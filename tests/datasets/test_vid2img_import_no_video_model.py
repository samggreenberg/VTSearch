"""An image import whose videos become frames never asks for a video model (#5747).

Video → Images turns each video into PNG frames before anything is embedded,
so the image dataset it lands in needs the image embedder and nothing else.  A
video embedder reached at any point of the import - the embed stage, a
post-import warm-up, a thumbnail - is a model download on a machine that has
only the image model cached, and a failure on one that is offline.
"""

from __future__ import annotations

import io
import json
import time

import numpy as np
import pytest

from vtscore.concurrency.progress import loading_tasks

_IMAGE_ROW = {"source_type": "image", "converter": None, "params": {}}
_VIDEO_ROW = {"source_type": "video", "converter": "video2image", "params": {"n_clips": "3"}}
_SPECS = [_IMAGE_ROW, _VIDEO_ROW]

#: Each video embedder's entry points that load or run its model.
_VIDEO_EMBEDDER_ENTRY_POINTS = ("load_models", "embed_media", "embed_media_bulk", "embed_text", "loaded_backbone")


@pytest.fixture
def mixed_folder(tmp_path):
    """Three distinct PNGs and one 2-second MP4 (3 frames come out of it)."""
    from PIL import Image

    from vtscore.utils.synthetic.video import _encode_frames

    folder = tmp_path / "mixed"
    folder.mkdir()
    for i, color in enumerate(("red", "green", "blue")):
        Image.new("RGB", (32, 32), color).save(folder / f"photo{i}.png")
    frames = [np.full((64, 64, 3), fill_value=(i * 13) % 256, dtype=np.uint8) for i in range(20)]
    _encode_frames(folder / "clip.mp4", frames, fps=10)
    return folder


@pytest.fixture
def video_model_calls(monkeypatch):
    """Record every call into a video embedder, and every embedder a warm-up is asked for."""
    from vtscore.embedding import loader
    from vtscore.media import all_embedders

    calls: list[str] = []

    def _recording(label, original):
        def _call(*args, **kwargs):
            calls.append(label)
            return original(*args, **kwargs)

        return _call

    video_names = set()
    for emb in all_embedders():
        if emb.media_type_id != "video":
            continue
        video_names.add(emb.name)
        for method in _VIDEO_EMBEDDER_ENTRY_POINTS:
            monkeypatch.setattr(emb, method, _recording(f"{emb.name}.{method}", getattr(emb, method)))
    assert video_names, "no video embedder is registered; this test's premise is gone"

    # The post-import warm-up runs on a daemon thread; record what it is asked
    # to warm instead of racing it.
    def _warm(embedder_names=None):
        names = list(embedder_names) if embedder_names is not None else loader.predict_embedders_to_preload()
        calls.extend(f"warm-up of {n}" for n in names if n in video_names)

    monkeypatch.setattr(loader, "smart_preload_in_background", _warm)
    return calls


@pytest.fixture(autouse=True)
def _bulk_embed_through_the_stub(monkeypatch):
    """Route each embedder's own bulk path through the stubbed ``embed_media``."""
    from vtscore.media import all_embedders

    for emb in all_embedders():
        monkeypatch.setattr(emb, "_embed_media_bulk_impl", lambda ms, emb=emb: [emb.embed_media(m) for m in ms])


def _finish(resp) -> list[dict]:
    """Wait for every task the import *resp* started; return them."""
    assert resp.status_code == 200, resp.get_data(as_text=True)
    task_ids = resp.get_json()["task_ids"]
    deadline = time.monotonic() + 60
    for task_id in task_ids:
        while not loading_tasks.is_finished(task_id) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert loading_tasks.is_finished(task_id), "import never finished"
    return [t for t in loading_tasks.list_tasks() if t["task_id"] in task_ids]


def _browse(client, dataset_id: str) -> list[dict]:
    """Every media of *dataset_id*, each thumbnail fetched as the grid would."""
    headers = {"X-Dataset-Id": dataset_id}
    ids = [m["id"] for m in client.get("/api/medias/ids", headers=headers).get_json()]
    for media_id in ids:
        assert client.get(f"/api/medias/{media_id}/thumbnail", headers=headers).status_code == 200
    return client.post("/api/medias/batch", json={"ids": ids}, headers=headers).get_json()


@pytest.mark.parametrize(
    "fields",
    [
        {"media_type": "image", "source_specs": _SPECS},
        {"media_type": "image", "source_specs": _SPECS, "reference_files": "true"},
        {"outputs": [{"media_type": "image", "category": "image", "source_specs": _SPECS}]},
    ],
    ids=["copied", "referenced", "multi-dataset-output"],
)
def test_folder_import(client, mixed_folder, video_model_calls, fields):
    (task,) = _finish(
        client.post(
            "/api/dataset/import/server_folder", json={"path": str(mixed_folder), "autofind": "false", **fields}
        )
    )

    assert task["error"] is None
    medias = _browse(client, task["dataset_id"])
    assert len(medias) == 6, "3 photos + 3 frames"
    assert {m["media_type"] for m in medias} == {"image"}
    assert video_model_calls == []


def test_browser_folder_upload(client, mixed_folder, video_model_calls):
    files = [(io.BytesIO(p.read_bytes()), f"mixed/{p.name}") for p in sorted(mixed_folder.iterdir())]
    resp = client.post(
        "/api/dataset/import-local-folder",
        data={"media_type": "image", "autofind": "false", "source_specs": json.dumps(_SPECS), "files": files},
        content_type="multipart/form-data",
    )
    (task,) = _finish(resp)

    assert task["error"] is None
    assert len(_browse(client, task["dataset_id"])) == 6
    assert video_model_calls == []
