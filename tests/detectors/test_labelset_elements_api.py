"""Tests for the labelset-driven right-pane API surface.

These cover three concerns introduced together so that a detector loaded
against a different dataset still shows its training labels on the right:

* ``POST /api/detectors/<name>/labels/<id>/vote`` - set an absolute
  ``target`` (``good`` / ``bad`` / ``remove``) on a saved labelset element
  (origin-keyed, dataset-agnostic), idempotent under stale-tab repeats.
* ``sync_labels_to_loaded_detector`` is now non-destructive across datasets:
  a vote in dataset B no longer wipes labels saved from dataset A.
"""

from __future__ import annotations

import shutil

import pytest

from vtsearch.settings import get_detectors_dir
from vtscore.utils.hashing import content_md5


@pytest.fixture(autouse=True)
def clean_detectors_dir():
    tm_dir = get_detectors_dir()
    if tm_dir.is_dir():
        shutil.rmtree(tm_dir)
    yield
    tm_dir = get_detectors_dir()
    if tm_dir.is_dir():
        shutil.rmtree(tm_dir)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _seed_cross_dataset_model(tm_name: str = "cross-ds-model", *, mark_loaded: bool = True) -> str:
    """Write a detector whose labelset references a *different* dataset.

    The labels' origins use importer ``"ds_a"`` so they don't resolve against
    the test medias (which use importer ``"test"``).

    When *mark_loaded* is ``True`` (default), also registers a
    :class:`DetectorContext` and marks the model as loaded; convenient for
    tests that exercise the labels-detail / vote APIs without running the
    real load task.  When ``False``, only the on-disk model + registry
    entry are created, so a subsequent ``POST /api/detectors/registry/load``
    triggers the full load task.
    """
    from vtscore.detectors.registry import (
        add_loaded_detector_id,
        register_detector,
        reset_for_tests,
    )
    from vtscore.detectors.store import _detector_path, _write_detector
    from vtscore.state.core import (
        DetectorContext,
        register_detector_context,
        set_thread_detector_context,
    )

    reset_for_tests()

    labelset = {
        "labels": [
            {
                "md5": "a1" * 16,
                "label": "good",
                "origin": {"importer": "ds_a", "params": {"size": "100"}},
                "origin_name": "alpha.wav",
                "filename": "alpha.wav",
            },
            {
                "md5": "b2" * 16,
                "label": "good",
                "origin": {"importer": "ds_a", "params": {"size": "100"}},
                "origin_name": "beta.wav",
                "filename": "beta.wav",
            },
            {
                "md5": "c3" * 16,
                "label": "bad",
                "origin": {"importer": "ds_a", "params": {"size": "100"}},
                "origin_name": "gamma.wav",
                "filename": "gamma.wav",
            },
        ]
    }
    _write_detector(
        _detector_path(tm_name),
        {
            "name": tm_name,
            "text_query": "",
            "media_type": "audio",
            "examples": [],
            "labelset": labelset,
        },
    )

    entry = register_detector(
        name=tm_name,
        media_type="audio",
    )
    detector_id = entry["id"]
    if mark_loaded:
        add_loaded_detector_id(detector_id)
        det_ctx = DetectorContext(detector_id)
        register_detector_context(det_ctx)
        set_thread_detector_context(det_ctx)
    return detector_id


# ---------------------------------------------------------------------------
# GET /api/detectors/<name>/labels-detail
# ---------------------------------------------------------------------------


class TestLabelsDetail:
    def test_returns_404_for_unknown_model(self, client):
        res = client.get("/api/detectors/does-not-exist/labels-detail")
        assert res.status_code == 404

    def test_lists_saved_labels_independent_of_loaded_dataset(self, client):
        """Right-pane data source must surface labels that don't resolve into
        the active dataset; the whole point of the labelset-driven pane."""
        _seed_cross_dataset_model()

        res = client.get("/api/detectors/cross-ds-model/labels-detail")
        assert res.status_code == 200
        body = res.get_json()

        assert body["media_type"] == "audio"
        assert len(body["good"]) == 2
        assert len(body["bad"]) == 1

        ids = {e["id"] for e in body["good"] + body["bad"]}
        assert len(ids) == 3, "ids must be unique per element"

        for elem in body["good"] + body["bad"]:
            # Cross-dataset: nothing resolves into the active dataset.
            assert elem["cid"] is None
            assert elem["media_type"] == "audio"
            assert elem["name"]  # display string non-empty
            # No region boxes were seeded, so the field is present but null.
            assert elem["region_box"] is None

    def test_region_box_surfaces_in_label_view(self, client):
        """A region-voted good label exposes its box so the Good pile can bust
        the thumbnail cache when the voted region changes."""
        from vtscore.detectors.registry import register_detector, reset_for_tests
        from vtscore.detectors.store import _detector_path, _write_detector

        reset_for_tests()
        _write_detector(
            _detector_path("region-model"),
            {
                "name": "region-model",
                "text_query": "",
                "media_type": "image",
                "examples": [],
                "labelset": {
                    "labels": [
                        {
                            "md5": "d4" * 16,
                            "label": "good",
                            "origin": {"importer": "ds_a", "params": {}},
                            "origin_name": "boxed.png",
                            "filename": "boxed.png",
                            "region_box": [0.1, 0.2, 0.7, 0.8],
                        },
                    ]
                },
            },
        )
        register_detector(name="region-model", media_type="image")

        body = client.get("/api/detectors/region-model/labels-detail").get_json()
        assert body["good"][0]["region_box"] == [0.1, 0.2, 0.7, 0.8]

    def test_out_of_dataset_label_is_blurred_by_the_rules_on_its_own_metadata(self, client):
        """A stored label outside the loaded dataset has no override and no
        dataset metadata, so the route applies ``blur_rules`` to the label's own
        stored metadata (#5696); a label with none stays sharp."""
        import vtsearch.settings as settings_mod
        from vtscore.detectors.registry import register_detector, reset_for_tests
        from vtscore.detectors.store import _detector_path, _write_detector

        reset_for_tests()
        origin = {"importer": "ds_a", "params": {}}
        _write_detector(
            _detector_path("blur-model"),
            {
                "name": "blur-model",
                "text_query": "",
                "media_type": "image",
                "examples": [],
                "labelset": {
                    "labels": [
                        {
                            "md5": "e5" * 16,
                            "label": "good",
                            "origin": origin,
                            "origin_name": "hot.png",
                            "metadata": {"Porn:": "0.95"},
                        },
                        {
                            "md5": "f6" * 16,
                            "label": "good",
                            "origin": origin,
                            "origin_name": "mild.png",
                            "metadata": {"Porn": 0.2},
                        },
                        {"md5": "a7" * 16, "label": "bad", "origin": origin, "origin_name": "bare.png"},
                    ]
                },
            },
        )
        register_detector(name="blur-model", media_type="image")
        settings_mod.set_blur_rules([{"field": "Porn", "op": ">=", "value": 0.8}])

        body = client.get("/api/detectors/blur-model/labels-detail").get_json()
        by_name = {e["origin_name"]: e for e in body["good"] + body["bad"]}
        assert by_name["hot.png"]["blurred"] is True
        assert by_name["mild.png"]["blurred"] is False
        assert by_name["bare.png"]["blurred"] is False

        settings_mod.set_blur_rules([])
        body = client.get("/api/detectors/blur-model/labels-detail").get_json()
        assert not any(e["blurred"] for e in body["good"] + body["bad"])


# ---------------------------------------------------------------------------
# resolve_current_dataset_cid: threaded lookups short-circuit the rebuild
# ---------------------------------------------------------------------------


class TestResolveWithThreadedLookups:
    """`resolve_current_dataset_cid` accepts a pre-built ``build_media_lookup``
    triple so loop callers resolve every element against one set of tables
    instead of rebuilding them (O(labels × N) → O(N + labels))."""

    def _elem(self):
        from vtscore.datasets.labelset import LabeledElement

        return LabeledElement.from_dict(
            {
                "md5": "a1" * 16,
                "label": "good",
                "origin": {"importer": "test", "params": {}},
                "origin_name": "alpha.wav",
                "filename": "alpha.wav",
            }
        )

    def test_passing_lookups_skips_snapshot_and_rebuild(self, monkeypatch):
        """When ``lookups`` is passed, neither ``snapshot_medias`` nor
        ``build_media_lookup`` runs; resolution uses the supplied tables."""
        import vtscore.state as state_mod
        from vtscore.detectors.labelset_elements import resolve_current_dataset_cid
        from vtscore.state.media_lookup import build_media_lookup

        media = {
            7: {
                "id": 7,
                "md5": "a1" * 16,
                "origin": {"importer": "test", "params": {}},
                "origin_name": "alpha.wav",
            }
        }
        lookups = build_media_lookup(media)

        def _boom(*args, **kwargs):
            raise AssertionError("per-call rebuild must be short-circuited when lookups are provided")

        monkeypatch.setattr(state_mod, "snapshot_medias", _boom)
        monkeypatch.setattr(state_mod, "build_media_lookup", _boom)

        assert resolve_current_dataset_cid(self._elem(), lookups) == 7

    def test_no_lookups_falls_back_to_snapshot_build(self, monkeypatch):
        """Without ``lookups`` the single-element path builds tables from a
        fresh snapshot; an empty snapshot resolves to ``None``."""
        import vtscore.state as state_mod
        from vtscore.detectors.labelset_elements import resolve_current_dataset_cid

        monkeypatch.setattr(state_mod, "snapshot_medias", lambda: {})
        assert resolve_current_dataset_cid(self._elem()) is None


# ---------------------------------------------------------------------------
# POST /api/detectors/<name>/labels/<id>/vote
# ---------------------------------------------------------------------------


class TestLabelElementVote:
    def test_flip_label(self, client):
        _seed_cross_dataset_model()
        detail = client.get("/api/detectors/cross-ds-model/labels-detail").get_json()
        elem = detail["good"][0]

        res = client.post(
            f"/api/detectors/cross-ds-model/labels/{elem['id']}/vote",
            json={"target": "bad"},
        )
        assert res.status_code == 200
        assert res.get_json()["action"] == "flipped"

        after = client.get("/api/detectors/cross-ds-model/labels-detail").get_json()
        assert len(after["good"]) == 1
        assert len(after["bad"]) == 2
        assert any(e["id"] == elem["id"] for e in after["bad"])

    def test_remove_target_removes_element(self, client):
        _seed_cross_dataset_model()
        detail = client.get("/api/detectors/cross-ds-model/labels-detail").get_json()
        elem = detail["good"][0]

        res = client.post(
            f"/api/detectors/cross-ds-model/labels/{elem['id']}/vote",
            json={"target": "remove"},
        )
        assert res.status_code == 200
        assert res.get_json()["action"] == "removed"

        after = client.get("/api/detectors/cross-ds-model/labels-detail").get_json()
        assert len(after["good"]) == 1
        assert len(after["bad"]) == 1
        assert not any(e["id"] == elem["id"] for e in after["good"] + after["bad"])

    def test_reassert_current_label_is_idempotent_noop(self, client):
        """H1: target == current label leaves the element in place.

        A stale tab re-asserting an element's existing label must not flip it
        off the labelset (the toggle bug the absolute-target migration closed).
        """
        _seed_cross_dataset_model()
        detail = client.get("/api/detectors/cross-ds-model/labels-detail").get_json()
        elem = detail["good"][0]

        res = client.post(
            f"/api/detectors/cross-ds-model/labels/{elem['id']}/vote",
            json={"target": "good"},
        )
        assert res.status_code == 200
        assert res.get_json()["action"] == "unchanged"

        after = client.get("/api/detectors/cross-ds-model/labels-detail").get_json()
        assert len(after["good"]) == 2
        assert any(e["id"] == elem["id"] for e in after["good"])

    def test_unknown_id_404(self, client):
        _seed_cross_dataset_model()
        res = client.post(
            "/api/detectors/cross-ds-model/labels/deadbeef/vote",
            json={"target": "good"},
        )
        assert res.status_code == 404

    def test_invalid_target_value_422(self, client):
        _seed_cross_dataset_model()
        detail = client.get("/api/detectors/cross-ds-model/labels-detail").get_json()
        elem = detail["good"][0]
        res = client.post(
            f"/api/detectors/cross-ds-model/labels/{elem['id']}/vote",
            json={"target": "maybe"},
        )
        # Schema-level OneOf validation → 422 with the standard errors envelope.
        assert res.status_code == 422
        assert "target" in res.get_json()["errors"]["json"]


# ---------------------------------------------------------------------------
# GET /api/detectors/<name>/labels/<id>/thumbnail
# ---------------------------------------------------------------------------


class TestLabelElementThumbnail:
    """The thumbnail endpoint is what the right-pane labelset list uses for
    every entry, so it must stay much smaller than ``/preview`` (which serves
    the full original file)."""

    def test_returns_404_for_unknown_model(self, client):
        res = client.get("/api/detectors/does-not-exist/labels/abc123/thumbnail")
        assert res.status_code == 404

    def test_returns_404_for_unknown_element(self, client):
        _seed_cross_dataset_model()
        res = client.get("/api/detectors/cross-ds-model/labels/deadbeef/thumbnail")
        assert res.status_code == 404

    def test_returns_404_when_file_unavailable_cross_dataset(self, client):
        """Cross-dataset elements with a fake importer can't be resolved on
        disk; the route should 404 cleanly, not 500."""
        _seed_cross_dataset_model()
        detail = client.get("/api/detectors/cross-ds-model/labels-detail").get_json()
        target = detail["good"][0]
        res = client.get(f"/api/detectors/cross-ds-model/labels/{target['id']}/thumbnail")
        assert res.status_code == 404

    def test_serves_in_dataset_image_with_only_media_path(self, client, tmp_path):
        """Regression: a thin-loaded image (``media_path`` set, ``media_bytes``
        absent) - e.g. a local-folder import - must serve a thumbnail, just as
        the center viewer's ``/api/medias/<id>/image`` does. The in-memory fast
        path used to read ``media_bytes`` only and, finding none, fell through
        to origin resolution that 404s, so the right pane showed no thumbnails
        even though clicking an entry rendered the full image fine.
        """

        from tests.helpers import make_png_bytes

        from vtscore.datasets.labelset import LabelSet
        from vtscore.detectors.labelset_elements import stable_element_id
        from vtscore.detectors.registry import register_detector
        from vtscore.detectors.store import _detector_path, _write_detector
        from vtsearch.state import medias

        png = make_png_bytes(color=(10, 20, 30))
        img_file = tmp_path / "folder_img.png"
        img_file.write_bytes(png)
        md5 = content_md5(png)

        origin = {"importer": "folder", "params": {"path": str(tmp_path)}}
        cid = 987654
        media = {
            "id": cid,
            "media_type": "image",
            "embedder": "siglip",
            "md5": md5,
            "filename": "folder_img.png",
            # Thin load: only a path on disk, no bytes held in memory.
            "media_path": str(img_file),
            "origin": origin,
            "origin_name": "folder_img.png",
        }

        name = "folder-img-model"
        labelset = {
            "labels": [
                {
                    "md5": md5,
                    "label": "good",
                    "origin": origin,
                    "origin_name": "folder_img.png",
                    "filename": "folder_img.png",
                }
            ]
        }
        _write_detector(
            _detector_path(name),
            {
                "name": name,
                "text_query": "",
                "media_type": "image",
                "examples": [],
                "labelset": labelset,
            },
        )
        register_detector(name=name, media_type="image", num_training=1)
        element_id = stable_element_id(LabelSet.from_dict(labelset).elements[0])

        saved = dict(medias)
        medias[cid] = media
        try:
            res = client.get(f"/api/detectors/{name}/labels/{element_id}/thumbnail")
            assert res.status_code == 200, res.get_json()
            # The thumbnail route downscales/re-encodes the image (so a labelset
            # of many high-res items doesn't decode every full-size bitmap at
            # once), so assert a valid bounded image rather than byte-equality.
            import io  # noqa: PLC0415

            from PIL import Image  # noqa: PLC0415

            from vtscore.media.image.thumbnail import DEFAULT_MAX_DIM  # noqa: PLC0415

            assert res.mimetype in ("image/jpeg", "image/png")
            with Image.open(io.BytesIO(res.data)) as thumb_img:
                assert max(thumb_img.size) <= DEFAULT_MAX_DIM
        finally:
            medias.clear()
            medias.update(saved)


# ---------------------------------------------------------------------------
# Cross-dataset: voting in dataset B preserves dataset A's labels on disk
# ---------------------------------------------------------------------------


class TestCrossDatasetVoteDoesNotWipeLabels:
    """Regression test for the bug where opening a detector against a fresh
    dataset and casting a single vote would overwrite the on-disk labelset
    with just that vote, destroying everything trained on the prior dataset.
    """

    def test_vote_in_active_dataset_merges_with_saved_labelset(self, client):
        from vtscore.detectors.label_sync import sync_labels_to_loaded_detector
        from vtscore.detectors.store import _detector_path, _read_detector
        from vtsearch.state import good_votes

        _seed_cross_dataset_model()

        # Active-dataset votes (test medias use importer "test").
        good_votes[1] = None
        good_votes[2] = None

        sync_labels_to_loaded_detector()

        saved = _read_detector(_detector_path("cross-ds-model"))
        assert saved is not None
        keys = {
            (el.get("origin", {}).get("importer", ""), el.get("origin_name", "")) for el in saved["labelset"]["labels"]
        }
        # Cross-dataset (ds_a) labels survived.
        assert ("ds_a", "alpha.wav") in keys
        assert ("ds_a", "beta.wav") in keys
        assert ("ds_a", "gamma.wav") in keys
        # Active-dataset votes were merged in.
        assert any(imp == "test" for imp, _ in keys)


# ---------------------------------------------------------------------------
# Cross-dataset: training uses ALL labels' vectors, not just current dataset
# ---------------------------------------------------------------------------


class TestCrossDatasetMLPTraining:
    """When a detector is loaded against a different dataset, the saved
    labels' origins are resolved + re-embedded, the resulting vectors are
    cached on the DetectorContext, and head training uses them.

    Without this, only labels that happen to resolve into the active
    dataset would contribute; defeating the point of the labelset-driven
    pane (the user's labels would be invisible to the model)."""

    def _seed_with_resolvable_labelset(self, tmp_path, monkeypatch):
        """Seed a model whose labelset elements are all resolvable.

        Stubs ``resolve_file_context`` to yield a unique temp WAV file
        per element, so that ``embed_file`` (already stubbed in conftest to
        fake_embed_audio) yields deterministic, distinct vectors.
        """
        from contextlib import contextmanager
        from pathlib import Path

        from vtscore.media.audio.audio_generator import generate_wav

        files: dict[str, Path] = {}
        for name, freq in (("alpha.wav", 220), ("beta.wav", 330), ("gamma.wav", 440)):
            path = tmp_path / name
            path.write_bytes(generate_wav(freq, 0.1))
            files[name] = path

        @contextmanager
        def _fake_resolve_ctx(origin, origin_name="", filename=""):
            yield files.get(origin_name) or files.get(filename)

        # labelset_embeddings imports resolve_file_context inside _embed_one,
        # so patching the resolver symbol is enough; the function-level
        # import picks the patched value.
        import vtscore.detectors.labelset_embeddings as lt_mod
        import vtscore.detectors.resolver as resolver_mod

        monkeypatch.setattr(resolver_mod, "resolve_file_context", _fake_resolve_ctx)
        # Defensive: patch the binding inside labelset_embeddings too in case
        # it ever moves to a top-level import.
        if hasattr(lt_mod, "resolve_file_context"):
            monkeypatch.setattr(lt_mod, "resolve_file_context", _fake_resolve_ctx)

        return _seed_cross_dataset_model(mark_loaded=False)

    def test_load_resolves_and_embeds_cross_dataset_labels(self, client, tmp_path, monkeypatch):
        from vtscore.detectors.labelset_elements import stable_element_id
        from vtscore.state.core import get_detector_context

        detector_id = self._seed_with_resolvable_labelset(tmp_path, monkeypatch)

        # Trigger the load task via the public API (so the embed pass runs).
        _load_detector_and_wait_local(client, detector_id)

        det_ctx = get_detector_context(detector_id)
        assert det_ctx is not None, "Load task must register a DetectorContext"
        assert len(det_ctx.label_embeddings) == 3, (
            f"Expected all 3 cross-dataset labels embedded, got {list(det_ctx.label_embeddings)}"
        )
        assert det_ctx.model is not None, "Load must train a head from cross-dataset vectors"

        # Verify the cache is keyed by stable_element_id (so subsequent
        # lookups find the right vector).
        from vtscore.datasets.labelset import LabelSet
        from vtscore.detectors.store import _detector_path, _read_detector

        saved = _read_detector(_detector_path("cross-ds-model"))
        assert saved is not None
        ls = LabelSet.from_dict(saved["labelset"])
        for el in ls.elements:
            assert stable_element_id(el) in det_ctx.label_embeddings

    def test_learned_sort_uses_cross_dataset_labels_with_zero_active_votes(self, client, tmp_path, monkeypatch):
        """No active-dataset votes; yet learned-sort should still produce a
        ranked list, because training uses the cross-dataset labelset."""
        detector_id = self._seed_with_resolvable_labelset(tmp_path, monkeypatch)
        _load_detector_and_wait_local(client, detector_id)

        res = client.post("/api/learned-sort", json={"wait": True})
        assert res.status_code == 200, res.get_data(as_text=True)
        data = res.get_json()
        assert "results" in data and len(data["results"]) > 0
        assert "threshold" in data


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _load_detector_and_wait_local(client, detector_id, timeout=5.0):
    """Local copy of tests.load_detector_and_wait that doesn't reset state, so
    the labelset and registered detector context survive the load.
    """
    import time

    from vtscore.concurrency.progress import detector_loading_tasks
    from vtscore.state.core import get_detector_context, set_thread_detector_context

    res = client.post("/api/detectors/registry/load", json={"detector_id": detector_id})
    assert res.status_code in (200, 202), res.get_data(as_text=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        active = [t for t in detector_loading_tasks.list_tasks() if t.get("status") != "idle"]
        if not active:
            break
        time.sleep(0.05)

    det_ctx = get_detector_context(detector_id)
    if det_ctx is not None:
        set_thread_detector_context(det_ctx)
    return res
