"""Every app entry point that resolves a detector's labels reads and writes its vector cache (#5763).

The labelset passes read the on-disk label-vector cache before an origin file
and write back what they resolve, but only for a context whose
``label_cache_id`` names a registry detector.  Each entry point sets it in its
own way, so each is pinned here through the real code path:

* **Load** (``POST /api/detectors/registry/load``): a detector loaded, unloaded
  and loaded again makes no origin call the second time and trains the same head.
* **Find**'s cold path: two runs resolve each off-dataset label once in total.
* **AutoFind and portable export** (``resolve_or_train_detector`` on a
  never-loaded detector): the throwaway context reads the cache.
* **The CLI autodetect**: a detector the registry knows by name reads it.
* **``POST /api/find/check-labels``** counts a cached label as resolved instead of
  fetching and embedding it again.

Every label here is off-dataset (its md5 and name match nothing loaded), so
without the cache each one goes down the origin path, which is stubbed with a
counter that hands back the vector the label's source media holds.
"""

from __future__ import annotations

import numpy as np
import pytest

import app as app_module
from tests import load_detector_and_wait
from vtscore.datasets.labelset import LabeledElement, LabelSet
from vtscore.detectors import labelset_embeddings
from vtscore.detectors.registry import register_detector
from vtscore.detectors.store import _detector_path, _write_detector
from vtscore.embedding.media_vectors import media_embedding
from vtsearch.state import snapshot_medias

_GOOD_IDS = [1, 2, 3, 4, 5, 6]
_BAD_IDS = [7, 8, 9, 10, 11, 12]


def _off_dataset_md5(cid: int) -> str:
    return f"offdataset{cid:022d}"


def _write_off_dataset_detector(name: str, snap: dict, media_type: str) -> tuple[str, dict[str, int]]:
    """Register a detector whose labels stand for *snap*'s medias but resolve in no loaded dataset.

    Returns its registry id and a map from each label's md5 to the cid whose
    vector the origin stub hands back for it.
    """
    elements, source = [], {}
    for cid in _GOOD_IDS + _BAD_IDS:
        md5 = _off_dataset_md5(cid)
        source[md5] = cid
        label = "good" if cid in _GOOD_IDS else "bad"
        elements.append(LabeledElement(md5=md5, label=label, origin_name=f"{md5}.bin", filename=f"{md5}.bin"))
    data = {
        "name": name,
        "text_query": "",
        "media_example": "",
        "media_type": media_type,
        "examples": [],
        "labelset": LabelSet(elements).to_dict(),
    }
    _write_detector(_detector_path(name), data)
    entry = register_detector(name=name, media_type=media_type, num_training=len(elements))
    assert snap, "the default dataset must be loaded"
    return entry["id"], source


@pytest.fixture
def origin(monkeypatch):
    """Replace the training-vector origin path; record each element it embeds.

    The stand-in vector is the one the label's source media holds in the
    requested embedder, so the head the labels train is a real one.
    """
    snap = snapshot_medias()
    calls: list[str] = []
    source: dict[str, int] = {}

    def _embed_one(elem, *, media_type, embedder_name):
        calls.append(elem.md5)
        cid = source.get(elem.md5)
        if cid is None:
            return None
        vec = media_embedding(snap[cid], embedder_name or None)
        return labelset_embeddings._LabelVector(np.array(vec, copy=True), None) if vec is not None else None

    monkeypatch.setattr(labelset_embeddings, "_embed_one", _embed_one)
    return calls, source


def _media_type(snap: dict) -> str:
    return next(iter(snap.values())).get("media_type", "audio")


class TestLoad:
    def test_a_second_load_reads_the_cache_and_trains_the_same_head(self, client, origin):
        from vtscore.detectors.training import score_rows_with_model, scoring_rows_for_snap
        from vtscore.state.core import get_detector_context

        calls, source = origin
        snap = snapshot_medias()
        detector_id, labels = _write_off_dataset_detector("cache-load", snap, _media_type(snap))
        source.update(labels)

        load_detector_and_wait(client, detector_id)
        first = get_detector_context(detector_id)
        assert first is not None and first.model is not None
        assert first.label_cache_id == detector_id
        assert len(calls) == len(labels), "the first Load should resolve every off-dataset label once"
        rows = scoring_rows_for_snap(snap, first.embedder or None)
        first_scores = np.asarray(score_rows_with_model(first.model, rows)[0])
        first_threshold = first.threshold

        res = client.post(f"/api/detectors/registry/{detector_id}/unload")
        assert res.status_code == 200
        assert get_detector_context(detector_id) is None
        load_detector_and_wait(client, detector_id)
        second = get_detector_context(detector_id)
        assert second is not None and second is not first

        assert len(calls) == len(labels), "the second Load went back to the labels' origins"
        assert second.threshold == first_threshold
        np.testing.assert_array_equal(np.asarray(score_rows_with_model(second.model, rows)[0]), first_scores)


class TestFind:
    def test_two_find_runs_resolve_each_label_once(self, monkeypatch, origin):
        from vtsearch.routes.detectors import find as find_mod

        calls, source = origin
        snap = snapshot_medias()
        detector_id, labels = _write_off_dataset_detector("cache-find", snap, _media_type(snap))
        source.update(labels)
        from vtscore.detectors.registry import get_detector

        entry = get_detector(detector_id)
        assert entry is not None
        monkeypatch.setattr(find_mod, "_load_find_dataset_medias", lambda ds: dict(snap))
        with app_module.app.test_request_context("/api/find"):
            for run in range(2):
                dc = find_mod._build_detector_config(entry)  # a fresh config per run
                find_mod._score_dataset({"name": f"run-{run}", "pkl_path": "ignored"}, [dc], 0, 0)
                assert dc["cold_ctx"].label_cache_id == detector_id
                assert dc["cold_ctx"].detector_id == "", "record_detector_embedder must stay a no-op"

        assert sorted(calls) == sorted(labels), (
            f"{len(calls)} origin resolutions for {len(labels)} labels over two Find runs"
        )


class TestAutoFindAndExport:
    def test_a_never_loaded_detector_reads_the_cache(self, origin):
        from vtscore.detectors.model_loading import resolve_or_train_detector
        from vtscore.detectors.store import _read_detector

        calls, source = origin
        snap = snapshot_medias()
        media_type = _media_type(snap)
        detector_id, labels = _write_off_dataset_detector("cache-autofind", snap, media_type)
        source.update(labels)
        det_data = _read_detector(_detector_path("cache-autofind"))

        trained: list = []
        for _ in range(2):
            mlp, _threshold, _diag = resolve_or_train_detector(
                detector_id,
                det_data,
                media_type,
                snap,
                on_progress=lambda *a, **k: None,
                use_loaded_context=False,
                ctx_sink=trained,
            )
            assert mlp is not None

        assert len(calls) == len(labels), "the second never-loaded train went back to the origins"
        assert [ctx.label_cache_id for ctx in trained] == [detector_id, detector_id]
        assert all(ctx.detector_id == "" for ctx in trained)

    def test_a_name_that_is_not_a_registry_id_gets_no_cache(self, origin):
        from vtscore.detectors.model_loading import resolve_or_train_detector
        from vtscore.detectors.store import _read_detector

        calls, source = origin
        snap = snapshot_medias()
        media_type = _media_type(snap)
        _detector_id, labels = _write_off_dataset_detector("cache-by-name", snap, media_type)
        source.update(labels)
        det_data = _read_detector(_detector_path("cache-by-name"))

        trained: list = []
        resolve_or_train_detector(
            "cache-by-name",  # AutoFind's fallback for a detector the registry does not list
            det_data,
            media_type,
            snap,
            on_progress=lambda *a, **k: None,
            use_loaded_context=False,
            ctx_sink=trained,
        )
        assert trained and trained[0].label_cache_id == ""


class TestCli:
    def test_the_cli_reads_the_cache_of_a_detector_the_registry_knows(self, origin):
        from vtscore.cli.detectors import _load_and_train_detectors

        calls, source = origin
        snap = snapshot_medias()
        media_type = _media_type(snap)
        _detector_id, labels = _write_off_dataset_detector("cache-cli", snap, media_type)
        source.update(labels)

        _load_and_train_detectors(["cache-cli"], media_type, dict(snap))
        assert len(calls) == len(labels)
        _load_and_train_detectors(["cache-cli"], media_type, dict(snap))
        assert len(calls) == len(labels), "the second CLI run went back to the labels' origins"


class TestCheckLabels:
    def test_a_cached_label_counts_as_resolved_without_being_embedded(self, monkeypatch, origin):
        from vtscore.detectors import resolver
        from vtscore.detectors.model_loading import resolve_or_train_detector
        from vtscore.detectors.registry import get_detector
        from vtscore.detectors.store import _read_detector
        from vtsearch.routes.detectors import find as find_mod

        calls, source = origin
        snap = snapshot_medias()
        media_type = _media_type(snap)
        detector_id, labels = _write_off_dataset_detector("cache-check", snap, media_type)
        det_data = _read_detector(_detector_path("cache-check"))
        # Cache every label but the last Bad: its origin stub finds no source media.
        source.update({md5: cid for md5, cid in labels.items() if cid != _BAD_IDS[-1]})
        resolve_or_train_detector(
            detector_id, det_data, media_type, snap, on_progress=lambda *a, **k: None, use_loaded_context=False
        )

        handed: list[list[dict]] = []

        def _resolve(lbls, media_type, *a, **k):
            handed.append(list(lbls))
            out = resolver.ResolvedLabels()
            out.total_count = len(lbls)
            out.missing_entries = list(lbls)
            return out

        monkeypatch.setattr(resolver, "resolve_label_embeddings", _resolve)
        entry = get_detector(detector_id)
        assert entry is not None
        warning = find_mod._check_detector_warning(entry, [])

        assert [lbl["md5"] for lbl in handed[0]] == [_off_dataset_md5(_BAD_IDS[-1])], (
            "check-labels re-resolved labels whose vectors are cached"
        )
        assert warning == {
            "detector_name": "cache-check",
            "total_labels": len(labels),
            "resolved_labels": len(labels) - 1,
            "failed_labels": 1,
        }
        assert len(calls) == len(labels)
