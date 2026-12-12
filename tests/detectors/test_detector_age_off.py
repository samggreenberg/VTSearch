"""Detector Age-Off: ``GET /api/detectors/registry`` ages off label-vector caches (#5764).

The listing sweeps a detector's aged-off caches the way the dataset listing
unregisters an expired dataset, with one difference: only the cached vectors
go, never the detector or its labels.  Every entry then carries the two fields
the dashboard's Age-Off column reads: ``vectors_cached`` and
``vectors_expires_at`` (the detector's own embedder's date, else the earliest).
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from vtscore.datasets.labelset import LabelSet
from vtscore.detectors import label_vector_cache as cache
from vtscore.detectors.registry import VECTOR_CACHE_KEY, get_detector, register_detector, update_detector
from vtscore.detectors.store import _detector_path, _write_detector

DAY = 86400.0
EMB = "emb_a"
OTHER_EMB = "emb_b"


@pytest.fixture
def det_id() -> str:
    name = "Age-off detector"
    _write_detector(_detector_path(name), {"name": name, "media_type": "image", "labelset": LabelSet([]).to_dict()})
    return register_detector(name=name, media_type="image")["id"]


def _cache(det_id: str, *, embedder: str = EMB, max_age_days: float | None, written: float, eid: str = "el-1") -> None:
    """Cache one label's vector in *embedder*, as written at *written* under *max_age_days*."""
    vec = np.random.default_rng(42).standard_normal(8).astype(np.float32)
    assert cache.write_vectors(det_id, embedder, {eid: (vec, None)}, dim=8, max_age_days=max_age_days, now=written)


def _listed(client, det_id: str) -> dict:
    res = client.get("/api/detectors/registry")
    assert res.status_code == 200
    (entry,) = [d for d in res.get_json()["detectors"] if d["id"] == det_id]
    return entry


def _registry_entry(det_id: str) -> dict:
    entry = get_detector(det_id)
    assert entry is not None
    return entry


def _embedder_dirs(det_id: str) -> list[str]:
    det_dir = cache.detector_cache_dir(det_id)
    return sorted(p.name for p in det_dir.iterdir()) if det_dir.is_dir() else []


class TestFields:
    def test_a_detector_with_nothing_cached(self, client, det_id):
        entry = _listed(client, det_id)
        assert entry["vectors_cached"] is False
        assert entry["vectors_expires_at"] is None

    def test_a_live_cache_lists_its_date(self, client, det_id):
        now = time.time()
        _cache(det_id, max_age_days=7, written=now)
        entry = _listed(client, det_id)
        assert entry["vectors_cached"] is True
        assert entry["vectors_expires_at"] == pytest.approx(now + 7 * DAY)

    def test_a_cache_stamped_without_an_age_off_never_ages_off(self, client, det_id):
        _cache(det_id, max_age_days=None, written=time.time())
        entry = _listed(client, det_id)
        assert entry["vectors_cached"] is True
        assert entry["vectors_expires_at"] is None

    def test_a_cache_whose_entries_were_all_pruned_counts_as_nothing_cached(self, client, det_id):
        _cache(det_id, max_age_days=7, written=time.time())
        assert cache.prune(det_id, []) == 1
        assert _registry_entry(det_id)[VECTOR_CACHE_KEY][EMB]["entries"] == 0
        entry = _listed(client, det_id)
        assert entry["vectors_cached"] is False
        assert entry["vectors_expires_at"] is None


class TestWhichDate:
    """With caches in two embedders, the detector's own embedder decides the date."""

    @pytest.fixture
    def two_caches(self, det_id) -> tuple[float, float]:
        now = time.time()
        _cache(det_id, embedder=EMB, max_age_days=3, written=now)
        _cache(det_id, embedder=OTHER_EMB, max_age_days=10, written=now)
        return now + 3 * DAY, now + 10 * DAY

    def test_the_detectors_embedder_wins(self, client, det_id, two_caches):
        update_detector(det_id, embedder=OTHER_EMB)
        assert _listed(client, det_id)["vectors_expires_at"] == pytest.approx(two_caches[1])

    def test_else_the_earliest_date(self, client, det_id, two_caches):
        update_detector(det_id, embedder="emb_with_nothing_cached")
        assert _listed(client, det_id)["vectors_expires_at"] == pytest.approx(two_caches[0])

    def test_the_detectors_embedder_wins_even_when_it_never_ages_off(self, client, det_id, two_caches):
        _cache(det_id, embedder="emb_forever", max_age_days=None, written=time.time())
        update_detector(det_id, embedder="emb_forever")
        assert _listed(client, det_id)["vectors_expires_at"] is None


class TestSweep:
    def test_an_aged_off_cache_is_deleted_and_the_detector_stays(self, client, det_id):
        _cache(det_id, max_age_days=1, written=time.time() - 10 * DAY)
        assert _embedder_dirs(det_id) == [EMB]

        entry = _listed(client, det_id)

        assert entry["vectors_cached"] is False
        assert entry["vectors_expires_at"] is None
        assert _embedder_dirs(det_id) == []
        assert VECTOR_CACHE_KEY not in _registry_entry(det_id)
        assert _detector_path(entry["name"]).exists()

    def test_only_the_aged_off_embedder_goes(self, client, det_id):
        now = time.time()
        _cache(det_id, embedder=EMB, max_age_days=1, written=now - 10 * DAY)
        _cache(det_id, embedder=OTHER_EMB, max_age_days=30, written=now)

        entry = _listed(client, det_id)

        assert _embedder_dirs(det_id) == [OTHER_EMB]
        assert set(_registry_entry(det_id)[VECTOR_CACHE_KEY]) == {OTHER_EMB}
        assert entry["vectors_cached"] is True
        assert entry["vectors_expires_at"] == pytest.approx(now + 30 * DAY)

    def test_a_listing_reads_no_cache_while_nothing_has_aged_off(self, client, det_id, monkeypatch):
        _cache(det_id, max_age_days=30, written=time.time())
        calls: list[str] = []
        monkeypatch.setattr(cache, "delete_expired", lambda detector_id, **_: calls.append(detector_id) or [])
        monkeypatch.setattr(cache, "cache_summary", lambda detector_id: calls.append(detector_id) or {})

        assert _listed(client, det_id)["vectors_cached"] is True
        assert calls == []

    def test_a_cache_that_cannot_be_deleted_still_lists_as_aged_off(self, client, det_id, monkeypatch):
        _cache(det_id, max_age_days=1, written=time.time() - 10 * DAY)

        def refuse(detector_id, **_):
            raise OSError("read-only file system")

        monkeypatch.setattr(cache, "delete_expired", refuse)

        entry = _listed(client, det_id)

        assert entry["vectors_cached"] is False
        assert entry["vectors_expires_at"] is None
        assert _embedder_dirs(det_id) == [EMB]
