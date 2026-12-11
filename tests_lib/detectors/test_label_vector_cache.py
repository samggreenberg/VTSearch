"""The detector label-vector cache store (#5762).

A detector's label vectors kept on disk, keyed by registry id, embedder and
element, so a warm Load reads them instead of resolving origins.  These tests
pin the store's contract: a hit is bit-identical to what was written; anything
that no longer matches (element, embedder, width, date) is deleted and misses;
prune, rename and unregister do what the plan says; and each embedder's cache
ages off on its own date.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
from numpy.typing import DTypeLike

import vtscore.config as config
from vtscore.detectors import label_vector_cache as cache
from vtscore.detectors import registry
from vtscore.media.structural import StructuralFeatures

DAY = 86400.0
T0 = 1_000_000_000.0
EMB = "emb_a"
OTHER_EMB = "emb_b"


@pytest.fixture(autouse=True)
def detectors_dir(tmp_path):
    """A scratch detectors directory, so the cache lands under ``tmp_path``."""
    scratch = dataclasses.replace(config.CoreConfig.from_settings(), detectors_dir=tmp_path / "detectors")
    config.register_core_config_builder(lambda path=None: scratch)
    return tmp_path / "detectors"


@pytest.fixture
def det_id() -> str:
    return registry.register_detector(name="Dog barks", media_type="image")["id"]


def _vec(seed: int, dim: int = 8, dtype: DTypeLike = np.float32) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(dim).astype(dtype)


def _write_vec(det_id: str, eid: str, vec: np.ndarray, *, box=None, embedder: str = EMB, **kwargs) -> int:
    kwargs.setdefault("dim", int(vec.shape[-1]))
    kwargs.setdefault("max_age_days", None)
    kwargs.setdefault("now", T0)
    return cache.write_vectors(det_id, embedder, {eid: (vec, box)}, **kwargs)


def _entry_files(det_id: str, embedder: str = EMB) -> list:
    edir = cache.detector_cache_dir(det_id) / embedder
    return sorted(p.name for p in edir.glob("*.npz"))


def _summary(det_id: str) -> dict | None:
    entry = registry.get_detector(det_id)
    assert entry is not None
    return entry.get(registry.VECTOR_CACHE_KEY)


class TestRoundTrip:
    def test_every_part_reads_back_bit_identical_with_its_dtype(self, det_id):
        vec = _vec(1, dtype=np.float16)
        rows = np.random.default_rng(2).standard_normal((5, 8)).astype(np.float32)
        feats = StructuralFeatures(
            keypoints=np.random.default_rng(3).random((6, 4)).astype(np.float16),
            descriptors=np.random.default_rng(4).integers(0, 256, (6, 128)).astype(np.uint8),
        )
        box = (0.1, 0.2, 0.6, 0.7)

        _write_vec(det_id, "e1", vec, box=box)
        cache.write_score_rows(det_id, EMB, {"e1": rows}, dim=8, max_age_days=None, now=T0)
        cache.write_local_features(det_id, EMB, {"e1": feats}, dim=8, max_age_days=None, now=T0)

        hit = cache.read_entry(det_id, EMB, "e1", dim=8, now=T0)
        assert hit is not None
        assert hit.element_id == "e1" and hit.embedder_name == EMB
        assert hit.vector is not None and hit.vector.dtype == np.float16
        assert hit.vector.tobytes() == vec.tobytes()
        assert hit.region_box == box
        assert hit.score_rows is not None and hit.score_rows.dtype == np.float32
        assert hit.score_rows.tobytes() == rows.tobytes()
        lf = hit.local_features
        assert lf is not None
        assert lf.keypoints.dtype == np.float16 and lf.keypoints.tobytes() == feats.keypoints.tobytes()
        assert lf.descriptors.dtype == np.uint8 and lf.descriptors.tobytes() == feats.descriptors.tobytes()

    def test_score_rows_given_as_a_list_read_back_as_their_stack(self, det_id):
        stack = np.random.default_rng(5).standard_normal((3, 8)).astype(np.float32)

        cache.write_score_rows(det_id, EMB, {"e1": list(stack)}, dim=8, max_age_days=None, now=T0)

        hit = cache.read_entry(det_id, EMB, "e1", dim=8, now=T0)
        assert hit is not None and hit.vector is None
        assert hit.score_rows is not None and hit.score_rows.tobytes() == stack.tobytes()

    def test_a_vector_rewritten_without_a_box_drops_the_old_box_and_keeps_the_rows(self, det_id):
        rows = np.ones((2, 8), dtype=np.float32)
        _write_vec(det_id, "e1", _vec(1), box=(0.0, 0.0, 0.5, 0.5))
        cache.write_score_rows(det_id, EMB, {"e1": rows}, dim=8, max_age_days=None, now=T0)

        _write_vec(det_id, "e1", _vec(2))

        hit = cache.read_entry(det_id, EMB, "e1", dim=8, now=T0)
        assert hit is not None
        assert hit.region_box is None
        assert hit.vector is not None and hit.vector.tobytes() == _vec(2).tobytes()
        assert hit.score_rows is not None and hit.score_rows.tobytes() == rows.tobytes()

    def test_an_uncached_element_misses(self, det_id):
        _write_vec(det_id, "e1", _vec(1))

        assert cache.read_entries(det_id, EMB, ["e1", "e2"], dim=8, now=T0).keys() == {"e1"}

    def test_the_files_are_numpy_without_pickle(self, det_id):
        _write_vec(det_id, "e1", _vec(1), box=(0.1, 0.1, 0.2, 0.2))

        (name,) = _entry_files(det_id)
        with np.load(cache.detector_cache_dir(det_id) / EMB / name, allow_pickle=False) as npz:
            assert set(npz.files) == {"vector", "region_box", "element_id", "embedder"}

    def test_an_unregistered_detector_gets_no_cache(self):
        assert _write_vec("0123abcd", "e1", _vec(1)) == 0
        assert not cache.detector_cache_dir("0123abcd").exists()

    def test_a_path_shaped_detector_id_is_refused(self):
        with pytest.raises(ValueError, match="Not a detector id"):
            cache.read_entry("../escape", EMB, "e1", dim=8)

    def test_a_vector_of_the_wrong_width_is_refused(self, det_id):
        with pytest.raises(ValueError, match="wide"):
            _write_vec(det_id, "e1", _vec(1, dim=4), dim=8)


class TestValidationOnRead:
    def test_an_entry_under_another_element_id_misses_and_is_deleted(self, det_id):
        _write_vec(det_id, "e1", _vec(1))
        edir = cache.detector_cache_dir(det_id) / EMB
        (name,) = _entry_files(det_id)
        # e1's file moved to where e2's entry would be.
        (edir / name).rename(cache._entry_path(edir, "e2"))

        assert cache.read_entry(det_id, EMB, "e2", dim=8, now=T0) is None
        assert _entry_files(det_id) == []
        assert _summary(det_id) == {EMB: {"expires_at": None, "entries": 0}}

    def test_an_entry_of_another_embedder_misses_and_is_deleted(self, det_id):
        _write_vec(det_id, "e1", _vec(1))
        _write_vec(det_id, "e1", _vec(2), embedder=OTHER_EMB)
        a_dir = cache.detector_cache_dir(det_id) / EMB
        b_dir = cache.detector_cache_dir(det_id) / OTHER_EMB
        # emb_b's entry for e1 copied over emb_a's.
        (a_dir / _entry_files(det_id)[0]).write_bytes((b_dir / _entry_files(det_id, OTHER_EMB)[0]).read_bytes())

        assert cache.read_entry(det_id, EMB, "e1", dim=8, now=T0) is None
        assert _entry_files(det_id) == []
        assert cache.read_entry(det_id, OTHER_EMB, "e1", dim=8, now=T0) is not None

    def test_an_entry_of_another_width_than_its_manifest_misses_and_is_deleted(self, det_id):
        _write_vec(det_id, "e1", _vec(1))
        _write_vec(det_id, "e2", _vec(2))
        edir = cache.detector_cache_dir(det_id) / EMB
        path = cache._entry_path(edir, "e2")
        cache._write_arrays(path, {"element_id": np.array("e2"), "embedder": np.array(EMB), "vector": _vec(2, dim=4)})

        assert cache.read_entries(det_id, EMB, ["e1", "e2"], dim=8, now=T0).keys() == {"e1"}
        assert not path.exists()

    def test_a_live_width_change_deletes_the_whole_cache(self, det_id):
        _write_vec(det_id, "e1", _vec(1))

        assert cache.read_entry(det_id, EMB, "e1", dim=16, now=T0) is None
        assert not (cache.detector_cache_dir(det_id) / EMB).exists()
        assert _summary(det_id) is None

    def test_a_torn_entry_misses_and_is_deleted(self, det_id):
        _write_vec(det_id, "e1", _vec(1))
        path = cache._entry_path(cache.detector_cache_dir(det_id) / EMB, "e1")
        path.write_bytes(path.read_bytes()[:40])

        assert cache.read_entry(det_id, EMB, "e1", dim=8, now=T0) is None
        assert not path.exists()

    def test_a_pickled_entry_is_never_unpickled(self, det_id):
        _write_vec(det_id, "e1", _vec(1))
        path = cache._entry_path(cache.detector_cache_dir(det_id) / EMB, "e1")
        with path.open("wb") as f:
            np.savez(f, element_id=np.array("e1"), embedder=np.array(EMB), vector=np.array([object()], dtype=object))

        assert cache.read_entry(det_id, EMB, "e1", dim=8, now=T0) is None
        assert not path.exists()

    def test_a_dim_less_read_checks_the_entry_against_its_manifest(self, det_id):
        _write_vec(det_id, "e1", _vec(1))

        assert cache.read_entry(det_id, EMB, "e1", dim=None, now=T0) is not None


class TestAgeOff:
    def test_expires_at_is_the_first_write_plus_the_max_age(self, det_id):
        _write_vec(det_id, "e1", _vec(1), max_age_days=3, now=T0)

        assert _summary(det_id) == {EMB: {"expires_at": T0 + 3 * DAY, "entries": 1}}

    def test_no_max_age_means_never(self, det_id):
        _write_vec(det_id, "e1", _vec(1), max_age_days=None)

        assert _summary(det_id) == {EMB: {"expires_at": None, "entries": 1}}

    def test_later_writes_and_reads_do_not_extend_it(self, det_id):
        _write_vec(det_id, "e1", _vec(1), max_age_days=3, now=T0)
        _write_vec(det_id, "e2", _vec(2), max_age_days=30, now=T0 + 2 * DAY)
        cache.read_entry(det_id, EMB, "e1", dim=8, now=T0 + 2 * DAY)

        assert _summary(det_id) == {EMB: {"expires_at": T0 + 3 * DAY, "entries": 2}}

    def test_an_expired_cache_misses_and_is_deleted(self, det_id):
        _write_vec(det_id, "e1", _vec(1), max_age_days=3, now=T0)

        assert cache.read_entry(det_id, EMB, "e1", dim=8, now=T0 + 3 * DAY - 1) is not None
        assert cache.read_entry(det_id, EMB, "e1", dim=8, now=T0 + 3 * DAY + 1) is None
        assert not (cache.detector_cache_dir(det_id) / EMB).exists()
        assert _summary(det_id) is None
        assert registry.get_detector(det_id) is not None

    def test_a_write_after_age_off_starts_a_new_cache_with_a_new_date(self, det_id):
        _write_vec(det_id, "e1", _vec(1), max_age_days=3, now=T0)

        _write_vec(det_id, "e2", _vec(2), max_age_days=3, now=T0 + 10 * DAY)

        assert _summary(det_id) == {EMB: {"expires_at": T0 + 13 * DAY, "entries": 1}}
        assert cache.read_entry(det_id, EMB, "e1", dim=8, now=T0 + 10 * DAY) is None

    def test_two_embedders_age_off_independently(self, det_id):
        _write_vec(det_id, "e1", _vec(1), embedder=EMB, max_age_days=3, now=T0)
        _write_vec(det_id, "e1", _vec(2), embedder=OTHER_EMB, max_age_days=3, now=T0 + 5 * DAY)
        later = T0 + 6 * DAY

        assert cache.read_entry(det_id, EMB, "e1", dim=8, now=later) is None
        assert cache.read_entry(det_id, OTHER_EMB, "e1", dim=8, now=later) is not None
        assert _summary(det_id) == {OTHER_EMB: {"expires_at": T0 + 8 * DAY, "entries": 1}}

    def test_delete_expired_sweeps_only_the_aged_off_embedders(self, det_id):
        _write_vec(det_id, "e1", _vec(1), embedder=EMB, max_age_days=3, now=T0)
        _write_vec(det_id, "e1", _vec(2), embedder=OTHER_EMB, max_age_days=None, now=T0)

        assert cache.delete_expired(det_id, now=T0 + 4 * DAY) == [EMB]
        assert _summary(det_id) == {OTHER_EMB: {"expires_at": None, "entries": 1}}
        assert cache.delete_expired(det_id, now=T0 + 4 * DAY) == []


class TestPrune:
    def test_entries_outside_the_live_set_are_deleted_in_every_embedder(self, det_id):
        for eid in ("e1", "e2", "e3"):
            _write_vec(det_id, eid, _vec(1))
            _write_vec(det_id, eid, _vec(2), embedder=OTHER_EMB)

        assert cache.prune(det_id, ["e2"]) == 4

        assert cache.read_entries(det_id, EMB, ["e1", "e2", "e3"], dim=8, now=T0).keys() == {"e2"}
        assert cache.read_entries(det_id, OTHER_EMB, ["e1", "e2", "e3"], dim=8, now=T0).keys() == {"e2"}
        assert _summary(det_id) == {
            EMB: {"expires_at": None, "entries": 1},
            OTHER_EMB: {"expires_at": None, "entries": 1},
        }

    def test_prune_can_name_one_embedder(self, det_id):
        _write_vec(det_id, "e1", _vec(1))
        _write_vec(det_id, "e1", _vec(2), embedder=OTHER_EMB)

        assert cache.prune(det_id, [], embedder_name=EMB) == 1
        assert cache.read_entry(det_id, OTHER_EMB, "e1", dim=8, now=T0) is not None

    def test_prune_with_nothing_cached_is_a_no_op(self, det_id):
        assert cache.prune(det_id, []) == 0


class TestDetectorLifecycle:
    def test_unregister_removes_the_cache_directory(self, det_id):
        _write_vec(det_id, "e1", _vec(1))
        _write_vec(det_id, "e1", _vec(2), embedder=OTHER_EMB)
        det_dir = cache.detector_cache_dir(det_id)
        assert det_dir.is_dir()

        assert registry.unregister_detector(det_id) is True

        assert not det_dir.exists()
        assert not det_dir.with_name(det_dir.name + ".lock").exists()

    def test_a_write_after_unregister_writes_nothing(self, det_id):
        registry.unregister_detector(det_id)

        assert _write_vec(det_id, "e1", _vec(1)) == 0
        assert not cache.detector_cache_dir(det_id).exists()

    def test_unregister_without_a_cache_leaves_no_files_behind(self, det_id, detectors_dir):
        registry.unregister_detector(det_id)

        assert not (detectors_dir / cache.CACHE_DIRNAME).exists()

    def test_a_rename_moves_nothing(self, det_id):
        _write_vec(det_id, "e1", _vec(1))
        det_dir = cache.detector_cache_dir(det_id)
        before = sorted(p.relative_to(det_dir) for p in det_dir.rglob("*"))

        assert registry.rename_detector(det_id, "Cat meows") is True

        assert sorted(p.relative_to(det_dir) for p in det_dir.rglob("*")) == before
        hit = cache.read_entry(det_id, EMB, "e1", dim=8, now=T0)
        assert hit is not None and hit.vector is not None
        assert hit.vector.tobytes() == _vec(1).tobytes()

    def test_two_detectors_keep_separate_caches(self, det_id):
        other = registry.register_detector(name="Cat meows", media_type="image")["id"]
        _write_vec(det_id, "e1", _vec(1))
        _write_vec(other, "e1", _vec(2))

        registry.unregister_detector(other)

        hit = cache.read_entry(det_id, EMB, "e1", dim=8, now=T0)
        assert hit is not None and hit.vector is not None and hit.vector.tobytes() == _vec(1).tobytes()


class TestRegistrySummary:
    def test_the_summary_tracks_the_entry_count(self, det_id):
        _write_vec(det_id, "e1", _vec(1))
        _write_vec(det_id, "e2", _vec(2))
        _write_vec(det_id, "e2", _vec(3))

        assert _summary(det_id) == {EMB: {"expires_at": None, "entries": 2}}
        assert cache.cache_summary(det_id) == _summary(det_id)

    def test_an_unchanged_summary_does_not_rewrite_the_registry(self, det_id):
        _write_vec(det_id, "e1", _vec(1))
        stamp = registry.REGISTRY_PATH.stat().st_mtime_ns
        text = registry.REGISTRY_PATH.read_text(encoding="utf-8")

        assert registry.record_vector_cache_summary(det_id, cache.cache_summary(det_id)) is False

        assert registry.REGISTRY_PATH.stat().st_mtime_ns == stamp
        assert registry.REGISTRY_PATH.read_text(encoding="utf-8") == text

    def test_an_empty_summary_removes_the_key(self, det_id):
        _write_vec(det_id, "e1", _vec(1))

        assert registry.record_vector_cache_summary(det_id, {}) is True

        assert registry.VECTOR_CACHE_KEY not in json.loads(registry.REGISTRY_PATH.read_text(encoding="utf-8"))[0]

    def test_an_unknown_detector_records_nothing(self):
        assert registry.record_vector_cache_summary("nope", {EMB: {"expires_at": None, "entries": 1}}) is False

    def test_an_embedder_name_unsafe_for_a_path_keeps_its_name_in_the_summary(self, det_id):
        name = "org/model:v2"

        _write_vec(det_id, "e1", _vec(1), embedder=name)

        assert _summary(det_id) == {name: {"expires_at": None, "entries": 1}}
        (edir,) = [p for p in cache.detector_cache_dir(det_id).iterdir() if p.is_dir()]
        assert "/" not in edir.name and ":" not in edir.name
        assert cache.read_entry(det_id, name, "e1", dim=8, now=T0) is not None
