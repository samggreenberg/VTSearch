"""Labelset passes read and write the detector label-vector cache (#5763).

:mod:`vtscore.detectors.labelset_vector_cache` puts the on-disk cache
(:mod:`vtscore.detectors.label_vector_cache`, #5762) between the loaded datasets
and the origin path in all three labelset caches: the training vector, the
MaxPatch score-row stack and a structural detector's local features.  These
tests pin what that buys and what it must not change:

* a label resolved from its origin once is read from disk on the next pass, by
  a fresh context, bit-identical (dtype included);
* a context with no ``label_cache_id`` (the eval harness, a bare test context)
  neither reads nor writes;
* only a vector final for the element's own box is kept, and a redrawn box misses;
* a label the scored dataset holds is written, but only once;
* a cancelled pass still writes what it resolved, and a completed one prunes
  the labels that left the labelset;
* a broken cache never fails a pass.

The origin path is replaced by counting stubs, so "resolved from its origin"
is a count rather than an importer fetch.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

import vtscore.config as config
from vtscore.datasets.labelset import LabeledElement, LabelSet
from vtscore.detectors import label_vector_cache as store
from vtscore.detectors import labelset_embeddings, labelset_structural, labelset_vector_cache, registry
from vtscore.detectors.labelset_elements import stable_element_id
from vtscore.embedding.matrix import PATCH_ROW_DTYPE
from vtscore.media.structural import StructuralFeatures
from vtscore.state.core import DetectorContext

SEM = "siglip"
PATCH = "dinov3_patch"
SEM_DIM = 768
PATCH_DIM = 768
BOX = (0.0, 0.0, 0.5, 0.5)
OTHER_BOX = (0.5, 0.5, 1.0, 1.0)


@pytest.fixture(autouse=True)
def detectors_dir(tmp_path):
    """A scratch detectors directory, so every cache lands under ``tmp_path``."""
    scratch = dataclasses.replace(config.CoreConfig.from_settings(), detectors_dir=tmp_path / "detectors")
    config.register_core_config_builder(lambda path=None: scratch)
    return tmp_path / "detectors"


@pytest.fixture
def det_id() -> str:
    return registry.register_detector(name="Cache wiring", media_type="image")["id"]


def _vec(seed: int, dim: int = SEM_DIM, dtype=np.float16) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(dim).astype(dtype)


@pytest.fixture
def origin(monkeypatch):
    """Stand the training-vector origin path in with a known vector per element; record each call."""
    calls: list[str] = []

    def _embed_one(elem, *, media_type, embedder_name):
        calls.append(elem.md5)
        seed = int(elem.md5[:6], 16)
        return labelset_embeddings._LabelVector(_vec(seed), labelset_embeddings._as_box(elem.region_box))

    monkeypatch.setattr(labelset_embeddings, "_embed_one", _embed_one)
    return calls


@pytest.fixture
def origin_rows(monkeypatch):
    """Stand the score-row origin path in with a known stack per element; record each call."""
    calls: list[str] = []

    def _from_origin(elem, *, media_type, embedder_name):
        calls.append(elem.md5)
        rng = np.random.default_rng(int(elem.md5[:6], 16))
        return list(rng.standard_normal((5, PATCH_DIM)).astype(np.float32))

    monkeypatch.setattr(labelset_embeddings, "_score_rows_from_origin", _from_origin)
    return calls


def _element(md5: str, label: str = "good", *, region_box=None) -> LabeledElement:
    return LabeledElement(md5=md5, origin_name=f"{md5}.jpg", label=label, region_box=region_box)


def _semantic_media(cid: int, md5: str, *, seed: int) -> dict:
    return {"id": cid, "md5": md5, "media_type": "image", "embedder": SEM, "embeddings": {SEM: _vec(seed)}}


def _patch_media(cid: int, md5: str, *, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "id": cid,
        "md5": md5,
        "media_type": "image",
        "embedder": PATCH,
        "embeddings": {PATCH: rng.standard_normal(PATCH_DIM).astype(np.float32)},
        "patch_grid": rng.standard_normal((2, 2, PATCH_DIM)).astype(PATCH_ROW_DTYPE),
    }


def _ctx(embedder_type: str = "semantic", label_cache_id: str = "") -> DetectorContext:
    return DetectorContext("", media_type="image", embedder_type=embedder_type, label_cache_id=label_cache_id)


def _populate(det_ctx: DetectorContext, labelset: LabelSet, snap: dict, **kwargs) -> DetectorContext:
    labelset_embeddings.populate_label_embeddings(det_ctx, labelset, media_type="image", snap=snap, **kwargs)
    return det_ctx


def _md5(i: int) -> str:
    return f"{i:06x}" + "0" * 26


# A dataset that holds none of the labels, so every label takes the origin path.
_FOREIGN = {900: _semantic_media(900, "f" * 32, seed=900)}
_FOREIGN_PATCH = {900: _patch_media(900, "f" * 32, seed=900)}


class TestTrainingVectors:
    def test_a_label_embedded_once_is_read_back_bit_identical(self, det_id, origin):
        labelset = LabelSet([_element(_md5(i), "good" if i < 2 else "bad") for i in range(4)])

        cold = _populate(_ctx(label_cache_id=det_id), labelset, _FOREIGN)
        assert len(origin) == 4
        warm = _populate(_ctx(label_cache_id=det_id), labelset, _FOREIGN)

        assert len(origin) == 4, "the second pass went to the origin again instead of the cache"
        assert warm.label_embeddings.keys() == cold.label_embeddings.keys()
        for eid, vec in cold.label_embeddings.items():
            assert warm.label_embeddings[eid].dtype == vec.dtype
            np.testing.assert_array_equal(warm.label_embeddings[eid], vec)
            assert warm.label_embedding_regions[eid] == cold.label_embedding_regions[eid]

    def test_a_context_without_a_registry_id_neither_reads_nor_writes(self, det_id, origin, detectors_dir):
        labelset = LabelSet([_element(_md5(1))])
        _populate(_ctx(label_cache_id=det_id), labelset, _FOREIGN)
        assert len(origin) == 1

        # The eval harness's and a bare test's context: the same labels, but no cache id.
        _populate(_ctx(), labelset, _FOREIGN)
        assert len(origin) == 2, "a context with no label_cache_id read the cache"

        other = registry.register_detector(name="Never cached", media_type="image")["id"]
        _populate(DetectorContext(other, media_type="image", embedder_type="semantic"), labelset, _FOREIGN)
        assert not store.detector_cache_dir(other).exists(), "detector_id alone must not address the cache"

    def test_a_cached_vector_is_read_only_for_its_own_box(self, det_id, origin):
        boxed = _element(_md5(1), region_box=BOX)
        _populate(_ctx(label_cache_id=det_id), LabelSet([boxed]), _FOREIGN)
        _populate(_ctx(label_cache_id=det_id), LabelSet([boxed]), _FOREIGN)
        assert len(origin) == 1

        redrawn = _element(_md5(1), region_box=OTHER_BOX)
        _populate(_ctx(label_cache_id=det_id), LabelSet([redrawn]), _FOREIGN)
        assert len(origin) == 2, "a redrawn box read the vector pooled under the old one"
        # ... and the redrawn box's vector replaced it.
        _populate(_ctx(label_cache_id=det_id), LabelSet([redrawn]), _FOREIGN)
        assert len(origin) == 2

    def test_a_fallback_for_a_failed_pool_is_not_kept(self, det_id, monkeypatch):
        calls: list[str] = []

        def _failed_pool(elem, *, media_type, embedder_name):
            calls.append(elem.md5)
            return labelset_embeddings._LabelVector(_vec(7), None)  # the image-level fallback

        monkeypatch.setattr(labelset_embeddings, "_embed_one", _failed_pool)
        boxed = LabelSet([_element(_md5(1), region_box=BOX)])
        _populate(_ctx(label_cache_id=det_id), boxed, _FOREIGN)
        _populate(_ctx(label_cache_id=det_id), boxed, _FOREIGN)
        assert len(calls) == 2, "a failed pool's fallback was cached, so it is never retried"

    def test_a_label_the_scored_dataset_holds_is_written_once(self, det_id, monkeypatch):
        held = _semantic_media(1, _md5(1), seed=1)
        labelset = LabelSet([_element(_md5(1))])
        writes: list[int] = []
        real_write = store.write_vectors
        monkeypatch.setattr(store, "write_vectors", lambda *a, **kw: writes.append(len(a[2])) or real_write(*a, **kw))

        _populate(_ctx(label_cache_id=det_id), labelset, {1: held})
        _populate(_ctx(label_cache_id=det_id), labelset, {1: held})
        assert writes == [1], f"the in-dataset vector was rewritten on every pass: {writes}"

        hit = store.read_entry(det_id, SEM, stable_element_id(labelset.elements[0]), dim=SEM_DIM)
        assert hit is not None
        np.testing.assert_array_equal(hit.vector, held["embeddings"][SEM])

    def test_the_scored_dataset_still_wins_over_the_cache(self, det_id, origin):
        """The cache changes when a vector is computed, never which one a label in the dataset gets."""
        labelset = LabelSet([_element(_md5(1))])
        _populate(_ctx(label_cache_id=det_id), labelset, _FOREIGN)  # caches the origin vector
        held = _semantic_media(1, _md5(1), seed=123)

        ctx = _populate(_ctx(label_cache_id=det_id), labelset, {1: held})
        np.testing.assert_array_equal(
            ctx.label_embeddings[stable_element_id(labelset.elements[0])], held["embeddings"][SEM]
        )

    def test_a_vector_of_another_width_is_not_read(self, det_id, origin):
        labelset = LabelSet([_element(_md5(1))])
        _populate(_ctx(label_cache_id=det_id), labelset, _FOREIGN)
        narrow = {900: {**_FOREIGN[900], "embeddings": {SEM: _vec(900, dim=16)}}}
        _populate(_ctx(label_cache_id=det_id), labelset, narrow)
        assert len(origin) == 2, "a vector of the old width was read into a space of another"


class TestScoreRows:
    def test_a_patch_labels_score_rows_are_read_back(self, det_id, origin, origin_rows):
        labelset = LabelSet([_element(_md5(1)), _element(_md5(2), "bad")])
        cold = _populate(_ctx("patch_semantic", det_id), labelset, _FOREIGN_PATCH)
        assert len(origin_rows) == 2
        warm = _populate(_ctx("patch_semantic", det_id), labelset, _FOREIGN_PATCH)

        assert len(origin_rows) == 2 and len(origin) == 2, "the warm pass went to the origin again"
        for cache_name in ("label_score_regions", "label_negative_regions"):
            cold_cache, warm_cache = getattr(cold, cache_name), getattr(warm, cache_name)
            assert warm_cache.keys() == cold_cache.keys()
            for eid, rows in cold_cache.items():
                assert len(warm_cache[eid]) == len(rows)
                for got, want in zip(warm_cache[eid], rows, strict=True):
                    assert got.dtype == want.dtype
                    np.testing.assert_array_equal(got, want)


class TestLocalFeatures:
    def test_structural_features_are_read_back(self, det_id, monkeypatch):
        calls: list[str] = []

        def _from_origin(elem, *, embedder):
            calls.append(elem.md5)
            rng = np.random.default_rng(int(elem.md5[:6], 16))
            return StructuralFeatures(
                keypoints=rng.random((6, 4)).astype(np.float32),
                descriptors=rng.integers(0, 256, (6, 128)).astype(np.uint8),
            )

        monkeypatch.setattr(labelset_structural, "_local_features_from_origin", _from_origin)

        class _Structural:
            supports_geometric_verification = True
            embedding_dim = None

        monkeypatch.setattr("vtscore.media.get_embedder", lambda name: _Structural())
        monkeypatch.setattr(labelset_structural, "keying_embedder_for_snap", lambda ctx, snap: "sift_vlad")

        labelset = LabelSet([_element(_md5(1)), _element(_md5(2), "bad")])
        cold = _ctx("structural", det_id)
        labelset_structural.populate_label_local_features(cold, labelset, snap={})
        warm = _ctx("structural", det_id)
        labelset_structural.populate_label_local_features(warm, labelset, snap={})

        assert len(calls) == 2, "the warm pass detected the features again"
        for eid, feats in cold.label_local_features.items():
            np.testing.assert_array_equal(warm.label_local_features[eid].keypoints, feats.keypoints)
            np.testing.assert_array_equal(warm.label_local_features[eid].descriptors, feats.descriptors)


class TestPassLifecycle:
    def test_a_completed_pass_prunes_labels_that_left_the_labelset(self, det_id, origin):
        kept, dropped = _element(_md5(1)), _element(_md5(2), "bad")
        _populate(_ctx(label_cache_id=det_id), LabelSet([kept, dropped]), _FOREIGN)
        _populate(_ctx(label_cache_id=det_id), LabelSet([kept]), _FOREIGN)

        ids = [stable_element_id(kept), stable_element_id(dropped)]
        assert set(store.read_entries(det_id, SEM, ids, dim=SEM_DIM)) == {stable_element_id(kept)}

    def test_a_cancelled_pass_keeps_what_it_resolved_and_prunes_nothing(self, det_id, origin):
        labelset = LabelSet([_element(_md5(i)) for i in range(1, 4)])
        stale = _element(_md5(9), "bad")
        _populate(_ctx(label_cache_id=det_id), LabelSet([stale]), _FOREIGN)

        class Cancelled(Exception):
            pass

        def _cancel_after_two(_name, done, _total):
            if done == 2:
                raise Cancelled

        with pytest.raises(Cancelled):
            _populate(_ctx(label_cache_id=det_id), labelset, _FOREIGN, on_progress=_cancel_after_two)

        ids = [stable_element_id(e) for e in [*labelset.elements, stale]]
        cached = set(store.read_entries(det_id, SEM, ids, dim=SEM_DIM))
        assert cached == {ids[0], ids[1], ids[3]}, "the resolved labels were lost, or a partial pass pruned"

    def test_a_broken_cache_never_fails_a_pass(self, det_id, origin, monkeypatch):
        def _boom(*_a, **_kw):
            raise OSError("disk full")

        monkeypatch.setattr(store, "write_vectors", _boom)
        monkeypatch.setattr(store, "read_entry", _boom)
        labelset = LabelSet([_element(_md5(1))])
        ctx = _populate(_ctx(label_cache_id=det_id), labelset, _FOREIGN)
        assert stable_element_id(labelset.elements[0]) in ctx.label_embeddings

    def test_a_new_cache_ages_off_on_the_hosts_dataset_max_age(self, det_id, origin, tmp_path):
        scratch = dataclasses.replace(
            config.CoreConfig.from_settings(), detectors_dir=tmp_path / "detectors", dataset_max_age_days=3
        )
        config.register_core_config_builder(lambda path=None: scratch)
        _populate(_ctx(label_cache_id=det_id), LabelSet([_element(_md5(1))]), _FOREIGN)

        summary = store.cache_summary(det_id)[SEM]
        assert summary["expires_at"] is not None
        manifest = store.detector_cache_dir(det_id) / SEM / store.MANIFEST_NAME
        created = json.loads(manifest.read_text())["created_at"]
        assert summary["expires_at"] == pytest.approx(created + 3 * 86400)


class TestRegistryIds:
    def test_a_registry_id_maps_and_anything_else_does_not(self, det_id):
        assert labelset_vector_cache.cache_id_for_registry_id(det_id) == det_id
        assert labelset_vector_cache.cache_id_for_registry_id("Cache wiring") == ""
        assert labelset_vector_cache.cache_id_for_registry_id("") == ""

    def test_a_detector_name_maps_to_its_registry_id(self, det_id):
        assert labelset_vector_cache.cache_id_for_detector_name("Cache wiring") == det_id
        # The labelset file is named after a slug, so a respelling is the same detector.
        assert labelset_vector_cache.cache_id_for_detector_name("cache wiring") == det_id
        assert labelset_vector_cache.cache_id_for_detector_name("Not registered") == ""

    def test_cached_vector_element_ids_counts_vectors_in_any_embedder(self, det_id, origin):
        labelset = LabelSet([_element(_md5(1)), _element(_md5(2), "bad")])
        _populate(_ctx(label_cache_id=det_id), LabelSet([labelset.elements[0]]), _FOREIGN)
        ids = [stable_element_id(e) for e in labelset.elements]

        assert labelset_vector_cache.cached_vector_element_ids(det_id, ids) == {ids[0]}
        assert labelset_vector_cache.cached_vector_element_ids("", ids) == set()
        assert labelset_vector_cache.cached_vector_element_ids("not a/registry id", ids) == set()
