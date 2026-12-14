"""A label missing from the scored dataset borrows its vectors from another loaded one (#5761).

:mod:`vtscore.detectors.labelset_borrow` sits between the scored dataset and the
origin path in all three caches a labelset pass fills: the training vector, the
MaxPatch score-row stack, and a structural detector's local features.  Each test
here registers a second loaded dataset that holds the label, scores a dataset
that doesn't, and checks the borrowed value against what the in-dataset path
yields when the second dataset is the one being scored.

The origin path is fenced off by replacing ``resolve_file_context``, which every
origin read (training vector, score rows, local features) goes through: a borrow
that fell through to it would fail the test rather than quietly re-embed.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from vtscore.datasets.labelset import LabeledElement, LabelSet
from vtscore.detectors import labelset_borrow, labelset_embeddings, labelset_structural
from vtscore.detectors.labelset_elements import stable_element_id
from vtscore.embedding.matrix import PATCH_ROW_DTYPE, media_score_rows
from vtscore.media.patch_embed import nearest_patch_to_box
from vtscore.media.structural import StructuralFeatures
from vtscore.state.core import DatasetContext, DetectorContext, register_context

SEM_DIM = 4
PATCH_DIM = 6
BOX = (0.0, 0.0, 0.5, 0.5)


@pytest.fixture
def no_origin_path(monkeypatch):
    """Fail any read that reaches an element's origin file."""
    from vtscore.detectors import resolver

    def _refuse(*_args, **_kwargs):
        raise AssertionError("the origin path ran: the label should have been borrowed")

    monkeypatch.setattr(resolver, "resolve_file_context", _refuse)


@pytest.fixture
def origin_calls(monkeypatch):
    """Stand the origin path in with a known vector, and record each element it embeds."""
    calls: list[str] = []
    sentinel = np.full(SEM_DIM, 9.0, dtype=np.float32)

    def _embed_one(elem, *, media_type, embedder_name):
        calls.append(elem.md5)
        return labelset_embeddings._LabelVector(sentinel, None)

    monkeypatch.setattr(labelset_embeddings, "_embed_one", _embed_one)
    return calls, sentinel


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _element(md5: str, label: str = "good", *, region_box=None) -> LabeledElement:
    return LabeledElement(md5=md5, origin_name=f"{md5}.jpg", label=label, region_box=region_box)


def _semantic_media(cid: int, md5: str, *, embedder: str = "siglip", seed: int) -> dict:
    vec = _rng(seed).standard_normal(SEM_DIM).astype(np.float32)
    return {"id": cid, "md5": md5, "media_type": "image", "embedder": embedder, "embeddings": {embedder: vec}}


def _patch_media(cid: int, md5: str, *, embedder: str = "dinov3_patch", seed: int) -> dict:
    rng = _rng(seed)
    return {
        "id": cid,
        "md5": md5,
        "media_type": "image",
        "embedder": embedder,
        "embeddings": {embedder: rng.standard_normal(PATCH_DIM).astype(np.float32)},
        "patch_grid": rng.standard_normal((2, 2, PATCH_DIM)).astype(PATCH_ROW_DTYPE),
    }


def _load(dataset_id: str, *medias: dict) -> dict[int, dict]:
    """Register a loaded dataset holding *medias*; return a snapshot of it."""
    ctx = DatasetContext(dataset_id)
    for media in medias:
        ctx.medias[media["id"]] = media
    register_context(ctx)
    return dict(ctx.medias)


def _detector(embedder_type: str, detector_id: str = "") -> DetectorContext:
    det_ctx = DetectorContext(detector_id, media_type="image")
    det_ctx.embedder_type = embedder_type
    return det_ctx


def _populate(det_ctx, labelset, snap):
    labelset_embeddings.populate_label_embeddings(det_ctx, labelset, media_type="image", snap=snap)
    return det_ctx


class TestTrainingVector:
    @pytest.mark.usefixtures("no_origin_path")
    def test_a_label_only_in_another_loaded_dataset_borrows_its_vector(self):
        scored = {1: _semantic_media(1, "a" * 32, seed=1)}
        other = _load("trained-on", _semantic_media(7, "b" * 32, seed=2))
        elem = _element("b" * 32)
        labelset = LabelSet([elem])

        borrowed = _populate(_detector("semantic"), labelset, scored)
        in_dataset = _populate(_detector("semantic"), labelset, other)

        eid = stable_element_id(elem)
        np.testing.assert_array_equal(borrowed.label_embeddings[eid], other[7]["embeddings"]["siglip"])
        np.testing.assert_array_equal(borrowed.label_embeddings[eid], in_dataset.label_embeddings[eid])
        assert borrowed.label_embedding_regions[eid] is None

    def test_nothing_is_borrowed_from_a_dataset_bound_to_another_embedder(self, origin_calls):
        """clip and siglip are both semantic: same type, different space."""
        calls, sentinel = origin_calls
        scored = {1: _semantic_media(1, "a" * 32, seed=1)}
        _load("clip-dataset", _semantic_media(7, "b" * 32, embedder="clip", seed=2))
        elem = _element("b" * 32)

        det_ctx = _populate(_detector("semantic"), LabelSet([elem]), scored)

        assert calls == ["b" * 32]
        np.testing.assert_array_equal(det_ctx.label_embeddings[stable_element_id(elem)], sentinel)

    @pytest.mark.usefixtures("no_origin_path")
    def test_the_vector_under_the_keying_name_is_borrowed_from_a_multi_embedder_media(self):
        scored = {1: _semantic_media(1, "a" * 32, seed=1)}
        lender = _patch_media(7, "b" * 32, seed=2)
        lender["embeddings"]["siglip"] = _rng(3).standard_normal(SEM_DIM).astype(np.float32)
        _load("dual", lender)
        elem = _element("b" * 32, "bad", region_box=BOX)

        det_ctx = _populate(_detector("semantic"), LabelSet([elem]), scored)

        eid = stable_element_id(elem)
        np.testing.assert_array_equal(det_ctx.label_embeddings[eid], lender["embeddings"]["siglip"])
        # A semantic detector has no patch space: it reads no grid, and its box
        # has no use, so the vector is final for it.
        assert det_ctx.label_negative_regions == {}
        assert det_ctx.label_score_regions == {}
        assert det_ctx.label_embedding_regions[eid] == BOX

    def test_a_dataset_never_indexed_when_every_label_resolves_in_the_scored_one(self, monkeypatch):
        def _refuse(_detector_id):
            raise AssertionError("indexed the other loaded datasets for a label the scored one holds")

        monkeypatch.setattr(labelset_borrow, "_loaded_datasets", _refuse)
        scored = {1: _semantic_media(1, "a" * 32, seed=1)}
        _load("other", _semantic_media(7, "a" * 32, seed=2))

        det_ctx = _populate(_detector("semantic"), LabelSet([_element("a" * 32)]), scored)

        assert len(det_ctx.label_embeddings) == 1


class TestPatchDetector:
    @pytest.mark.usefixtures("no_origin_path")
    def test_a_boxed_label_borrows_its_patch_and_its_score_rows(self):
        scored = {1: _patch_media(1, "a" * 32, seed=1)}
        other = _load("trained-on", _patch_media(7, "b" * 32, seed=2))
        good = _element("b" * 32, "good", region_box=BOX)
        labelset = LabelSet([good])

        borrowed = _populate(_detector("patch_semantic"), labelset, scored)
        in_dataset = _populate(_detector("patch_semantic"), labelset, other)

        eid = stable_element_id(good)
        expected_vec = nearest_patch_to_box(np.asarray(other[7]["patch_grid"]), BOX)
        np.testing.assert_array_equal(borrowed.label_embeddings[eid], expected_vec)
        np.testing.assert_array_equal(borrowed.label_embeddings[eid], in_dataset.label_embeddings[eid])
        assert borrowed.label_embedding_regions[eid] == BOX

        expected_rows = media_score_rows(other[7], "dinov3_patch")
        np.testing.assert_array_equal(np.stack(borrowed.label_score_regions[eid]), expected_rows)
        np.testing.assert_array_equal(
            np.stack(borrowed.label_score_regions[eid]), np.stack(in_dataset.label_score_regions[eid])
        )

    @pytest.mark.usefixtures("no_origin_path")
    def test_a_bad_label_borrows_its_flood(self):
        scored = {1: _patch_media(1, "a" * 32, seed=1)}
        other = _load("trained-on", _patch_media(7, "b" * 32, seed=2))
        bad = _element("b" * 32, "bad")

        det_ctx = _populate(_detector("patch_semantic"), LabelSet([bad]), scored)

        eid = stable_element_id(bad)
        # Image-level row + the 2x2 grid's four cells.
        assert len(det_ctx.label_negative_regions[eid]) == 5
        np.testing.assert_array_equal(np.stack(det_ctx.label_negative_regions[eid]), media_score_rows(other[7]))

    def test_no_grid_is_borrowed_from_another_patch_embedders_space(self, monkeypatch, origin_calls):
        """The lender holds a dinov3 vector, but its patch slot (and grid) is dinov2's."""
        calls, sentinel = origin_calls
        monkeypatch.setattr(labelset_embeddings, "_patch_output_from_file", lambda *_a, **_k: None)
        scored = {1: _patch_media(1, "a" * 32, seed=1)}
        lender = _patch_media(7, "b" * 32, embedder="dinov2_patch", seed=2)
        lender["embeddings"]["dinov3_patch"] = _rng(3).standard_normal(PATCH_DIM).astype(np.float32)
        _load("dinov2-dataset", lender)
        boxed = _element("b" * 32, "good", region_box=BOX)

        det_ctx = _populate(_detector("patch_semantic"), LabelSet([boxed]), scored)

        eid = stable_element_id(boxed)
        # The boxed Good went down the origin path for its patch.
        assert calls == ["b" * 32]
        np.testing.assert_array_equal(det_ctx.label_embeddings[eid], sentinel)
        assert eid not in det_ctx.label_score_regions

    @pytest.mark.usefixtures("no_origin_path")
    def test_a_boxless_label_still_borrows_the_vector_named_for_its_embedder(self):
        lender = _patch_media(7, "b" * 32, embedder="dinov2_patch", seed=2)
        lender["embeddings"]["dinov3_patch"] = _rng(3).standard_normal(PATCH_DIM).astype(np.float32)
        _load("dinov2-dataset", lender)
        boxless = _element("b" * 32, "good")
        borrow = labelset_borrow.LoadedDatasetBorrow("dinov3_patch")

        # A boxless label's training vector needs no grid, so it is borrowed;
        # its score rows would be dinov2's grid, so they are not.
        vec = borrow.training_vector(boxless, patch_capable=True)
        np.testing.assert_array_equal(vec, lender["embeddings"]["dinov3_patch"])
        assert borrow.score_rows(boxless) is None


def _structural_media(cid: int, md5: str, *, embedder: str = "sift_vlad", seed: int) -> dict:
    rng = _rng(seed)
    return {
        "id": cid,
        "md5": md5,
        "media_type": "image",
        "embedder": embedder,
        "embeddings": {embedder: rng.standard_normal(SEM_DIM).astype(np.float32)},
        "local_features": StructuralFeatures(
            keypoints=rng.random((5, 4)).astype(np.float32),
            descriptors=rng.random((5, 128)).astype(np.float32),
        ),
    }


class TestStructuralDetector:
    @pytest.mark.usefixtures("no_origin_path")
    def test_local_features_are_borrowed_from_a_dataset_bound_to_the_same_structural_embedder(self):
        scored = {1: _structural_media(1, "a" * 32, seed=1)}
        other = _load("trained-on", _structural_media(7, "b" * 32, seed=2))
        elem = _element("b" * 32)

        det_ctx = _detector("structural")
        labelset_structural.populate_label_local_features(det_ctx, LabelSet([elem]), snap=scored)

        assert det_ctx.label_local_features[stable_element_id(elem)] is other[7]["local_features"]

    def test_no_features_are_borrowed_from_another_structural_embedder(self, monkeypatch):
        """The lender holds a sift_vlad vector, but its structural slot (and features) are sift_vlad_doc's."""
        from vtscore.detectors import resolver

        fetched: list[str] = []

        @contextmanager
        def _no_file(origin, origin_name, filename):
            fetched.append(origin_name)
            yield None

        monkeypatch.setattr(resolver, "resolve_file_context", _no_file)
        scored = {1: _structural_media(1, "a" * 32, seed=1)}
        lender = _structural_media(7, "b" * 32, embedder="sift_vlad_doc", seed=2)
        lender["embeddings"]["sift_vlad"] = _rng(3).standard_normal(SEM_DIM).astype(np.float32)
        _load("doc-dataset", lender)
        elem = _element("b" * 32)

        det_ctx = _detector("structural")
        labelset_structural.populate_label_local_features(det_ctx, LabelSet([elem]), snap=scored)

        assert fetched == [elem.origin_name]
        assert stable_element_id(elem) not in det_ctx.label_local_features


class TestLoadedDatasetOrder:
    @pytest.mark.usefixtures("no_origin_path")
    def test_the_detectors_trained_on_dataset_is_tried_first(self):
        from vtscore.detectors.registry import record_detector_training, register_detector

        entry = register_detector(name="borrow-det", media_type="image")
        scored = {1: _semantic_media(1, "a" * 32, seed=1)}
        _load("first-loaded", _semantic_media(7, "b" * 32, seed=2))
        trained_on = _load("trained-on", _semantic_media(9, "b" * 32, seed=3))
        record_detector_training(entry["id"], 1, dataset_id="trained-on")
        elem = _element("b" * 32)

        det_ctx = _populate(_detector("semantic", entry["id"]), LabelSet([elem]), scored)

        np.testing.assert_array_equal(
            det_ctx.label_embeddings[stable_element_id(elem)], trained_on[9]["embeddings"]["siglip"]
        )

    def test_a_dataset_that_changes_while_indexed_lends_nothing(self, monkeypatch):
        from vtscore import state
        from vtscore.state.media_lookup import build_media_lookup

        ctx = DatasetContext("moving")
        ctx.medias[7] = _semantic_media(7, "b" * 32, seed=2)
        register_context(ctx)

        def _index_while_a_load_lands(target):
            lookups = build_media_lookup(dict(target.medias))
            target.medias[8] = _semantic_media(8, "c" * 32, seed=4)
            return lookups

        monkeypatch.setattr(state, "cached_media_lookups", _index_while_a_load_lands)

        borrow = labelset_borrow.LoadedDatasetBorrow("siglip")
        assert list(borrow.medias(_element("b" * 32))) == []
