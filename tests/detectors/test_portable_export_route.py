"""Tests for POST /api/detectors/<id>/portable-bundle.

Exercises the standalone-bundle export end-to-end: train a detector on the
active dataset, stream the zip, and verify it carries a valid ONNX scorer plus a
manifest/README describing the embedder and threshold - and nothing else.
:class:`TestPortableExportAccess` pins who may export one (#5831).
"""

from __future__ import annotations

import io
import json
import zipfile

import pytest
from tests.fixtures.medias import DEFAULT_AUDIO_EMBEDDER
from tests.helpers import setup_trainable_model_in_registry
from vtsearch.state import medias, snapshot_medias


def _export(client, detector_id):
    return client.post(f"/api/detectors/{detector_id}/portable-bundle")


class TestPortableExport:
    def test_export_returns_valid_bundle(self, client):
        import onnx  # noqa: PLC0415

        detector_id = setup_trainable_model_in_registry(
            "portable-export",
            good_ids=[1, 2, 3],
            bad_ids=[18, 19, 20],
            snap=snapshot_medias(),
        )
        resp = _export(client, detector_id)
        assert resp.status_code == 200, resp.get_json()
        assert resp.mimetype == "application/zip"

        with zipfile.ZipFile(io.BytesIO(resp.data)) as zf:
            assert sorted(zf.namelist()) == ["README.md", "detector.onnx", "manifest.json"]
            manifest = json.loads(zf.read("manifest.json"))
            onnx_model = onnx.load_from_string(zf.read("detector.onnx"))

        onnx.checker.check_model(onnx_model)
        assert manifest["format"] == "vtsearch-portable-detector"
        assert manifest["detector_name"] == "portable-export"
        # Audio test medias bind the default CLAP embedder (512-dim).
        assert manifest["embedder"]["name"] == "clap_general"
        # The exact HF checkpoint travels in the bundle so it's fully actionable.
        assert manifest["embedder"]["model_id"] == "laion/larger_clap_general"
        assert manifest["embedder"]["embedding_dim"] == 512
        assert 0.0 <= manifest["scoring"]["threshold"] <= 1.0
        assert manifest["training_labels"] == {"good": 3, "bad": 3}
        assert manifest["contains_media_data"] is False

    def test_export_onnx_scores_match_find(self, client):
        """The exported ONNX must score the dataset identically to the live head."""
        ort = pytest.importorskip("onnxruntime")
        import numpy as np  # noqa: PLC0415

        from vtscore.detectors.model_loading import resolve_or_train_detector  # noqa: PLC0415
        from vtscore.detectors.store import _detector_path, _read_detector  # noqa: PLC0415
        from vtscore.detectors.training import score_media_with_model  # noqa: PLC0415

        detector_id = setup_trainable_model_in_registry(
            "portable-parity",
            good_ids=[1, 2, 3],
            bad_ids=[18, 19, 20],
            snap=snapshot_medias(),
        )
        resp = _export(client, detector_id)
        assert resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(resp.data)) as zf:
            onnx_bytes = zf.read("detector.onnx")

        snap = snapshot_medias()
        det_data = _read_detector(_detector_path("portable-parity"))
        mlp, _threshold, _diag = resolve_or_train_detector(detector_id, det_data, "audio", snap)
        assert mlp is not None
        live = {r["id"]: r["score"] for r in score_media_with_model(mlp, snap, embedder_name=DEFAULT_AUDIO_EMBEDDER)}

        # Re-embed the same medias and run them through the exported graph.
        ids = sorted(live)
        x = np.stack([np.asarray(snap[i]["embeddings"][DEFAULT_AUDIO_EMBEDDER], dtype=np.float32) for i in ids])
        session = ort.InferenceSession(onnx_bytes)
        onnx_scores = session.run(["score"], {"embedding": x})[0].ravel()
        for i, s in zip(ids, onnx_scores, strict=True):
            assert s == pytest.approx(live[i], abs=1e-4)

    def test_export_unknown_detector(self, client):
        assert _export(client, "does-not-exist").status_code == 404

    def test_export_no_medias(self, client):
        detector_id = setup_trainable_model_in_registry(
            "portable-no-medias",
            good_ids=[1, 2, 3],
            bad_ids=[18, 19, 20],
            snap=snapshot_medias(),
        )
        saved = dict(medias)
        medias.clear()
        try:
            assert _export(client, detector_id).status_code == 400
        finally:
            medias.update(saved)

    def test_export_blocks_structural_detector(self, client, monkeypatch):
        """A structural detector is rejected (409) rather than silently mis-exported.

        Bypasses the (unrelated) dataset-type-compatibility gate via monkeypatch
        so the new exportability gate itself is what's under test.
        """
        import vtsearch.routes.detectors.scoring as scoring_mod

        monkeypatch.setattr(scoring_mod, "_dataset_supplies_detector_type", lambda *_a, **_kw: True)
        detector_id = setup_trainable_model_in_registry(
            "portable-structural",
            good_ids=[1, 2, 3],
            bad_ids=[18, 19, 20],
            snap=snapshot_medias(),
            embedder_type="structural",
        )
        resp = _export(client, detector_id)
        assert resp.status_code == 409
        assert "structural" in resp.get_json()["message"].lower()

    def test_export_patch_semantic_gets_caveat(self, client, monkeypatch):
        """A patch detector exports normally, flagged with the whole-item caveat."""
        import onnx  # noqa: PLC0415
        import vtscore.embedding.binding as binding_mod
        import vtsearch.routes.detectors.scoring as scoring_mod

        monkeypatch.setattr(scoring_mod, "_dataset_supplies_detector_type", lambda *_a, **_kw: True)
        monkeypatch.setattr(binding_mod, "keying_embedder_for_type", lambda *_a, **_kw: DEFAULT_AUDIO_EMBEDDER)
        detector_id = setup_trainable_model_in_registry(
            "portable-patch",
            good_ids=[1, 2, 3],
            bad_ids=[18, 19, 20],
            snap=snapshot_medias(),
            embedder_type="patch_semantic",
        )
        resp = _export(client, detector_id)
        assert resp.status_code == 200, resp.get_json()

        with zipfile.ZipFile(io.BytesIO(resp.data)) as zf:
            manifest = json.loads(zf.read("manifest.json"))
            onnx.checker.check_model(onnx.load_from_string(zf.read("detector.onnx")))

        assert len(manifest["caveats"]) == 1
        assert "WHOLE item" in manifest["caveats"][0]

    def test_export_detector_without_labels(self, client):
        from vtscore.detectors.registry import register_detector  # noqa: PLC0415
        from vtscore.detectors.store import _detector_path, _write_detector  # noqa: PLC0415

        _write_detector(
            _detector_path("portable-empty"),
            {"name": "portable-empty", "media_type": "audio", "examples": [], "labelset": {"labels": []}},
        )
        entry = register_detector(name="portable-empty", media_type="audio", num_training=0)
        resp = _export(client, entry["id"])
        assert resp.status_code == 400


class TestPortableExportAccess:
    """Exporting a bundle takes access to the detector, as reading or training it does (#5831).

    The test client is the ``"default"`` user; the detectors here belong to
    :attr:`OTHER`.  The bundle carries the trained head and its threshold, so a
    stranger who has the id is refused before the route trains anything.
    """

    OTHER = "other_user"

    def _seed(self, name, readers=None):
        return setup_trainable_model_in_registry(
            name,
            good_ids=[1, 2, 3],
            bad_ids=[18, 19, 20],
            snap=snapshot_medias(),
            created_by=self.OTHER,
            readers=readers,
        )

    def test_a_stranger_is_refused_before_anything_is_trained(self, client, monkeypatch):
        import vtscore.detectors.model_loading as model_loading  # noqa: PLC0415

        def _must_not_train(*_a, **_kw):
            raise AssertionError("the route trained a detector the caller cannot access")

        monkeypatch.setattr(model_loading, "resolve_or_train_detector", _must_not_train)
        detector_id = self._seed("portable-theirs")

        resp = _export(client, detector_id)

        assert resp.status_code == 403, resp.get_data(as_text=True)
        assert resp.get_json()["message"] == "You do not have access to this detector"

    def test_a_stranger_is_refused_even_with_no_medias_loaded(self, client):
        """The access check runs before every other check, the no-medias 400 included."""
        detector_id = self._seed("portable-theirs-empty")
        saved = dict(medias)
        medias.clear()
        try:
            assert _export(client, detector_id).status_code == 403
        finally:
            medias.update(saved)

    @pytest.mark.parametrize("readers", [["default"], ["*"]], ids=["named-reader", "wildcard-reader"])
    def test_a_reader_exports(self, client, readers):
        detector_id = self._seed("portable-shared", readers=readers)

        resp = _export(client, detector_id)

        assert resp.status_code == 200, resp.get_data(as_text=True)
        assert resp.mimetype == "application/zip"
        with zipfile.ZipFile(io.BytesIO(resp.data)) as zf:
            assert json.loads(zf.read("manifest.json"))["detector_name"] == "portable-shared"
