"""API contract tests.

Verifies that every major API endpoint returns the correct:
- HTTP status code
- Content-Type header (JSON for data endpoints)
- Response shape (required keys, correct types)
- Consistent error format {"error": "..."} with appropriate status codes

These tests complement the existing functional tests by focusing on the
*contract*; the shape of the response that the frontend relies on.
"""

from __future__ import annotations

import json

from vtsearch.state import (
    good_votes,
    bad_votes,
)


class TestMediasContract:
    """GET /api/medias/ids and POST /api/medias/batch response shapes."""

    def _all_ids(self, client) -> list[int]:
        return [m["id"] for m in client.get("/api/medias/ids").get_json()]

    def _batch(self, client) -> list[dict]:
        ids = self._all_ids(client)
        return client.post("/api/medias/batch", json={"ids": ids}).get_json()

    def test_ids_returns_json_array(self, client):
        resp = client.get("/api/medias/ids")
        assert resp.status_code == 200
        assert resp.content_type.startswith("application/json")
        data = resp.get_json()
        assert isinstance(data, list)
        for item in data:
            assert isinstance(item["id"], int)
            assert isinstance(item["media_type"], str)

    def test_batch_each_media_has_required_fields(self, client):
        required = {"id", "media_type", "filename", "md5", "custom_metadata"}
        for item in self._batch(client):
            assert required.issubset(item.keys()), f"Missing keys: {required - item.keys()}"

    def test_batch_custom_metadata_is_dict(self, client):
        for item in self._batch(client):
            assert isinstance(item["custom_metadata"], dict)

    def test_batch_id_is_integer(self, client):
        for item in self._batch(client):
            assert isinstance(item["id"], int)

    def test_batch_file_size_in_custom_metadata(self, client):
        for item in self._batch(client):
            assert "File Size" in item["custom_metadata"]
            assert isinstance(item["custom_metadata"]["File Size"], int)
            assert item["custom_metadata"]["File Size"] > 0

    def test_batch_md5_is_32_char_hex_string(self, client):
        for item in self._batch(client):
            assert isinstance(item["md5"], str)
            assert len(item["md5"]) == 32

    def test_batch_excludes_embedding_and_media_bytes(self, client):
        for item in self._batch(client):
            assert "embedding" not in item
            assert "media_bytes" not in item
            assert "media_string" not in item


class TestVotesContract:
    """GET /api/votes response shape."""

    def test_returns_json_with_required_keys(self, client):
        resp = client.get("/api/votes")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "good" in data
        assert "bad" in data
        assert "click_times" in data
        assert "learned_scores" in data

    def test_good_and_bad_are_lists(self, client):
        resp = client.get("/api/votes")
        data = resp.get_json()
        assert isinstance(data["good"], list)
        assert isinstance(data["bad"], list)

    def test_click_times_is_dict(self, client):
        resp = client.get("/api/votes")
        data = resp.get_json()
        assert isinstance(data["click_times"], dict)

    def test_learned_scores_is_dict(self, client):
        resp = client.get("/api/votes")
        data = resp.get_json()
        assert isinstance(data["learned_scores"], dict)

    def test_learned_scores_response_is_strict_json(self, client):
        """Logical-bug audit M13: even if ``last_learned_scores`` somehow holds
        a non-finite float, the ``/api/votes`` response must still parse under
        strict JSON (``json.loads`` with ``parse_constant`` raising).  Python's
        ``json.dumps`` emits the literal token ``NaN`` for ``float('nan')`` by
        default, which browser ``JSON.parse`` rejects; so without the route's
        ``finite_or`` guard this returns invalid JSON to every Angular client.
        """
        from vtsearch.state import last_learned_scores

        last_learned_scores[1] = float("nan")
        last_learned_scores[2] = float("inf")
        last_learned_scores[3] = float("-inf")
        last_learned_scores[4] = 0.42

        resp = client.get("/api/votes")
        assert resp.status_code == 200

        # ``parse_constant`` is invoked for ``NaN``, ``Infinity``, and
        # ``-Infinity``; fail loudly so a regression at the route handler
        # surfaces here instead of as a browser-side parse error in prod.
        def _reject_constant(c):
            raise AssertionError(f"non-strict JSON token in /api/votes response: {c!r}")

        data = json.loads(resp.data.decode("utf-8"), parse_constant=_reject_constant)

        # Non-finite inputs round-trip as the sentinel (-1.0); finite ones pass through.
        assert data["learned_scores"]["1"] == -1.0
        assert data["learned_scores"]["2"] == -1.0
        assert data["learned_scores"]["3"] == -1.0
        assert data["learned_scores"]["4"] == 0.42

    def test_vote_response_shape(self, client):
        resp = client.post("/api/medias/1/vote", json={"target": "good"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["ok"] is True
        # H1 contract: server returns the new absolute state and click-time
        # so the client can reconcile its optimistic view directly.
        assert data["state"] == "good"
        assert isinstance(data["click_time"], int)

    def test_vote_response_state_on_idempotent_call(self, client):
        client.post("/api/medias/1/vote", json={"target": "good"})
        # Second call with the same target is idempotent; server still
        # returns state="good" so the client knows it landed.
        resp = client.post("/api/medias/1/vote", json={"target": "good"})
        data = resp.get_json()
        assert data["state"] == "good"
        assert isinstance(data["click_time"], int)

    def test_vote_response_state_on_unvote(self, client):
        client.post("/api/medias/1/vote", json={"target": "good"})
        resp = client.post("/api/medias/1/vote", json={"target": "none"})
        data = resp.get_json()
        assert data["state"] == "none"
        assert data["click_time"] is None

    def test_disk_sync_failure_surfaces_as_500(self, client, monkeypatch):
        """H30 regression: an ``os.replace``-style failure inside
        ``sync_labels_to_loaded_detector`` must surface as a 500 with a
        clear message, not bubble as an opaque uncaught exception.
        """
        from vtscore.detectors import label_sync

        def _boom() -> None:
            raise OSError("disk full")

        monkeypatch.setattr(label_sync, "sync_labels_to_loaded_detector", _boom)

        resp = client.post("/api/medias/1/vote", json={"target": "good"})
        assert resp.status_code == 500
        data = resp.get_json() or {}
        blob = json.dumps(data)
        assert "disk full" in blob or "persist vote" in blob


class TestSortContract:
    """POST /api/sort response shape."""

    def test_response_has_results_and_threshold(self, client):
        resp = client.post("/api/sort", json={"text": "test query"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert "results" in data
        assert "threshold" in data

    def test_results_are_list(self, client):
        resp = client.post("/api/sort", json={"text": "test"})
        data = resp.get_json()
        assert isinstance(data["results"], list)

    def test_threshold_is_number(self, client):
        resp = client.post("/api/sort", json={"text": "test"})
        data = resp.get_json()
        assert isinstance(data["threshold"], (int, float))

    def test_each_result_has_id_and_similarity(self, client):
        resp = client.post("/api/sort", json={"text": "test"})
        data = resp.get_json()
        for entry in data["results"]:
            assert "id" in entry
            assert "similarity" in entry
            assert isinstance(entry["id"], int)
            assert isinstance(entry["similarity"], (int, float))


class TestLearnedSortContract:
    """POST /api/learned-sort response shape."""

    def test_response_has_results_and_threshold(self, client):
        good_votes.update({1: None, 2: None})
        bad_votes.update({3: None, 4: None})
        resp = client.post("/api/learned-sort", json={"wait": True})
        assert resp.status_code == 200
        data = resp.get_json()
        assert "results" in data
        assert "threshold" in data

    def test_each_result_has_id_and_score(self, client):
        good_votes.update({1: None, 2: None})
        bad_votes.update({3: None, 4: None})
        resp = client.post("/api/learned-sort", json={"wait": True})
        data = resp.get_json()
        for entry in data["results"]:
            assert "id" in entry
            assert "score" in entry
            assert isinstance(entry["id"], int)
            assert isinstance(entry["score"], (int, float))


class TestBalanceContract:
    """GET/POST /api/balance response shape."""

    def test_get_returns_the_balance(self, client):
        resp = client.get("/api/balance")
        assert resp.status_code == 200
        data = resp.get_json()
        assert isinstance(data["beta"], (int, float))
        assert "status" in data and "threshold" in data
        assert "line_preference" not in data and "min_precision" not in data

    def test_post_returns_the_balance(self, client):
        resp = client.post("/api/balance", json={"beta": 2.0})
        assert resp.status_code == 200
        assert resp.get_json()["beta"] == 2.0

    def test_the_min_precision_endpoint_is_gone(self, client):
        """The precision floor is retired (#4421)."""
        # 405 for the POST: the SPA fallback answers GET on any path.
        assert client.get("/api/min-precision").status_code == 404
        assert client.post("/api/min-precision", json={"min_precision": 0.5}).status_code in (404, 405)

    def test_the_inclusion_endpoint_is_gone(self, client):
        """Inclusion is retired as a user preference (#4269)."""
        # 405 for the POST: the SPA fallback answers GET on any path.
        assert client.get("/api/inclusion").status_code == 404
        assert client.post("/api/inclusion", json={"inclusion": 3}).status_code in (404, 405)


class TestLabelsExportContract:
    """GET /api/labels/export response shape."""

    def test_returns_json_with_labels_key(self, client):
        resp = client.get("/api/labels/export")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "labels" in data
        assert isinstance(data["labels"], list)

    def test_with_votes_labels_contain_required_fields(self, client):
        good_votes[1] = None
        bad_votes[2] = None
        resp = client.get("/api/labels/export")
        data = resp.get_json()
        assert len(data["labels"]) >= 2
        for label in data["labels"]:
            assert "md5" in label
            assert "label" in label
            assert label["label"] in ("good", "bad")


class TestLabelsImportContract:
    """POST /api/labels/import response shape."""

    def test_returns_applied_and_skipped(self, client):
        labels = [{"md5": "nonexistent", "label": "good"}]
        resp = client.post("/api/labels/import", json={"labels": labels})
        assert resp.status_code == 200
        data = resp.get_json()
        assert "applied" in data
        assert "skipped" in data
        assert isinstance(data["applied"], int)
        assert isinstance(data["skipped"], int)


class TestDatasetStatusContract:
    """GET /api/dataset/status response shape."""

    def test_returns_required_fields(self, client):
        resp = client.get("/api/dataset/status")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "loaded" in data
        assert "num_medias" in data
        assert isinstance(data["loaded"], bool)
        assert isinstance(data["num_medias"], int)

    def test_has_votes_field(self, client):
        resp = client.get("/api/dataset/status")
        data = resp.get_json()
        assert "has_votes" in data
        assert isinstance(data["has_votes"], bool)


class TestMediaTypesContract:
    """GET /api/media-types response shape."""

    def test_returns_media_types_list(self, client):
        resp = client.get("/api/media-types")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "media_types" in data
        assert isinstance(data["media_types"], list)
        assert len(data["media_types"]) > 0

    def test_each_type_has_required_fields(self, client):
        resp = client.get("/api/media-types")
        data = resp.get_json()
        for mt in data["media_types"]:
            assert "type_id" in mt
            assert "name" in mt
            assert isinstance(mt["type_id"], str)
            assert isinstance(mt["name"], str)

    def test_advertises_has_thumbnail_capability(self, client):
        """Each type reports ``has_thumbnail`` (drives VTSBrowse bin shape and
        thumbnail painting). Image renders a thumbnail and audio a waveform PNG,
        so both are True; text has no still image, so it is False."""
        resp = client.get("/api/media-types")
        by_id = {mt["type_id"]: mt for mt in resp.get_json()["media_types"]}
        for mt in by_id.values():
            assert isinstance(mt["has_thumbnail"], bool)
        assert by_id["image"]["has_thumbnail"] is True
        assert by_id["audio"]["has_thumbnail"] is True
        assert by_id["text"]["has_thumbnail"] is False


class TestSettingsContract:
    """GET/PUT /api/settings response shape."""

    def test_get_returns_all_settings(self, client):
        resp = client.get("/api/settings")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "volume" in data
        assert "autofind_detectors" in data
        assert isinstance(data["volume"], (int, float))
        assert isinstance(data["autofind_detectors"], list)

    def test_get_defaults_returns_dict(self, client):
        resp = client.get("/api/settings/defaults")
        assert resp.status_code == 200
        data = resp.get_json()
        assert isinstance(data, dict)
        assert "volume" in data

    def test_put_returns_updated_settings(self, client):
        resp = client.put("/api/settings", json={"volume": 0.5})
        assert resp.status_code == 200
        data = resp.get_json()
        assert "volume" in data


class TestExportersContract:
    """GET /api/exporters response shape."""

    def test_returns_list(self, client):
        resp = client.get("/api/exporters")
        assert resp.status_code == 200
        data = resp.get_json()
        assert isinstance(data, list)

    def test_each_exporter_has_name(self, client):
        resp = client.get("/api/exporters")
        data = resp.get_json()
        for exp in data:
            assert "name" in exp
            assert isinstance(exp["name"], str)


class TestImportersContract:
    """GET /api/dataset/importers response shape."""

    def test_returns_importers_dict(self, client):
        resp = client.get("/api/dataset/importers")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "importers" in data
        assert isinstance(data["importers"], list)

    def test_all_importers_returns_importers_dict(self, client):
        resp = client.get("/api/dataset/all-importers")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "importers" in data
        assert isinstance(data["importers"], list)

    def test_all_importers_is_superset(self, client):
        resp1 = client.get("/api/dataset/importers")
        resp2 = client.get("/api/dataset/all-importers")
        names1 = {i["name"] for i in resp1.get_json()["importers"]}
        names2 = {i["name"] for i in resp2.get_json()["importers"]}
        assert names1.issubset(names2)


class TestLabelImportersContract:
    """GET /api/label-importers response shape."""

    def test_returns_list(self, client):
        resp = client.get("/api/label-importers")
        assert resp.status_code == 200
        data = resp.get_json()
        assert isinstance(data, list)

    def test_each_importer_has_name(self, client):
        resp = client.get("/api/label-importers")
        data = resp.get_json()
        for imp in data:
            assert "name" in imp


class TestDetectorsRegistryContract:
    """GET/POST/DELETE /api/detectors/registry response shape."""

    def test_get_returns_detectors_list(self, client):
        resp = client.get("/api/detectors/registry")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "detectors" in data
        assert isinstance(data["detectors"], list)

    def test_create_returns_model(self, client):
        resp = client.post(
            "/api/detectors/registry",
            json={"name": "test_det", "media_type": "audio"},
        )
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["ok"] is True
        assert data["detector"]["name"] == "test_det"

    def test_delete_returns_ok(self, client):
        resp = client.post(
            "/api/detectors/registry",
            json={"name": "to_delete", "media_type": "audio"},
        )
        detector_id = resp.get_json()["detector"]["id"]
        resp = client.delete(f"/api/detectors/registry/{detector_id}")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["ok"] is True

    def test_rename_returns_ok(self, client):
        resp = client.post(
            "/api/detectors/registry",
            json={"name": "old_name", "media_type": "audio"},
        )
        detector_id = resp.get_json()["detector"]["id"]
        resp = client.put(
            f"/api/detectors/registry/{detector_id}/rename",
            json={"name": "new_name"},
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["ok"] is True
        assert data["name"] == "new_name"


class TestTextsortSuggestionsContract:
    """GET/POST /api/textsort-suggestions response shape."""

    def test_get_returns_suggestions_list(self, client):
        resp = client.get("/api/textsort-suggestions")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "suggestions" in data
        assert isinstance(data["suggestions"], list)

    def test_post_returns_ok(self, client):
        resp = client.post("/api/textsort-suggestions", json={"text": "test query"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["ok"] is True

    def test_stored_suggestion_appears_in_list(self, client):
        client.post("/api/textsort-suggestions", json={"text": "my suggestion"})
        resp = client.get("/api/textsort-suggestions")
        data = resp.get_json()
        assert "my suggestion" in data["suggestions"]


class TestCoverageAtlasContract:
    """GET/POST /api/coverage-atlas/next response shape."""

    def test_get_returns_required_fields(self, client):
        resp = client.get("/api/coverage-atlas/next")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "id" in data
        assert "coverage_level" in data
        assert "exhausted" in data

    def test_post_returns_required_fields(self, client):
        resp = client.post("/api/coverage-atlas/next", json={"scores": {}})
        assert resp.status_code == 200
        data = resp.get_json()
        assert "id" in data
        assert "coverage_level" in data
        assert "exhausted" in data


class TestLabelingStatusContract:
    """GET /api/labeling-status response shape."""

    def test_returns_json(self, client):
        resp = client.get("/api/labeling-status")
        assert resp.status_code == 200
        data = resp.get_json()
        assert isinstance(data, dict)

    def test_with_votes_returns_indicator_fields(self, client):
        """With sufficient votes, response should have labeling status indicators."""
        for i in range(1, 4):
            client.post(f"/api/medias/{i}/vote", json={"target": "good"})
        for i in range(4, 7):
            client.post(f"/api/medias/{i}/vote", json={"target": "bad"})
        resp = client.get("/api/labeling-status")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "error" not in data
        assert "good_count" in data
        assert "bad_count" in data
        assert "total_count" in data
        for key in ("smart", "stable", "span"):
            assert key in data
            assert "status" in data[key]


class TestFillFromSortContract:
    """POST /api/labels/fill-from-sort response shape."""

    def test_dry_run_returns_counts(self, client):
        sort_results = [{"id": i, "score": 0.9 if i <= 5 else 0.1} for i in range(1, 11)]
        resp = client.post(
            "/api/labels/fill-from-sort",
            json={
                "sort_results": sort_results,
                "threshold": 0.5,
                "sides": "both",
                "confirm": False,
            },
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert "good_count" in data
        assert "bad_count" in data

    def test_confirm_returns_applied_and_results(self, client):
        sort_results = [{"id": i, "score": 0.9 if i <= 3 else 0.1} for i in range(1, 11)]
        resp = client.post(
            "/api/labels/fill-from-sort",
            json={
                "sort_results": sort_results,
                "threshold": 0.5,
                "sides": "both",
                "confirm": True,
            },
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert "good_applied" in data
        assert "bad_applied" in data
        assert "results" in data


class TestDatasetRegistryContract:
    """GET /api/datasets/registry response shape."""

    def test_returns_datasets_dict(self, client):
        resp = client.get("/api/datasets/registry")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "datasets" in data
        assert isinstance(data["datasets"], list)


class TestDetectorDetailContract:
    """GET /api/detectors/registry/<id> response shape: the detector's labelset file, with its id."""

    def test_detail_returns_the_detector_file(self, client):
        res = client.post(
            "/api/detectors/registry",
            json={"name": "Contract Detail", "media_type": "audio", "text_query": "q"},
        )
        detector_id = res.get_json()["detector"]["id"]
        resp = client.get(f"/api/detectors/registry/{detector_id}")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["id"] == detector_id
        assert data["name"] == "Contract Detail"
        assert isinstance(data["labelset"]["labels"], list)


class TestErrorResponseFormat:
    """All error responses should use consistent JSON format."""

    def test_404_media_error_is_json(self, client):
        resp = client.get("/api/medias/99999/audio")
        assert resp.status_code == 404
        data = resp.get_json()
        assert data["message"] == "not found"
        assert data["code"] == 404
        assert "request_id" in data

    def test_400_sort_error_is_json(self, client):
        # The sort blueprint now returns flask-smorest's standard error
        # envelope: empty / whitespace ``text`` is a handler-level reject
        # that surfaces as 400 with ``message`` (not the legacy
        # ``{"error": str}`` shape). Keeping the test name for grep
        # continuity.
        resp = client.post("/api/sort", json={"text": ""})
        assert resp.status_code == 400
        data = resp.get_json()
        assert "message" in data

    def test_400_vote_error_is_json(self, client):
        # The media-vote blueprint uses flask-smorest's standard error
        # envelope: a ``target`` value that fails the OneOf check surfaces
        # as 422 with a per-field ``errors`` dict. (H1 renamed the field
        # from ``vote`` to ``target`` to flag the absolute-state contract.)
        resp = client.post("/api/medias/1/vote", json={"target": "invalid"})
        assert resp.status_code == 422
        data = resp.get_json()
        assert "errors" in data

    def test_400_balance_error_is_json(self, client):
        # The sorting blueprint returns flask-smorest's standard error
        # envelope: type mismatches surface as 422 with a per-field
        # ``errors`` dict, not the legacy ``{"error": str}`` shape.
        resp = client.post("/api/balance", json={"beta": "not_a_number"})
        assert resp.status_code == 422
        data = resp.get_json()
        assert "errors" in data

    def test_400_labels_import_error_is_json(self, client):
        # The labels blueprint now returns flask-smorest's standard
        # error envelope: type mismatches surface as 422 with a
        # per-field ``errors`` dict, not the legacy ``{"error": str}``
        # shape. Keeping the test name for grep continuity.
        resp = client.post("/api/labels/import", json={"labels": "not_a_list"})
        assert resp.status_code == 422
        data = resp.get_json()
        assert "errors" in data

    def test_400_settings_error_is_json(self, client):
        # The settings blueprint now returns flask-smorest's standard
        # error envelope: type mismatches surface as 422 with a
        # per-field ``errors`` dict, not the legacy ``{"error": str}``
        # shape. Keeping the test name for grep continuity.
        resp = client.put("/api/settings", json={"volume": "not_a_number"})
        assert resp.status_code == 422
        data = resp.get_json()
        assert "errors" in data

    def test_400_learned_sort_no_votes_is_json(self, client):
        # The sorting blueprint now returns flask-smorest's standard
        # error envelope: handler-level rejects (no good/bad votes)
        # surface as 400 with ``message``, not the legacy
        # ``{"error": str}`` shape. Keeping the test name for grep
        # continuity.
        resp = client.post("/api/learned-sort", json={"wait": True})
        assert resp.status_code == 400
        data = resp.get_json()
        assert "message" in data

    def test_404_unknown_exporter_is_json(self, client):
        resp = client.post(
            "/api/exporters/export",
            json={
                "exporter_name": "nonexistent_exporter",
            },
        )
        assert resp.status_code == 404
        data = resp.get_json()
        assert "nonexistent_exporter" in data["message"]
        assert "request_id" in data

    def test_400_missing_exporter_name_is_json(self, client):
        # Migrated to flask-smorest: schema-level validation surfaces
        # missing required fields as 422 + ``errors`` (not 400 + ``error``).
        resp = client.post("/api/exporters/export", json={})
        assert resp.status_code == 422
        data = resp.get_json()
        assert "errors" in data


class TestApiCacheControl:
    """API responses should prevent browser caching of mutable data."""

    def test_datasets_registry_no_store(self, client):
        resp = client.get("/api/datasets/registry")
        assert resp.headers.get("Cache-Control") == "no-store"

    def test_dataset_status_no_store(self, client):
        resp = client.get("/api/dataset/status")
        assert resp.headers.get("Cache-Control") == "no-store"

    def test_medias_no_store(self, client):
        resp = client.get("/api/medias/ids")
        assert resp.headers.get("Cache-Control") == "no-store"
