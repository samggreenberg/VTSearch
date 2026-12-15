"""API surface for vote surfacing provenance (issue #2850).

The three vote routes accept an optional ``provenance`` block, validate it
against the closed vocabulary in :mod:`vtscore.datasets.vote_provenance`, and
persist it into the detector's labelset.  Nothing reads it back to change
behaviour — this is the recording slice only.

The schemas use ``unknown = "exclude"``, so an unrecognised *key* is silently
dropped by design (the frontend is allowed to attach advisory keys).  An
unrecognised *value* for a key we do declare is a different matter and must be
rejected: a typo'd ``surfaced_by`` silently stored as nothing would look
exactly like a legacy vote to any later analysis.
"""

from __future__ import annotations

import shutil

import pytest

from tests import load_detector_and_wait
from vtscore.datasets.vote_provenance import METADATA_KEY
from vtscore.detectors.store import _detector_path, _read_detector
from vtsearch.state import bad_votes, good_votes

FULL = {
    "flow": "list_review",
    "select_mode": "hard",
    "sort_kind": "learned",
    "rank_at_vote": 12,
    "score_at_vote": 0.44,
}


def _recorded(media_id: int) -> dict | None:
    from vtscore.state import get_active_detector_context

    return get_active_detector_context().vote_provenance.get(media_id)


def _must_record(media_id: int) -> dict:
    """:func:`_recorded` narrowed to a non-``None`` result."""
    out = _recorded(media_id)
    assert out is not None, f"no provenance recorded for media {media_id}"
    return out


class TestSingleVoteRoute:
    """``POST /api/medias/<id>/vote``."""

    def test_provenance_is_recorded(self, client):
        resp = client.post("/api/medias/1/vote", json={"target": "good", "provenance": FULL})
        assert resp.status_code == 200
        assert 1 in good_votes
        assert _recorded(1) == {"v": 1, **FULL}

    def test_vote_without_provenance_still_works(self, client):
        """Every existing client keeps working, and records nothing."""
        resp = client.post("/api/medias/1/vote", json={"target": "good"})
        assert resp.status_code == 200
        assert _recorded(1) is None

    def test_unknown_flow_value_is_rejected(self, client):
        resp = client.post(
            "/api/medias/1/vote",
            json={"target": "good", "provenance": {"flow": "toplist"}},
        )
        assert resp.status_code == 422
        assert 1 not in good_votes

    def test_unknown_select_mode_is_rejected(self, client):
        resp = client.post(
            "/api/medias/1/vote",
            json={"target": "good", "provenance": {"select_mode": "margin"}},
        )
        assert resp.status_code == 422

    def test_negative_rank_is_rejected(self, client):
        resp = client.post(
            "/api/medias/1/vote",
            json={"target": "good", "provenance": {"rank_at_vote": -3}},
        )
        assert resp.status_code == 422

    def test_idempotent_revote_does_not_overwrite(self, client):
        """A stale tab re-asserting the current target made no surfacing
        event, so it must not rewrite the first click's record."""
        client.post(
            "/api/medias/1/vote",
            json={"target": "good", "provenance": {"flow": "autopilot", "phase": "hard"}},
        )
        resp = client.post(
            "/api/medias/1/vote",
            json={"target": "good", "provenance": {"flow": "list_review"}},
        )
        assert resp.status_code == 200
        assert _must_record(1)["flow"] == "autopilot"

    def test_a_flip_records_the_new_context(self, client):
        client.post(
            "/api/medias/1/vote",
            json={"target": "good", "provenance": {"flow": "autopilot", "phase": "hard"}},
        )
        client.post(
            "/api/medias/1/vote",
            json={"target": "bad", "provenance": {"flow": "list_review"}},
        )
        assert 1 in bad_votes
        assert _must_record(1)["flow"] == "list_review"

    def test_unvote_clears_the_record(self, client):
        client.post("/api/medias/1/vote", json={"target": "good", "provenance": FULL})
        client.post("/api/medias/1/vote", json={"target": "none"})
        assert _recorded(1) is None

    def test_provenance_reaches_the_exported_labelset(self, client):
        client.post("/api/medias/1/vote", json={"target": "good", "provenance": FULL})
        resp = client.get("/api/labels/export")
        assert resp.status_code == 200
        labels = resp.get_json()["labels"]
        recorded = [el for el in labels if (el.get("metadata") or {}).get(METADATA_KEY)]
        assert len(recorded) == 1
        assert recorded[0]["metadata"][METADATA_KEY]["rank_at_vote"] == 12


class TestBulkVoteRoute:
    """``POST /api/medias/vote-bulk``."""

    def test_defaults_to_the_bulk_flow(self, client):
        """A batch action over a hand-selected set is its own surfacing flow,
        and the client never has to say so."""
        resp = client.post("/api/medias/vote-bulk", json={"ids": [1, 2], "target": "good"})
        assert resp.status_code == 200
        assert _must_record(1)["flow"] == "bulk"
        assert _must_record(2)["flow"] == "bulk"

    def test_explicit_provenance_overrides_the_default(self, client):
        resp = client.post(
            "/api/medias/vote-bulk",
            json={"ids": [1], "target": "good", "provenance": {"flow": "bulk", "sort_kind": "learned"}},
        )
        assert resp.status_code == 200
        assert _must_record(1)["sort_kind"] == "learned"

    def test_unknown_value_is_rejected(self, client):
        resp = client.post(
            "/api/medias/vote-bulk",
            json={"ids": [1], "target": "good", "provenance": {"flow": "nope"}},
        )
        assert resp.status_code == 422
        assert 1 not in good_votes


class TestDetectorLabelVoteRoute:
    """``POST /api/detectors/<name>/labels/<element_id>/vote``."""

    def _detector_with_one_label(self, client):
        from vtscore.datasets.labelset import LabeledElement, LabelSet
        from vtscore.detectors.labelset_elements import stable_element_id
        from vtscore.detectors.registry import register_detector
        from vtscore.detectors.store import _detector_path, _write_detector

        from vtsearch.state import medias

        media = medias[1]
        el = LabeledElement(
            md5=media["md5"],
            label="good",
            origin=media.get("origin"),
            origin_name=media.get("origin_name", ""),
            filename=media.get("filename", ""),
        )
        path = _detector_path("prov-test")
        _write_detector(path, {"name": "prov-test", "labelset": LabelSet([el]).to_dict()})
        # The label routes serve only a registered detector its caller may access (#5820).
        register_detector(name="prov-test", media_type=media.get("media_type", "audio"), num_training=1)
        return "prov-test", stable_element_id(el), path

    def test_a_flip_defaults_to_labelset_review(self, client):
        """This surface reviews already-saved labels; it is not a draw off any
        ranking, so it gets its own flow rather than borrowing ``list_review``."""
        from vtscore.datasets.labelset import LabelSet
        from vtscore.detectors.store import _read_detector

        name, element_id, path = self._detector_with_one_label(client)
        try:
            resp = client.post(f"/api/detectors/{name}/labels/{element_id}/vote", json={"target": "bad"})
            assert resp.status_code == 200
            assert resp.get_json()["action"] == "flipped"

            payload = _read_detector(path)
            assert payload is not None
            stored = LabelSet.from_dict(payload["labelset"]).elements[0]
            assert stored.label == "bad"
            assert stored.metadata is not None
            assert stored.metadata[METADATA_KEY]["flow"] == "labelset_review"
        finally:
            path.unlink(missing_ok=True)

    def test_an_unchanged_reassert_writes_nothing(self, client):
        from vtscore.datasets.labelset import LabelSet
        from vtscore.detectors.store import _read_detector

        name, element_id, path = self._detector_with_one_label(client)
        try:
            resp = client.post(f"/api/detectors/{name}/labels/{element_id}/vote", json={"target": "good"})
            assert resp.get_json()["action"] == "unchanged"
            payload = _read_detector(path)
            assert payload is not None
            stored = LabelSet.from_dict(payload["labelset"]).elements[0]
            assert stored.metadata is None
        finally:
            path.unlink(missing_ok=True)

    def test_unknown_value_is_rejected(self, client):
        name, element_id, path = self._detector_with_one_label(client)
        try:
            resp = client.post(
                f"/api/detectors/{name}/labels/{element_id}/vote",
                json={"target": "bad", "provenance": {"phase": "idle"}},
            )
            assert resp.status_code == 422
        finally:
            path.unlink(missing_ok=True)


class TestPersistenceThroughTheLoadedDetector:
    """The real write chain: vote -> ``sync_labels_to_loaded_detector`` -> disk.

    The per-route tests above stop at in-memory vote state. This one goes the
    whole way, because the in-memory half is not the part that can silently
    fail: the labelset is *rebuilt from live votes on every vote*, so a break
    anywhere in the compose/restore chain shows up as provenance that looks
    recorded and is gone by the next click.
    """

    @pytest.fixture(autouse=True)
    def clean_detectors_dir(self):
        """Detectors live on disk, so each test starts and ends with none."""
        from vtsearch.settings import get_detectors_dir

        def _wipe():
            d = get_detectors_dir()
            if d.is_dir():
                shutil.rmtree(d)

        _wipe()
        yield
        _wipe()

    def _loaded_detector(self, client, name: str) -> str:
        res = client.post(
            "/api/detectors/registry",
            json={"name": name, "media_type": "audio", "text_query": "t"},
        )
        assert res.status_code in (200, 201), res.get_data(as_text=True)
        detector_id = res.get_json()["detector"]["id"]
        load_detector_and_wait(client, detector_id)
        return detector_id

    def _labels(self, name: str) -> list[dict]:
        data = _read_detector(_detector_path(name))
        assert data is not None
        return data["labelset"]["labels"]

    def test_a_vote_writes_its_provenance_into_the_detector_json(self, client):
        from vtsearch.state import medias

        if not medias:
            pytest.skip("No medias loaded")
        media_id = next(iter(medias))
        self._loaded_detector(client, "ProvSync")

        resp = client.post(
            f"/api/medias/{media_id}/vote",
            json={"target": "good", "provenance": FULL},
        )
        assert resp.status_code == 200

        labels = self._labels("ProvSync")
        assert len(labels) == 1
        assert labels[0]["metadata"][METADATA_KEY] == {"v": 1, **FULL}

    def test_a_second_vote_does_not_erase_the_first_ones_record(self, client):
        """The erasure hazard, end to end.

        Voting media B rewrites the whole labelset from live vote state, so if
        anything in the chain dropped A's provenance, A's record would vanish
        on B's click while looking perfectly fine until then.
        """
        from vtsearch.state import medias

        if len(medias) < 2:
            pytest.skip("Need two medias")
        first, second = list(medias)[:2]
        self._loaded_detector(client, "ProvSync2")

        client.post(
            f"/api/medias/{first}/vote",
            json={"target": "good", "provenance": {"flow": "autopilot", "phase": "hard"}},
        )
        client.post(
            f"/api/medias/{second}/vote",
            json={"target": "bad", "provenance": {"flow": "list_review", "rank_at_vote": 2}},
        )

        by_md5 = {el["md5"]: el for el in self._labels("ProvSync2")}
        assert by_md5[medias[first]["md5"]]["metadata"][METADATA_KEY]["phase"] == "hard"
        assert by_md5[medias[second]["md5"]]["metadata"][METADATA_KEY]["rank_at_vote"] == 2

    def test_a_webhook_label_export_leaves_rank_and_score_behind(self, client):
        """#5131, the Export modal's path: labels in, Webhook body out, the detector JSON untouched.

        The rank and score were measured by this server's embedder and head, so
        an export carries only how the item was drawn; the detector keeps both.
        """
        from unittest import mock

        from vtsearch.state import medias

        if not medias:
            pytest.skip("No medias loaded")
        media_id = next(iter(medias))
        self._loaded_detector(client, "ProvExport")
        client.post(f"/api/medias/{media_id}/vote", json={"target": "good", "provenance": FULL})

        # What the Export modal fetches, then posts to the chosen exporter.
        labels = client.get("/api/labels/export?detector_name=ProvExport&enrich=1").get_json()["labels"]
        resp = mock.MagicMock(status_code=200)
        with (
            mock.patch(
                "vtscore.security.url_validation.socket.getaddrinfo",
                return_value=[(2, 1, 0, "", ("93.184.216.34", 0))],
            ),
            mock.patch("requests.Session.post", return_value=resp) as post,
        ):
            res = client.post(
                "/api/exporters/export",
                json={
                    "exporter_name": "webhook",
                    "field_values": {"url": "https://example.com/hook"},
                    "payload_kind": "labelset",
                    "results": {"labels": labels, "selected_columns": ["md5", "label"]},
                },
            )
        assert res.status_code == 200, res.get_data(as_text=True)

        body = post.call_args.kwargs["json"]
        assert body["selected_columns"] == ["md5", "label"]
        (sent,) = body["labels"]
        assert sent["metadata"][METADATA_KEY] == {
            "v": 1,
            "flow": "list_review",
            "select_mode": "hard",
            "sort_kind": "learned",
        }
        (kept,) = self._labels("ProvExport")
        assert kept["metadata"][METADATA_KEY] == {"v": 1, **FULL}
