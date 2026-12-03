"""A detector used on another dataset mid-Tune (#5730): its Find pass is dropped, and Tune is told why.

A detector's Find pass lives on its one in-memory context, keyed in the media
ids of the dataset it scored.  A request that names the detector with another
dataset re-derives its votes there (``ensure_votes_match_active_dataset``), and
the pass goes with them.  So:

* a request from another dataset while the pass is **scoring** must not leave
  the pass filed under that dataset, which made the very next request here
  throw it away and the test of the line, started on the pass's own response,
  answer "Nothing to test yet: score the dataset first";
* a request from another dataset **after** the pass drops it, and the test's
  verbs then answer 409 ``find_pass_missing`` naming that dataset, so the app
  can score again and say why;
* a fresh pass clears the note.
"""

from __future__ import annotations

import copy
import logging
import threading

import app as app_module
from tests import load_detector_and_wait
from tests.helpers import setup_trainable_model_in_registry
from vtscore.state.core import (
    DatasetContext,
    DetectorContext,
    get_detector_context,
    get_thread_dataset_context,
    register_context,
)
from vtsearch.state import snapshot_medias


def _home_ctx() -> DatasetContext:
    """The fixture's dataset, which the test thread has active."""
    ctx = get_thread_dataset_context()
    assert ctx is not None
    return ctx


def _det(detector_id: str) -> DetectorContext:
    """The loaded context of *detector_id*."""
    ctx = get_detector_context(detector_id)
    assert ctx is not None
    return ctx


def _other_dataset(name: str = "other-photos") -> str:
    """Register and load a second dataset: the fixture's media under new md5s and origins, so no label resolves there."""
    from vtscore.datasets.registry import add_loaded_id, register_dataset

    home = _home_ctx()
    entry = register_dataset(name=name, media_type="audio", num_items=len(home.medias), pkl_path=f"/tmp/{name}.pkl")
    ctx = DatasetContext(entry["id"])
    for cid, media in home.medias.items():
        other = copy.deepcopy(media)
        other["md5"] = f"{name}-{media.get('md5')}"
        other["origin"] = {"importer": "test", "params": {"dataset": name}}
        other["origin_name"] = f"{name}_{media.get('origin_name')}"
        other["filename"] = f"{name}_{media.get('filename')}"
        ctx.medias[cid] = other
    register_context(ctx)
    add_loaded_id(entry["id"])
    return entry["id"]


def _setup(client) -> tuple[str, str, str]:
    """A detector trained on the fixture dataset, and a second dataset: ``(home, other, detector)``."""
    home = _home_ctx().dataset_id
    detector = setup_trainable_model_in_registry(
        "lost-pass", good_ids=[1, 2, 3, 4, 5, 6], bad_ids=[7, 8, 9, 10, 11, 12], snap=snapshot_medias()
    )
    load_detector_and_wait(client, detector)
    return home, _other_dataset(), detector


def _name(dataset_id: str) -> str:
    """What the refusal calls *dataset_id*: its registry name, else the id itself."""
    from vtscore.datasets.registry import get_dataset

    return (get_dataset(dataset_id) or {}).get("name", "") or dataset_id


def _on(dataset: str, detector: str) -> dict:
    return {"X-Dataset-Id": dataset, "X-Detector-Id": detector}


def _score(client, dataset: str, detector: str) -> None:
    resp = client.post("/api/find-label", json={"detector_id": detector}, headers=_on(dataset, detector))
    assert resp.status_code == 200, resp.get_json()


def _start(client, dataset: str, detector: str):
    return client.post("/api/line-test/start", json={}, headers=_on(dataset, detector))


class TestUsedElsewhereAfterThePass:
    def test_start_says_which_dataset_dropped_the_pass(self, client, caplog):
        home, other, detector = _setup(client)
        _score(client, other, detector)
        # Any request naming the detector with its home dataset: a Train poll, say.
        with caplog.at_level(logging.WARNING, logger="vtsearch.runtime.request_hooks"):
            assert client.get("/api/votes", headers=_on(home, detector)).status_code == 200
        # The warning names the request that did it, and both datasets.
        warned = [r.getMessage() for r in caplog.records if "dropped its live Find session" in r.getMessage()]
        assert len(warned) == 1
        assert warned[0].startswith("GET /api/votes named detector")
        assert home in warned[0] and other in warned[0]

        resp = _start(client, other, detector)
        assert resp.status_code == 409
        body = resp.get_json()
        assert body["error_code"] == "find_pass_missing"
        assert body["used_on"] == _name(home)
        assert body["used_on"] in body["message"]
        assert "Score the dataset again" in body["message"]

    def test_a_vote_on_the_lost_test_says_the_same(self, client):
        home, other, detector = _setup(client)
        _score(client, other, detector)
        data = _start(client, other, detector).get_json()
        picks = data["test"]["picks"] or [1]
        client.get("/api/votes", headers=_on(home, detector))

        resp = client.post(
            "/api/line-test/votes",
            json={"votes": [{"id": picks[0], "label": "good"}]},
            headers=_on(other, detector),
        )
        assert resp.status_code == 409
        assert resp.get_json()["error_code"] == "find_pass_missing"
        assert resp.get_json()["used_on"] == _name(home)

    def test_scoring_again_clears_the_note_and_the_test_starts(self, client):
        home, other, detector = _setup(client)
        _score(client, other, detector)
        client.get("/api/votes", headers=_on(home, detector))
        assert _start(client, other, detector).status_code == 409

        _score(client, other, detector)
        assert _det(detector).find_session_dropped is None
        assert _start(client, other, detector).status_code == 200

    def test_never_scored_names_no_dataset(self, client):
        _home, other, detector = _setup(client)
        resp = _start(client, other, detector)
        assert resp.status_code == 409
        body = resp.get_json()
        assert body["error_code"] == "find_pass_missing" and body["used_on"] == ""
        assert body["message"] == "Nothing to test yet: score the dataset first."


class TestUsedElsewhereWhileScoring:
    def test_the_pass_is_filed_under_the_dataset_it_scored(self, client, monkeypatch):
        """A request from the home dataset lands mid-pass: the pass still installs whole, here, and the test starts."""
        import vtscore.detectors.training as training

        home, other, detector = _setup(client)
        scored, proceed = threading.Event(), threading.Event()
        real_score = training.score_media_with_model

        def score_then_wait(*args, **kwargs):
            results = real_score(*args, **kwargs)
            scored.set()
            assert proceed.wait(timeout=30)
            return results

        monkeypatch.setattr(training, "score_media_with_model", score_then_wait)
        outcome: dict = {}

        def run_pass() -> None:
            with app_module.app.test_client() as pass_client:
                resp = pass_client.post("/api/find-label", json={"detector_id": detector}, headers=_on(other, detector))
                outcome["status"] = resp.status_code

        worker = threading.Thread(target=run_pass)
        worker.start()
        try:
            assert scored.wait(timeout=30)
            # The detector re-derives its votes on the home dataset while the pass scores.
            assert client.get("/api/votes", headers=_on(home, detector)).status_code == 200
            assert _det(detector).votes_dataset_id == home
        finally:
            proceed.set()
            worker.join(timeout=30)
        assert outcome["status"] == 200

        ctx = _det(detector)
        assert ctx.votes_dataset_id == other and ctx.find_mode and ctx.find_scores
        resp = _start(client, other, detector)
        assert resp.status_code == 200, resp.get_json()
        assert resp.get_json()["test"] is not None


class TestMediaRequestsFromTheOtherDataset:
    """The single-tab request that dropped the pass (#5737): Browse's thumbnails.

    Browse on the home dataset queues thumbnail batches the browser keeps
    sending after the user moves to Tune on another dataset (they are never
    aborted, and a slow link holds them back for seconds).  The SPA's media
    URLs named the detector too, so each one that landed after the pass
    re-derived the detector's votes on the home dataset and threw the pass
    away.  They now name the dataset alone, and such a request has no detector
    to touch.
    """

    @staticmethod
    def _browser_get(path: str) -> int:
        """GET *path* as the browser sends a media URL: no headers, on a worker thread of its own.

        The fixture's client fills in the test thread's pair, and the test
        thread carries a thread-local detector; a server worker has neither.
        """
        status: dict = {}

        def fetch() -> None:
            with app_module.app.test_client() as browser:
                status["code"] = browser.get(path).status_code

        worker = threading.Thread(target=fetch)
        worker.start()
        worker.join(timeout=30)
        return status["code"]

    def test_a_late_thumbnail_batch_leaves_the_pass_alone(self, client, caplog):
        home, other, detector = _setup(client)
        _score(client, other, detector)

        # As `ActiveContextService.mediaUrl` builds them: the home dataset, no detector.
        with caplog.at_level(logging.WARNING, logger="vtsearch.runtime.request_hooks"):
            assert self._browser_get(f"/api/medias/thumbnails?dataset_id={home}&ids=1,2,3") == 200
            assert self._browser_get(f"/api/medias/1/thumbnail?dataset_id={home}") in (200, 404)
        assert not [r for r in caplog.records if "dropped its live Find session" in r.getMessage()]

        ctx = _det(detector)
        assert ctx.votes_dataset_id == other and ctx.find_mode and ctx.find_scores
        assert ctx.find_session_dropped is None
        resp = _start(client, other, detector)
        assert resp.status_code == 200, resp.get_json()
        assert resp.get_json()["test"] is not None

    def test_the_old_url_naming_the_detector_dropped_it(self, client):
        """The URL the SPA used to build, for contrast: it is what took the pass."""
        home, other, detector = _setup(client)
        _score(client, other, detector)

        assert self._browser_get(f"/api/medias/thumbnails?dataset_id={home}&detector_id={detector}&ids=1,2,3") == 200

        assert _det(detector).find_session_dropped == (other, home)
        assert _start(client, other, detector).get_json()["error_code"] == "find_pass_missing"
