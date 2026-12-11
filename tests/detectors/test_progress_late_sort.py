"""Retraining a detector on a second dataset: each sort lands after the status poll, and still counts (#5773).

A detector carried over from another dataset trains on every dataset's labels,
so its learned sort outlives the 2 s ``/api/labeling-status`` poll, and the
poll's worker built each step before that step's sort had parked its model.
The step stayed modelless for good: in Autopilot no light ever turned green,
and the Smart plot had no dot for anything recent.  These run the real vote,
status and sort routes in that order.
"""

from __future__ import annotations

import copy
import time

from tests import load_detector_and_wait
from tests.helpers import setup_trainable_model_in_registry
from vtscore.concurrency.async_jobs import labeling_status_jobs
from vtscore.state.core import (
    DatasetContext,
    get_active_detector_context,
    register_context,
    set_thread_dataset_context,
)
from vtscore.utils.hashing import content_md5
from vtsearch.state import snapshot_medias

#: The detector's labels on the dataset it was trained on.
GOOD = [1, 2, 3]
BAD = [18, 19, 20]

#: What the user labels on the second dataset.
VOTES = [(4, "good"), (17, "bad"), (5, "good"), (16, "bad"), (6, "good"), (15, "bad")]


def _second_dataset() -> DatasetContext:
    """The first dataset's vectors under new identities, so none of the detector's labels resolve there."""
    ctx = DatasetContext("ds_b_5773")
    for cid, media in snapshot_medias().items():
        moved = copy.copy(media)
        moved["md5"] = content_md5(f"b_{cid}".encode())
        moved["origin"] = {"importer": "test_b", "params": {"id": cid}}
        moved["origin_name"] = moved["filename"] = f"b_{cid}.wav"
        ctx.medias[cid] = moved
    register_context(ctx)
    return ctx


def _fresh_status(client, headers) -> dict:
    """Poll ``/api/labeling-status`` until its background refresh has caught the cache up."""
    for _ in range(20):
        body = client.get("/api/labeling-status", headers=headers).get_json()
        if not body["stale"]:
            return body
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and labeling_status_jobs.active_jobs():
            for job in labeling_status_jobs.active_jobs():
                job.done_event.wait(timeout=1.0)
    raise AssertionError("labeling-status never caught up")


def test_sorts_that_land_after_the_poll_are_plotted(client):
    detector_id = setup_trainable_model_in_registry(
        "late-sort-5773", good_ids=GOOD, bad_ids=BAD, snap=snapshot_medias()
    )
    load_detector_and_wait(client, detector_id)
    ds_b = _second_dataset()
    set_thread_dataset_context(ds_b)
    headers = {"X-Dataset-Id": ds_b.dataset_id, "X-Detector-Id": get_active_detector_context().detector_id}

    for cid, target in VOTES:
        assert client.post(f"/api/medias/{cid}/vote", json={"target": target}, headers=headers).status_code == 200
        # The poll's worker builds this vote's step while its sort is still training.
        _fresh_status(client, headers)
        assert client.post("/api/learned-sort", json={"wait": True}, headers=headers).status_code == 200
    status = _fresh_status(client, headers)

    smart = client.get("/api/indicator-score-history?metric=smart", headers=headers).get_json()
    stable = client.get("/api/indicator-score-history?metric=stable", headers=headers).get_json()
    assert smart["complete"] and len(smart["history"]) == len(VOTES)
    assert stable["complete"] and len(stable["history"]) == len(VOTES) - 1
    assert "Not enough" not in status["smart"]["reason"]
    assert "Not enough" not in status["stable"]["reason"]
