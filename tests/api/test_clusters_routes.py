"""The Cluster Browse routes: is there a tree, one split of it, and who is in it (#5850).

A dataset of 60 photos in two groups, one of them made of two halves, plus a
handful in neither.  The layout and the clusterer are stubbed (the clusters
are given); the tree over them, its lifecycle and the routes are real.
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vtscore.concurrency.async_jobs import projection_jobs
from vtscore.projection import Projection
from vtscore.projection import cluster_tree as ct
from vtscore.projection.similarity_order import SimilarityOrder
from vtscore.state.core import DatasetContext, get_context, register_context

DATASET = "photos"

#: Where each kind of item sits, and its ids.  ``odd`` ones are in no group.
KINDS: dict[str, tuple[dict[int, float], range]] = {
    "cats": ({0: 1.0, 1: 0.5}, range(1, 16)),
    "dogs": ({0: 1.0, 1: -0.5}, range(16, 31)),
    "cars": ({4: 1.0}, range(31, 51)),
    "odd": ({7: 1.0}, range(51, 61)),
}
ANIMALS = set(range(1, 31))
CARS = set(range(31, 51))
ODD = set(range(51, 61))


def _load(dataset_id: str = DATASET, *, embedded: bool = True) -> DatasetContext:
    ctx = DatasetContext(dataset_id)
    rng = np.random.default_rng(0)
    for axes, ids in KINDS.values():
        for i in ids:
            media: dict[str, Any] = {"id": i, "media_type": "image", "md5": f"md5-{i}", "filename": f"{i}.jpg"}
            if embedded:
                vector = 0.05 * rng.standard_normal(8)
                for axis, value in axes.items():
                    vector[axis] += value
                media["embedder"] = "clip"
                media["embeddings"] = {"clip": vector.astype(np.float32)}
            ctx.medias[i] = media
    register_context(ctx)
    return ctx


def _found_layers(coords: np.ndarray, _min_size: int) -> list[np.ndarray]:
    """The clusters "found": the halves, then the groups.  Read off the vectors, so it does for a subset too."""
    animal, car = coords[:, 0] > 0.5, coords[:, 4] > 0.5
    fine = np.select([animal & (coords[:, 1] > 0), animal, car], [0, 1, 2], default=-1)
    return [fine, np.select([animal, car], [0, 1], default=-1)]


@pytest.fixture(autouse=True)
def _stubbed_fits(monkeypatch):
    monkeypatch.setattr(ct, "clustering_available", lambda: True)
    monkeypatch.setattr(ct, "_reduced", lambda unit, *_args: unit)
    monkeypatch.setattr(ct, "_cluster_layers", _found_layers)

    def _layout(matrix, ids, **kwargs):
        coords = np.random.default_rng(0).standard_normal((len(ids), 2)).astype(np.float32)
        return Projection(uuid.uuid4().hex, list(ids), coords, "fake")

    with (
        patch("vtscore.projection.fit_projection", side_effect=_layout),
        patch(
            "vtscore.projection.similarity_order.fit_similarity_order",
            side_effect=lambda matrix, ids, **kwargs: SimilarityOrder(sorted(ids, reverse=True), "umap"),
        ),
    ):
        yield


def _get(client, path: str = "", dataset_id: str = DATASET, **params):
    return client.get(f"/api/clusters{path}", query_string=params, headers={"X-Dataset-Id": dataset_id})


def _await_jobs() -> None:
    for _ in range(600):
        active = projection_jobs.active_jobs()
        if not active:
            return
        active[0].done_event.wait(timeout=0.05)
    raise TimeoutError("projection job did not finish")


def _ready(client, dataset_id: str = DATASET, **params) -> str:
    """Ask, wait for the build it started, and ask again: the tree's id."""
    assert _get(client, dataset_id=dataset_id, **params).get_json()["status"] == "building"
    _await_jobs()
    answer = _get(client, dataset_id=dataset_id, **params).get_json()
    assert answer["status"] == "ready"
    return answer["tree_id"]


class TestStatus:
    def test_the_first_ask_builds_and_a_later_one_is_ready(self, client):
        _load()
        first = _get(client)
        assert first.status_code == 200
        body = first.get_json()
        assert body["status"] == "building" and body["job_id"]
        _await_jobs()
        ready = _get(client).get_json()
        assert ready == {"status": "ready", "tree_id": ready["tree_id"], "item_count": 60, "media_type": "image"}

    def test_the_map_is_built_with_it(self, client):
        _load()
        _ready(client)
        meta = client.get("/api/projection/meta", headers={"X-Dataset-Id": DATASET}).get_json()
        assert meta["status"] == "ready"

    def test_a_server_without_the_clusterer_says_so(self, client, monkeypatch):
        monkeypatch.setattr(ct, "clustering_available", lambda: False)
        _load()
        body = _get(client).get_json()
        assert body["status"] == "unavailable" and "toponymy" in body["message"]

    def test_nothing_to_group_is_a_409(self, client):
        _load(embedded=False)
        assert _get(client).status_code == 409
        assert _get(client, subset=True).status_code == 409

    def test_a_dataset_must_be_named(self, client):
        assert client.get("/api/clusters", headers={"X-Dataset-Id": ""}).status_code == 400


class TestOneSplit:
    def test_the_first_screen_adds_up(self, client):
        _load()
        tree = _ready(client)
        body = _get(client, "/0", tree=tree).get_json()
        assert body["tree_id"] == tree
        assert [g["count"] for g in body["groups"]] == [30, 20]
        assert [g["group_count"] for g in body["groups"]] == [2, 0]
        assert body["other"]["count"] == 10
        assert set(body["other"]["reps"]) == ODD
        assert [(step["id"], step["count"], step["other_count"]) for step in body["path"]] == [(0, 60, 10)]
        # A group is shown by its own items.
        assert set(body["groups"][0]["reps"]) <= ANIMALS
        assert set(body["groups"][1]["reps"]) == CARS

    def test_opening_a_group_shows_the_groups_in_it_and_the_way_back(self, client):
        _load()
        tree = _ready(client)
        animals = _get(client, "/0", tree=tree).get_json()["groups"][0]
        body = _get(client, f"/{animals['id']}", tree=tree).get_json()
        assert [g["count"] for g in body["groups"]] == [15, 15]
        assert body["other"] is None
        assert [step["id"] for step in body["path"]] == [0, animals["id"]]
        # A picture seen on the group is found again inside it.
        assert set(animals["reps"]) <= {r for g in body["groups"] for r in g["reps"]}

    def test_a_group_with_none_inside_has_no_other(self, client):
        _load()
        tree = _ready(client)
        cars = _get(client, "/0", tree=tree).get_json()["groups"][1]
        body = _get(client, f"/{cars['id']}", tree=tree).get_json()
        assert body["groups"] == [] and body["other"] is None
        assert body["path"][-1]["count"] == 20

    def test_members_are_the_same_split_as_ids(self, client):
        _load()
        tree = _ready(client)
        body = _get(client, "/0/members", tree=tree).get_json()
        assert [set(g["member_ids"]) for g in body["groups"]] == [ANIMALS, CARS]
        # In the similarity order (here, descending ids), through the groups inside.
        assert body["groups"][0]["member_ids"] == sorted(ANIMALS, reverse=True)
        assert body["ungrouped_ids"] == sorted(ODD, reverse=True)
        cars = _get(client, f"/{body['groups'][1]['id']}/members", tree=tree).get_json()
        assert cars["groups"] == []
        assert cars["ungrouped_ids"] == sorted(CARS, reverse=True)

    def test_a_group_read_under_another_tree_is_a_409(self, client):
        _load()
        _ready(client)
        for path in ("/0", "/0/members"):
            res = _get(client, path, tree="another")
            assert res.status_code == 409
            assert res.get_json()["error_code"] == "clusters_changed"

    def test_a_split_never_starts_a_build(self, client):
        _load()
        assert _get(client, "/0", tree="any").status_code == 409
        assert projection_jobs.active_jobs() == []

    def test_an_unknown_group_is_a_404(self, client):
        _load()
        assert _get(client, "/99", tree=_ready(client)).status_code == 404

    def test_the_tree_must_be_named(self, client):
        _load()
        assert _get(client, "/0").status_code == 422


class TestRemovedItems:
    def test_counts_drop_and_the_view_keeps_its_place(self, client):
        ctx = _load()
        tree = _ready(client)
        before = _get(client, "/0", tree=tree).get_json()["groups"]
        for i in (*CARS, 1, 2, 51):
            del ctx.medias[i]
        body = _get(client, "/0", tree=tree).get_json()
        # The cars are all gone, so there is no card for them.
        assert [(g["id"], g["count"]) for g in body["groups"]] == [(before[0]["id"], 28)]
        assert body["other"]["count"] == 9
        assert body["path"][0]["count"] == 37
        assert body["path"][0]["group_count"] == 1
        members = _get(client, "/0/members", tree=tree).get_json()
        assert len(members["groups"]) == 1 and len(members["groups"][0]["member_ids"]) == 28


class TestSubset:
    IDS = [*range(1, 16), *range(31, 51)]  # the cats and the cars

    def _browse(self, client) -> str:
        res = client.post("/api/projection/build", json={"ids": self.IDS}, headers={"X-Dataset-Id": DATASET})
        assert res.get_json()["status"] == "building"
        _await_jobs()
        answer = _get(client, subset=True).get_json()
        assert answer["status"] == "ready" and answer["item_count"] == 35
        return answer["tree_id"]

    def test_a_subset_has_its_own_tree(self, client):
        _load()
        whole, some = _ready(client), self._browse(client)
        assert whole != some
        body = _get(client, "/0", tree=some, subset=True).get_json()
        assert [g["count"] for g in body["groups"]] == [20, 15]
        assert _get(client, "/0", tree=whole).status_code == 200
        assert _get(client, "/0", tree=whole, subset=True).status_code == 409

    def test_items_verify_takes_out_leave_the_counts(self, client):
        _load()
        tree = self._browse(client)
        res = client.post("/api/projection/subset/remove", json={"ids": [1, 2, 3]}, headers={"X-Dataset-Id": DATASET})
        assert res.status_code == 200
        body = _get(client, "/0", tree=tree, subset=True).get_json()
        assert [g["count"] for g in body["groups"]] == [20, 12]


class TestTunePositives:
    def test_the_positives_are_grouped_as_their_map_is_made_ready(self, client):
        """Their context is laid out outside the layout build, which is what groups a dataset."""
        from vtsearch.routes.detectors.registry.stats import _run_positives_browse_build

        built = _load("__detpos__d1")
        with patch("vtscore.detectors.positives_browse.build_positives_browse_context", return_value=built):
            _run_positives_browse_build(
                MagicMock(), "task", {}, built.dataset_id, embedder_name="clip", cached_embeddings=None, display_name=""
            )
        _await_jobs()
        assert get_context(built.dataset_id) is built
        assert _get(client, dataset_id=built.dataset_id).get_json()["status"] == "ready"

    def test_a_failure_to_group_leaves_the_map_ready(self, client):
        from vtsearch.routes.detectors.registry.stats import _run_positives_browse_build

        tracker, built = MagicMock(), _load("__detpos__d2")
        with (
            patch("vtscore.detectors.positives_browse.build_positives_browse_context", return_value=built),
            patch("vtscore.projection.cluster_service.request_cluster_tree", side_effect=ValueError("no")),
        ):
            _run_positives_browse_build(
                tracker, "task", {}, built.dataset_id, embedder_name="clip", cached_embeddings=None, display_name=""
            )
        tracker.update.assert_called_with("idle", "", 0, 0, step=None, total_steps=None)
