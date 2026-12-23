"""The tree of groups behind Cluster Browse (#5850): ``vtscore.projection.cluster_tree`` and ``cluster_service``.

What a tree must hold whatever the fit did: every split adds up, no item is in
two groups or in none, a parent's representatives are its children's, and the
full-space neighbours decide who belongs.  Then what keeps it: the container
entry, items removed since, and the per-dataset lifecycle for a whole dataset
and for a subset.

UMAP and the clusterer are stubbed at their two seams (``_reduced`` and
``_cluster_layers``), so a test names the clusters it wants found.  The slow
class at the end runs the real ones.
"""

from __future__ import annotations

import json
import threading
from unittest.mock import patch

import numpy as np
import pytest

from vtscore.concurrency.async_jobs import projection_jobs
from vtscore.datasets.container import append_cluster_tree, append_similarity_order, read_cluster_tree
from vtscore.projection import Projection
from vtscore.projection import cluster_service as cs
from vtscore.projection import cluster_tree as ct
from vtscore.projection import service as svc
from vtscore.projection.cluster_tree import MAX_REPS, ClusteringUnavailable, ClusterTree, fit_cluster_tree
from vtscore.projection.similarity_order import SimilarityOrder
from vtscore.state.core import DatasetContext, register_context

D = 16

#: The scene: where each kind of item sits, and how many there are.  ``a1`` and
#: ``a2`` are two halves of one group.  ``cloud`` is a loose handful the
#: clusterer never calls a group, whose items are nearest to each other.
SCENE = {"a1": ({0: 1.0, 1: 0.5}, 30), "a2": ({0: 1.0, 1: -0.5}, 30), "b": ({5: 1.0}, 40), "cloud": ({9: 1.0}, 20)}
N = sum(count for _axes, count in SCENE.values())

#: One item of each real group that the clusterer leaves out; its neighbours are all in the group.
LEFT_OUT = (0, 30, 60)


def _scene() -> tuple[np.ndarray, np.ndarray]:
    """The scene's vectors, and each row's kind."""
    rng = np.random.default_rng(3)
    rows, kinds = [], []
    for kind, (axes, count) in SCENE.items():
        centre = np.zeros(D)
        for axis, value in axes.items():
            centre[axis] = value
        rows.append(centre + 0.05 * rng.standard_normal((count, D)))
        kinds += [kind] * count
    return np.concatenate(rows).astype(np.float32), np.array(kinds)


VECTORS, KINDS = _scene()
#: Shuffled and offset, so an id is never mistaken for a row.
IDS = [int(i) for i in 1000 + np.random.default_rng(4).permutation(N)]
ID_OF = dict(enumerate(IDS))


def _labels(*groups: tuple[str, ...]) -> np.ndarray:
    """One layer: a label per group of kinds, ``-1`` for the rest and for :data:`LEFT_OUT`."""
    labels = np.full(N, -1)
    for label, kinds in enumerate(groups):
        labels[np.isin(KINDS, kinds)] = label
    labels[list(LEFT_OUT)] = -1
    return labels


FINE = _labels(("a1",), ("a2",), ("b",))
COARSE = _labels(("a1", "a2"), ("b",))
WIDE = _labels(("a1",), ("a2",), ("b",), ("cloud",))


@pytest.fixture
def found(monkeypatch):
    """Have the clusterer find the given layers (finest first), without a UMAP or the library."""

    def _use(*layers: np.ndarray) -> None:
        monkeypatch.setattr(ct, "clustering_available", lambda: True)
        monkeypatch.setattr(ct, "_reduced", lambda unit, *_args: unit)
        monkeypatch.setattr(ct, "_cluster_layers", lambda _coords, _min_size: list(layers))

    return _use


def _ids_of(*kinds: str) -> set[int]:
    return {ID_OF[int(row)] for row in np.flatnonzero(np.isin(KINDS, kinds))}


def _assert_sound(tree: ClusterTree, ids: set[int]) -> None:
    """Every guarantee a tree gives about who is in it, at every node."""
    assert sorted(tree.ids.tolist()) == sorted(ids)
    for i, node in enumerate(tree.nodes):
        members = tree.member_ids(i)
        assert len(members) == node.count
        loose = tree.ungrouped_ids(i)
        inside = [m for child in node.children for m in tree.member_ids(child)]
        assert sorted(inside + loose) == sorted(members), f"node {i} does not add up"
        assert tree.other_count(i) == (len(loose) if node.children else 0)
        assert len(set(node.reps)) == len(node.reps) <= MAX_REPS
        assert set(node.other_reps) <= set(loose)
        if node.children:
            assert set(node.reps) <= {r for child in node.children for r in tree.nodes[child].reps}
        else:
            assert set(node.reps) <= set(members)
            assert len(node.reps) == min(MAX_REPS, node.count)
        for child in node.children:
            assert tree.nodes[child].parent == i


class TestFit:
    def test_nested_groups_and_what_is_left_over(self, found):
        found(FINE, COARSE)
        tree = fit_cluster_tree(VECTORS, IDS)
        _assert_sound(tree, set(IDS))
        a, b = tree.nodes[0].children  # largest first
        assert set(tree.member_ids(a)) == _ids_of("a1", "a2")
        assert set(tree.member_ids(b)) == _ids_of("b")
        assert {frozenset(tree.member_ids(c)) for c in tree.nodes[a].children} == {
            frozenset(_ids_of("a1")),
            frozenset(_ids_of("a2")),
        }
        # b is the same cluster in both layers, and is listed once.
        assert tree.nodes[b].children == ()
        # The cloud was in no group, and its neighbours are not in one either.
        assert set(tree.ungrouped_ids(0)) == _ids_of("cloud")

    def test_an_item_left_out_joins_the_group_its_neighbours_are_in(self, found):
        found(FINE, COARSE)
        with patch.object(ct, "_settle"):
            before = fit_cluster_tree(VECTORS, IDS)
        after = fit_cluster_tree(VECTORS, IDS)
        out = {ID_OF[row] for row in LEFT_OUT}
        assert out <= set(before.ungrouped_ids(0))
        assert not out & set(after.ungrouped_ids(0))
        # Down every level: the a1 item is with a1, not in the Other of a.
        a = after.nodes[0].children[0]
        assert after.other_count(a) == 0

    def test_a_split_vote_stays_in_other(self):
        votes = np.array([[0, 0, 1, 1], [0, 0, 0, 1], [-1, -1, -1, 0], [2, 2, 2, 2]])
        assert ct._majority(votes).tolist() == [-1, 0, -1, 2]

    def test_a_neighbour_the_search_never_found_does_not_vote(self, found, monkeypatch):
        found(FINE, COARSE)
        monkeypatch.setattr(ct, "_nearest", lambda _unit, rows, k, _seed: np.full((len(rows), k), -1))
        tree = fit_cluster_tree(VECTORS, IDS)
        _assert_sound(tree, set(IDS))
        assert {ID_OF[row] for row in LEFT_OUT} <= set(tree.ungrouped_ids(0))

    def test_clusters_that_cross_never_share_an_item(self, found):
        """A finer cluster astride two coarser ones keeps only the part in the one holding most of it."""
        astride = np.full(N, -1)
        astride[(KINDS == "a2") | (KINDS == "b")] = 0  # 30 of a, 40 of b
        astride[KINDS == "a1"] = 1
        found(astride, _labels(("a1", "a2"), ("b",)))
        tree = fit_cluster_tree(VECTORS, IDS)
        _assert_sound(tree, set(IDS))

    def test_a_group_the_vote_grew_into_its_parent_is_spliced_out(self):
        root, only = ct._Group(np.arange(100)), ct._Group(np.arange(97))
        root.children, only.children = [only], [ct._Group(np.arange(40)), ct._Group(np.arange(40, 80))]
        ct._drop_repeats(root)
        assert [len(child.rows) for child in root.children] == [40, 40]

    def test_a_clean_two_way_split_opens_the_tree(self, found):
        found(WIDE, COARSE)
        tree = fit_cluster_tree(VECTORS, IDS)
        a = tree.nodes[0].children[0]
        assert set(tree.member_ids(a)) == _ids_of("a1", "a2")
        assert len(tree.nodes[a].children) == 2

    def test_a_two_way_split_through_neighbours_does_not(self, found):
        """The clusterer can cut any cloud in two; that alone is not worth a first screen."""
        found(WIDE, np.arange(N) % 2)
        tree = fit_cluster_tree(VECTORS, IDS)
        _assert_sound(tree, set(IDS))
        assert {frozenset(tree.member_ids(c)) for c in tree.nodes[0].children} == {
            frozenset(_ids_of(kind)) for kind in SCENE
        }

    def test_a_rough_two_way_split_beats_no_groups(self, found):
        found(np.arange(N) % 2)
        assert len(fit_cluster_tree(VECTORS, IDS).nodes[0].children) == 2

    def test_a_dataset_with_no_clusters_is_one_flat_group(self, found):
        found()
        tree = fit_cluster_tree(VECTORS, IDS)
        _assert_sound(tree, set(IDS))
        assert len(tree.nodes) == 1
        assert tree.nodes[0].children == ()
        assert set(tree.ungrouped_ids(0)) == set(IDS)

    def test_too_few_items_to_group_need_no_clusterer(self, monkeypatch):
        monkeypatch.setattr(ct, "clustering_available", lambda: False)
        n = 2 * ct.MIN_GROUP - 1
        tree = fit_cluster_tree(VECTORS[:n], IDS[:n])
        _assert_sound(tree, set(IDS[:n]))
        assert len(tree.nodes) == 1

    def test_without_the_clusterer_it_says_so_before_fitting_anything(self, monkeypatch):
        monkeypatch.setattr(ct, "clustering_available", lambda: False)
        with patch.object(ct, "_reduced") as reduced, pytest.raises(ClusteringUnavailable, match="toponymy"):
            fit_cluster_tree(VECTORS, IDS)
        reduced.assert_not_called()

    def test_members_run_in_the_similarity_order(self, found):
        found(FINE, COARSE)
        order = SimilarityOrder(sorted(IDS, reverse=True), "umap")
        tree = fit_cluster_tree(VECTORS, IDS, order=order)
        for i in range(len(tree.nodes)):
            # Across the groups inside it too, not one after the other.
            assert tree.member_ids(i) == sorted(tree.member_ids(i), reverse=True)
            assert tree.ungrouped_ids(i) == sorted(tree.ungrouped_ids(i), reverse=True)

    def test_items_the_order_misses_go_last_as_given(self):
        ids = IDS[:6]
        tree = fit_cluster_tree(VECTORS[:6], ids, order=SimilarityOrder([ids[4], ids[1]], "umap"))
        assert tree.member_ids(0) == [ids[4], ids[1], ids[0], ids[2], ids[3], ids[5]]

    def test_a_parent_shows_its_groups_in_proportion_to_their_size(self, found):
        found(COARSE)
        tree = fit_cluster_tree(VECTORS, IDS)
        reps = tree.nodes[0].reps
        assert len(reps) == MAX_REPS
        from_a = sum(r in _ids_of("a1", "a2") for r in reps)
        assert from_a == round(MAX_REPS * 60 / 100)
        # And from the first few on, whatever number a view has room for.
        assert {("a" if r in _ids_of("a1", "a2") else "b") for r in reps[:3]} == {"a", "b"}

    def test_a_groups_first_representatives_differ(self, found):
        """A leaf made of two halves shows both at once, not a run from one."""
        found(COARSE)
        tree = fit_cluster_tree(VECTORS, IDS)
        first, second = tree.nodes[tree.nodes[0].children[0]].reps[:2]
        assert (first in _ids_of("a1")) != (second in _ids_of("a1"))

    def test_the_same_fit_has_the_same_name_and_another_has_another(self, found):
        found(FINE, COARSE)
        first, again = fit_cluster_tree(VECTORS, IDS), fit_cluster_tree(VECTORS, IDS)
        assert first.tree_id == again.tree_id
        found(COARSE)
        assert fit_cluster_tree(VECTORS, IDS).tree_id != first.tree_id

    def test_accepts_a_read_only_matrix(self):
        mat = VECTORS[:6].copy()
        mat.setflags(write=False)
        assert sorted(fit_cluster_tree(mat, IDS[:6]).ids.tolist()) == sorted(IDS[:6])

    def test_ids_must_label_every_row(self):
        with pytest.raises(ValueError, match="ids length"):
            fit_cluster_tree(VECTORS, IDS[:-1])


class TestNearest:
    def test_exact_neighbours_leave_out_the_item_itself(self, monkeypatch):
        unit = ct._unit_rows(np.random.default_rng(0).standard_normal((50, D)).astype(np.float32))
        monkeypatch.setattr(ct, "_PAIRS_PER_CHUNK", 7 * len(unit))  # several uneven chunks
        rows = np.arange(0, 50, 3)
        near = ct._nearest(unit, rows, 5, None)
        for row, got in zip(rows, near, strict=True):
            cosines = unit @ unit[row]
            cosines[row] = -np.inf
            assert set(got.tolist()) == set(np.argsort(-cosines)[:5].tolist())


class TestRemovingItems:
    def _tree(self, found) -> ClusterTree:
        found(FINE, COARSE)
        return fit_cluster_tree(VECTORS, IDS, order=SimilarityOrder(sorted(IDS), "umap"))

    def test_counts_drop_and_ids_hold(self, found):
        tree = self._tree(found)
        gone = set(IDS[::3])
        left = tree.restricted_to(set(IDS) - gone)
        _assert_sound(left, set(IDS) - gone)
        assert left.tree_id == tree.tree_id
        assert len(left.nodes) == len(tree.nodes)
        for i in range(len(tree.nodes)):
            assert left.member_ids(i) == [m for m in tree.member_ids(i) if m not in gone]

    def test_lost_representatives_are_replaced(self, found):
        tree = self._tree(found)
        b = tree.nodes[0].children[1]
        gone = set(tree.nodes[b].reps[:15])
        left = tree.restricted_to(set(IDS) - gone)
        assert not gone & set(left.nodes[b].reps)
        assert left.nodes[b].reps[0] == tree.nodes[b].reps[15]
        assert len(left.nodes[b].reps) == 25

    def test_a_group_can_end_up_empty(self, found):
        tree = self._tree(found)
        b = tree.nodes[0].children[1]
        left = tree.restricted_to(set(IDS) - _ids_of("b"))
        _assert_sound(left, set(IDS) - _ids_of("b"))
        assert (left.nodes[b].count, left.nodes[b].reps, left.member_ids(b)) == (0, (), [])

    def test_nothing_removed_is_the_same_tree(self, found):
        tree = self._tree(found)
        assert tree.restricted_to(IDS) is tree
        assert tree.covers(IDS[:5]) and not tree.covers([IDS[0], 7])


class TestPayload:
    def test_round_trips_through_the_container(self, found, tmp_path):
        found(FINE, COARSE)
        tree = fit_cluster_tree(VECTORS, IDS, embedder="siglip")
        path = tmp_path / "ds.pkl"
        append_cluster_tree(path, tree.to_payload())
        append_cluster_tree(path, tree.to_payload())  # replaces, never doubles
        payload = read_cluster_tree(path)
        assert payload == tree.to_payload()
        assert payload is not None
        back = ClusterTree.from_payload(payload)
        assert back.nodes == tree.nodes
        assert (back.tree_id, back.embedder, back.method) == (tree.tree_id, "siglip", ct.TREE_METHOD)

    def test_absent_reads_as_none(self, tmp_path):
        assert read_cluster_tree(tmp_path / "missing.pkl") is None

    @pytest.mark.parametrize(
        "damage",
        [
            lambda p: p["ids"].pop(),
            lambda p: p["ranks"].pop(),
            lambda p: p["nodes"][1].__setitem__(0, 3),  # a gap before the first group
            lambda p: p["nodes"][1].__setitem__(2, 4),  # a parent that comes later
            lambda p: p["nodes"].clear(),
        ],
    )
    def test_nodes_that_do_not_slice_the_ids_are_refused(self, found, damage):
        found(FINE, COARSE)
        payload = json.loads(json.dumps(fit_cluster_tree(VECTORS, IDS).to_payload()))
        damage(payload)
        with pytest.raises(ValueError, match="cluster tree"):
            ClusterTree.from_payload(payload)


# ----------------------------------------------------------------------
# Per-dataset lifecycle
# ----------------------------------------------------------------------


def _ctx(name: str = "groups") -> DatasetContext:
    ctx = DatasetContext(name)
    for media_id, vector in zip(IDS, VECTORS, strict=True):
        ctx.medias[media_id] = {
            "id": media_id,
            "media_type": "image",
            "embedder": "siglip",
            "embeddings": {"siglip": vector},
        }
    # Registered: a projection job whose dataset is not loaded fails unrun.
    register_context(ctx)
    return ctx


@pytest.fixture
def container(tmp_path):
    """Point the dataset's persistence at a temp container."""
    path = str(tmp_path / "groups.pkl")
    with patch("vtscore.projection.store.pkl_path_for", return_value=path):
        yield path


@pytest.fixture(autouse=True)
def _fake_layout_fits():
    """The 2-D layout and the 1-D order are not what is under test, and each is a UMAP."""

    def _layout(matrix, ids, **kwargs):
        coords = np.random.default_rng(len(ids)).standard_normal((len(ids), 2)).astype(np.float32)
        return Projection("pid", list(ids), coords, "fake")

    with (
        patch("vtscore.projection.fit_projection", side_effect=_layout),
        patch(
            "vtscore.projection.similarity_order.fit_similarity_order",
            side_effect=lambda matrix, ids, **kwargs: SimilarityOrder(sorted(ids, reverse=True), "umap"),
        ),
    ):
        yield


@pytest.fixture
def fits(monkeypatch, found) -> list[int]:
    """Count the fits: how many items each was over."""
    found()
    counted: list[int] = []
    real = cs.fit_cluster_tree

    def _counting(matrix, ids, **kwargs):
        counted.append(len(ids))
        return real(matrix, ids, **kwargs)

    monkeypatch.setattr(cs, "fit_cluster_tree", _counting)
    return counted


def _fit_layout(ctx: DatasetContext, ids: list[int] | None = None) -> None:
    """Build a layout as the runner does, here and now: the dataset's, or a subset's over *ids*."""
    from vtscore.embedding.matrix import get_embedding_matrix, get_embedding_submatrix

    if ids is None:
        sorted_ids, matrix = get_embedding_matrix(ctx, "siglip")
    else:
        sorted_ids, matrix = get_embedding_submatrix(ctx, ids, "siglip")
        ctx._subset_ids = list(sorted_ids)
    svc.fit_and_install_layout(ctx, list(sorted_ids), matrix, "square", subset=ids is not None)


def _await_jobs() -> None:
    """Block until the projection runner has nothing running or parked."""
    for _ in range(600):
        active = projection_jobs.active_jobs()
        if not active:
            return
        active[0].done_event.wait(timeout=0.05)
    raise TimeoutError("projection job did not finish")


class TestWithTheLayout:
    def test_a_dataset_layout_brings_its_tree_and_saves_it(self, container, fits):
        ctx = _ctx()
        _fit_layout(ctx)
        tree = cs.cluster_tree_for(ctx)
        assert tree is not None and sorted(tree.ids.tolist()) == sorted(IDS)
        assert tree.embedder == "siglip"
        # In the order fit beside it.
        assert tree.member_ids(0) == sorted(IDS, reverse=True)
        payload = read_cluster_tree(container)
        assert payload is not None and payload["tree_id"] == tree.tree_id
        # A second layout keeps the tree, and a fresh process reads it.
        _fit_layout(ctx)
        fresh = cs.cluster_tree_for(_ctx())
        assert fresh is not None and fresh.tree_id == tree.tree_id
        assert fits == [N]

    def test_a_subset_layout_brings_a_tree_of_its_own_in_memory(self, container, fits):
        ctx = _ctx()
        _fit_layout(ctx, IDS[:50])
        tree = cs.cluster_tree_for(ctx, subset=True)
        assert tree is not None and sorted(tree.ids.tolist()) == sorted(IDS[:50])
        assert cs.cluster_tree_for(ctx) is None
        assert read_cluster_tree(container) is None

    def test_a_subset_lists_its_members_in_the_datasets_order_when_there_is_one(self, container, fits):
        append_similarity_order(container, sorted(IDS), "umap")
        ctx = _ctx()
        _fit_layout(ctx, IDS[:50])
        tree = cs.cluster_tree_for(ctx, subset=True)
        assert tree is not None and tree.member_ids(0) == sorted(IDS[:50])

    def test_a_failed_fit_leaves_the_layout_standing(self, container):
        ctx = _ctx()
        with patch.object(cs, "fit_cluster_tree", side_effect=RuntimeError("boom")):
            _fit_layout(ctx)
        assert ctx._pyramids and cs.cluster_tree_for(ctx) is None

    def test_a_missing_clusterer_leaves_the_layout_standing(self, container, monkeypatch):
        monkeypatch.setattr(ct, "clustering_available", lambda: False)
        ctx = _ctx()
        _fit_layout(ctx)
        assert ctx._pyramids and cs.cluster_tree_for(ctx) is None

    def test_a_cancelled_build_stops(self, container):
        from vtscore.concurrency.progress_tracker import CancelledError

        with patch.object(cs, "fit_cluster_tree", side_effect=CancelledError()), pytest.raises(CancelledError):
            _fit_layout(_ctx())

    def test_a_reprojection_keeps_the_tree(self, container, fits):
        """It is about the map; the groups are not read off it."""
        ctx = _ctx()
        _fit_layout(ctx)
        before = cs.cluster_tree_for(ctx)
        svc.reset_full_projection(ctx)
        assert cs.cluster_tree_for(ctx) is before


class TestStaying:
    """When a stored tree still serves."""

    def test_items_removed_since_are_dropped_without_a_fit(self, container, fits):
        ctx = _ctx()
        _fit_layout(ctx)
        before = cs.cluster_tree_for(ctx)
        for media_id in IDS[:7]:
            del ctx.medias[media_id]
        after = cs.cluster_tree_for(ctx)
        assert before is not None and after is not None
        assert sorted(after.ids.tolist()) == sorted(IDS[7:])
        assert after.tree_id == before.tree_id
        assert cs.cluster_tree_for(ctx) is after  # cut down once, not on every ask

    def test_an_item_it_misses_ends_it(self, container, fits):
        ctx = _ctx()
        _fit_layout(ctx)
        ctx.medias[5] = {**ctx.medias[IDS[0]], "id": 5}
        assert cs.cluster_tree_for(ctx) is None
        _fit_layout(ctx)
        tree = cs.cluster_tree_for(ctx)
        assert tree is not None and tree.covers([5, *IDS])
        assert fits == [N, N + 1]

    @pytest.mark.parametrize(("field", "value"), [("embedder", "another"), ("method", "an older way")])
    def test_a_tree_fit_another_way_is_not_served(self, container, fits, field, value):
        ctx = _ctx()
        _fit_layout(ctx)
        payload = read_cluster_tree(container)
        assert payload is not None
        append_cluster_tree(container, {**payload, field: value})
        assert cs.cluster_tree_for(_ctx()) is None

    def test_an_unreadable_tree_is_not_served(self, container, fits):
        append_cluster_tree(container, {"method": ct.TREE_METHOD, "nodes": []})
        assert cs.cluster_tree_for(_ctx()) is None

    def test_a_cull_of_the_subset_drops_the_items(self, container, fits):
        """Verify in Tune's Browse takes items out of the subset it is showing."""
        ctx = _ctx()
        _fit_layout(ctx, IDS[:50])
        before = cs.cluster_tree_for(ctx, subset=True)
        svc.remove_subset_ids(ctx, IDS[:10])
        after = cs.cluster_tree_for(ctx, subset=True)
        assert before is not None and after is not None
        assert sorted(after.ids.tolist()) == sorted(IDS[10:50])
        assert after.tree_id == before.tree_id
        assert fits == [50]

    def test_a_cull_during_the_fit_is_honoured(self, container, found):
        found()
        ctx = _ctx()
        real = cs.fit_cluster_tree

        def _cull_then_fit(matrix, ids, **kwargs):
            svc.remove_subset_ids(ctx, IDS[:10])
            return real(matrix, ids, **kwargs)

        with patch.object(cs, "fit_cluster_tree", side_effect=_cull_then_fit):
            _fit_layout(ctx, IDS[:50])
        tree = cs.cluster_tree_for(ctx, subset=True)
        assert tree is not None and sorted(tree.ids.tolist()) == sorted(IDS[10:50])

    def test_a_subset_the_user_left_gets_no_tree(self, container, found):
        found()
        ctx = _ctx()
        real = cs.fit_cluster_tree

        def _leave_then_fit(matrix, ids, **kwargs):
            ctx._subset_ids = sorted(IDS[60:90])
            return real(matrix, ids, **kwargs)

        with patch.object(cs, "fit_cluster_tree", side_effect=_leave_then_fit):
            _fit_layout(ctx, IDS[:50])
        assert ctx._subset_cluster_tree is None


class TestRequest:
    """What a view of the groups is told."""

    def test_a_stored_tree_is_ready(self, container, fits):
        ctx = _ctx()
        _fit_layout(ctx)
        answer = cs.request_cluster_tree(ctx)
        assert answer == {"status": "ready", "tree": cs.cluster_tree_for(ctx)}
        assert projection_jobs.active_jobs() == []

    def test_a_dataset_without_a_layout_builds_one_with_its_tree(self, container, fits):
        ctx = _ctx()
        first = cs.request_cluster_tree(ctx)
        assert first["status"] == "building"
        assert first["job_id"] == ctx._full_job_id
        _await_jobs()
        assert ctx._projection is not None
        assert cs.request_cluster_tree(ctx)["status"] == "ready"
        assert fits == [N]

    def test_a_layout_without_a_tree_fits_the_tree_alone(self, container, fits):
        ctx = _ctx()
        with patch.object(svc, "_fit_tree_best_effort"):
            _fit_layout(ctx)
        with patch("vtscore.projection.fit_projection") as layout_fit:
            first = cs.request_cluster_tree(ctx)
            assert first["status"] == "building"
            _await_jobs()
        layout_fit.assert_not_called()
        assert cs.request_cluster_tree(ctx)["status"] == "ready"
        assert read_cluster_tree(container) is not None

    def test_a_subset_layout_without_a_tree_fits_the_tree_alone(self, container, fits):
        ctx = _ctx()
        with patch.object(svc, "_fit_tree_best_effort"):
            _fit_layout(ctx, IDS[:50])
        assert cs.request_cluster_tree(ctx, subset=True)["status"] == "building"
        _await_jobs()
        answer = cs.request_cluster_tree(ctx, subset=True)
        assert answer["status"] == "ready"
        assert sorted(answer["tree"].ids.tolist()) == sorted(IDS[:50])

    def test_an_ask_during_a_layout_build_reports_that_build(self, container, found):
        found()
        ctx = _ctx()
        started, release = threading.Event(), threading.Event()
        real = cs.fit_cluster_tree

        def _held(matrix, ids, **kwargs):
            started.set()
            release.wait(timeout=10)
            return real(matrix, ids, **kwargs)

        with patch.object(cs, "fit_cluster_tree", side_effect=_held):
            built = svc.build_layout(ctx)
            assert started.wait(timeout=10)
            asked = [cs.request_cluster_tree(ctx) for _ in range(2)]
            release.set()
            _await_jobs()
        assert [a["status"] for a in asked] == ["building", "building"]
        assert {a["job_id"] for a in asked} == {built["job_id"]}
        assert asked[0]["message"].startswith(f"Grouping {N} items")
        assert cs.request_cluster_tree(ctx)["status"] == "ready"

    def test_a_failed_fit_is_reported_once_and_the_next_ask_starts_over(self, container, found):
        found()
        ctx = _ctx()
        with patch.object(cs, "fit_cluster_tree", side_effect=RuntimeError("boom")):
            _fit_layout(ctx)  # swallowed there: the map is fine
            first = cs.request_cluster_tree(ctx)
            _await_jobs()
            failed = cs.request_cluster_tree(ctx)
            retried = cs.request_cluster_tree(ctx)
            _await_jobs()
        assert failed == {"status": "error", "error": "boom"}
        assert retried["status"] == "building" and retried["job_id"] != first["job_id"]

    def test_without_the_clusterer_the_view_is_told(self, container, monkeypatch):
        monkeypatch.setattr(ct, "clustering_available", lambda: False)
        answer = cs.request_cluster_tree(_ctx())
        assert answer["status"] == "unavailable" and "toponymy" in answer["message"]
        assert projection_jobs.active_jobs() == []

    def test_there_must_be_something_to_group(self, container):
        with pytest.raises(svc.NothingToProject, match="Dataset is empty"):
            cs.request_cluster_tree(DatasetContext("empty"))
        with pytest.raises(svc.NothingToProject, match="No subset"):
            cs.request_cluster_tree(_ctx(), subset=True)


@pytest.mark.slow
@pytest.mark.xdist_group("numba-umap-jit")
class TestTheRealFit:
    """UMAP and the clusterer themselves: an upgrade of either is what would break this."""

    @pytest.fixture(autouse=True)
    def _require_toponymy(self):
        pytest.importorskip("toponymy")

    def test_it_finds_the_groups_that_are_there(self):
        rng = np.random.default_rng(0)
        centres = 4 * np.eye(3, D)
        kinds = np.repeat(np.arange(3), 80)
        vectors = (centres[kinds] + 0.4 * rng.standard_normal((240, D))).astype(np.float32)
        ids = list(range(500, 740))
        tree = fit_cluster_tree(vectors, ids, random_state=0)
        _assert_sound(tree, set(ids))
        groups = [{int(kinds[m - 500]) for m in tree.member_ids(child)} for child in tree.nodes[0].children]
        assert sorted(groups, key=min) == [{0}, {1}, {2}]
        assert tree.other_count(0) == 0

    def test_approximate_neighbours_are_mostly_the_exact_ones(self):
        unit = ct._unit_rows(np.random.default_rng(1).standard_normal((3000, 8)).astype(np.float32))
        rows = np.arange(0, 3000, 11)
        exact = ct._nearest_exact(unit, rows, 15, "cpu")
        near = ct._nearest_approximate(unit, rows, 15, 0)
        assert near.shape == exact.shape
        assert not (near == rows[:, None]).any()
        shared = [len(set(a) & set(b)) for a, b in zip(near.tolist(), exact.tolist(), strict=True)]
        assert np.mean(shared) > 0.9 * 15
