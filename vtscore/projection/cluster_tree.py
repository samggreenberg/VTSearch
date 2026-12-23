"""A dataset as a tree of groups: the structure behind Cluster Browse (#5850).

The Canvas lays a dataset out on one 2-D map.  This is the other way in: the
root holds a handful of groups, each group the groups inside it, and so on
down.  Every split also has an **Other**: the items of a group that are in none
of its sub-groups.  :func:`fit_cluster_tree` builds the tree and the rest of the
module keeps one per dataset, as :mod:`vtscore.projection.similarity_order`
keeps its order.  ``docs/plans/cluster-browse.md`` has the measurements behind
the method and the view that is to come.

**How a tree is fit.**

1. The embeddings are reduced to 5-D by a cosine UMAP, and Toponymy's layered
   density clusterer finds clusters there at several sizes.  It needs no text,
   so it runs for any media type.  In the full space the same clusterer leaves
   most of a dataset in no cluster at all.
2. The layers are nested, coarse to fine: a finer cluster goes under the
   smallest group that holds more than half of it.
3. The **full-space** neighbours settle who belongs.  An item left out of a
   split joins a sub-group when more than half of its :data:`VOTE_NEIGHBOURS`
   nearest neighbours by cosine are in it, and stays in Other when not.
4. Each group gets representatives.  A group with none inside picks typical
   items that differ from each other.  One with sub-groups takes *theirs*, in
   proportion to size, so a picture seen on a group is found again one level
   down.

Nothing about a tree depends on a name or a label.

**What it stores.**  One permutation of the media ids, and nodes that each own
a contiguous slice of it.  A node's sub-groups are consecutive sub-slices,
largest first, and its Other is the rest of its slice.  So a group's items are
exactly its sub-groups' items plus its Other, whatever the fit did.  Beside
each id is its place in the 1-D similarity order, which is how members are
listed.

**Persistence.**  Ids and positions only, no vectors, in the dataset's
container (``cluster_tree.json``) and cached on the
:class:`~vtscore.state.DatasetContext`.  It is a derived cache under the same
carve-out as the similarity order: a pure function of the pickle's medias,
checked against the live ids, the embedder and :data:`TREE_METHOD` on read,
swept with the container, and costing only a fit if lost.  A subset's tree (a
Browse of some of the items) is kept in memory only, as its layout is.

**When items change.**  A tree that still places every live item serves after
items were removed: :meth:`ClusterTree.restricted_to` drops them from the
slices and recounts, and node ids and :attr:`ClusterTree.tree_id` hold, so a
view keeps its place.  A group may end up empty or with a single group inside.
A tree that misses an item is fit again, under a new ``tree_id``.

**When it is fit.**  With every Browse layout, after the layout is cached and
saved (:func:`vtscore.projection.service.fit_and_install_layout`), so the map
opens without waiting for it.  A layout built before this existed gets its tree
on the first :func:`request_cluster_tree`.

The unseeded fit is not reproducible run to run, like the 2-D layout's, and is
safe for the same reason: a tree is frozen once built.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from vtscore.projection.similarity_order import SimilarityOrder
    from vtscore.state import DatasetContext

logger = logging.getLogger(__name__)

#: Names the way trees are fit.  A stored tree carrying another name is fit
#: again, so change this whenever a rule below changes.
TREE_METHOD = "umap5-layers-vote/1"

#: A group holds at least this many items, and at least ``n / MIN_GROUP_DIVISOR``
#: of them (the signposts' rule, :mod:`vtscore.projection.signpost_build`).
MIN_GROUP = 10
MIN_GROUP_DIVISOR = 300

#: How many full-space neighbours vote on where a left-out item belongs.
VOTE_NEIGHBOURS = 15

#: How many representatives a group (and an Other) keeps, best first.
MAX_REPS = 48

#: The clusterer keeps coarsening while a layer has this many clusters.  A
#: dataset that never reaches the first is asked again for the second, so one
#: made of two or three groups still shows them.
_LAYER_FLOORS = (4, 2)

#: A cluster holding this much of its container is the container again.
_SAME_GROUP = 0.95

_CLUSTER_DIM = 5
_CLUSTER_NEIGHBOURS = 15
_CLUSTER_MIN_DIST = 0.1
_CLUSTER_MIN_SAMPLES = 5
_VOTE_ROUNDS = 3

#: Above this many items the CPU finds neighbours approximately (UMAP's own
#: NN-descent) instead of comparing every pair.
_EXACT_NEIGHBOURS_MAX = 50_000

#: Similarities held at once while comparing pairs (512 MB of float32).
_PAIRS_PER_CHUNK = 2**27

#: Representatives are picked from an even sample this large of a big group.
_REP_SAMPLE = 2_000

#: ``(current, total, message)`` progress sink, as the load stages take it.
ProgressFn = Callable[[int, int, str], None]


class ClusteringUnavailable(RuntimeError):
    """The clusterer is not installed, so no groups can be found."""


# ----------------------------------------------------------------------
# The tree
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ClusterNode:
    """One group: the slice ``[start, end)`` of its tree's ids, and what is inside.

    ``children`` are node ids, largest first, whose slices follow each other
    from ``start``.  ``reps`` are the media ids that stand for the group, best
    first; ``other_reps`` stand for its Other.  ``parent`` is ``-1`` at the root.
    """

    start: int
    end: int
    parent: int
    children: tuple[int, ...]
    reps: tuple[int, ...]
    other_reps: tuple[int, ...]

    @property
    def count(self) -> int:
        """How many items the group holds, its sub-groups' and Other's included."""
        return self.end - self.start


@dataclass(frozen=True, eq=False)
class ClusterTree:
    """A dataset's items as nested groups (see the module docstring).

    ``ids`` is the permutation the nodes slice and ``ranks[i]`` is where
    ``ids[i]`` falls in the 1-D similarity order.  Node ``0`` is the root, and a
    parent comes before its children.  ``tree_id`` names the fit: node ids mean
    the same thing for as long as it holds.
    """

    tree_id: str
    embedder: str
    ids: np.ndarray
    ranks: np.ndarray
    nodes: tuple[ClusterNode, ...]
    method: str = TREE_METHOD

    @cached_property
    def _id_set(self) -> frozenset[int]:
        return frozenset(self.ids.tolist())

    def covers(self, ids: Iterable[int]) -> bool:
        """Whether every one of *ids* has a place in this tree."""
        return self._id_set.issuperset(ids)

    def other_start(self, node_id: int) -> int:
        """Where *node_id*'s Other begins in :attr:`ids`; the slice's end for a group with no groups inside."""
        node = self.nodes[node_id]
        return self.nodes[node.children[-1]].end if node.children else node.end

    def other_count(self, node_id: int) -> int:
        """How many of *node_id*'s items are in none of its sub-groups (0 if it has none)."""
        return self.nodes[node_id].end - self.other_start(node_id)

    def member_ids(self, node_id: int) -> list[int]:
        """Every item of *node_id*, look-alikes together (the 1-D similarity order)."""
        node = self.nodes[node_id]
        return self._by_rank(node.start, node.end)

    def ungrouped_ids(self, node_id: int) -> list[int]:
        """The items of *node_id* in no group under it: its Other, or everything when it holds no groups."""
        node = self.nodes[node_id]
        return self._by_rank(self.other_start(node_id) if node.children else node.start, node.end)

    def path(self, node_id: int) -> list[int]:
        """The node ids from the root down to *node_id*, both included."""
        steps = [node_id]
        while self.nodes[steps[-1]].parent >= 0:
            steps.append(self.nodes[steps[-1]].parent)
        return steps[::-1]

    def _by_rank(self, start: int, end: int) -> list[int]:
        return self.ids[start:end][np.argsort(self.ranks[start:end], kind="stable")].tolist()

    def restricted_to(self, ids: Iterable[int]) -> ClusterTree:
        """This tree over only *ids*, every node keeping its id.

        Counts, slices and representatives are redone from what is left.  A
        node may end up empty.  Returns ``self`` when nothing was dropped.
        """
        keep = np.isin(self.ids, np.fromiter(ids, dtype=np.int64))
        if keep.all():
            return self
        before = np.concatenate([[0], np.cumsum(keep)])
        kept = replace(
            self,
            ids=self.ids[keep],
            ranks=self.ranks[keep],
            nodes=tuple(replace(node, start=int(before[node.start]), end=int(before[node.end])) for node in self.nodes),
        )
        live = kept._id_set
        nodes = list(kept.nodes)
        for i in range(len(nodes) - 1, -1, -1):  # children first
            node = nodes[i]
            if node.children:
                reps = _interleave([nodes[c] for c in node.children])
                other = _topped_up(node.other_reps, live, kept.ungrouped_ids(i))
            else:
                reps, other = _topped_up(node.reps, live, kept.member_ids(i)), ()
            nodes[i] = replace(node, reps=reps, other_reps=other)
        return replace(kept, nodes=tuple(nodes))

    def to_payload(self) -> dict[str, Any]:
        """The tree as JSON-ready ids, positions and node rows (what the container stores)."""
        return {
            "method": self.method,
            "tree_id": self.tree_id,
            "embedder": self.embedder,
            "ids": self.ids.tolist(),
            "ranks": self.ranks.tolist(),
            "nodes": [[n.start, n.end, n.parent, list(n.reps), list(n.other_reps)] for n in self.nodes],
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ClusterTree:
        """Read back :meth:`to_payload`; ``ValueError`` when the nodes do not slice the ids."""
        rows = payload["nodes"]
        children: list[list[int]] = [[] for _ in rows]
        for i, row in enumerate(rows):
            if i > 0:
                if not 0 <= int(row[2]) < i:
                    raise ValueError(f"cluster tree node {i} has no parent before it")
                children[int(row[2])].append(i)
        tree = cls(
            tree_id=str(payload["tree_id"]),
            embedder=str(payload["embedder"]),
            ids=np.asarray(payload["ids"], dtype=np.int64),
            ranks=np.asarray(payload["ranks"], dtype=np.int64),
            nodes=tuple(
                ClusterNode(
                    int(start),
                    int(end),
                    int(parent),
                    tuple(children[i]),
                    tuple(int(r) for r in reps),
                    tuple(int(r) for r in other_reps),
                )
                for i, (start, end, parent, reps, other_reps) in enumerate(rows)
            ),
            method=str(payload["method"]),
        )
        tree._check()
        return tree

    def _check(self) -> None:
        """Raise ``ValueError`` unless the root slices every id and children tile the front of their parent."""
        if not self.nodes or (self.nodes[0].start, self.nodes[0].end) != (0, len(self.ids)):
            raise ValueError("cluster tree root does not hold every item")
        if len(self.ranks) != len(self.ids):
            raise ValueError("cluster tree has a position for some items only")
        for i, node in enumerate(self.nodes):
            at = node.start
            for child in node.children:
                if self.nodes[child].start != at:
                    raise ValueError(f"cluster tree node {i}: its groups do not follow each other")
                at = self.nodes[child].end
            if not node.start <= at <= node.end:
                raise ValueError(f"cluster tree node {i}: its groups do not fit in it")


def _interleave(children: Sequence[ClusterNode]) -> tuple[int, ...]:
    """A parent's representatives: its children's, taking each child's next in proportion to its size."""
    taken = [0] * len(children)
    out: list[int] = []
    while len(out) < MAX_REPS:
        due = [(c.count / (taken[i] + 1), -i) for i, c in enumerate(children) if taken[i] < len(c.reps)]
        if not due:
            break
        i = -max(due)[1]
        out.append(children[i].reps[taken[i]])
        taken[i] += 1
    return tuple(out)


def _topped_up(reps: Sequence[int], live: frozenset[int], members: list[int]) -> tuple[int, ...]:
    """The *reps* still in *live*, then items spread evenly through *members* where some were lost."""
    kept = [r for r in reps if r in live]
    want = min(MAX_REPS, len(members))
    if len(kept) < want:
        have = set(kept)
        spare = [m for m in members if m not in have]
        picks = np.linspace(0, len(spare) - 1, want - len(kept)).round().astype(int)
        kept.extend(spare[i] for i in picks)
    return tuple(kept)


# ----------------------------------------------------------------------
# The fit
# ----------------------------------------------------------------------


class _Group:
    """A group while it is being fit: matrix rows, and the groups inside it."""

    __slots__ = ("rows", "children")

    def __init__(self, rows: np.ndarray) -> None:
        self.rows = rows
        self.children: list[_Group] = []


def clustering_available() -> bool:
    """Whether the clusterer (``toponymy``) is installed.  Needs no text and no namer."""
    from vtscore.projection.signpost_build import signposting_available  # noqa: PLC0415

    return signposting_available()


def can_hold_groups(n: int) -> bool:
    """Whether *n* items are enough for two groups.  Fewer get a tree with none, and need no clusterer."""
    return n >= 2 * MIN_GROUP


def _require_clusterer(n: int) -> None:
    """Raise :class:`ClusteringUnavailable` when *n* items may hold groups and nothing here can find them."""
    if can_hold_groups(n) and not clustering_available():
        raise ClusteringUnavailable("Grouping items needs the toponymy library, which is not installed here.")


def fit_cluster_tree(
    matrix: np.ndarray,
    ids: Sequence[int],
    *,
    order: SimilarityOrder | None = None,
    embedder: str = "",
    random_state: int | None = None,
    on_heartbeat: Callable[[int], None] | None = None,
) -> ClusterTree:
    """Fit a tree over the ``(N, d)`` embedding *matrix*; ``ids[i]`` labels row ``i``.

    *order* is the 1-D similarity order members are listed in (as given, for
    an item it misses or when there is none).  A dataset the clusterer finds no
    groups in, or one too small for any, gets a tree that is only a root.
    ``on_heartbeat(elapsed_seconds)`` ticks during the UMAP fit.  Raises
    :class:`ClusteringUnavailable` when groups are possible and the clusterer
    is not installed.
    """
    unit = np.array(matrix, dtype=np.float32, copy=True, order="C")
    if unit.ndim != 2:
        raise ValueError(f"matrix must be 2-D (N, d), got shape {unit.shape}")
    n = len(unit)
    if len(ids) != n:
        raise ValueError(f"ids length {len(ids)} != matrix rows {n}")
    _require_clusterer(n)
    unit = _unit_rows(unit)
    ids_arr = np.asarray(ids, dtype=np.int64)
    ranks = _ranks(ids_arr, order)
    root = _Group(np.arange(n))
    if can_hold_groups(n):
        min_size = max(MIN_GROUP, round(n / MIN_GROUP_DIVISOR))
        layers = _cluster_layers(_reduced(unit, random_state, on_heartbeat), min_size)
        root = _nest(layers, n, min_size)
        _settle(root, unit, random_state)
        _drop_repeats(root)
    return _frozen(root, unit, ids_arr, ranks, embedder)


def _ranks(ids: np.ndarray, order: SimilarityOrder | None) -> np.ndarray:
    """Each row's place in *order*; rows it misses go last, as given."""
    place = {media_id: i for i, media_id in enumerate(order.ids)} if order is not None else {}
    last = len(place)
    return np.array([place.get(media_id, last + i) for i, media_id in enumerate(ids.tolist())], dtype=np.int64)


def _unit_rows(mat: np.ndarray) -> np.ndarray:
    return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)


def _reduced(unit: np.ndarray, random_state: int | None, on_heartbeat: Callable[[int], None] | None) -> np.ndarray:
    """The low-dimensional space the clusterer looks for dense spots in."""
    from vtscore.projection.umap_projection import _umap_layout  # noqa: PLC0415

    return _umap_layout(
        unit,
        n_neighbors=_CLUSTER_NEIGHBOURS,
        min_dist=_CLUSTER_MIN_DIST,
        random_state=random_state,
        on_heartbeat=on_heartbeat or (lambda _elapsed: None),
        n_components=_CLUSTER_DIM,
        metric="cosine",
    )


def _cluster_layers(coords: np.ndarray, min_size: int) -> list[np.ndarray]:
    """Cluster labels per layer, finest first (``-1`` for an item in none); empty when there are no clusters."""
    from toponymy.clustering import build_raw_cluster_layers  # noqa: PLC0415

    for floor in _LAYER_FLOORS:
        try:
            layers = build_raw_cluster_layers(
                coords, min_clusters=floor, base_min_cluster_size=min_size, min_samples=_CLUSTER_MIN_SAMPLES
            )
        except ValueError:  # how it says "fewer clusters than that"
            logger.debug("Fewer than %d groups of %d+ among %d items.", floor, min_size, len(coords))
            continue
        return [np.asarray(layer) for layer in layers]
    return []


def _nest(layers: Sequence[np.ndarray], n: int, min_size: int) -> _Group:
    """The clusters of *layers* (finest first) as one tree over ``n`` rows.

    Coarse to fine, each cluster goes under the deepest group holding more than
    half of it, and keeps only the rows no other group there has taken, so
    groups under one parent never share an item.  One that would hold nearly
    all of its container is that container seen again, and is skipped.
    """
    groups = [_Group(np.arange(n))]
    parents = [-1]
    owner = np.zeros(n, dtype=np.int64)  # the deepest group placed so far that holds each row
    for labels in reversed(layers):
        by_label = np.argsort(labels, kind="stable")
        sizes = np.bincount(labels[labels >= 0]) if (labels >= 0).any() else np.empty(0, dtype=np.int64)
        at = int((labels < 0).sum())
        for size in sizes.tolist():
            rows = by_label[at : at + size]
            at += size
            within: dict[int, int] = {}
            for group, count in zip(*np.unique(owner[rows], return_counts=True), strict=True):
                g = int(group)
                while g >= 0:
                    within[g] = within.get(g, 0) + int(count)
                    g = parents[g]
            holder = max(g for g, count in within.items() if 2 * count > size)
            mine = rows[owner[rows] == holder]
            if len(mine) < min_size or len(mine) >= _SAME_GROUP * len(groups[holder].rows):
                continue
            owner[mine] = len(groups)
            group_obj = _Group(mine)
            groups[holder].children.append(group_obj)
            groups.append(group_obj)
            parents.append(holder)
    return groups[0]


def _walk(group: _Group) -> Iterable[_Group]:
    yield group
    for child in group.children:
        yield from _walk(child)


def _settle(root: _Group, unit: np.ndarray, random_state: int | None) -> None:
    """Move each left-out item into the sub-group most of its full-space neighbours are in, top down.

    An item that joins a group may be left out of the split inside it, and is
    asked again there.
    """
    n = len(unit)
    left = np.ones(n, dtype=bool)
    for group in _walk(root):
        if not group.children:
            left[group.rows] = False
    asked = np.flatnonzero(left)
    if not len(asked):
        return
    near = _nearest(unit, asked, min(VOTE_NEIGHBOURS, n - 1), random_state)
    at = np.full(n, -1, dtype=np.int64)  # each asked row's place in ``near``
    at[asked] = np.arange(len(asked))

    # Which sub-group of the split at hand holds each row.  The spare last entry
    # is what a neighbour the approximate search never found (-1) reads: no vote.
    own = np.full(n + 1, -1, dtype=np.int64)
    for group in _walk(root):
        if not group.children:
            continue
        for i, child in enumerate(group.children):
            own[child.rows] = i
        # One item joining can tip a neighbour's vote, hence the rounds.
        for _round in range(_VOTE_ROUNDS):
            out = group.rows[own[group.rows] < 0]
            voted = _majority(own[near[at[out]]])
            if not (voted >= 0).any():
                break
            own[out] = voted
        inside = own[group.rows]
        for i, child in enumerate(group.children):
            child.rows = group.rows[inside == i]
        own[group.rows] = -1


def _majority(votes: np.ndarray) -> np.ndarray:
    """Per row of *votes*, the value more than half of it holds, else ``-1``."""
    k = votes.shape[1]
    # A value with more than half the row is also its middle value.
    pick = np.partition(votes, k // 2, axis=1)[:, k // 2]
    return np.where(2 * (votes == pick[:, None]).sum(axis=1) > k, pick, -1)


def _drop_repeats(group: _Group) -> None:
    """Splice out a lone sub-group the vote grew into nearly all of its parent."""
    for child in group.children:
        _drop_repeats(child)
    while len(group.children) == 1 and len(group.children[0].rows) >= _SAME_GROUP * len(group.rows):
        group.children = group.children[0].children


def _nearest(unit: np.ndarray, rows: np.ndarray, k: int, random_state: int | None) -> np.ndarray:
    """The *k* nearest rows of *unit* by cosine to each of *rows*, itself left out."""
    from vtscore.config.device import resolve_device  # noqa: PLC0415

    device = resolve_device()
    if device.startswith("cuda"):
        try:
            return _nearest_exact(unit, rows, k, device)
        except RuntimeError:  # out of memory included
            logger.warning("Neighbour search failed on %s; using the CPU.", device, exc_info=True)
    if len(unit) <= _EXACT_NEIGHBOURS_MAX:
        return _nearest_exact(unit, rows, k, "cpu")
    return _nearest_approximate(unit, rows, k, random_state)


def _nearest_exact(unit: np.ndarray, rows: np.ndarray, k: int, device: str) -> np.ndarray:
    import torch  # noqa: PLC0415

    everything = torch.from_numpy(unit).to(device)
    chunk = max(1, min(2048, _PAIRS_PER_CHUNK // len(unit)))
    out = np.empty((len(rows), k), dtype=np.int64)
    for at in range(0, len(rows), chunk):
        some = torch.from_numpy(rows[at : at + chunk]).to(device)
        sims = everything[some] @ everything.T
        sims[torch.arange(len(some), device=device), some] = -2.0  # below any cosine
        out[at : at + chunk] = sims.topk(k, dim=1).indices.cpu().numpy()
    return out


def _nearest_approximate(unit: np.ndarray, rows: np.ndarray, k: int, random_state: int | None) -> np.ndarray:
    from umap.umap_ import nearest_neighbors  # noqa: PLC0415

    # One more than asked for, since each row is among its own neighbours.
    found = nearest_neighbors(unit, k + 1, "cosine", {}, False, np.random.RandomState(random_state))
    near = np.asarray(found[0], dtype=np.int64)[rows]
    itself = near == rows[:, None]
    itself[~itself.any(axis=1), -1] = True  # crowded out by exact duplicates: drop the farthest instead
    return near[~itself].reshape(len(rows), k)


def _frozen(root: _Group, unit: np.ndarray, ids: np.ndarray, ranks: np.ndarray, embedder: str) -> ClusterTree:
    """Lay the fitted groups out as one permutation plus the nodes that slice it."""
    mean = unit.mean(axis=0)
    nodes: list[ClusterNode] = []
    laid: list[np.ndarray] = []

    def _add(group: _Group, start: int, parent: int) -> int:
        node_id = len(nodes)
        node = ClusterNode(start, start + len(group.rows), parent, (), (), ())
        nodes.append(node)  # holds the id while the groups inside take theirs
        at = start
        children: list[int] = []
        for child in sorted(group.children, key=lambda g: -len(g.rows)):
            children.append(_add(child, at, node_id))
            at += len(child.rows)
        loose = group.rows
        if children:
            loose = np.setdiff1d(loose, np.concatenate([c.rows for c in group.children]), assume_unique=True)
        loose = loose[np.argsort(ranks[loose], kind="stable")]
        laid.append(loose)
        # An Other is where the odd ones out are, so none is held back there.
        picks = tuple(ids[_varied(unit, mean, loose, pool_share=1.0 if children else 0.6)].tolist())
        if children:
            node = replace(
                node, children=tuple(children), reps=_interleave([nodes[c] for c in children]), other_reps=picks
            )
        else:
            node = replace(node, reps=picks)
        nodes[node_id] = node
        return node_id

    _add(root, 0, -1)
    rows = np.concatenate(laid) if laid else np.empty(0, dtype=np.int64)
    tree = ClusterTree("", embedder, ids[rows], ranks[rows], tuple(nodes))
    digest = hashlib.sha256(tree.ids.tobytes())
    digest.update(repr([(n.start, n.end, n.parent) for n in nodes]).encode("utf-8"))
    tree = replace(tree, tree_id=digest.hexdigest()[:16])
    tree._check()
    return tree


def _varied(unit: np.ndarray, mean: np.ndarray, rows: np.ndarray, *, pool_share: float) -> np.ndarray:
    """Up to :data:`MAX_REPS` of *rows*: the most typical first, then each the least like those before it.

    Chosen from the *pool_share* of them nearest their middle, so a group is
    not introduced by its strays.  Any first few of the answer are varied too,
    whatever number a view has room for.
    """
    rows = rows[:: max(1, len(rows) // _REP_SAMPLE)]
    if not len(rows):
        return rows
    # Off the dataset's mean, which every vector shares and tells nothing apart.
    vecs = _unit_rows(unit[rows] - mean)
    typical = np.argsort(-(vecs @ vecs.mean(axis=0)), kind="stable")
    pool = typical[: max(2 * MAX_REPS, int(np.ceil(len(rows) * pool_share)))]
    vecs = vecs[pool]
    picks = [0]
    apart = 1.0 - vecs @ vecs[0]
    apart[0] = -1.0
    while len(picks) < min(MAX_REPS, len(pool)):
        i = int(apart.argmax())
        picks.append(i)
        apart = np.minimum(apart, 1.0 - vecs @ vecs[i])
        apart[picks] = -np.inf
    return rows[pool[picks]]


# ----------------------------------------------------------------------
# Per-dataset lifecycle: memory → container → fit
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class HeldTree:
    """A tree cached on a context, and the state of the items it was last cut down to.

    ``items`` is the context's ``media_revision`` (a whole dataset) or
    ``_subset_content_version`` (a subset); while it holds, the tree is served
    as it is.  ``None`` for a tree nothing has checked yet.
    """

    tree: ClusterTree
    items: int | None


#: One fit at a time per dataset: a layout build and a request racing for the
#: same tree wait on each other instead of fitting twice.
_fit_locks: dict[str, threading.Lock] = {}
_fit_locks_guard = threading.Lock()

#: Makes "is a fit running, else start one" one step.
_request_lock = threading.Lock()


def _fit_lock(dataset_id: str) -> threading.Lock:
    with _fit_locks_guard:
        return _fit_locks.setdefault(dataset_id, threading.Lock())


def _embedder_of(ctx: DatasetContext) -> str:
    """The embedder whose vectors *ctx*'s layouts and tree are fit on."""
    return ctx.routed_embedder("score") or ""


def _items_of(ctx: DatasetContext, subset: bool) -> tuple[int, list[int]]:
    """The live ids a tree of *ctx* must place, and the state they were read at."""
    # The state first: items that change in between leave it behind, so the
    # tree is checked again rather than trusted.
    if subset:
        return ctx._subset_content_version, list(ctx._subset_ids or ())
    revision = ctx.media_revision
    return revision, list(ctx.medias)


def cluster_tree_for(ctx: DatasetContext, *, subset: bool = False) -> ClusterTree | None:
    """*ctx*'s tree over its live items: cached, else read from its container.  Never fits.

    With *subset*, the tree of the items its subset layout holds, which is only
    ever cached.  Items removed since the fit are gone from the answer.
    ``None`` when there is no tree, or none that places every item in the
    embedder's current space.
    """
    items, ids = _items_of(ctx, subset)
    if not ids:
        return None
    held = ctx._subset_cluster_tree if subset else ctx._cluster_tree
    if held is not None and held.items == items:
        return held.tree
    embedder = _embedder_of(ctx)

    def _serves(tree: ClusterTree) -> bool:
        return tree.method == TREE_METHOD and tree.embedder == embedder and tree.covers(ids)

    tree = held.tree if held is not None and _serves(held.tree) else None
    if tree is None and not subset:
        stored = _read(ctx.dataset_id)
        if stored is not None and _serves(stored):
            tree = stored
        elif stored is not None:
            logger.info("The stored cluster tree of %s is out of date; will re-fit.", ctx.dataset_id)
    if tree is None:
        return None
    tree = tree.restricted_to(ids)
    _hold(ctx, HeldTree(tree, items), subset)
    return tree


def _hold(ctx: DatasetContext, held: HeldTree, subset: bool) -> None:
    if subset:
        ctx._subset_cluster_tree = held
    else:
        ctx._cluster_tree = held


def _read(dataset_id: str) -> ClusterTree | None:
    """The tree in the dataset's container, or ``None``."""
    from vtscore.projection.store import pkl_path_for  # noqa: PLC0415

    pkl_path = pkl_path_for(dataset_id)
    if pkl_path is None:
        return None
    from vtscore.datasets.container import read_cluster_tree  # noqa: PLC0415

    payload = read_cluster_tree(pkl_path)
    if payload is None:
        return None
    try:
        return ClusterTree.from_payload(payload)
    except (KeyError, TypeError, ValueError):
        logger.warning("The stored cluster tree of %s is unreadable; will re-fit.", dataset_id, exc_info=True)
        return None


def _persist(dataset_id: str, tree: ClusterTree) -> None:
    """Best-effort save of *tree* into the dataset's container."""
    from vtscore.projection.store import pkl_path_for  # noqa: PLC0415

    pkl_path = pkl_path_for(dataset_id)
    if pkl_path is None:
        return
    try:
        from vtscore.datasets.container import append_cluster_tree  # noqa: PLC0415

        append_cluster_tree(pkl_path, tree.to_payload())
    except Exception:
        logger.warning("Failed to persist the cluster tree of %s", dataset_id, exc_info=True)


def ensure_cluster_tree(
    ctx: DatasetContext,
    sorted_ids: list[int],
    matrix: np.ndarray,
    *,
    subset: bool = False,
    on_progress: ProgressFn | None = None,
) -> ClusterTree | None:
    """*ctx*'s tree: the stored one, else a fit of *matrix* now, cached (and persisted for a whole dataset).

    *matrix* is the one the layout was fit on, row ``i`` being
    ``sorted_ids[i]``.  One fit at a time per dataset: a second caller waits,
    then finds the first one's tree.  ``None`` when *subset* and the user has
    moved on to a subset these ids do not cover, which has no use for the tree.
    """
    from vtscore.projection.params import resolve_projection_params  # noqa: PLC0415

    with _fit_lock(ctx.dataset_id):
        stored = cluster_tree_for(ctx, subset=subset)
        if stored is not None:
            return stored
        if subset and not _still_browsed(ctx, sorted_ids):
            return None
        _require_clusterer(len(sorted_ids))
        message = f"Grouping {len(sorted_ids):,} items…"

        def _heartbeat(elapsed: int) -> None:
            if on_progress is not None:
                on_progress(0, 0, f"{message} {elapsed}s")

        if on_progress is not None:
            on_progress(0, 0, message)
        tree = fit_cluster_tree(
            matrix,
            sorted_ids,
            order=_order_for(ctx, sorted_ids, matrix, subset),
            embedder=_embedder_of(ctx),
            random_state=resolve_projection_params(ctx).random_state,
            on_heartbeat=_heartbeat,
        )
        if subset and not _still_browsed(ctx, sorted_ids):
            return None
        _hold(ctx, HeldTree(tree, None), subset)
        if not subset:
            _persist(ctx.dataset_id, tree)
        # Items may have gone while it was fitting.
        return cluster_tree_for(ctx, subset=subset)


def _still_browsed(ctx: DatasetContext, sorted_ids: list[int]) -> bool:
    """Whether *ctx*'s subset is still *sorted_ids*, or what removals left of it."""
    return bool(ctx._subset_ids) and set(ctx._subset_ids) <= set(sorted_ids)


def _order_for(ctx: DatasetContext, sorted_ids: list[int], matrix: np.ndarray, subset: bool) -> SimilarityOrder | None:
    """The 1-D order to list members in: the dataset's own where it has one, else (a subset) one fit here."""
    from vtscore.projection.params import resolve_projection_params  # noqa: PLC0415
    from vtscore.projection.similarity_order import fit_similarity_order, stored_similarity_order  # noqa: PLC0415

    order = stored_similarity_order(ctx, sorted_ids)
    if order is None and subset:
        params = resolve_projection_params(ctx)
        order = fit_similarity_order(
            matrix,
            sorted_ids,
            n_neighbors=params.n_neighbors,
            min_dist=params.min_dist,
            random_state=params.random_state,
        )
    return order


def request_cluster_tree(ctx: DatasetContext, *, subset: bool = False) -> dict[str, Any]:
    """What a view of *ctx*'s groups is told.

    - ``{"status": "ready", "tree": ClusterTree}`` once there is a tree over the
      live items.
    - ``{"status": "building", ...}`` (as
      :func:`~vtscore.projection.service.build_progress` words it) while one is
      on its way.  The tree comes with the layout, so an ask during a layout
      build reports that build, and an ask before any layout starts one.  A
      layout without a tree gets a fit of the tree alone.
    - ``{"status": "error", "error": ...}`` once for a fit that failed; then it
      is forgotten, so the next ask starts over rather than every poll
      re-running a failing fit.
    - ``{"status": "unavailable", "message": ...}`` when the clusterer is not
      installed.

    Raises :class:`~vtscore.projection.service.NothingToProject` (or the
    matrix builders' ``ValueError``) for a dataset with nothing to group, and
    with *subset* when no subset is being browsed.
    """
    from vtscore.concurrency.async_jobs import projection_jobs  # noqa: PLC0415
    from vtscore.projection import service  # noqa: PLC0415

    with _request_lock:
        tree = cluster_tree_for(ctx, subset=subset)
        if tree is not None:
            return {"status": "ready", "tree": tree}
        _items, ids = _items_of(ctx, subset)
        if not ids:
            what = "No subset is being browsed" if subset else "Dataset is empty"
            raise service.NothingToProject(f"{what} — nothing to group.")
        try:
            _require_clusterer(len(ids))
        except ClusteringUnavailable as exc:
            return {"status": "unavailable", "message": str(exc)}

        # The job the last ask was told about: a layout build, or a fit of the tree alone.
        waiting_id = ctx._subset_cluster_job_id if subset else ctx._cluster_job_id
        job = projection_jobs.get(waiting_id) if waiting_id else None
        if job is not None:
            if job.status in ("running", "pending"):
                return service.build_progress(job)
            _remember_job(ctx, None, subset)
            if job.status == "error":
                return {"status": "error", "error": job.error or "Grouping the items failed."}
            # Done with no tree over these items (its best-effort fit failed, or
            # they changed under it), or cancelled: start over below.

        layout_id = ctx._subset_job_id if subset else ctx._full_job_id
        job = projection_jobs.get(layout_id) if layout_id else None
        if job is None or job.status not in ("running", "pending"):
            # Names a job only when there is no layout yet, and the build brings the tree.
            started = None if subset else service.build_layout(ctx).get("job_id")
            job = (projection_jobs.get(started) if started else None) or _start_fit(ctx, subset)
        _remember_job(ctx, job.job_id, subset)
        return service.build_progress(job)


def _remember_job(ctx: DatasetContext, job_id: str | None, subset: bool) -> None:
    if subset:
        ctx._subset_cluster_job_id = job_id
    else:
        ctx._cluster_job_id = job_id


def _start_fit(ctx: DatasetContext, subset: bool):
    """Start a fit of the tree alone, on the layout builds' runner."""
    from vtscore.concurrency.async_jobs import projection_jobs  # noqa: PLC0415
    from vtscore.embedding.matrix import get_embedding_matrix, get_embedding_submatrix  # noqa: PLC0415

    embedder = ctx.routed_embedder("score")
    if subset:
        sorted_ids, matrix = get_embedding_submatrix(ctx, list(ctx._subset_ids or ()), embedder)
    else:
        sorted_ids, matrix = get_embedding_matrix(ctx, embedder)
        matrix = matrix.copy()  # so the job is independent of any later change to the dataset
    ids = list(sorted_ids)

    def _run(job):
        from vtscore.state.core import thread_dataset_context  # noqa: PLC0415

        with thread_dataset_context(ctx):
            job.set_phase(1, 1, "grouping items")
            job.result = ensure_cluster_tree(ctx, ids, matrix, subset=subset, on_progress=job.update_progress)

    signature = (ctx.dataset_id, "cluster_tree", subset, tuple(ids))
    return projection_jobs.start(signature, _run, dataset_id=ctx.dataset_id)


__all__ = [
    "MAX_REPS",
    "TREE_METHOD",
    "VOTE_NEIGHBOURS",
    "ClusterNode",
    "ClusterTree",
    "ClusteringUnavailable",
    "can_hold_groups",
    "cluster_tree_for",
    "clustering_available",
    "ensure_cluster_tree",
    "fit_cluster_tree",
    "request_cluster_tree",
]
