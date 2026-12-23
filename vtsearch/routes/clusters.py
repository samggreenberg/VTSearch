"""The ``clusters`` blueprint: a dataset as a tree of groups, for Cluster Browse (#5850).

HTTP only.  The tree, its fit and its lifecycle live in
:mod:`vtscore.projection.cluster_tree` and
:mod:`vtscore.projection.cluster_service`; it comes with every Browse layout
(:mod:`vtsearch.routes.projection`), for the whole dataset and for a subset.

* ``GET /api/clusters``: whether there is a tree, and which.  It answers
  ``building`` while one is on its way, and the client asks again.
* ``GET /api/clusters/<id>``: one split: the groups inside a group and its
  Other, with counts and representative items.
* ``GET /api/clusters/<id>/members``: the same split as item ids, which
  selecting, listing and ringing a group need.  Apart from the split itself, so
  a view can draw before it has every id of a large dataset.

**A group's id holds only within one tree.**  The per-group routes take the
``tree_id`` it was read under, and one that is no longer served is a 409
``clusters_changed``, never an answer about another group.  Removing items
keeps the tree and its ids, with smaller counts.

``vtscore.projection`` is imported inside the handlers for the reason
:mod:`vtsearch.routes.projection` gives: it pulls numba, and this module loads
at startup.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from flask_smorest import Blueprint, abort

from vtsearch.routes._context import MISSING_DATASET_HEADER, require_dataset_header
from vtsearch.schemas.clusters import (
    ClusterMembersSchema,
    ClusterNodeQuerySchema,
    ClusterNodeSchema,
    ClusterTreeStatusSchema,
)
from vtsearch.schemas.projection import ProjectionSubsetQuerySchema
from vtsearch.state import get_active_context

if TYPE_CHECKING:
    from vtscore.projection.cluster_tree import ClusterTree

clusters_bp = Blueprint(
    "clusters",
    __name__,
    description="A dataset as a tree of groups of look-alikes (Cluster Browse).",
)

_CHANGED = (
    "The dataset no longer has the tree ``tree`` names (``error_code: clusters_changed``): ask ``GET /api/clusters``."
)
_UNKNOWN_GROUP = "No group has this id in the tree."


def _served_tree(query: dict[str, Any], node_id: int) -> ClusterTree:
    """The tree the request names, if it is still served and has *node_id*.  Never starts a fit."""
    from vtscore.projection.cluster_service import cluster_tree_for

    tree = cluster_tree_for(get_active_context(), subset=query["subset"])
    if tree is None or tree.tree_id != query["tree"]:
        abort(409, message="The groups were found again since these were read.", error_code="clusters_changed")
    if node_id >= len(tree.nodes):
        abort(404, message=_UNKNOWN_GROUP)
    return tree


def _live_groups(tree: ClusterTree, node_id: int) -> list[int]:
    """The groups inside *node_id*, less any whose items have all been removed."""
    return [child for child in tree.nodes[node_id].children if tree.nodes[child].count]


def _summary(tree: ClusterTree, node_id: int) -> dict[str, Any]:
    node = tree.nodes[node_id]
    return {
        "id": node_id,
        "count": node.count,
        "group_count": len(_live_groups(tree, node_id)),
        "other_count": tree.other_count(node_id),
        "reps": list(node.reps),
    }


@clusters_bp.route("/api/clusters", methods=["GET"])
@clusters_bp.arguments(ProjectionSubsetQuerySchema, location="query")
@clusters_bp.response(200, ClusterTreeStatusSchema)
@clusters_bp.alt_response(409, description="There is nothing to group: no items, no embeddings, or no subset layout.")
@clusters_bp.alt_response(400, description=MISSING_DATASET_HEADER)
@require_dataset_header
def cluster_tree_status(query: dict):
    """Whether the dataset's groups are ready to browse, starting on them if nothing has.

    The tree of groups comes with the Browse layout, so an ask during a layout
    build reports that build's progress, an ask before any starts one, and a
    layout from before the groups existed gets them alone.  Poll until
    ``ready``.  With ``subset``, the groups of the subset layout's items.
    """
    from vtscore.projection.cluster_service import request_cluster_tree
    from vtscore.projection.service import media_type_for

    ctx = get_active_context()
    try:
        answer = request_cluster_tree(ctx, subset=query["subset"])
    except ValueError as exc:
        # As for POST /api/projection/build: the service's "nothing to project"
        # and the matrix builder's ValueErrors mean the same thing here.
        abort(409, message=str(exc))
    if answer["status"] != "ready":
        return answer
    tree = answer["tree"]
    return {
        "status": "ready",
        "tree_id": tree.tree_id,
        "item_count": len(tree.ids),
        "media_type": media_type_for(ctx),
    }


@clusters_bp.route("/api/clusters/<int:node_id>", methods=["GET"])
@clusters_bp.arguments(ClusterNodeQuerySchema, location="query")
@clusters_bp.response(200, ClusterNodeSchema)
@clusters_bp.alt_response(404, description=_UNKNOWN_GROUP)
@clusters_bp.alt_response(409, description=_CHANGED)
@clusters_bp.alt_response(400, description=MISSING_DATASET_HEADER)
@require_dataset_header
def get_cluster(query: dict, node_id: int):
    """One group opened: the groups inside it, its Other, and the way back up. Group ``0`` is the whole dataset.

    ``groups`` and ``other`` always add up to the group's count.  ``path``
    carries each step's ``other_count``, which is what was left behind on the
    way here.
    """
    tree = _served_tree(query, node_id)
    other_count = tree.other_count(node_id)
    return {
        "tree_id": tree.tree_id,
        "path": [_summary(tree, step) for step in tree.path(node_id)],
        "groups": [_summary(tree, child) for child in _live_groups(tree, node_id)],
        "other": {"count": other_count, "reps": list(tree.nodes[node_id].other_reps)} if other_count else None,
    }


@clusters_bp.route("/api/clusters/<int:node_id>/members", methods=["GET"])
@clusters_bp.arguments(ClusterNodeQuerySchema, location="query")
@clusters_bp.response(200, ClusterMembersSchema)
@clusters_bp.alt_response(404, description=_UNKNOWN_GROUP)
@clusters_bp.alt_response(409, description=_CHANGED)
@clusters_bp.alt_response(400, description=MISSING_DATASET_HEADER)
@require_dataset_header
def get_cluster_members(query: dict, node_id: int):
    """Every item of a group, by which of the groups inside it holds it.

    Each item appears once.  Every list runs in the dataset's 1-D similarity
    order, so look-alikes sit side by side.
    """
    tree = _served_tree(query, node_id)
    return {
        "tree_id": tree.tree_id,
        "groups": [{"id": child, "member_ids": tree.member_ids(child)} for child in _live_groups(tree, node_id)],
        "ungrouped_ids": tree.ungrouped_ids(node_id),
    }


__all__ = ["clusters_bp"]
