"""Schemas for the Cluster Browse routes: a dataset as a tree of groups (#5850).

``vtsearch/routes/clusters.py``:

* ``GET /api/clusters`` -> :class:`ClusterTreeStatusSchema`
* ``GET /api/clusters/<id>`` -> :class:`ClusterNodeSchema`
* ``GET /api/clusters/<id>/members`` -> :class:`ClusterMembersSchema`

A group's ``id`` means something in one tree only, so every answer carries the
tree's ``tree_id`` and the per-group routes take it back as ``?tree=``.
"""

from __future__ import annotations

from marshmallow import Schema, fields, validate

from vtsearch.schemas.projection import ProjectionSubsetQuerySchema

_TREE_ID = "The tree the group ids belong to. Pass it back as ``?tree=`` to name a group."


class ClusterNodeQuerySchema(ProjectionSubsetQuerySchema):
    """Query for the per-group reads."""

    tree = fields.String(
        required=True,
        metadata={"description": "The ``tree_id`` the group's id was read under."},
    )


class ClusterTreeStatusSchema(Schema):
    """Response for ``GET /api/clusters``: the tree's identity, or why there is none yet."""

    status = fields.String(
        required=True,
        validate=validate.OneOf(["ready", "building", "error", "unavailable"]),
        metadata={
            "description": (
                "``ready``: read the groups from ``GET /api/clusters/0``. ``building``: they are being found; ask "
                "again. ``error``: that failed (said once; the next ask starts over). ``unavailable``: this server "
                "has no clusterer installed, and ``message`` says so."
            )
        },
    )
    tree_id = fields.String(load_default=None, metadata={"description": f"When ``ready``: {_TREE_ID}"})
    item_count = fields.Integer(
        load_default=None, metadata={"description": "When ``ready``: how many items the tree holds."}
    )
    media_type = fields.String(load_default=None, metadata={"description": "When ``ready``: the items' media type."})
    # Progress (when status == "building"), as GET /api/projection/meta reports it.
    # ``message`` is the reason when status == "unavailable".
    job_id = fields.String(load_default=None)
    current = fields.Integer(load_default=None)
    total = fields.Integer(load_default=None)
    message = fields.String(load_default=None)
    step = fields.Integer(load_default=None)
    total_steps = fields.Integer(load_default=None)
    overall = fields.Float(load_default=None)
    overall_step_end = fields.Float(load_default=None)
    eta_seconds = fields.Float(load_default=None)
    error = fields.String(load_default=None)


class ClusterGroupSchema(Schema):
    """One group as a card or a path step shows it: how big, and a picture of it."""

    id = fields.Integer(required=True, metadata={"description": "The group's id in this tree; ``0`` is the root."})
    count = fields.Integer(
        required=True,
        metadata={"description": "How many items it holds, everything under it included."},
    )
    group_count = fields.Integer(
        required=True,
        metadata={"description": "How many groups are directly inside it. ``0``: it opens as a flat list."},
    )
    other_count = fields.Integer(
        required=True,
        metadata={
            "description": "How many of its items are in none of the groups inside it. ``0`` when it holds no groups."
        },
    )
    reps = fields.List(
        fields.Integer(),
        required=True,
        metadata={
            "description": (
                "Media ids that stand for the group, best first; show as many as fit. A group with groups inside "
                "takes them from those, in proportion to size."
            )
        },
    )


class ClusterOtherSchema(Schema):
    """The items of a split that are in none of its groups."""

    count = fields.Integer(required=True)
    reps = fields.List(
        fields.Integer(),
        required=True,
        metadata={"description": "Media ids that stand for them, each unlike those before it."},
    )


class ClusterNodeSchema(Schema):
    """Response for ``GET /api/clusters/<id>``: one split. ``groups`` and ``other`` add up to the group's count."""

    tree_id = fields.String(required=True, metadata={"description": _TREE_ID})
    path = fields.List(
        fields.Nested(ClusterGroupSchema),
        required=True,
        metadata={"description": "The groups opened to get here, the root first and this group last."},
    )
    groups = fields.List(
        fields.Nested(ClusterGroupSchema),
        required=True,
        metadata={"description": "The groups inside this one, largest first as they were found."},
    )
    other = fields.Nested(
        ClusterOtherSchema,
        required=True,
        allow_none=True,
        metadata={"description": "Its items in none of ``groups``. Null when there are none, or no groups."},
    )


class ClusterGroupMembersSchema(Schema):
    """The items of one group of a split."""

    id = fields.Integer(required=True)
    member_ids = fields.List(fields.Integer(), required=True)


class ClusterMembersSchema(Schema):
    """Response for ``GET /api/clusters/<id>/members``: every item of the group, once.

    Each list is in the 1-D similarity order, look-alikes side by side.
    """

    tree_id = fields.String(required=True, metadata={"description": _TREE_ID})
    groups = fields.List(
        fields.Nested(ClusterGroupMembersSchema),
        required=True,
        metadata={
            "description": "The items of each group inside this one, in the order ``GET /api/clusters/<id>`` lists them."
        },
    )
    ungrouped_ids = fields.List(
        fields.Integer(),
        required=True,
        metadata={"description": "The items in none of ``groups``: its Other, or every item when it holds no groups."},
    )
