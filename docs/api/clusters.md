# Clusters

[← Back to API index](../API.md)

> Every Clusters route is scoped to the requesting dataset through the
> [`X-Dataset-Id` context header](../API.md#context-headers-x-dataset-id--x-detector-id),
> and answers 400 without it.
>
> This page covers purpose and non-obvious semantics. Exact request and
> response fields are in the [OpenAPI spec](../API.md#machine-readable-schema)
> (`frontend/openapi.json`).

---

A dataset as a **tree of groups** of look-alikes: the whole dataset (group `0`)
holds a handful of groups, each group the groups inside it, and so on down. At
every split, the items in none of the sub-groups are its **Other**, so a
group's sub-groups and its Other always add up to its count. The structure
behind Cluster Browse; how the groups are found is in
[`vtscore/docs/packages/projection.md`](../../vtscore/docs/packages/projection.md#the-tree-of-groups).

Every route takes `?subset=true` for the groups of the current subset layout's
items (a Browse of Find results, or of Tune's positives) in place of the whole
dataset's.

## Group ids and the tree

A group's `id` holds only within one tree, which `tree_id` names. The per-group
routes take it back as `?tree=`:

- **An id read under another tree is a 409 `clusters_changed`**, never an answer
  about another group. Ask [`GET /api/clusters`](#is-there-a-tree) again and
  start from group `0`.
- **Removing items keeps the tree.** `tree_id` and every group's `id` hold, and
  the counts drop. A group whose items are all gone is left out of the lists.
- **Adding items ends it.** The groups are found again, under a new `tree_id`.
- **The per-group routes never start a fit.**

## Is there a tree

```
GET /api/clusters
X-Dataset-Id: <dataset id>
```

→ `{ "status": "ready", "tree_id", "item_count", "media_type" }`

The tree is found with every [Browse layout](datasets.md#vtsbrowse-projection),
after the map is ready, so an ask during a layout build waits on that build. An
ask before any starts one, and a layout from before the groups existed gets them
alone. The other answers:

- `{ "status": "building", "job_id", ... }`, with the progress fields of
  [`POST /api/medias/similarity-order`](medias.md#similarity-order). Ask again
  until it is `ready`.
- `{ "status": "error", "error" }` once, for a fit that failed. The next ask
  starts over.
- `{ "status": "unavailable", "message" }` on a server without the clustering
  library. The map does not need it.

409 when there is nothing to group: an empty dataset, one without embeddings,
or `subset` with no subset layout.

A small or shapeless dataset still gets a tree. It has no groups, and all of its
items are in group `0`.

## One split

```
GET /api/clusters/{node_id}?tree=<tree_id>
X-Dataset-Id: <dataset id>
```

→ `{ "tree_id", "path": [{id, count, group_count, other_count, reps}], "groups": [{id, count, group_count, other_count, reps}], "other": {count, reps} }`

- **`groups`**: the groups inside this one, largest first as they were found.
  Empty for a group with none inside.
- **`other`**: the items in none of `groups`. `null` when there are none, and for
  a group with no groups inside, whose items are simply its own.
- **`path`**: from the whole dataset down to this group, both included. Each
  step's `other_count` is what was left behind there.
- **`reps`**: item ids to show a group by, best first, at most 48. The first few
  are the right ones to show at any size. A group's come from the groups inside
  it, in proportion to their size, so an item seen on a group is found again one
  level down.

404 for an id with no group in the tree; 409 `clusters_changed` as above.

## Who is in it

```
GET /api/clusters/{node_id}/members?tree=<tree_id>
X-Dataset-Id: <dataset id>
```

→ `{ "tree_id", "groups": [{id, member_ids}], "ungrouped_ids" }`

Every item of the group exactly once: under the sub-group that holds it, at any
depth, or in `ungrouped_ids`, the Other's items. For a group with none inside,
`ungrouped_ids` is all of it. Each list runs in the dataset's 1-D similarity
order, so look-alikes sit side by side.

Errors as for [one split](#one-split).
