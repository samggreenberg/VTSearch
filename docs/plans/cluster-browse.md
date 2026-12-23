# Design: Cluster Browse — walk a dataset as a tree of thumbnail groups

A second way to look at a dataset in Browse, for #5850. The Canvas lays every
item out on one 2-D map to pan and zoom. Cluster Browse shows a tree instead:
the first screen holds a handful of groups, each drawn as a grid of thumbnails
sized by how many items it holds. Opening a group shows the groups inside it,
and so on down. Whatever fits no group at a split is shown as **Other**, so
nothing disappears on the way down.

It is a view of the same dataset under the same Browse button, with a
`Canvas | Clusters` switch. Nothing here trains, votes or scores.

**The idea that holds it together: a group is a tile, and opening a group is
zooming in.** Every gesture, button and panel means the same thing in both
views. Only the middle of the page changes, and only in what "deeper" means: the
Canvas magnifies the map, Clusters goes down the tree.

## Decisions

The owner's calls on #5850, 2026-12-23:

- **A 5-D reduction may find the groups; the 768-d vectors decide who is in
  them.**
- **Other opens as one scrolling grid**, in the dataset's 1-D UMAP order. It is
  not clustered again.
- **Gestures copy the Canvas**: click selects a whole group, right-click lists it
  in the left panel in 1-D order, double-click opens it.
- **Both views everywhere Browse opens**, from the first version: whole datasets,
  Find results and Tune positives. After items are removed, a few empty or
  trivial branches are acceptable.

## The tree

### What it must guarantee

- **Every split adds up.** A group's items are exactly its sub-groups' items
  plus its Other. The counts on screen always sum to the parent's count.
- **The vectors decide, never the text.** A group exists because of where its
  items sit in the embedding space. Names, where a dataset has them, are
  decoration: two groups called "Dogs" inside "Dogs" are fine.
- **A parent's thumbnails come from its children.** They are drawn from the
  sub-groups in proportion to size, so a picture seen on a group is found again
  one level down.
- **Ids only.** The tree stores item ids, never vectors.

### Storage: one ordering of the ids

Store the dataset as **one permutation of its ids**, plus a list of nodes that
each own a contiguous slice of it. A node's sub-groups are consecutive
sub-slices, and its Other is the rest of its slice. "Every split adds up" is
then true by construction, a member list is a slice (so paging is free), and
the whole tree costs one id per item however deep it goes. Inside a leaf or an
Other, the slice follows the dataset's 1-D similarity order.

This is the shape of the two derived caches Browse already keeps beside a
dataset, the similarity order (`vtscore/projection/similarity_order.py`) and a
Face dataset's people (`vtscore/datasets/people.py`), and it qualifies for the
same exception to "No Persisted Vectors": a pure function of the pickle,
checked against the live ids on read, deleted with the dataset, and costing only
time to lose. Follow their pattern for the context slot, the container entry and
the ready / building / error answer.

### How to pick the groups

Five ways of building the tree, tried on 5,000 COCO photos (val2017, the app's
SigLIP vectors; the density methods used a minimum group of 17). "Other, first
screen" is the share of the dataset in no group at the top. "Other, anywhere" is
the share whose path ends in some Other rather than in a smallest group.

| Method | Groups, first screen | Other, first screen | Other, anywhere | Mean clicks to an item's last stop |
|---|---|---|---|---|
| The coverage atlas already in the pickle (k-means, 3-way) | 3 | none | none | 5.9 |
| k-means in 768-d, misfits to Other | 8 | 12% | 38% | 2.2 |
| Density clusters straight in 768-d | 8 | 65% | 77% | 0.6 |
| Density clusters on a 5-D reduction | 17 | 4% | 32% | 2.5 |
| **Same, then 768-d neighbours settle who belongs** | 17 | **1.5%** | **23%** | 2.7 |

**Chosen: the last row.** Reduce to 5-D with UMAP, find nested density clusters
there with the layered clusterer Toponymy already ships (it needs no text, so it
runs for images), then decide membership in the full space: an item the
clusterer left out joins a sub-group when more than half of its 15 nearest
768-d neighbours are in it, and stays in Other when not.

- **Why not cluster in 768-d alone.** Density clustering needs dense spots, and
  distances in 768-d are too even to have them: two thirds of the dataset lands
  in Other on the first screen, and a third still does after the neighbour vote.
- **Why not k-means.** It cuts space into the number of pieces it is told to,
  whether or not the data has them, and needs a second rule to have an Other at
  all.
- **Why not the coverage atlas.** It is free, but it has no Other, splits only
  three ways, and takes six clicks. It is a coverage index and stays one.

Two more seeds of the 5-D reduction gave 16 and 18 groups, 1.6% and 1.5% in
Other on the first screen, and 24% and 25% anywhere. That is one dataset, one embedder and
one size; the tuning item below owes the rest.

**Cost.** The clusterer is cheap (1.4 s for 100k synthetic 5-D points on a
4-core CPU). The 5-D UMAP is the expense, and it is one more UMAP fit beside
the 2-D map and the 1-D similarity order. Each fit rebuilds the same
nearest-neighbour graph today, and the neighbour vote wants that graph too, so
computing it once and sharing it is the obvious saving. A text dataset already
fits a 5-D reduction for its signposts; share that as well.

**Edge cases.** The clusterer raises when it finds too few clusters, so a small
or shapeless dataset gets a tree with no groups, shown as one flat grid. Its
result is not reproducible run to run (nor is the unseeded UMAP), which is safe
for the reason the 2-D map is: the tree is frozen once built.

## Rough UI

```text
┌───────────┬──────────────────────────────────────────────────┬───────────┐
│ Details:  │ [Canvas|Clusters]      [zoom + fit -] [size - +] │ Selection │
│ 173 items ├──────────────────────────────────────────────────┤ (1,098)   │
│ ┌───────┐ │ [All 5,000] Other 77 › [▣▣ 1,133] Other 72       │           │
│ │ large │ ├──────────────────────────────────────────────────┤ ▣ ▣ ▣     │
│ │ view  │ │ 1,133 = 6 groups + 72 in Other. Left in Other on │ ▣ ▣ ▣     │
│ └───────┘ │ the way here: 77. In groups you passed: 3,790.   │ ▣ ▣ ▣     │
│           │ ┌ 386 · 34% ────────────┐ ┏ 179 · 16% ━━━━━━━━━┓ │ ▣ ▣ ▣     │
│ ▣ ▣ ▣ ▣   │ │ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣       │ ┃ ▣ ▣ ▣    selected  ┃ │           │
│ ▣ ▣ ▣ ▣   │ │ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣       │ ┃ ▣ ▣ ▣              ┃ │ as on the │
│ ▣ ▣ ▣ ▣   │ │ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣       │ ┃ ▣ ▣ ▣              ┃ │ Canvas    │
│ the group │ └───────────────────────┘ ┗━━━━━━━━━━━━━━━━━━━━┛ │           │
│ you right-│ ┌ 173 ──────┐ ┌ 166 ──────┐ ┌ 106 ──────┐  …     │           │
│ clicked,  │ │ ▣ ▣ ▣ ▣   │ │ ▣ ▣ ▣ ▣   │ │ ▣ ▣ ▣     │        │           │
│ in 1-D    │ └───────────┘ └───────────┘ └───────────┘        │           │
│ order     │ ┌ Other 72 · 6% · in none of the 6 groups above ┐│           │
│           │ │ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣                         ││           │
└───────────┴──────────────────────────────────────────────────┴───────────┘
```

- **Size shows count.** Groups run largest first in rows that fill the width. A
  row's height follows its share of the items and its columns split by size, with
  a floor of one row of three. The exact count and percentage are printed on
  every group, since the floor makes small groups look bigger than they are.
- **Other is pinned to the bottom** of every split that has one, in view while
  the groups above it scroll. It takes every gesture a group takes.
- **The path is the record of what was left behind.** Each step shows the group
  you opened and, beside it, that step's Other with its count. Clicking either
  goes there. A group without a name is shown by two of its own thumbnails.
- **The bottom of the tree is a flat grid.** A group with no groups inside, and
  every Other, opens as a grid of its items in 1-D order. There each item is a
  tile of its own, as at the Canvas's deepest zoom.
- **The switch** sits in the Browse toolbar and the choice is remembered. The
  selection survives a switch; the place does not.
- **The toolbar is the Canvas's own**, less the map-only tools: the same icon
  buttons in the same order (`vt-icon` `zoom-in`, `zoom-fit`, `zoom-out`, then the
  small and large `image` for thumbnail size), never text labels, with tooltips
  reworded for groups. The switch is the one new control.

### Gestures, side by side

| Gesture | On the Canvas today | In Clusters |
|---|---|---|
| Hover | Preview the tile's picture | Preview the thumbnail under the pointer |
| Click | Select the tile's items; clear them if any were selected | The same, for the group, Other or item |
| Selected look | Solid ring for all of a tile, dashed for part of it | The same rings on a group |
| Right-click | List the tile in the left panel | List the group in the left panel |
| Double-click | Zoom in there | Open that group |
| `+`, Zoom in | Zoom in | Open the group last pointed at or focused |
| Double right-click on empty space, `-`, Zoom out | Zoom out | Up one level |
| Zoom to fit | The whole map | Back to All |
| Arrow keys | Pan | Move between groups |
| Ctrl-A | Select everything in view | Select everything in the open group, Other included |
| Wheel | Zoom | **Scroll** |

The wheel is the one gesture that cannot carry over: a level can hold more
groups than fit the screen, and something has to scroll it.

Click and double-click already share a tile on the Canvas, which holds the select
back until the double-click window passes and drops it if a second click lands.
The group cards need the same rule, so share the code. Each step down is also a
browser history entry, so the browser's Back goes up.

### The left panel's order

The left panel does not use the 1-D order today. It walks a tile's items along a
curve over the 2-D map (`_hilbert_order` in `vtscore/projection/pyramid.py`). The
1-D UMAP order exists beside it and already serves the Find results list. For one
panel to read the same way from either view, move the Canvas's panel onto the 1-D
order too: that is the **Bin-popup ordering** item in
[`vtsbrowse.md`](vtsbrowse.md), and it belongs with the first version of this.

## Conflicts with what exists

| Where they meet | The conflict | Proposed answer |
|---|---|---|
| **Three hierarchies over one set of vectors** | The coverage atlas, Toponymy's topics and this tree will disagree about the same dataset. | Accept it for the atlas, which users never see. For text datasets, build the topics from this tree's groups, so the Canvas signposts and the groups agree. |
| **Toponymy is off for images, and optional** | Signposts are gated on text and on the library being installed. | Use only its clusterer, behind a new gate that needs neither text nor a name. Without the library, Clusters says it is unavailable; the Canvas is untouched. |
| **Browse prep gets slower** | One more UMAP fit in the build that the ingest stage, the Browse button and subset maps all share (`fit_and_install_layout`). | Fit the tree after the map is saved, as the similarity order is, so the Canvas opens as fast as today. Clusters shows a progress bar if opened early. |
| **Browse over part of a dataset** | Tune positives and Find results lay out a temporary subset. A tree of the whole dataset is the wrong tree for them, and the 1-D order is only fitted for whole datasets. | Fit a tree for the subset, in memory only. Take the 1-D order from the dataset where it covers the items, and fit one where it does not. |
| **Verify in Tune's Browse removes items** | The map drops them without a refit. | Filter the removed ids out of the slices and recount, so the counts stay right. Groups that end up empty or holding a single group may stay; no refit. |
| **Items added or deleted later** | Node numbers and member lists go stale. | Stamp the tree with an id; a request against an old one answers 409 and the view reloads, as the People view does. Deletions prune, additions refit. |
| **Map-only tools** | The marquee, the minimap, the legend and the signposts have nothing to act on here. | Hide them in Clusters. The path takes the minimap's job of saying where you are. |
| **`browse-view` is already near 2,000 lines** | It mixes the page (panels, selection, audio, verify) with the canvas. Its styles use 6.2 kB of the 8 kB the build allows. | Split the canvas half into its own component first, with no visible change. Then add the cluster view beside it. |
| **Text has no thumbnails** | The Canvas draws text as coloured density tiles, which say nothing inside a card. | Rows of opening lines in place of a grid. Topic names later. |
| **Face datasets already have People** | On faces, small groups are roughly people. | Keep both. People is the calibrated answer; Clusters also shows groups larger than one person. |
| **Screenshots, guide, hints** | The Browse toolbar changes in every shot of it, and the guide describes one view. | Queue the reshoots, add one new shot, one guide section and one hint. |

Blurring, hover preview, audio on hover, the details panel and the selection
panel carry over: all of them work on item ids, not on map positions.

## Open work

In the order they unblock each other. The first version is the first four.

<!-- item-sep -->

- **Build, store and serve the cluster tree** — a new `cluster_tree` module in
  `vtscore/projection/`: the 5-D reduction, the layered clusters, the 768-d
  neighbour vote, thumbnails picked bottom-up, one permutation plus node slices.
  Fitted after the map in `fit_and_install_layout`, for whole datasets (kept with
  the dataset) and for subsets (in memory). Served by routes for one node (its
  groups, its Other, counts, thumbnail ids) and for its members. Removing items
  filters the slices. Tests hold the guarantees above on synthetic vectors,
  including a dataset with no clusters.
  *Recommended Claude model: Opus. A tree that is subtly wrong still looks right.*

<!-- item-sep -->

- **Split the canvas out of `browse-view`** — the page keeps the panels,
  selection, audio and verify; the canvas, its toolbar, minimap and legend move
  into their own component. No visible change.
  *Recommended Claude model: Opus. Regression-prone.*

<!-- item-sep -->

- **One order in the left panel** — the Bin-popup ordering item, owned by
  [`vtsbrowse.md`](vtsbrowse.md) and pulled into this version.
  *Recommended Claude model: Sonnet.*

<!-- item-sep -->

- **The Clusters view** — the switch, path, group cards, pinned Other, flat
  grids and the gesture table, on the split above, everywhere Browse opens and for
  every media type. Text cards show opening lines. Brings the guide section, the
  hint, the new screenshot and the reshoot queue entry.
  *Recommended Claude model: Opus, for the gesture and selection parity.*

<!-- item-sep -->

- **Tune the tree at scale** — needs a run. The minimum group size is a fraction
  of the dataset (`n / 300`, the signposts' rule), so at a million items the
  smallest group would hold over 3,000 and the tree would stop too early. Measure
  a fixed small minimum, a cap on groups per screen, and the share in Other, at
  100k and up, on photos, video, audio and faces.
  *Recommended Claude model: Opus.*

<!-- item-sep -->

- **One neighbour graph per build** — compute the full-space nearest neighbours
  once and hand them to the 2-D map, the similarity order, the 5-D reduction and
  the vote, on both the CPU and the GPU path.
  *Recommended Claude model: Opus.*

<!-- item-sep -->

- **Names for text groups** — build the topics from this tree, so its names and
  the Canvas signposts agree. *Recommended Claude model: Opus.*

<!-- item-sep -->
