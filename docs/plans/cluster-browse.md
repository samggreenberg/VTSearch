# Design: Cluster Browse — walk a dataset as a tree of thumbnail groups

A second way to look at a dataset in Browse, for #5850. The Canvas lays every
item out on one 2-D map to pan and zoom. Cluster Browse shows a tree instead:
the first screen holds a handful of groups, each drawn as a grid of thumbnails
sized by how many items it holds. Opening a group shows the groups inside it,
and so on down. Whatever fits no group at a split is shown as **Other**, so
nothing disappears on the way down.

It is a view of the same dataset under the same Browse button, with a
`Canvas | Clusters` switch. Nothing here trains, votes or scores.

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
Other, the slice follows the dataset's similarity order, so look-alikes sit
together.

This is the shape of the two derived caches Browse already keeps beside a
dataset, the similarity order (`vtscore/projection/similarity_order.py`) and a
Face dataset's people (`vtscore/datasets/people.py`), and it qualifies for the
same exception to "No Persisted Vectors": a pure function of the pickle,
checked against the live ids on read, deleted with the dataset, and costing only
time to lose. Follow their pattern for the context slot, the container entry and
the ready / building / error answer.

### How to pick the groups

Five ways of building the tree, tried on 5,000 COCO photos (val2017, the app's
SigLIP vectors; the density methods used a minimum group of 17). "Other, first screen" is the share of the
dataset in no group at the top. "Other, anywhere" is the share whose path ends in
some Other rather than in a smallest group.

| Method | Groups, first screen | Other, first screen | Other, anywhere | Mean clicks to an item's last stop |
|---|---|---|---|---|
| The coverage atlas already in the pickle (k-means, 3-way) | 3 | none | none | 5.9 |
| k-means in 768-d, misfits to Other | 8 | 12% | 38% | 2.2 |
| Density clusters straight in 768-d | 8 | 65% | 77% | 0.6 |
| Density clusters on a 5-D reduction | 17 | 4% | 32% | 2.5 |
| **Same, then 768-d neighbours settle who belongs** | 17 | **1.5%** | **23%** | 2.7 |

**Proposed: the last row.** Reduce to 5-D with UMAP, find nested density clusters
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

Two more seeds of the 5-D reduction gave 16 and 18 groups, the same 1.5% and
1.6% in Other, and 24% and 25% anywhere. That is one dataset, one embedder and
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
│ Details   │ [Canvas|Clusters]  [↑ Up]                  [- +]  │ Selection │
│           ├──────────────────────────────────────────────────┤ (0)       │
│ the item  │ [All 5,000] (Other 77) › [▣▣ 1,133] (Other 72)    │           │
│ under the ├──────────────────────────────────────────────────┤ as on the │
│ pointer   │ 1,133 = 6 groups + 72 in Other. Left in Other on  │ Canvas    │
│ or        │ the way here: 77. In groups you passed: 3,790.    │           │
│ clicked   │ ┌1─ 386 · 34% ───────── ☐┐ ┌2─ 179 · 16% ───── ☐┐ │           │
│           │ │ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣        │ │ ▣ ▣ ▣              │ │           │
│           │ │ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣        │ │ ▣ ▣ ▣              │ │           │
│           │ │ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣        │ │ ▣ ▣ ▣              │ │           │
│           │ └────────────────────────┘ └────────────────────┘ │           │
│           │ ┌3─ 173 ── ☐┐ ┌4─ 166 ── ☐┐ ┌5─ 106 ── ☐┐  …      │           │
│           │ │ ▣ ▣ ▣ ▣   │ │ ▣ ▣ ▣ ▣   │ │ ▣ ▣ ▣     │         │           │
│           │ └───────────┘ └───────────┘ └───────────┘         │           │
│           │ ┌0╌ Other 72 · 6% ╌ in none of the 6 groups ╌ ☐ ┐ │           │
│           │ ╎ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣ ▣                      ╎ │           │
└───────────┴──────────────────────────────────────────────────┴───────────┘
```

- **Size shows count.** Groups run largest first in rows that fill the width. A
  row's height follows its share of the items and its columns split by size, with
  a floor of one row of three. The exact count and percentage are printed on
  every group, since the floor makes small groups look bigger than they are.
- **Other is pinned to the bottom** at every split that has one, dashed, always
  in view while the groups above it scroll.
- **The path is the record of what was left behind.** Each step shows the group
  you opened and, beside it, that step's Other with its count. Clicking either
  goes there. A group without a name is shown by two of its own thumbnails.
- **A group with no sub-groups, and every Other, opens as a flat grid** with
  look-alikes side by side: `vt-browse-bin-member-grid`, already virtual-scrolled.
- **Moving around.** Click a group, or press its number (1–9, and 0 for Other).
  Backspace, Esc or Up goes back one step. Each step is a browser history entry.
- **Selecting.** The box in a group's corner selects everything in it. In a flat
  grid a click selects one item, as in the bin details panel today.
- **The switch.** `Canvas | Clusters` sits in the Browse toolbar and the choice is
  remembered. The selection survives a switch; the place does not.

## Conflicts with what exists

| Where they meet | The conflict | Proposed answer |
|---|---|---|
| **A click on the Canvas selects; a click here opens** | The same gesture means two things in two views of one page. | Open on click, select by the box. The Canvas has zoom for going deeper; here the click is the only natural "go in". |
| **Three hierarchies over one set of vectors** | The coverage atlas, Toponymy's topics and this tree will disagree about the same dataset. | Accept it for the atlas, which users never see. For text datasets, build the topics from this tree's groups, so the Canvas signposts and the groups agree. |
| **Toponymy is off for images, and optional** | Signposts are gated on text and on the library being installed. | Use only its clusterer, behind a new gate that needs neither text nor a name. Without the library, Clusters says it is unavailable; the Canvas is untouched. |
| **Browse prep gets slower** | One more UMAP fit in the build that the ingest stage, the Browse button and subset maps all share (`fit_and_install_layout`). | Fit the tree after the map is saved, as the similarity order is, so the Canvas opens as fast as today. Clusters shows a progress bar if opened early. |
| **Browse over part of a dataset** | Tune positives and Find results lay out a temporary subset. A tree of the whole dataset is the wrong tree for them. | Fit one for the subset, in memory only. |
| **Verify in Tune's Browse removes items** | The map drops them without a refit. | The tree does the same: shrink the slices, recount, and drop a group left empty. |
| **Items added or deleted later** | Node numbers and member lists go stale. | Stamp the tree with an id; a request against an old one answers 409 and the view reloads, as the People view does. Deletions prune, additions refit. |
| **"In view" actions** | Ctrl-A, the marquee, the minimap, the legend, zoom and signposts all assume a map. | Hide the map-only ones in Clusters. Ctrl-A selects the open group, Other included. |
| **`browse-view` is already near 2,000 lines** | It mixes the page (panels, selection, audio, verify) with the canvas. Its styles use 6.2 kB of the 8 kB the build allows. | Split the canvas half into its own component first, with no visible change. Then add the cluster view beside it. |
| **Text has no thumbnails** | A grid of blank tiles says nothing. | Rows of opening lines in place of a grid, plus the topic name where there is one. |
| **Face datasets already have People** | On faces, small groups are roughly people. | Keep both. People is the calibrated answer; Clusters also shows groups larger than one person. |
| **Screenshots, guide, hints** | The Browse toolbar changes in every shot of it, and the guide describes one view. | Queue the reshoots, add one new shot, one guide section and one hint. |

Blurring, hover preview, audio on hover, the details panel and the selection
panel carry over: all of them work on item ids, not on map positions.

## Questions to settle first

1. **May a 5-D reduction help find the groups?** Proposed: yes, with membership
   settled in 768-d.
2. **What is inside Other?** Proposed: a flat grid, look-alikes together. In the
   test tree the largest Other held 85 items.
3. **What does clicking a group do?** Proposed: open it.
4. **Where does the switch appear first?** Proposed: Dashboard Browse, then Find
   results and Tune.

## Open work

In the order they unblock each other.

<!-- item-sep -->

- **Build, store and serve the cluster tree** — a new `cluster_tree` module in
  `vtscore/projection/`: the 5-D reduction, the layered clusters, the 768-d
  neighbour vote, thumbnails picked bottom-up, one permutation plus node slices.
  Kept with the dataset, fitted after the map in `fit_and_install_layout`, and
  served by routes for one node (its groups, its Other, counts, thumbnail ids)
  and for a page of its members. Tests hold the guarantees above on synthetic
  vectors, including a dataset with no clusters.
  *Recommended Claude model: Opus. A tree that is subtly wrong still looks right.*

<!-- item-sep -->

- **Split the canvas out of `browse-view`** — the page keeps the panels,
  selection, audio and verify; the canvas, its toolbar, minimap and legend move
  into their own component. No visible change.
  *Recommended Claude model: Opus. Regression-prone.*

<!-- item-sep -->

- **The Clusters view** — the switch, path, group cards, pinned Other, flat
  grids and keys, on the split above, for every media type with thumbnails.
  Brings the guide section, the hint, the new screenshot and the reshoot queue
  entry. *Recommended Claude model: Sonnet, once the first two have landed.*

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

- **Clusters over Find results and Tune positives** — the subset tree, and
  pruning it when Verify removes items. *Recommended Claude model: Sonnet.*

<!-- item-sep -->

- **Text groups** — opening lines in place of thumbnails, and topics built from
  this tree so its names and the Canvas signposts agree.
  *Recommended Claude model: Opus for the topics, Sonnet for the cards.*

<!-- item-sep -->
