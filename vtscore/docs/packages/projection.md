# `vtscore.projection`

The Flask-free backend of **VTSBrowse**, the browse canvas: take a
dataset's `(N, d)` embedding matrix, reduce it to a frozen 2-D layout,
aggregate that layout into a multi-resolution tile pyramid the canvas
streams while panning and zooming, and letter the map with named
regions.

Nothing here is interactive. The package computes structures; only the
HTTP endpoints that serve them live outside it (in the host app). The
package root re-exports the pure-NumPy stages (`fit_projection`,
`Projection`, `build_pyramid`, the pyramid types, the label types,
`compact_layout`, `snap_to_grid`, the binning helpers and the params resolver);
`store` and `service` are **not** re-exported because they pull in the
dataset registry and job runners - import them by submodule.

Related docs: [`embedding.md`](embedding.md) for the matrix this
consumes; [`state.md`](state.md) for the `DatasetContext` fields that
cache a projection and its pyramids; [`concurrency.md`](concurrency.md)
for the background-job runner the builds ride on.

## Contents

**The two stages**

| Module | Concern |
|--------|---------|
| `vtscore/projection/umap_projection.py` | Stage 1 - `fit_projection`, the `Projection` dataclass, `remove_ids` |
| `vtscore/projection/compaction.py` | Stage 1.5 - `compact_layout`, slide clusters together to close the empty oceans |
| `vtscore/projection/gridsnap.py` | Stage 1.5 - `snap_to_grid`, compress a layout onto a grid of bins, one item per cell (ShuffleSnap); the Compress levels (`COMPRESS_LEVELS`, `compress_room`); `grid_base_radius` |
| `vtscore/projection/pyramid.py` | Stage 2 - `build_pyramid`, `Pyramid` / `Tile` / `HexCell` / `LevelMeta`, `rebin_like`, `tile_member_ids` |
| `vtscore/projection/hexbin.py` | Vectorised d3-style hexagonal binning (no d3 dependency): `hexbin_assign(points, radius)` -> per-point `(q, r)` cells, `hex_center(q, r, radius)` |
| `vtscore/projection/squarebin.py` | Vectorised square-grid binning, same shape: `squarebin_assign`, `square_center` |
| `vtscore/projection/persistence.py` | Serialisation helpers shared with the ZIP container |
| `vtscore/projection/params.py` | `resolve_projection_params` / `ProjectionParams` / `projection_embedder_for` - the one resolver for the knobs a layout is fit under |

**The lifecycle** - what turns those stages into a browsable map.

| Module | Concern |
|--------|---------|
| `vtscore/projection/store.py` | Where a layout lives on disk: `pkl_path_for`, `persist_projection`, `load_persisted_layout`, and the `projection_params_match` freshness guard |
| `vtscore/projection/service.py` | The state machine: `build_layout`, `fit_and_install_layout`, the subset fit and cull, `prep_subset_layout` (that subset fit started ahead of a Browse the user is likely to ask for, only on an otherwise idle server), and the meta / labels / tile payloads |
| `vtscore/projection/similarity_order.py` | The 1-D order a Face dataset's example picker lists it in (look-alikes together): `fit_similarity_order`, `ordered_ids`, and `similarity_order_for`, which serves it from the context, else the container, else a fit it persists (#5465) |
| `vtscore/projection/cluster_tree.py` | A dataset as a tree of groups: `fit_cluster_tree`, the `ClusterTree` / `ClusterNode` types - see [The tree of groups](#the-tree-of-groups) |
| `vtscore/projection/cluster_service.py` | Its lifecycle: `ensure_cluster_tree` (fit after a layout), `cluster_tree_for` (what is served, never a fit), `request_cluster_tree` (what a view polls) |

**Signposts** - the "street sign" naming layer.

| Module | Concern |
|--------|---------|
| `vtscore/projection/labels.py` | The data contract: `RegionLabel`, `RegionLabelSet`, `make_label_set` |
| `vtscore/projection/signpost_prep.py` | `prep_signposts`, the one entry point every build path calls: texts → fit → cache |
| `vtscore/projection/signpost_texts.py` | The `object_to_text` layer: one cached text per media, provider per media type |
| `vtscore/projection/signpost_captioners.py` | The generative text tier (image VLM, audio captioner) |
| `vtscore/projection/signpost_build.py` | Fit Toponymy over a frozen layout and flatten its topic tree into labels |
| `vtscore/projection/signpost_namers.py` | Which namer the fit uses (keyphrases, or a configured LLM) and the guard that ends a failing LLM fit |
| `vtscore/projection/demo_signposts.py` | Ground-truth signposts read from a dataset's hierarchical `category` |
| `vtscore/projection/signpost_serve.py` | The read side: which set to letter a layout with, and the background self-heal of a stale one |

`vtscore/projection/assets/` holds the zero-shot tag vocabularies
(`audioset527_labels.txt`, `openimages600_labels.txt`).

---

## Stage 1: `fit_projection`

```python
def fit_projection(
    matrix: np.ndarray,          # (N, d), from get_embedding_matrix
    ids: list[int],              # ids[i] labels row i
    *,
    n_neighbors: int = PROJECTION_N_NEIGHBORS,
    min_dist: float = PROJECTION_MIN_DIST,
    min_n_for_umap: int = 10,
    random_state: int | None = None,
    compact: bool = PROJECTION_COMPACT_DEFAULT,   # False
    on_progress: ProgressCallback | None = None,
) -> Projection: ...
```

The signature defaults (`PROJECTION_N_NEIGHBORS = 15`,
`PROJECTION_MIN_DIST = 0.1`, from [`vtscore.config`](config.md)) know
nothing about the dataset's embedder or the operator's settings.
Production callers resolve the knobs with
`vtscore/projection/params.py::resolve_projection_params(ctx)`, which
applies, in order: an explicit settings override
(`get_setting("projection_n_neighbors")` / `get_setting("projection_min_dist")`, counted only when it
differs from the global default), the per-embedder
tuned default (`PROJECTION_DEFAULTS_BY_EMBEDDER`), then the global
default. Every knob is stamped onto the returned `Projection`.

UMAP runs with the plain `"euclidean"` metric and no per-fit
normalisation. That is correct rather than sloppy: embeddings are
L2-normalised at ingest (see [`embedding.md`](embedding.md#normalisation)),
so Euclidean distance on the unit sphere is monotonic in cosine
distance.

**The fit is unseeded by default** (`random_state=None`), which keeps
UMAP's numba parallelism on. That is only safe because a projection is
computed exactly once per dataset and then frozen and persisted - it
never re-runs, so its non-reproducibility never surfaces. Pass an int
for a reproducible fit, at the cost of parallelism; tests do. The app
does only when `VTSEARCH_PROJECTION_SEED` is set
(`PROJECTION_SEED` in [`vtscore.config`](config.md)), which
`resolve_projection_params` hands every fit; the user-docs screenshot
harness sets it so the Browse shots frame the same map on every refresh.
The signposts' own clustering UMAP (`signpost_build._clusterable_vectors`)
is fit under the seed stamped on the layout it labels, so a seeded map gets
the same signs too.

Small datasets can't support a neighbour graph (UMAP needs
`n_neighbors < N`), so `n_neighbors` is clamped to `N - 1`, and below
`min_n_for_umap` points the layout falls back to a deterministic PCA-2
- or a trivial layout for `N ≤ 2` (or 1-D embeddings) - rather than
failing.

`umap` is imported lazily, so importing this package never pays numba's
JIT until an actual fit runs.

### `Projection`

| Field | Description |
|-------|-------------|
| `projection_id` | Minted at the one-time fit; tiles derived from this layout are cached against it |
| `ids` / `coords` | `coords[i]` is the 2-D point for media id `ids[i]`; `(N, 2)` float32 |
| `method` | `"umap"`, `"pca"`, or `"trivial"` |
| `n_neighbors` / `min_dist` / `compact` | The knobs this layout was fit under, stamped so a persisted projection can be invalidated when the settings change (`vtscore/projection/store.py::projection_params_match`). `None` on the fallbacks and on legacy containers |
| `grid` / `grid_room` | The bin lattice `snap_to_grid` compressed the layout onto (`"square"` or `"hex"`) and that grid's room in cells per item (`1.0` solid, `1.4` for `"mostly"`), or `None` for a layout left where UMAP put it. The room is checked against the `projection_compress` level by the freshness guard, and `grid` is read by `build_pyramid` to line its bins up with the grid |
| `random_state` | The seed the UMAP fit ran under; `None` when unseeded, on the fallbacks, and on legacy containers. Checked only when a seed is asked for: a seeded process refits a layout persisted under any other seed, while an unseeded one serves any layout |
| `bounds` (property) | `(xmin, ymin, xmax, ymax)`, zeros when empty |

`remove_ids(projection, remove)` returns a new `Projection` without
those ids - it does not re-fit, so the surviving points keep their exact
positions. That is what the Find→Browse flow uses when the user removes
false positives: the layout stays put and the viewport is preserved.

## Stage 1.5: compaction

UMAP leaves wide empty gaps between islands, so a zoom-to-fit on the raw
layout is mostly dead water. `compact_layout` clusters the points and
slides each cluster together **as a rigid body**, preserving its
internal shape exactly - only the between-cluster gaps shrink.

It is **off by default** (`PROJECTION_COMPACT_DEFAULT = False`, measured
as a consistent loss) and, when enabled, only runs on the UMAP path; the
PCA and trivial fallbacks are too small to be worth packing.

### Compress: snap onto a grid

`snap_to_grid(coords, shape, *, room=1.0)` (`vtscore/projection/gridsnap.py`)
goes further than compaction: it moves every item to its own cell of a
grid with about `room · N` cells, its proportions matched to the layout's,
choosing the assignment that moves the items least (total squared
displacement). The large-scale arrangement survives because each item
lands near where UMAP put it. At `room=1` the grid has exactly `N` cells
and the map fills its frame with no oceans at all; above 1 the grid is a
full rectangle and the spare cells stay empty wherever the items moving
least leaves them, which is mostly in the oceans, so thin seams survive
between clusters and every item moves less. The assignment is solved by
[ShuffleSnap](https://arxiv.org/abs/2612.06808) (the `shufflesnap`
package, imported lazily): exact small assignments in strided windows,
coarse strides first, within a fraction of a percent of the optimum on
real UMAP embeddings and seconds at 10^5 points.

`fit_projection(..., compress=level, grid_shape=...)` applies it after
UMAP (and after compaction, when both are on), on the UMAP path only,
and stamps `grid` and `grid_room` on the `Projection`. The level is one
of `COMPRESS_LEVELS`: `"fully"` (room 1), `"mostly"` (room 1.4) or
`"off"`; `compress_room(level)` gives the room and raises on any other
name. `resolve_projection_params` reads `compress` from
`get_setting("projection_compress")`, `"off"` by default
(`PROJECTION_COMPRESS_DEFAULT`) and whenever the setting names no level:
it is unscored against the Part 1 sweep's metrics, and the price is that
every item shifts a little off its UMAP position and, at `"fully"`,
clusters UMAP kept apart end up touching.

**The grid is built in the geometry of the bins** the layout will be
tiled with (`grid_shape` is the dataset's bin shape), because a grid
that doesn't line up with the bins aliases against them: stripes of
empty bins at the deepest zoom, a density moiré above it. `"square"`
puts items at unit-cell centres; `"hex"` puts them on the hex lattice of
column spacing 1, nudged a hair off centre so ties at coarser bins'
edges break the same way everywhere. `build_pyramid` recognises a
projection whose `grid` matches its `bin_shape` and sizes level 0 with
`grid_base_radius`, a power-of-two multiple of the one-cell radius, so
the deepest level holds one item per bin and every interior bin above it
holds `4^k` (at most `4^k` on a grid with room, where some cells are
empty).

## Stage 2: `build_pyramid`

The canvas can't stream `N` individual points, so the layout is
aggregated into cells, at several zoom levels, grouped into tiles.

| Type | What it is |
|------|-----------|
| `HexCell` | One aggregated cell at one level: lattice keys `(q, r)`, centre `(cx, cy)`, `count` (density), and `rep_id` |
| `Tile` | The non-empty cells inside one `(level, tx, ty)` spatial cell - the unit the tile endpoint serves |
| `LevelMeta` | Per-level sizing: `level`, `radius`, `n_cells` |
| `Pyramid` | The whole thing: `projection_id`, `bounds`, `base_radius`, `tile_span`, `point_count`, `levels`, `tiles`, `bin_shape` |

`rep_id` is the media the canvas draws for that cell: at the deepest
level it is the clip nearest the cell centroid, and coarser levels
inherit a finer level's representative rather than picking a new one, so
a thumbnail doesn't change identity as you zoom out.

Useful methods: `level_radius(level)` (`base_radius / 2**level`),
`get_tile(level, tx, ty)`, `meta()` (the JSON summary the meta endpoint
returns). `max_useful_levels(point_count)` caps how deep it is worth
going. `tile_member_ids(...)` resolves which ids sit in a cell, backed
by a lazily-filled, process-scoped membership cache that is excluded
from equality and never persisted - the frozen coords re-imply it.

### Hex or square?

`BIN_SHAPES` is `("hex", "square")` (`DEFAULT_BIN_SHAPE = "hex"`), and
the choice is **per media type, not a user setting**:
`bin_shape_for_media_type(t)` returns `"square"` when
`MediaType.has_thumbnail` is true (image, video, document, face, and audio
via its waveform PNG) and `"hex"` otherwise (text, or an unknown type). A
square grid tiles thumbnails without gaps; a hex lattice packs abstract
density better.

`rebin_like(projection, template, *, preserve_reps=True)` builds a
pyramid for a new projection using an existing one's geometry, so two
layouts stay comparable.

---

## Signposts

The naming layer that letters the map - "continents" at level 0, then
"countries", then "states". The canvas shows each sign only while the
zoom is near its level.

`RegionLabel` is the whole contract: a `text` anchored at `(x, y)` in
projection space, tagged with the pyramid `level` it belongs to (which
may be **fractional** - the canvas interpolates visibility on a
continuous axis), plus a `score` used as the de-clutter tiebreak and a
`source` naming which namer produced it. A `RegionLabelSet` carries the
`projection_id` it was fit against, so a set can never be served over a
layout it doesn't belong to; a stale set is inert, never wrong.

Signs are **derived text**: names, 2-D anchors, scalar scores. No
keyphrase vectors or model state persist - the topic model and the
clusterable UMAP are dropped on the floor at the end of the build.

### The pipeline, and why it splits where it does

`signpost_prep.prep_signposts` is the single entry point, called by the ingest
projection stage, by the lazy Browse build, by the Find→Browse
subset build, and by `signpost_serve`'s background self-heal of a stale
set. It splits the work by cost profile:

- **Per-media texts** are the only full-corpus model cost - Toponymy's
  contrastive keyphrase mining reads *every* object's text, not just the
  exemplars it shows the LLM - and they are clustering-independent. So
  they are computed once and **cached on the media dicts**, which means
  a text computed at ingest persists inside the dataset pickle and every
  later browse or subset re-fit reuses it (fields `signpost_text`,
  `signpost_text_source`, `signpost_text_kind`). A text computed later,
  by a lazy Browse build, a subset build or a relabel, is written into the
  container's `signpost_texts.json` entry, which loading folds back into
  the medias, so the next process reuses it too. Cached strings are
  derived text, which the
  [no-persisted-vectors rule](../architecture.md#the-no-persisted-vectors-rule)
  allows.
- **Clustering and naming** are layout-scoped and cheap (a ~5-D UMAP
  plus the fit), so they re-run fresh per layout, full or subset.

That is also why a Find→Browse subset **re-fits** its signs rather than
filtering the dataset-level ones: contrastive keyphrases recompute
against the subset's own siblings, which measured better than filtering -
and it stays interactive because the expensive half is
already cached.

### Text providers

Providers are registered per media type
(`signpost_texts.register_signpost_text_provider` /
`register_signpost_captioner`). Text media use their own content. The
zero-shot tier matches each media against a fixed vocabulary by cosine:
CLAP against AudioSet-527 for audio, SigLIP against OpenImages-600 for
images, top-5 each; an operator can replace a type's vocabulary through
the server-tier `browse_signpost_vocab` setting. The
generative tier (`signpost_captioners`) instead produces free text -
`Qwen/Qwen2.5-VL-3B-Instruct` for images,
`MU-NLPC/whisper-small-audio-captioning` for audio - and is **opt-in per
media type** through the `browse_signpost_captioner` setting. A captioner always wraps the tag
provider as a fallback, so a failed model download or a per-item decode
failure degrades to tags rather than leaving the map blank.

**Image signposts are switched off.** `signpost_texts.signposts_enabled`
answers `False` for `image`, so `provider_for("image")` is `None` whatever is
registered or opted into, and `signpost_serve.label_set_for` serves no set
over an image layout: not one built by an earlier run, not one persisted in the
container, not one derived from category paths. A build over a media type with
no provider walks two phases, not three. The image providers stay registered,
so reviving them is a matter of emptying `_SIGNPOSTS_OFF`.

Because the text is per media and already paid for, it is also shown:
`signpost_metadata_entry` hands it to the media type's
`display_metadata`, titled by kind ("AI Caption" / "AI Tags") so it
reads as machine-generated rather than curated truth.

### Two vector spaces, deliberately

`signpost_build` feeds Toponymy two matrices that are allowed to differ:

- **`clusterable_vectors`** - a dedicated ~5-D cosine UMAP of the
  **score** embedder's matrix, the same space the frozen 2-D layout was
  fit in, so a named cluster is a compact region *on the map*. A cluster
  scattered across the layout would put its anchor in the noise.
- **`embedding_vectors`** - the **text-capable** embedder's matrix, the
  space keyphrase strings embed into, so the keyphrase↔cluster alignment
  means something.

For a single cross-modal embedder (CLAP, SigLIP) both are the same
matrix - the configuration the signpost studies validated.

### Degradation, and the one case that isn't silent

Everything is best-effort: a missing prerequisite returns `None` and the
map stays unlettered. The prerequisites are not equal, though. A missing
text-capable embedder, or a media type with no provider, is a routine
data-dependent skip and stays silent. A missing `toponymy` install is
**not**: `scripts/install.sh` installs it unconditionally, so its
absence means a broken environment. Build paths therefore gate on
`signpost_build.require_signposting()`, which logs a one-time error,
while the serve and signature paths use the quiet
`signposting_available()` probe, since `None` there is expected on every
poll.

### What the fit swallows, and where it says so

Toponymy narrates naming hiccups through `warnings.warn`, one per topic,
which floods a CLI run. `_fit_topic_layers` therefore suppresses
toponymy-origin warnings for the duration of the fit - but **counts**
them rather than discarding them, and logs one line when the fit
returns: the suppressed count with a per-message breakdown, how many
topics fell back to the literal name `"unnamed"`, and how many
duplicate-name disambiguation passes ran. The line is `debug` on a clean
fit and `warning` as soon as either count is non-zero.

The count is the only signal a broken prompt parse would ever give. The
namer built by `make_keyphrase_namer` reads Toponymy's own prompt layouts
with two regexes, so
a library bump can invalidate them silently; when it does, the naming
retry path burns three `wait_random_exponential(4, 10)` sleeps per
colliding cluster and says nothing. Warnings from other modules are
forwarded untouched.

### Naming with an LLM, and falling back

The default namer, `make_keyphrase_namer`, never calls a model: each name
is built from the keyphrases Toponymy hands it. The `signpost_labeler`
knob (`"keyphrase"` or `"llm"`) can switch the fit to one of Toponymy's
own LLM namers (`OpenAINamer`, `OllamaNamer`, `HuggingFaceNamer`), chosen
by `signpost_llm_provider` and set up by `signpost_llm_model` and
`signpost_llm_base_url`; the key comes from the `VTSEARCH_LLM_API_KEY`
environment variable, never a setting. `signpost_namers.build_llm_for_fit`
builds it once per process, with an English-only, six-words-or-fewer
prompt, and checks it answers before the fit starts.

The order is **llm → keyphrase → none**, and no step fails the build:

- An LLM that is not set up, has no client package, needs a key it lacks
  or does not answer the check is skipped, with one warning per process,
  and the fit names with keyphrases.
- During the fit `guard_llm_namer` wraps it. A failed call or an answer
  Toponymy cannot parse goes back to Toponymy's own retries, but is
  counted: four in a row, or one error the namer calls fatal (a rejected
  key), raises `LlmNamerTripped`, which Toponymy does not retry.
  `signpost_build` catches it and refits the layers with keyphrases, so a
  dead endpoint costs one fit, not one timeout per topic.
- Without Toponymy at all, the map stays unlettered (see above).

Each label's `source` names the namer that actually ran, and
`RegionLabelSet.labeler` reads it back. The persisted
`labeler_signature` starts with that namer (`keyphrase`, or
`llm:<provider>:<model>:v<prompt version>`), so changing the knobs
relabels a stored set once, in the background, and a set that fell back
to keyphrases is tried with the LLM again in the next process. The
projection meta reports `labeler` and `available_labelers`
(`signpost_serve.labeler_meta`).

### Demo signposts

`demo_signposts` is the deliberate cheat: instead of clustering,
keyphrases and an LLM, it reads each media's hierarchical `category` - a
`/`-separated path like `"Europe/France/Île-de-France/Paris"` - and
letters the map straight from those ground-truth labels. Each distinct
path prefix becomes one named region (`"Europe"` at depth 0,
`"Europe/France"` at depth 1, …), anchored at the medoid of its
members' points.

It exists so the sign *display* - zoom-band fading, multi-level
hand-off, de-cluttering - can be exercised end to end without the heavy
naming pipeline, and so a demo dataset shipping a path-encoded taxonomy
lights up the moment it is browsed (an image dataset excepted: its signposts
are off).

---

## The tree of groups

`cluster_tree.py` reads a dataset as a tree instead of a map (#5850): the root
holds a handful of groups, each group the groups inside it, and every split has
an **Other**, the items in none of its sub-groups. It needs no text and no
labels, so it works for any media type.

```python
from vtscore.projection.cluster_tree import fit_cluster_tree

tree = fit_cluster_tree(matrix, ids, order=similarity_order, embedder="siglip")
for group in tree.nodes[0].children:              # largest first
    tree.nodes[group].count, tree.nodes[group].reps
tree.other_count(0), tree.ungrouped_ids(0)        # in none of them
tree.member_ids(group)                            # in 1-D order when given one
```

**The shape.** One permutation of the ids, plus nodes that each own a
contiguous slice of it. Sub-groups are consecutive sub-slices and Other is the
rest, so every split adds up by construction. `restricted_to(live_ids)` drops
removed items without a fit: node ids and `tree_id` hold and the counts drop.

**The fit.**

1. Reduce to 5-D with a cosine UMAP and run Toponymy's
   `build_raw_cluster_layers` there. A group holds at least
   `max(10, n / 300)` items.
2. Nest the layers, coarse to fine. A layer of two or three clusters opens the
   tree only when at most 1% of its items' full-space neighbours are in another
   cluster: the clusterer can cut any cloud in two, but a clean cut is real.
3. Let the full space decide who belongs. A left-out item joins a sub-group when
   more than half of its 15 nearest neighbours by cosine are in it. The search
   compares every pair on a GPU, or on a CPU up to 50,000 items; above that it
   is UMAP's approximate one.
4. Pick up to 48 representatives per group. A group with sub-groups takes
   theirs, in proportion to size.

Fewer than 20 items, or no clusters found, gives a tree with only a root.
Without `toponymy` installed the fit raises `ClusteringUnavailable`
(`require_clusterer(n)` is the check on its own).

**Why this method.** Five were tried on 5,000 COCO photos (val2017, SigLIP
vectors, a minimum group of 17). "First screen" is the share of the dataset in
no group at the top; "anywhere" is the share whose path ends in some Other.

| Method | Groups, first screen | Other, first screen | Other, anywhere | Mean steps to an item's last stop |
|---|---|---|---|---|
| The coverage atlas (k-means, 3-way) | 3 | none | none | 5.9 |
| k-means in the full space, misfits to Other | 8 | 12% | 38% | 2.2 |
| Density clusters in the full space | 8 | 65% | 77% | 0.6 |
| Density clusters on a 5-D reduction | 17 | 4% | 32% | 2.5 |
| **Same, then the full-space neighbours decide who belongs** | 17 | **1.5%** | **23%** | 2.7 |

Density clustering needs dense spots, and distances in 768-d are too even to
have them. K-means cuts space into as many pieces as it is told to, whether or
not the data has them. Two more seeds gave 16 and 18 groups, with 1.6% and 1.5%
in Other on the first screen. That is one dataset, one embedder and one size.

**The lifecycle** (`cluster_service.py`). `fit_and_install_layout` fits the tree
last, once the layout is cached and saved, and best-effort: a failed fit is
logged and the layout stands. A whole dataset's tree is kept in the container
and a subset's in memory only. `request_cluster_tree(ctx)` answers `ready` (with
the tree), `building` (the job and its progress, starting one if nothing is
running), `error` (once, then the next ask starts over) or `unavailable`.

---

## Persistence

`persistence.py` holds the serialisation helpers only; the ZIP container
module (`vtscore.datasets.container`) does the actual writing; `store.py`
resolves which container a dataset writes to (`pkl_path_for`), writes and
removes layouts (`persist_projection`, `remove_persisted_projections`),
and judges whether what is already stored is still fresh
(`load_persisted_layout`, `load_any_persisted_layout`,
`projection_params_match`).

The 1-D similarity order (`similarity_order.py`) is stored the same way, as
the container's `similarity_order.json`: media ids only, served while it
still names every current item (ids removed since are skipped) and re-fit
once it misses one. So is the [tree of groups](#the-tree-of-groups), as
`cluster_tree.json`: ids and positions, no vectors, served on the same terms and
only for the embedder and method it was fit with.

Signpost texts computed after the dataset pickle was written go in the
container's `signpost_texts.json` (`container.append_signpost_texts`):
each item's text fields and `md5`, keyed by media id. `read_container`
folds the entry into the medias, skipping an id the pickle lacks or whose
`md5` differs. Rewriting the pickle writes a fresh container without the
entry, so the entry is always the newer copy and wins.

Storing a projection and its pyramid **is** a carve-out from the
[no-persisted-vectors rule](../architecture.md#the-no-persisted-vectors-rule),
and a narrow one: what gets written is the
2-D layout and the aggregated cells, not the `(N, d)` embeddings they
were derived from. The projection is frozen at ingest precisely so it
never re-runs; that is what makes the unseeded fit acceptable, and it is
why `projection_id` exists as a cache key for every tile derived from
it.

---

## Cross-references

- [`embedding.md`](embedding.md) - `get_embedding_matrix` produces the
  input, and `l2_normalize` is why the euclidean metric is correct.
- [`state.md`](state.md) - `DatasetContext._projection` / `_pyramids` /
  `_region_labels` and their subset twins, which `service.py` is the one
  place that drives.
- [`datasets.md`](datasets.md) - the ingest projection stage, and the
  container format that persists the result.
