# `vtscore.datasets`

Dataset ingestion: what gets loaded into memory, where it came from, and
how it gets persisted. Everything that converts external bytes (a folder of
WAVs, an HTTP archive, a `.pkl` snapshot, a demo download) into the
in-memory media dict that the rest of `vtscore` operates on lives here.
The package owns three things: the domain objects (`Origin`, `LabeledElement`,
`LabelSet`), the loaders / exporter that move data in and out of memory,
and the auto-discovered registries of importers and media sources that
plug new bytes-providers into the system.

## Contents

The largest package in the library. Every module, grouped by role.

**Domain objects and provenance**

| Module | Concern |
|--------|---------|
| `vtscore/datasets/origin.py` | `Origin` - importer name + the params that reproduce one element |
| `vtscore/datasets/labelset.py` | `LabeledElement`, `LabelSet`, `element_key`, `labelset_for_export`, `label_entry_for_export`, `elements_for_media`; the scored-media hit dict (`build_media_hit`, `hit_custom_metadata`) |
| `vtscore/datasets/metadata.py` | Per-media metadata extraction |
| `vtscore/datasets/file_types.py` | Best-effort file-type labelling for media dicts |
| `vtscore/datasets/config.py` | Dataset configurations, built from the media-type registry |
| `vtscore/datasets/demo_counts.py` | Exact demo-dataset media counts, measured once and written down |
| `vtscore/datasets/source_item.py` | Find a converter output's source item (a face's photo) in the sibling dataset of the same multi-dataset import |
| `vtscore/datasets/source_groups.py` | Group a ranking of converter outputs by source item (faces by photo), each group scored as its best member |
| `vtscore/datasets/people.py` | A Face dataset's people: its faces merged into people at the face ball's floor (`fit_people`, `PeoplePartition`), stored in the container and cached on the context; `request_people` is what a view polls - see [People](#people) |
| `vtscore/datasets/co_occurrence.py` | The photo index: which faces of a dataset were cut from one photo, read off each face's own converter refs (no sibling needed), and which groups of faces (people) share photos |
| `vtscore/datasets/blur_rules.py` | Blur rules: which ingest metadata fields mark an image as worth blurring. `partition_blur_rules` keeps the well-formed `{field, op, value}` rules and names each malformed one's problem; `matches_blur_rules(rules, custom_metadata)` is whether any rule matches a media's raw `custom_metadata` (lenient field matching and value coercion; a missing field or an incomparable value never matches) |
| `vtscore/datasets/blur_state.py` | Per-dataset blur state: an item's override if a user set one, else the blur rules (`effective_blurred`). `set_blur_override` records one on the context and queues its `<stem>.blur.json` sidecar; `blurred_ids(ctx, rules)` is the cached set of blurred ids; `read_blur_overrides` / `flush_blur_writes` read and land the sidecar |
| `vtscore/datasets/vote_provenance.py` | Vocabulary + validation for a vote's surfacing provenance, stored in `LabeledElement.metadata` (recorded and round-tripped, less its rank and score on export; nothing acts on it yet) |

**Loading and persistence**

| Module | Concern |
|--------|---------|
| `vtscore/datasets/loader.py` | `export_dataset_to_file` and the loader re-export façade |
| `vtscore/datasets/loader_common.py` | Helpers shared by the three loader modules (leaf; no cycles) |
| `vtscore/datasets/loader_folder.py` | Folder loaders (whole and chunked, and the deferred chunk walk) |
| `vtscore/datasets/chunks.py` | `DeferredChunk`, a chunk walked but not built (a resumed CLI run's skip) |
| `vtscore/datasets/loader_pickle.py` | Pickle loaders (whole and chunked) |
| `vtscore/datasets/loader_demo.py` | Demo-dataset loader |
| `vtscore/datasets/load_pipeline.py` | Load entry points: an importer's form values in, a background load out; chunking (`consume_chunks_into`, `auto_chunk_size`) |
| `vtscore/datasets/load_workers.py` | What every load flow shares: the download / embed gates and their controller, the task harness, field parsers, failure handling |
| `vtscore/datasets/load_origin.py` | The single-dataset load: the importer under the gates, then every post-import stage |
| `vtscore/datasets/load_staging.py` | The combine flow's staging import, saved to a temporary pkl under `STAGING_DIR` |
| `vtscore/datasets/load_multi.py` | Multi-dataset imports: one importer run fanned out into one dataset per `OutputSpec` |
| `vtscore/datasets/import_event.py` | `DatasetImported`, the frozen event a finished import hands its `on_finished` callback |
| `vtscore/datasets/stages/` | The post-import stages the pipeline runs - see below |
| `vtscore/datasets/container.py` | ZIP-based dataset container format |
| `vtscore/datasets/registry.py` | Persistent on-disk registry of `.pkl` datasets |
| `vtscore/datasets/ingest.py` / `ingest_task.py` | Re-run origins to ingest missing medias, foreground and background |
| `vtscore/datasets/split.py` | Deterministic category-stratified splits for evaluation |

**Bytes providers**

| Module | Concern |
|--------|---------|
| `vtscore/datasets/importers/` | Dataset-importer registry, ABCs (`base/`, including `OutputSpec` in `base/outputs.py` and default dataset naming in `base/naming.py`), the picker tabs (`tabs.py`), a dataset origin as the rows a Stats window shows (`origin_rows.py`), and the built-in importers |
| `vtscore/datasets/sources/` | `MediaSource` registry and the built-in low-level media sources |
| `vtscore/datasets/downloader/` | Demo-dataset downloaders, per media type |
| `vtscore/datasets/archive.py` | Extract zip/tar/rar archives and load their media |
| `vtscore/datasets/archive_stream.py` | Stream one member out of a tar/zip **without** extracting |

**Load-time transforms and helpers**

| Module | Concern |
|--------|---------|
| `vtscore/datasets/clipper_chain.py` | Ordered converter / clipper / cleaner steps applied at load |
| `vtscore/datasets/media_type_detection.py` | Sample a folder and guess which media type dominates |
| `vtscore/datasets/pdf.py` | PDF page rendering |
| `vtscore/datasets/thumbnail_warm.py` | Background thumbnail warm-up for archive-member datasets |

### `vtscore/datasets/stages/`

The post-import pipeline, one module per stage, run in this order:

| Module | Stage |
|--------|-------|
| `clipper.py` | Clipper / converter chain, plus per-clip MD5 + embedding fixup |
| `embedding.py` | Embed items the importer left unembedded |
| `finalize.py` | Drop failed embeds, collapse duplicates, build the coverage atlas |
| `projection.py` | Optional 2-D UMAP projection build + persist (with the [tree of groups](projection.md#the-tree-of-groups)); a Face dataset's 1-D similarity order and its [people](#people) |
| `registry.py` | Save to the dataset registry, migrate the context id |

`_common.py` holds shared constants and helpers; `_load_profiler.py` and
`_load_cost_model.py` are the env-gated per-phase timing recorder
(`VTSEARCH_PROFILE_LOAD`) and the affine cost coefficients fit from its
measurements, which pace the load's progress bar (an import publishes no
remaining-time estimate).

---

## What you load into

Every loader populates a single dict, conventionally bound to the name
`medias`, keyed by sequential integer IDs starting at 1. Each value is a
plain `dict[str, Any]` (there is no `Media` dataclass) with the shape
below. The same shape round-trips through `export_dataset_to_file` /
`load_dataset_from_pickle`. See also
[`concepts.md`](../concepts.md) for media items, origins and labelsets.

| Key                  | Type                          | Notes                                                                                  |
|----------------------|-------------------------------|----------------------------------------------------------------------------------------|
| `id`                 | `int`                         | Sequential media ID, same as the dict key.                                             |
| `media_type`         | `str`                         | Media type id: `"audio"`, `"image"`, `"text"`, `"video"`, `"document"`, `"face"`.       |
| `embedder`           | `str`                         | Name of the registered `MediaEmbedder` that produced the **primary** vector.           |
| `md5`                | `str`                         | Hex digest of the **source bytes**. See "MD5" gotcha.                                  |
| `embeddings`         | `dict[str, np.ndarray]`       | `embedder_name -> vector`. One media can carry a vector per bound embedder; read it through `vtscore.embedding.media_vectors`. Empty until the embed stage runs (loaders don't embed). Pickled as contiguous `float32` arrays. |
| `filename`           | `str`                         | Basename of the source file, e.g. `"clip_123.wav"`.                                    |
| `category`           | `str`                         | Category derived from the parent folder name (or `"unknown"`).                         |
| `origin`             | `dict \| None`                | Serialised `Origin.to_dict()`: `{"importer": ..., "params": {...}}`.                  |
| `origin_name`        | `str`                         | Unique name within the origin (typically the relative path or filename).               |
| `media_bytes`        | `bytes \| None`               | Inline raw bytes (default). `None` when `thin=True`.                                   |
| `media_path`         | `str \| None`                 | Filesystem path. Set by thin loaders instead of `media_bytes`.                         |
| `media_string`       | `str \| None`                 | Text payload for `media_type == "text"` (the loaded paragraph).                        |
| `duration`           | `float \| None`               | Seconds, for audio / video.                                                            |
| `file_size`          | `int`                         | Bytes on disk.                                                                         |
| `width` / `height`   | `int \| None`                 | Image / video dimensions.                                                              |
| `word_count` / `character_count` | `int \| None`     | Text statistics.                                                                       |
| `custom_metadata`    | `dict[str, Any] \| None`      | Arbitrary per-media display metadata attached by importers.                            |
| `media_url`          | `str \| None`                 | Optional URL for lazy-fetch flows (set by URL-based importers).                        |

Importers may attach additional keys; the schema above is the durable
subset that `export_dataset_to_file` preserves (see
`vtscore/datasets/loader.py`).

**MD5 gotcha:** `md5` is the hash of the **raw source file bytes**,
computed by `vtscore/utils/hashing.py` (`file_md5`, streamed, in thin mode;
`content_md5` over the bytes already read otherwise). It is
*not* the hash of the embedding, of `media_bytes` after any in-memory
transformation, or of a clipped sub-region. Callers can short-circuit this calculation by passing `content_md5s`
to the folder loader.

---

## Domain objects

### `Origin`

`vtscore/datasets/origin.py`: the importer name plus the params
needed to reproduce one media element. Every media dict carries one
(serialised via `Origin.to_dict()`); every `LabeledElement` carries
one. Hashable, equal by value, and the canonical persisted form of
"where this thing came from"; the *no persisted vectors* rule means
an Origin plus a fresh embedder must be sufficient to re-derive the
embedding.

```python
from vtscore.datasets import Origin

o = Origin("server_folder", {"path": "/data/audio", "media_type": "audio"})
o.to_dict()           # {'importer': 'server_folder', 'params': {...}}
o.display()           # 'server_folder(/data/audio)'
Origin.from_dict(o.to_dict()) == o      # True
```

### `LabeledElement`

`vtscore/datasets/labelset.py`: one `(md5, label, origin, …)` tuple,
the unit of a labelset. The optional `metadata` field is a free-form
`dict[str, Any]` that round-trips through `to_dict()` / `from_dict()`,
so an importer can attach external system identifiers that survive
re-export.

| Field         | Type                                          | Notes                                                              |
|---------------|-----------------------------------------------|--------------------------------------------------------------------|
| `md5`         | `str`                                         | Content hash (matches the corresponding media dict's `md5`).       |
| `label`       | `str`                                         | `"good"` or `"bad"`.                                               |
| `origin`      | `dict \| None`                                | Serialised `Origin`; `None` for legacy label files with no origin. |
| `origin_name` | `str`                                         | Unique name within the origin.                                     |
| `filename`    | `str`                                         | Original basename.                                                 |
| `category`    | `str`                                         | Class label from the source dataset structure.                     |
| `metadata`    | `dict[str, Any] \| None`                      | Free-form per-element metadata (round-trips).                      |
| `region_box`  | `tuple[float, float, float, float] \| None`   | Normalised `(x0, y0, x1, y1)` for region-level yes-votes.          |

`to_dict()` only emits non-empty optional fields, keeping the
serialised form compact for legacy consumers that only look at
`md5` and `label`.

A label import path reads an entry's box through `imported_region_box(label, raw)`
(same module). It returns the box as a float 4-tuple only for a `"good"` label
whose value is four numbers, and `None` for anything else, so a hand-edited file
degrades to an image-level label rather than failing the import.

### `LabelSet`

`vtscore/datasets/labelset.py`: `LabelSet(elements=None, *,
detector_meta=None)` - an ordered list of `LabeledElement` plus an
optional `detector_meta` block (`media_type`, `input_spec`, and the
detector's `training_domain_summary` when it records one, #5571). The
serialised form `{"labels": [...], "detector_meta": {...}}` is a strict
superset of the legacy `{"labels": [{"md5", "label"}, …]}` shape.

`labelset_for_export(payload)` (same module) is that serialised form as it
leaves the server, and every labelset export goes through it: a
`LabelsetSource` push and the payload an exporter's `export_labelset`
receives. It drops what was measured by this server's embedder or head, which
means nothing to a receiver that trains its own (#5131): `threshold` from
`detector_meta`, and `rank_at_vote` / `score_at_vote` from each element's
`vt:provenance` (`vote_provenance.NON_PORTABLE_FIELDS`). The rest of the
payload passes through, and the detector's own JSON keeps every field.
`detector_meta`'s `training_domain_summary` is the one embedder-stamped block
it lets through (#5571): it says which embedder and width drew it, a reader in
any other refuses it, and nothing trains on it, so the labels stay as
embedder-agnostic as before.
`label_entry_for_export(entry)` is its per-entry half, for an export that never
holds the whole labelset (`ResultsExporter.export_labelset_streaming`).

`elements_for_media(media, label)` (same module) is the conversion the label
export applies to a voted media: the `LabeledElement` s it records, a dupe
set expanded to one per member. A `build_media_hit` hit works as *media* too,
which is how the CLI's `--stream-results --as-labelset` labels hits without
their medias.

```python
from vtscore.datasets import LabelSet, LabeledElement

ls = LabelSet([
    LabeledElement(md5="abc", label="good", filename="dog1.wav"),
    LabeledElement(md5="def", label="bad",  filename="cat1.wav"),
])
ls2 = LabelSet.from_dict(ls.to_dict())
len(ls2)                  # 2

# Construction from live state:
ls3 = LabelSet.from_clips_and_votes(medias, good_votes, bad_votes)
ls4 = LabelSet.from_results(autodetect_results)

# Merge across sources (variadic); elements dedup by Origin when present, else md5.
merged = ls_a.merge(ls_b, ls_c, conflict_policy="drop")
```

`"drop"` is the only supported `conflict_policy` today; entries with
disagreeing labels across inputs are silently removed. See
`element_key` in `vtscore/datasets/labelset.py` for the dedup key.

---

## Hits

The other shape a scored media leaves the library in, beside a labelset's
elements: the dict CLI autodetect results and the routes serve, and that
`elements_for_media` accepts as a media. Both live in
`vtscore/datasets/labelset.py` (`vtscore.utils.hits` until #5399, now a
deprecated alias for that module).

### `build_media_hit`

The single source of truth for the scored-media hit-dict shape, used
wherever scored rows are assembled (e.g. `vtscore.cli` autodetect
results). If you score a media against a detector and want to
return the result, build the row through this function rather than
constructing the dict by hand - that's how new optional fields
(clip boundaries, MD5, origin) get picked up automatically.

```python
def build_media_hit(
    cid: int,
    media: dict[str, Any],
    score: float,
    **extra: Any,
) -> dict[str, Any]:
```

Defined in `vtscore/datasets/labelset.py`.

#### Shape

The returned dict always has these keys:

| Key        | Type    | Source                                                       |
|------------|---------|--------------------------------------------------------------|
| `id`       | `int`   | the *cid* argument                                           |
| `filename` | `str`   | `media["filename"]`, falling back to `f"media_{cid}"`        |
| `category` | `str`   | `media["category"]`, falling back to `"unknown"`             |
| `score`    | `float` | `round(score, 4)`                                            |

Optional keys are added only when the corresponding field is present
on *media*:

| Key               | Added when…                                        |
|-------------------|----------------------------------------------------|
| `custom_metadata` | `media["custom_metadata"]` is a non-empty dict      |
| `origin`          | `media["origin"] is not None`                      |
| `origin_name`     | `media["origin_name"]` is truthy                   |
| `md5`             | `media["md5"]` is truthy                           |
| `clip_start`      | `media["clip_start"] is not None`                  |
| `clip_end`        | `media["clip_end"] is not None`                    |
| `clip_box`        | `media["clip_box"] is not None`                    |
| `clip_index`      | `media["clip_index"] is not None`                  |

`custom_metadata` is the importer-supplied metadata the media carries
(asset ids, catalogue rows, whatever the source system attached), and
it is what lets an exporter correlate a hit back to that system. It is
a fresh dict, so mutating it cannot reach back into the loaded media,
and the `embedding` key is stripped: that key is the pre-computed
vector channel of `custom_metadata_map`, consumed at load time, and a
numpy array has no business in an export.

The `clip_*` keys are how sub-medias produced by a clipper round-trip
through scoring. They are passed through unchanged so the consumer
can reconstruct the time-range / spatial-region the score applies
to.

#### Example

```python
from vtscore.datasets.labelset import build_media_hit

media = {
    "filename": "talk_01.wav",
    "category": "podcast",
    "origin": {"importer": "server_folder", "params": {"folder": "/srv/sounds"}},
    "origin_name": "/srv/sounds/talk_01.wav",
    "md5": "abc123",
    "custom_metadata": {"asset_id": "XY-7"},
    "clip_start": 12.5,
    "clip_end": 17.5,
    "clip_index": 2,
}

hit = build_media_hit(cid=42, media=media, score=0.873, label="good")

# hit == {
#     "id": 42,
#     "filename": "talk_01.wav",
#     "category": "podcast",
#     "score": 0.873,
#     "custom_metadata": {"asset_id": "XY-7"},
#     "origin": {"importer": "server_folder", "params": {"folder": "/srv/sounds"}},
#     "origin_name": "/srv/sounds/talk_01.wav",
#     "md5": "abc123",
#     "clip_start": 12.5,
#     "clip_end": 17.5,
#     "clip_index": 2,
#     "label": "good",
# }
```

Extra keyword arguments are merged in last, so callers can attach
detector-specific or call-site-specific fields (`label="good"`,
`detector="my-detector"`) without needing to extend this function.

### `hit_custom_metadata`

```python
def hit_custom_metadata(media: dict[str, Any]) -> dict[str, Any]:
```

The filter `build_media_hit` applies to `media["custom_metadata"]`, exposed
on its own for every other surface that serves that dict to an outside
caller. Returns a **fresh** dict - mutating it cannot reach back into the
loaded media - carrying the importer's metadata minus the `embedding` key,
and `{}` when the media has no `custom_metadata` (or a non-dict one).

Reach for it anywhere a media's `custom_metadata` leaves the process: an
export row, an API response, a payload handed to a plugin. Filtering the
media's *top-level* keys is not enough, because `custom_metadata_map` lets
an importer ship a pre-computed vector **nested inside** `custom_metadata`
(see `vtscore.datasets.loader_folder.load_dataset_from_folder`). That vector
is consumed at load time and is a numpy array, so left in it breaks
`json.dumps` - and persisting it would be exactly the vector persistence the
[no-persisted-vectors rule](../architecture.md#the-no-persisted-vectors-rule)
forbids.

---

## Loaders and exporter

The public surface in `vtscore/datasets/loader.py` is a re-export façade
over three sibling modules. It re-exports **loaders only** — the demo
metadata parsers live in `vtscore/datasets/metadata.py` and the
pickle-safety names in `vtscore/security/pickle.py`; import those from
their own modules rather than through the façade. Helpers the three
siblings share (`ProgressCallback`, the MD5 and
embedding coercion helpers) live in `vtscore/datasets/loader_common.py`,
a dependency-free leaf, so the façade can import its siblings at the top
of the file instead of at the bottom to dodge a cycle.

| Function                        | Module                    | Populates / returns                                  |
|---------------------------------|---------------------------|------------------------------------------------------|
| `load_dataset_from_folder`      | `loader_folder.py`    | Populates `medias` in-place; returns `None`.         |
| `load_dataset_from_folder_chunked` | `loader_folder.py` | Iterator of chunk dicts.                             |
| `iter_folder_chunks_deferred`   | `loader_folder.py`    | Iterator of `DeferredChunk`s: the same chunks, unbuilt, each keyed by its files' path, size and mtime. |
| `load_dataset_from_pickle`      | `loader_pickle.py`    | Populates `medias` in-place; returns the cached `coverage_atlas` payload, or `None`. |
| `load_dataset_from_pickle_chunked` | `loader_pickle.py` | Iterator of chunk dicts.                             |
| `load_demo_dataset`             | `loader_demo.py`       | Populates `medias` in-place; returns `None`.         |
| `export_dataset_to_file`        | `loader.py`           | Returns ZIP-container **bytes** (caller writes to disk). |

All three primary loaders **mutate** the `medias` dict the caller passes
in; they clear it first, then populate it with int IDs (the folder
loader numbers from 1; the pickle loader keeps the IDs stored in the
pickle). They do **not** return the dict; treat the in-place
mutation as the result. **Folder and pickle loaders never call an
embedder**: items without a pre-computed vector leave unembedded, and
the framework embed stage
(`vtscore/datasets/stages/embedding.py::embed_missing`) fills them in.
Before it embeds anything, an import (that stage, and the CLI's import
embed pass) checks every vector filed under a registered embedder's name
against the width that embedder declares, so a plugin importer's own
`{name: vector}` entries are held to the same rule as the folder and
`.npz` paths (`MismatchedVectorError` on a mismatch).

### Folder loader

```python
from vtscore.datasets import load_dataset_from_folder

medias: dict[int, dict] = {}
load_dataset_from_folder(
    folder_path=Path("/data/sounds"),
    media_type="audio",
    medias=medias,
    thin=False,                   # True stores media_path instead of media_bytes
    recursive=True,
)
```

Other keyword arguments: `origin` (serialised `Origin` stamped on each
media), `on_progress`, and hooks that short-circuit work the caller has
already done (keys are relative paths or basenames; an ambiguous
basename raises `ValueError`):

- `content_vectors: dict[str, np.ndarray]`: reuse a pre-computed embedding per filename; `content_embedder_name` names the embedder that produced them. Each vector is validated on adoption (float32, 1-D, finite), and one filed under a registered embedder's name must have the width that embedder declares, or the load raises `MismatchedVectorError`.
- `content_md5s: dict[str, str]`: reuse a pre-computed MD5.
- `custom_metadata_map: dict[str, dict[str, Any]]`: attach `custom_metadata`; nested `"md5"` and `"embedding"` keys take priority over both the above.

`load_dataset_from_folder_chunked(folder_path, media_type, chunk_size,
...)` takes the same arguments (minus `medias`) and yields chunk dicts.

`media_type` is looked up in the `vtscore.media` registry by
`MediaType.folder_import_name`, so a new media type registered through
the media-tier plugin path becomes loadable without touching this
function.

### Pickle loader

```python
from vtscore.datasets import load_dataset_from_pickle, export_dataset_to_file

medias: dict[int, dict] = {}
load_dataset_from_pickle(Path("dataset.pkl"), medias, thin=False)

# round-trip: exporter returns bytes; caller writes them:
Path("snapshot.pkl").write_bytes(export_dataset_to_file(medias, embedder="clap"))
```

`export_dataset_to_file(medias, *, embedder="", clipper="",
media_type="", name="", created_at=None, expires_at=None,
extra_pickle_keys=None, on_stage=None)` returns a ZIP container
(`medias.pkl` + `meta.json`) as `bytes`, with embeddings as contiguous
`float32` numpy arrays, which deserialise under
[`vtscore.security.pickle.safe_pickle_load`](../../security/pickle.py).
`load_dataset_from_pickle` reads only this container (a raw, non-ZIP
pickle raises `zipfile.BadZipFile`); medias whose bytes can't be resolved
or whose embedding is missing are skipped. `load_dataset_from_pickle_chunked(file_path,
chunk_size, thin=False)` yields chunk dicts.
Pickle files are the **only sanctioned vector store**: detector
labelsets, settings, and sync source files persist origins and
re-derive embeddings on demand.

### Demo loader

```python
from vtscore.datasets import load_demo_dataset, DEMO_DATASETS

medias: dict[int, dict] = {}
load_demo_dataset("esc50_s", medias, embedder_name="clap")
```

`load_demo_dataset(dataset_name, medias, on_progress=None,
embedder_name="", converter_name="", clipper_name="",
clipper_params=None, use_cache=True)` is a cache-aware wrapper: it loads a cached
`.pkl` from `vtscore.config.EMBEDDINGS_DIR` when one exists and its
media bytes are still reachable, and otherwise downloads + embeds
fresh. `converter_name` loads the source type and converts it (cached
under a separate key). The package root also re-exports the raw
downloaders behind some demos (`download_esc50`, `download_cifar10`,
`download_ucf101_subset`, `download_20newsgroups`) and the generic
`download_file_with_progress` (`vtscore/datasets/downloader/`), which
resumes a dropped transfer and, for a demo URL in the downloader's mirror
table (`_MIRRORS` in `downloader/core.py`), falls back to its mirrors when the
canonical host fails. Unknown names raise `ValueError`. The actual download / embedding is delegated to each
`MediaType.load_demo_source` implementation, so adding a new demo
dataset is a media-tier concern.

### Progress

The folder and demo loaders take an optional
`on_progress: Callable[[str, str, int, int], None]`. When omitted they
report into the calling thread's bound sink
(`vtscore.concurrency.progress.resolve_progress_callback`), a no-op if
nothing is bound. `load_dataset_from_pickle` reports only to an explicit
`on_progress`, and `load_dataset_from_pickle_chunked` takes none. See [`concurrency.md`](concurrency.md#per-thread-progress-callback).

---

## Demo metadata loaders

Per-format helpers in `vtscore/datasets/metadata.py` that turn an
on-disk demo dataset's metadata sidecar (CSV, MAT, CIFAR pickle
batch, folder tree) into a `dict[str, dict[str, Any]]` keyed by
filename (`load_cifar10_batch` instead returns `(images, labels,
filenames)`): `load_esc50_metadata`, `load_urbansound8k_metadata`,
`load_audio_metadata_from_folders`, `load_oxford_flowers_metadata`,
`load_places365_metadata`, `load_cifar10_batch`,
`load_video_metadata_from_folders`,
`load_image_metadata_from_folders`,
`load_paragraph_metadata_from_folders`. Library consumers normally
don't call these directly; they're plumbed into the demo loaders.
They're public because external scripts re-use them when staging
their own copies of the same datasets.

---

## Importers

`DatasetImporter` (`vtscore/datasets/importers/base/dataset_importer.py`) is the ABC
for "convert external bytes into a `medias` dict". Subclasses declare
`fields: list[PluginField]`, implement `run(field_values, medias,
thin=False)` (or the higher-level `list_records` + `fetch_record`
hooks), and expose a module-level `IMPORTER` sentinel.

```python
from vtscore.datasets import get_importer, list_importers

imp = get_importer("server_folder")    # None if absent
for i in list_importers():             # includes hidden_from_picker importers
    print(i.name, i.display_name)
```

Third-party importers can register via the `vtscore.importers`
entry-point group; built-ins win on name clashes. See
[plugins](plugins.md) for the registry mechanism in general.

### Built-in importers

| Name                   | Display name                 | Category | Notes                                                                 |
|------------------------|------------------------------|----------|-----------------------------------------------------------------------|
| `server_folder`        | Folder                       | server   | Server-side folder scan.                                              |
| `server_files`         | Manifest                     | server   | A list of server-side file paths.                                     |
| `local_folder`         | Folder                       | local    | Hidden. Browser folder upload.                                        |
| `local_files`          | Files                        | local    | Hidden. Browser file upload.                                          |
| `local_archive_member` | Archive members (no extract) | server   | Hidden. Reads archive members in place, without extracting.           |
| `pickle`               | Upload Saved Dataset         | services | Hidden. `.pkl` round-trip path.                                       |
| `http_archive`         | Import from URL              | services | Hidden. Downloads + extracts an archive.                              |
| `demo`                 | Downloaded Media             | demo     | Wraps `load_demo_dataset`.                                            |
| `synthetic`            | Synthetic Media              | demo     | Generates deterministic media via `vtscore.utils.synthetic`.          |
| `combine_datasets`     | Combined Datasets            | services | Hidden. Merges loaded datasets.                                       |

"Hidden" means `hidden_from_picker = True`: the app's picker doesn't
list it, but it is registered and callable.

**Multi-media imports.** Every importer accepts a `source_specs` form
value: a list of `SourceSpec(source_type, converter, params)` rows
that fan one import out across several source media types, each
optionally run through a named `MediaConverter`. The framework owns
conversion and ingestion; subclasses never call `get_converter()`
themselves.

**Importer override points** (pick one, simplest first):

1. `list_records()` + `fetch_record()`: single-source-type service
   importer. Default `fetch_source_media()` delegates here.
2. `fetch_source_media(spec, ...)`: multi-source-type service
   importer where the backend serves one type per query. Framework
   calls you once per spec; you yield raw source-type media dicts.
3. `fetch_all_source_media(specs, ...)`: multi-source-type service
   importer where one upstream call returns mixed types. Framework
   calls you once with the full spec list; you yield
   `(spec, raw_media)` pairs. Default delegates to
   `fetch_source_media()` per spec.
4. `run()`: folder-shaped importers that own the medias dict
   directly (typical body: stage files, call
   `load_dataset_from_folder()` + `run_converters_on_folder()`).

For hooks 1–3 the framework also assigns sequential IDs, fills
`media["origin"]` from `build_origin()`, and runs each spec's
converter on the yielded raw media before storing the result.

**Per-record hooks (`list_records` / `fetch_record`).** Hook 1's
bulk variant `_fetch_records_bulk_impl` lets you replace the per-item
loop with batched / concurrent I/O.

**Resolving back to a file.** Importers whose media is reachable on
disk **must** override `resolve_file(origin, origin_name, filename) ->
Path | None` (`vtscore/datasets/importers/base/core.py::ImporterBase.resolve_file`). Cross-dataset
features (applying a saved detector to a different dataset via Find,
re-embedding a labelset after switching embedders) depend on it. The
default returns `None`, which is only correct when the media genuinely
cannot be relocated (e.g. browser-uploaded pickles with no server path).

---

## Media sources

`MediaSource` (`vtscore/datasets/sources/base.py`) is a thin
abstraction *below* the importer: it knows how to enumerate items at a
location (`list_items(extensions=None)`), fetch one by key
(`fetch_item(key)`), and resolve a stored origin back to a file
(`resolve_path(origin_name="", filename="")`), returning `MediaItem` /
`FetchedItem` records; `fetch_items` / `resolve_paths` are the batch
forms. Importers that deal
with individual files (server folder, HTTP archive) compose a
`MediaSource`; importers that don't (pickle, combine_datasets) skip
this layer entirely.

```python
from vtscore.datasets.sources import get_source_for_origin

origin = {"importer": "server_folder", "params": {"path": "/data/audio"}}
src = get_source_for_origin(origin)
if src is not None:
    for item in src.list_items(extensions=[".wav"]):
        fetched = src.fetch_item(item.key)
    src.cleanup()                 # archive sources may have a temp dir
```

Auto-discovery uses the `SOURCE` sentinel; matching is by the
factory's `name` against `origin["importer"]`. Sources are
**stateful** (an HTTP archive may unpack a zip on first access), so
each `get_source_for_origin` call returns a fresh instance; call
`cleanup()` when done.

### Built-in media sources

| Name                   | Module                                               | Use case                                  |
|------------------------|------------------------------------------------------|-------------------------------------------|
| `server_folder`        | `vtscore/datasets/sources/local_folder.py`           | Local filesystem folder.                  |
| `server_files`         | `vtscore/datasets/sources/server_files.py`           | A manifest of server-side paths.          |
| `http_archive`         | `vtscore/datasets/sources/http_archive.py`           | Downloaded zip / tar; unpacks on demand.  |
| `local_archive`        | `vtscore/datasets/sources/local_archive.py`          | An archive on local disk.                 |
| `local_archive_member` | `vtscore/datasets/sources/local_archive_member.py`   | Stream one member without extracting.     |
| `url_download`         | `vtscore/datasets/sources/url_download.py`           | A single file at a URL (exemplar media).  |

---

## On-disk dataset registry

`vtscore/datasets/registry.py` maintains a JSON manifest at
`<DATA_DIR>/dataset_registry.json` listing every dataset the user has
*saved* to disk (one `.pkl` per dataset, in `get_saved_datasets_dir()`,
which reads `get_setting("saved_datasets_dir")`).

```python
from vtscore.datasets.registry import (
    list_datasets, get_dataset, register_dataset, unregister_dataset,
    add_loaded_id, remove_loaded_id, is_loaded,
)

register_dataset(                      # keyword-only; returns the new entry
    name="My Sounds", media_type="audio", num_items=1234,
    pkl_path="/data/saved_datasets/ds_xxx.pkl",
    origin="server_folder", embedder="clap",
)
```

Also: `update_dataset`, `rename_dataset`, `find_by_pkl_path`,
`get_loaded_ids`, `begin_load` / `end_load`, `REGISTRY_PATH`.

This is **not the same** as the in-memory dataset *context* registry
in [`vtscore.state`](state.md), which tracks `DatasetContext`s
currently live in RAM. The two coordinate via `_loaded_ids` (the set
of saved-dataset IDs whose `.pkl` is currently materialised into a
context) but their lifecycles are independent: a dataset can be saved
without being loaded, and a context can exist for a one-shot in-memory
load that was never registered.

Per-entry fields include `created_by`, `readers` (list of usernames or
`"*"`), `file_type_counts`, and `import_group` / `output_category`: the id
every dataset of one multi-dataset import shares and the output category each
stands for (`None` / `""` for a single-dataset import).
`vtscore.datasets.source_item` reads them to find a converter output's source
item: `find_source_sibling` picks the group's entry whose `output_category` is
the converter's `source_type`, and `resolve_source_item` joins the output's
`source_file` to that sibling's `origin_name`. `vtscore.datasets.source_groups`
builds on it: `group_by_source` turns a descending ranking of outputs into one
of their source items (a group per photo, scored as its best face; an output
whose source cannot be named is a group of its own), and raises
`SourceNotLoadedError` naming a sibling that is registered but not loaded.
`vtscore.datasets.co_occurrence` asks the same join of the Face dataset alone:
`PhotoIndex(medias)` keys each face by its photo (`source_path`, else
`source_file`, unioned across a `dupe_set` face's members, so collapsed copies
of one photo are one photo, the item `SourceResolver` finds), and over people
given as face-id lists answers `photos_of`, `appears_with` (the other groups
sharing a photo, most shared first) and `shared_photos` (each with every face
cut from it). Ids only; cache it on `media_revision`, never persist it.
Access-control helpers
(`can_user_access`, `is_owner`, `list_datasets_for_user`,
`update_readers`, and its `(ok, err)` form `set_readers`) implement
multi-user visibility rules; library-only consumers without users can
ignore them and treat every dataset as visible. `update_readers` returns
a `ReadersUpdate` (see [security.md](security.md#readers-updates)).

---

## People

`vtscore.datasets.people` merges a Face dataset's crops into **people**
(#5586, the first slice of Co-face Browse). A `PeoplePartition` is the people
(tuples of face ids, the largest person first, each led by its
representative), the `unplaced` faces, and the stamps it was cut under:
`method`, `linkage`, `cutoff` and the `compat` tag of the face space. Every
face is in at most one person; a person with one face is a person.

**The cut is the face ball's.** A face belongs to a person when its cosine to
the person's unit centroid clears the ball's beta 1 floor for the dataset's
`Face Compat` tag (`people_cutoff`, the one place the cut is read; the floors
come from `face_ball.json` through `vtscore.media.face.face_ball.face_ball_for`,
fitted by `vtscore.media.face.face_ball_fit`). A space with no floor gets no partition, and is told so
in the ball's wording (`not_calibrated_message`).

**The fit** (`fit_people`, deterministic, no seed):

1. each face's 20 nearest faces by cosine (chunked dot products, never an
   `N x N` matrix), keeping the edges that clear the cut; the connected
   components are candidates;
2. each component re-cut by centroid linkage on the unit sphere (the cosine
   between unit centroids, merging the closest pair while it clears the cut),
   then each face moved to the cluster whose centroid it clears best, or left
   as a person of its own;
3. faces under `HARD_VIEW_QUALITY` (`vtscore.media.face.imagekit_bridge`) sit
   out steps 1 and 2, then join the person whose centroid they clear best,
   else stay unplaced.

The linkage is not scipy's: scipy's centroid linkage is Euclidean between the
clusters' raw means, which for unit vectors spread like one person's faces
are far shorter than 1, and it merges people the cosine keeps apart.

**Persistence and lifecycle.** Ids and stamps only, stored as the container's
`people.json` (`append_people` / `read_people`) and cached on the context
(`DatasetContext._people`, the `people` reset group), the carve-out the 1-D
similarity order uses. A stored partition serves while it places every
current face (`restricted_to` drops faces removed since), and is fit again
once it misses one or was cut under another cut, space, method or linkage.
The load pipeline's people stage fits it when a Face dataset is built;
`people_for` serves it (cache, then container, then a fit), and
`request_people` is what a view polls:

```python
from vtscore.datasets.people import request_people

answer = request_people(ctx)            # force=True fits it again
answer["status"]   # "ready" (answer["people"]), "building" (a job id and its
                   # progress), "error" (once), or "not_calibrated"
```

`request_people` raises `NothingToPartition` (a `ValueError`) for a dataset
that is not Face, or whose faces have no vectors.

---

## Splits

`split_dataset(medias, test_fraction, seed)` does category-stratified
train/test splits with reproducible per-category RNGs derived from
`SHA-256("<seed>:<category>")` (`vtscore/datasets/split.py`). Returns
`(simulate, test)` dicts.
Adding or removing categories does not perturb the split of other
categories. Categories of size ≥ 2 are guaranteed at least one item
in each split; clip IDs are preserved (not renumbered).

```python
from vtscore.datasets import split_dataset

simulate, test = split_dataset(medias, test_fraction=0.2, seed=42)
```

---

## Concurrency gates

`vtscore/datasets/load_workers.py` holds two module-level
[`ConcurrencyGate`](concurrency.md#concurrencygate)s (semaphores whose
limit is re-read on every `acquire()`) that drive dataset loading:

| Gate              | Limit source                                              | Phase covered                                       |
|-------------------|-----------------------------------------------------------|-----------------------------------------------------|
| `_download_gate`  | `get_setting("max_concurrent_dataset_downloads")`         | Importer's download / import step (bandwidth-bound) |
| `_embed_gate`     | `get_setting("max_concurrent_dataset_embeddings")`        | Embedding + post-load (CPU/GPU/RAM-bound)           |

A load acquires the download gate first, switches to the embed gate
on the importer's first `"embedding"` progress event, and runs
post-load steps (clipping, dedup, coverage atlas)
under the embed gate. One dataset can start downloading while another
is still embedding. Library consumers normally don't touch these
gates directly; they're driven by the load orchestrator and read
their limits with `vtscore.config.get_setting`.

`reset_load_gates_for_tests()` rebinds both gates to fresh instances
between tests, so code outside `load_workers` reads them through the
module (`load_workers._embed_gate`), never through a `from ... import`
copy; the same holds for the hook
`register_last_embedder_persistence_hook` installs. The public names
(`reset_load_gates_for_tests`, `register_last_embedder_persistence_hook`,
`clear_dataset`, `STAGING_DIR`) still import from
`vtscore.datasets.load_pipeline`.

**Several datasets from one import** (`load_multi.py`). A multi-dataset
load runs the importer's acquire phase once, under the download gate,
through `ImporterBase.run_outputs`, then fans the result into one
`DatasetContext` per `OutputSpec` (media type, source rows, embedders,
clipper, cleaners, name). Each goes through the post-import stages on
its own and lands as its own registry entry with its own
`DatasetImported` event; each output's origin records only its own
`media_type` / `source_specs`, so a reload rebuilds that one dataset.
An output whose converter rows read another output (a Face output reads
the Image output) is finalized after it, and its outputs follow the
merges made there (`vtscore.media.near_dupes.follow_source_merges`; see
[`media.md`](media.md#near-duplicate-collapsing)), so two copies of a
photo merged in the Image dataset leave one face, not one per copy.

**When an import ends.** `_run_origin_load_in_background(...,
on_finished=None)` calls *on_finished* once with a frozen
`DatasetImported(outcome, dataset_id, name, user, media_type, n_media,
origin, error, notify, n_imported, n_dropped, dropped)` (`outcome` is
`SUCCEEDED` or `FAILED`; a cancelled import is not reported). `n_imported` is
how many items reached the finalize stage, and `dropped` the ones it left out
for want of a vector, as the `DroppedGroup`s the registry entry keeps. The pipeline leaves `notify` at `True`; the app sets it from
the user's `import_alerts_enabled` setting and routes the event to the
functions an admin names with `--on-dataset-imported`.

---

## `DEMO_DATASETS`

```python
from vtscore.datasets import DEMO_DATASETS

DEMO_DATASETS["esc50_s"]
# {'label': 'ESC-50 (S)', 'description': ..., 'categories': [...], 'media_type': 'audio', ...}
```

A flat `dict[str, dict]` assembled at import time from every registered
media type's demo datasets (`vtscore/datasets/config.py`, via
`all_demo_datasets()`). Adding a media type plugin
automatically adds its demos here; there is no central registration
step. `load_demo_dataset(name, medias)` keys into this dict; the
`demo` importer enumerates it for its picker.

---

## Cross-references

- [`concepts.md`](../concepts.md) - media items, origins, labelsets.
- [`state.md`](state.md) - `DatasetContext`, the in-memory home of a loaded `medias` dict.
- [`converters.md`](converters.md) - `run_converters_on_folder`, which importers call for multi-media imports.
- [`embedding.md`](embedding.md) - the embed stage's vector helpers and the cached matrix.
- [`security.md`](security.md) - `safe_pickle_load` and server-path confinement.
- [`../extending/dataset-importers.md`](../extending/dataset-importers.md) - writing a `DatasetImporter`.
