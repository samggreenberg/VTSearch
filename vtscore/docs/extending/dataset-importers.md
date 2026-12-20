# Writing a `DatasetImporter`

A dataset importer pulls media into a VTSearch dataset from a source;
a local folder, an HTTP archive, an S3 bucket, a database, a remote
embedding service, anything. The library auto-discovers importers
under `vtscore.datasets.importers` (sentinel `IMPORTER`) and also walks
the `vtscore.importers` entry-point group, so a third-party
distribution can ship one by `pip install`-ing a package with the
right `pyproject.toml` block. Subclass
[`DatasetImporter`](../../datasets/importers/base/dataset_importer.py)
(`vtscore/datasets/importers/base/` is a **package**, not a module:
`core.py` holds `ImporterBase`, `dataset_importer.py` the
`DatasetImporter` subclass, `specs.py` the `SourceSpec` dataclass,
`outputs.py` the `OutputSpec` multi-dataset helpers, `origin.py` the
origin-serialisation helpers, and `naming.py` the display-name
helpers; `base/__init__.py` re-exports all of them, so
`from vtscore.datasets.importers.base import DatasetImporter, PluginField`
is the import you want),
declare your `fields`, and either implement `run()` (full control) or
the `list_records()` / `fetch_record()` hooks (default `run()` does
the rest).

**App-side counterpart:** [`docs/EXTENDING-plugins.md § Adding a Data
Importer`](../../../docs/EXTENDING-plugins.md#adding-a-data-importer)
covers the form / picker / multi-media UI wiring. This guide focuses
on the library API and third-party packaging.

## Contents

- [The minimum contract](#the-minimum-contract)
  - [Member reference](#member-reference)
- [Two ways to implement: `run()` vs. per-record hooks](#two-ways-to-implement-run-vs-per-record-hooks)
- [Building media dicts](#building-media-dicts)
- [Pre-computed embeddings, MD5s, and metadata](#pre-computed-embeddings-md5s-and-metadata)
- [Multi-media imports](#multi-media-imports)
- [Multi-dataset imports](#multi-dataset-imports)
- [Chunked loading and resumed CLI runs](#chunked-loading-and-resumed-cli-runs)
- [Reporting progress](#reporting-progress)
- [Entry-point registration](#entry-point-registration)
- [Testing pattern](#testing-pattern)
- [Worked example](#worked-example)

## The minimum contract

A `DatasetImporter` subclass must set four class attributes and
implement one of its override points (the two commonest are below):

| Attribute | Purpose |
|-----------|---------|
| `name: str` | Snake-case identifier (registry key, CLI subcommand, API path segment) |
| `display_name: str` | Human-readable label |
| `description: str` | One-sentence subtitle |
| `fields: list[PluginField]` | User-configurable inputs (rendered into a form / CLI flags / validation schema) |

Every optional hook and class attribute (all on `ImporterBase` in
`base/core.py` or `DatasetImporter` in `base/dataset_importer.py`) is in
the [Member reference](#member-reference) below.

Then either:

- Override `run(field_values, medias, thin=False)` to populate `medias`
  in place; full control of the import flow, used by every
  folder-style importer; or
- Implement `list_records(field_values) → list` plus
  `fetch_record(record, field_values, thin) → dict | None`, optionally
  overriding `_fetch_records_bulk_impl()` for batched / concurrent
  fetches; used by service-style importers (see the
  [worked example](#worked-example) below - no in-tree importer takes
  this path today, since every built-in one overrides `run()`).

Expose a module-level `IMPORTER = YourImporter()` so the registry picks
it up. The sentinel must be an already-instantiated plugin object, not
the class.

### Member reference

**Required to implement (pick one; see [Choosing your override point](#choosing-your-override-point)):**

| Member | Signature | Description |
|--------|-----------|-------------|
| `list_records()` + `fetch_record()` | see [Two ways to implement](#two-ways-to-implement-run-vs-per-record-hooks) | **Hook 1.** Per-record / bulk-record split for **single-source-type** service importers. Default `fetch_source_media()` delegates to these |
| `fetch_source_media()` | `(spec: SourceSpec, field_values: dict, thin: bool = False) -> Iterator[dict]` | **Hook 2.** Per-spec fetch for **multi-source-type** service importers. Yield raw media dicts of `spec.source_type`; framework runs `spec.converter` on each. See [Multi-media imports](#multi-media-imports) |
| `fetch_all_source_media()` | `(specs: list[SourceSpec], field_values: dict, thin: bool = False) -> Iterator[tuple[SourceSpec, dict]]` | **Hook 3.** Bulk fetch for service-style importers whose backend returns mixed source types in one call. Yield `(spec, raw_media)` pairs; framework runs converters and ingests. Default delegates to `fetch_source_media()` per spec. See [Multi-media imports](#multi-media-imports) |
| `run()` | `(field_values: dict, medias: dict, thin: bool = False) -> None` | **Hook 4.** Full control: populate `medias` in-place yourself. Used by folder-shaped importers that delegate to `load_dataset_from_folder()` and `run_converters_on_folder()` |

**Optional overrides:**

| Member | Signature | Description |
|--------|-----------|-------------|
| `_fetch_records_bulk_impl()` | `(records: list, field_values: dict, thin: bool) -> list[dict | None]` | Batched fetch hook. Default loops `fetch_record`. Override to issue concurrent / batched I/O |
| `run_cli()` | `(field_values: dict, medias: dict, thin: bool = False) -> None` | CLI variant; default wraps `file` field paths as `CliUploadedFile` and delegates to `run()`. Override only when CLI behaviour genuinely diverges |
| `get_field_options()` | `(field_key: str, current_values: dict) -> Sequence[FieldOption]` | Compute dropdown options for fields declared with `dynamic_options=True`; each option is a plain string or a `(value, label)` tuple. See [Dynamic field options](../../../docs/EXTENDING-plugins.md#dynamic-field-options) |
| `get_field_listing()` | `(field_key: str, path: str, current_values: dict) -> PathListing \| Mapping` | List one folder of a `"plugin_path"` field's tree (an API's folders, a bucket), for the browser beside the field; `path` is `/`-separated and relative to your root `""`. See [Plugin-served path browsers](../../../docs/EXTENDING-plugins.md#plugin-served-path-browsers) |
| `default_display_name()` | `(field_values: dict) -> str` | Name the datasets this importer produces. Shown live in the form's Dataset Name box and used verbatim when the user leaves it blank. Default derives a name from your URL / path / upload fields. See [Naming the imported dataset](../../../docs/EXTENDING-plugins.md#naming-the-imported-dataset) |
| `run_chunked()` | `(field_values, chunk_size, thin) -> Iterator[dict]` | Yield chunks of medias for piecewise processing. Also override the `supports_chunked` property to return `True` |
| `run_outputs()` | `(field_values, outputs: list[OutputSpec], thin) -> Iterator[tuple[OutputSpec, dict]]` | **Multi-dataset import:** produce every dataset in `outputs` from one run, yielding `(output, medias)`. Default runs `run()` once per output. Override to acquire the source once. See [Multi-dataset imports](#multi-dataset-imports) |
| `run_outputs_chunked()` | `(field_values, outputs, chunk_size, thin) -> Iterator[tuple[OutputSpec, dict]]` | Chunked twin of `run_outputs()`; the hook the pipeline drives when `supports_chunked` is `True`. Default runs `run_chunked()` once per output |
| `multi_output` | `bool` (class attribute, default `True`) | Whether one run may produce several datasets. Set `False` on an importer fixed to one dataset (the demo importer); the form then never offers **Multi-Dataset** and the API refuses `outputs` |
| `category` | `str` (class attribute, default `"services"`) | The Add Dataset picker tab: `"services"`, `"server"`, `"local"`, `"demo"`, or `""` (left out of the tabbed picker). A new tab id can be given a label and icon with `vtscore.datasets.importers.tabs.register_picker_tab()` |
| `origin_suppressed` | `bool` (class attribute, default `False`) | `True` makes `build_origin()` return empty `params`; for importers that set a per-media origin on every record (see [Origins](#origins)) |
| `extra_origin_keys` | `tuple[str, ...]` (class attribute, default `()`) | Non-field `field_values` keys to copy into the origin `params`; `source_specs` is always added |
| `handles_own_clipping` | `bool` (class attribute, default `False`) | `True` when `run()` applies the clipper itself (the demo importer), so the pipeline skips its own clipper stage instead of clipping twice |
| `picker_view` | `str` (class attribute, default `"form"`) | Which Add Dataset widget renders the importer; the other values (`"local_folder"`, `"local_files"`, `"server_folder"`, `"demo"`) select built-in UI sections, so a new importer keeps `"form"` |
| `run_chunked_cli()` | `(field_values, chunk_size, thin) -> Iterator[dict]` | CLI variant of `run_chunked()` |
| `run_chunked_cli_deferred()` | `(field_values, chunk_size, thin) -> Iterator[DeferredChunk]` | `run_chunked_cli()`'s chunks walked but not built, so a resumed `--resume` run passes the ones it already wrote without reading them. Default wraps `run_chunked_cli()`'s built chunks. See [Chunked loading](#chunked-loading-and-resumed-cli-runs) |
| `build_origin()` | `(field_values: dict) -> dict` | Build an origin dict for provenance tracking. Default uses importer name + string field values |
| `build_cli_args()` | `(field_values: dict) -> str` | Reconstruct CLI arguments from field values |
| `origin_display()` | `(origin: dict) -> str` | Human-readable string for an origin dict |
| `describe_origin_param()` | `(key: str, value: str) -> str` | Word one origin param's value for the dataset Stats window, which labels each row with your field's own `label`. Default: `Yes` / `No` for a checkbox, a media type's name, `source_specs` as the converters run (`"Images → Faces"`), anything else as recorded. Override to name a value you record as an id (the demo importer names its demo); return `""` to leave the row out, and delegate to the base implementation for the keys you leave alone |
| `can_reload_from_origin()` | `(origin: dict) -> bool` | Whether data can be re-loaded from an origin. Default: `True` |
| `reload_from_origin()` | `(origin: dict) -> dict | None` | Extract field_values from an origin for re-import |
| `resolve_file()` | `(origin, origin_name, filename) -> Path | None` | Resolve a media file from origin info. Default: `None` |
| `effective_source_specs()` | `(field_values: dict) -> list[SourceSpec]` | Resolve the user's form values into a flat list of `(source_type, converter, params)` rows for multi-media imports. See [Multi-media imports](#multi-media-imports) |

The instance attributes that carry pre-computed vectors, MD5s and
metadata are under
[Pre-computed embeddings, MD5s, and metadata](#pre-computed-embeddings-md5s-and-metadata).

## Two ways to implement: `run()` vs. per-record hooks

Both paths end up with the same shape: `medias[id] = {...}`. The split
mirrors `MediaEmbedder.embed_media` / `embed_media_bulk`.

**Use `run()` when** the import is fundamentally a single pass over a
local resource (typically files in a folder). You control the entire
flow, including how IDs are assigned.

**Use the per-record hooks when** records come from a remote service.
`list_records()` returns whatever opaque shape you want;
`fetch_record(record, field_values, thin)` turns one record into one
media dict (returning `None` to skip), and the default `run()` assigns
sequential integer IDs starting at 1, fills in `origin` from
`build_origin(field_values)` where the record didn't set its own, and
populates `medias`.

When the per-record API supports batching or you want to issue
concurrent I/O, override `_fetch_records_bulk_impl(records,
field_values, thin)` and return a same-length list. The framework
calls `fetch_records_bulk()` once with every record, so a single
bulk-request or `ThreadPoolExecutor.map` covers the entire dataset.

## Building media dicts

Each entry in `medias` is a dict with these keys (most are required;
see [`vtscore/datasets/importers/base/core.py`](../../datasets/importers/base/core.py)
for the importer-side instance attributes that feed into the loader):

| Key | Type | Required | Notes |
|-----|------|----------|-------|
| `id` | `int` | Yes (set by framework when using the hook path) | 1-based |
| `media_type` | `str` | Yes | The media type's `type_id` (`"audio"`, `"image"`, …). The key is `media_type`, **not** `type` |
| `filename` | `str` | Yes | Display name and origin-resolution key |
| `md5` | `str` | Recommended | Hex digest; computed by loader if absent |
| `embeddings` | `dict[str, np.ndarray]` | Recommended | Per-embedder `{name: vector}` dict; skips the embedding model when it carries a vector. Leave `{}` to let the framework embed. |
| `embedder` | `str` | Yes when `embeddings` is set | Name of the embedder that produced the vector (must match the dict key) |
| `media_bytes` | `bytes \| None` | Conditional | The actual content; `None` in thin mode |
| `media_path` | `str \| None` | Conditional | Local path; required for thin mode if no `media_url` |
| `media_url` | `str \| None` | Optional | Remote URL the framework lazy-fetches bytes from on demand |
| `media_string` | `str \| None` | Conditional | Text content (text-type media only) |
| `duration` | `float` | Yes | Seconds; `0` for non-temporal media |
| `file_size` | `int` | Yes | Bytes |
| `category` | `str` | Yes | Free-form; usually `""` |
| `origin` | `dict \| None` | Recommended | Per-media provenance (see below) |
| `origin_name` | `str` | Recommended | Stable identifier within the origin |
| `custom_metadata` | `dict` | Optional | Per-media display fields surfaced in the labeling UI |

Folder-style importers usually delegate everything after the download
to `vtscore.datasets.loader.load_dataset_from_folder`, which walks the
folder, assigns IDs, and stamps any vectors supplied in
`self.content_vectors`. It does not embed: the load pipeline's embed stage
(`vtscore.datasets.stages.embedding.embed_missing`) fills in every media
still lacking a vector. Service-style importers
build the dicts directly (see the [worked example](#worked-example)
below).

### Origins

Every media should carry an `origin` dict that identifies the importer
and parameters needed to refetch the same content. The framework
automatically calls `build_origin(field_values)` after `run()` and
applies the result to every media whose `origin` is `None`, so the
common case requires no work. The default (importer name + stringified
field values) is tuned declaratively: `PluginField.include_in_origin`
(off by default for `file` and `password` fields),
`PluginField.origin_serializer`, and the class attributes
`extra_origin_keys` / `origin_suppressed`. Override `build_origin()`
only when those can't express what you need; e.g. when the importer
fans out across multiple sources within a single dataset.

`origin` flows through the registry, through dataset pickle export /
import, and is what `vtscore.datasets.sources.get_source_for_origin`
keys on to resolve a media file later. If your importer should be
reloadable (i.e. someone with the labelset can recreate the dataset),
keep `origin.params` round-trippable through your `fields`.

## Pre-computed embeddings, MD5s, and metadata

Importers that already have vectors or hashes shouldn't waste compute
re-deriving them. Call `self.yield_precomputed(filename, embedding=...,
md5=..., metadata=...)` once per file during `run()`; it writes the three
instance attributes below in one motion (writing them directly still
works):

| Attribute | Purpose |
|-----------|---------|
| `content_vectors: dict[str, np.ndarray]` | filename → embedding; loader skips the embedding model |
| `content_md5s: dict[str, str]` | filename → hex MD5; loader skips its own hashing |
| `custom_metadata_map: dict[str, dict[str, Any]]` | filename → per-file metadata dict; entries with an `"md5"` or `"embedding"` key override the above |

They are inputs to `load_dataset_from_folder()` and its chunked twin
(pass `content_vectors=self.content_vectors`, and so on), which is where
they take effect; nothing else reads them off the importer.

Lookup tries the relative path first (for files in subdirectories),
then the basename. When both keys exist for the same file with
different values, the loader logs a warning and keeps the
relative-path entry. When a bare basename would match multiple files
in the folder (e.g. `class_a/foo.wav` and `class_b/foo.wav` with a
single `"foo.wav"` key) without an explicit relative-path entry for
every match, the loader raises `ValueError`; supply the full
relative path for each file to disambiguate.

Supplied vectors are validated once, at ingestion, by
`vtscore.embedding.precomputed.normalize_vector`: a ragged, non-1-D,
empty or non-finite vector, or one whose width disagrees with the
embedder it is filed under, raises `MismatchedVectorError` (a
`ValueError` subclass) naming the file. A `(1, D)` row is flattened and
any float dtype becomes `float32`. A *nameless* vector (a
`custom_metadata_map` `"embedding"`, or `content_vectors` with no
embedder name) is stamped with the load's embedder by the embed stage,
which checks its width then. A vector you put straight into a media
dict's `embeddings` (a dict you build yourself) skips `normalize_vector`:
the embed stage checks only its width against the embedder it is filed
under, so it must already be a finite `float32` row.
Don't persist vectors
or model weights to disk on your own; the library re-derives them
from origins.

## Multi-media imports

Every importer can pull in multiple source media types in one shot;
e.g. images, plus videos converted to images, plus documents
converted to images.  The user submits a list of `source_specs` in
the dataset modal; the framework iterates them and dispatches
converters.  Each `SourceSpec` ([`vtscore/datasets/importers/base/specs.py`](../../datasets/importers/base/specs.py))
is `(source_type, converter, params)`:

- `converter is None` means "include directly": fetch files of
  `source_type` straight into the dataset.
- `converter is set` means "fetch files of `source_type`, then pass
  them through the named converter with `params`".

**The framework owns conversion and ingestion.** Subclasses never
call `get_converter()` or `converter.convert()` themselves; they
just yield raw source-type media, and the framework runs each spec's
converter on it before assigning IDs and storing the result.

### Choosing your override point

`DatasetImporter` exposes four override points. Pick the simplest
one that fits your backend:

| When your backend looks like… | Override |
|------------------------------|----------|
| One query, one media type per import (no per-source-type fan-out) | `list_records()` + `fetch_record()` |
| Different query per media type (framework loops specs for you) | `fetch_source_media(spec, ...)` |
| One query that returns mixed types in one response | `fetch_all_source_media(specs, ...)` |
| Folder-shaped (already on disk; delegates to `load_dataset_from_folder()` / `run_converters_on_folder()`) | `run()` directly |

The first three hooks all hand back raw source-type media; the
framework runs converters and ingests.  Only `run()` gives up that
help in exchange for full control.  The built-in `server_folder`
importer is the canonical `run()`-shaped example; the per-source-type
hooks have no in-tree user. A worked example of each hook is in
[`docs/EXTENDING-plugins.md` § Multi-media imports](../../../docs/EXTENDING-plugins.md#multi-media-imports);
the ABC in `vtscore/datasets/importers/base/dataset_importer.py` is the
exact contract.

The default `fetch_source_media()` delegates to `list_records()` +
`fetch_record()`, and the default `fetch_all_source_media()`
delegates to `fetch_source_media()` per spec; each hook is a
strict generalisation of the one above it.  You can also call
`self.effective_source_specs(field_values)` directly from any of
these (or from a custom `run()`) to inspect the resolved spec list.

> **Heads-up:** `fetch_source_media()` and `fetch_all_source_media()`
> only run when `effective_source_specs()` resolves to at least one
> spec.  An importer that overrides one of those hooks but does
> **not** declare a `media_type` field (declaring the output type)
> falls through to the `list_records()` path and raises
> `NotImplementedError` at runtime.

## Multi-dataset imports

Multi-media imports are many-to-one; a **multi-dataset** import is
one-to-many: one run of the importer produces several datasets, one per
`OutputSpec` (`vtscore.datasets.importers.base`). Each `OutputSpec`
carries one dataset's `media_type` and `source_specs` (the two values
a single-dataset import's form holds), a `category` (the kind of
media the row stands for, which names the dataset), and the
per-dataset embedder / clipper / cleaners the pipeline applies.

The base class handles it with no change on your side:
`run_outputs(field_values, outputs, thin)` and
`run_outputs_chunked(field_values, outputs, chunk_size, thin)` yield
`(output, medias)` by running `run()` / `run_chunked()` once per output
on `output.narrow(field_values)`; the host drives the chunked one when
`supports_chunked` is `True`. `parse_output_specs(raw)` validates a
request's `outputs`, and `output_dataset_name(base, output)` names each
dataset (`"<base> – <Category>"` unless the output carries its own
`dataset_name`).

Override the hook your loading mode uses only when acquiring the source
is expensive and can be shared, and yield the very `OutputSpec` objects
you were given. Set `multi_output = False` on an importer whose run is
fixed to one dataset; `to_dict()` then reports
`supports_multi_output: false` (as it does for any importer without a
`media_type` field) and the app offers no multi-dataset mode for it.
The worked override and what the app's pipeline does per output are in
[`docs/EXTENDING-plugins.md` § Multi-dataset imports](../../../docs/EXTENDING-plugins.md#multi-dataset-imports).

## Chunked loading and resumed CLI runs

An importer that can load a source too big to hold at once overrides
`run_chunked(field_values, chunk_size, thin)` (and `run_chunked_cli`
when its CLI path differs), yielding medias dicts of at most
`chunk_size` items with ids from 1, and returns `True` from the
`supports_chunked` property. The defaults run `run()` / `run_cli()`
once and yield the result as one chunk.

A resumed CLI run (`--stream-results --resume`) walks the chunks again
from the start to reach the ones it has not written, and needs only to
check that each one it did write is unchanged. It reaches them through
`run_chunked_cli_deferred(field_values, chunk_size, thin)`, which
yields one `DeferredChunk` (`vtscore.datasets.importers.base`) per
chunk: its `count` (the size of what `build` returns; every later
chunk's ids depend on it), a `build()` callable that makes the chunk,
called at most once and before the next chunk is pulled, and an
optional `key()` callable that returns what the chunk holds without
reading any file's contents (paths, sizes, mtimes), as
JSON-serialisable data. A chunk with a `key` is checked by it and never
built unless the run needs its media; one without is built and checked
by its media. The default wraps each chunk `run_chunked_cli` yields,
built and keyless.

Override it when building is what costs and the walk knows a chunk's
items before reading them: yield the chunks `run_chunked_cli` yields,
in its order and at its boundaries, and wrap one you cannot count
without reading (a PDF's pages) as `DeferredChunk.built(medias)`. The
`server_folder` importer is the in-tree example; its folder walk is
`vtscore.datasets.loader.iter_folder_chunks_deferred`, which keys each
chunk by a `[relative path, size, mtime_ns]` row per file. A worked
override is in
[`docs/EXTENDING-plugins.md` § Deferred chunks](../../../docs/EXTENDING-plugins.md#deferred-chunks-for-a-resumed-cli-run).

## Reporting progress

```python
from vtscore.concurrency.progress import update_progress

update_progress("downloading", "Downloading file 3/10", 3, 10)
update_progress("embedding", "Embedding 7/10", 7, 10)
```

`update_progress()` resolves the progress sink the **calling thread**
bound, which for an importer's `run()` is the tracker behind this
import's own dashboard row. If you would rather hold the callback than
call the free function, `resolve_progress_callback()` from the same
module returns it; both come from the same per-thread lookup, and both
are inert when no load is in flight (a unit test calling your importer
directly, say).

There is no process-wide progress sink to fall back to: reporting from a
thread that bound nothing discards the tick. A worker thread you spawn
yourself must therefore bind the parent's sink before it reports -
capture `cb = resolve_progress_callback()` in the parent and call
`set_thread_progress(cb)` (same module) at the top of the worker.

Status strings are conventional, not enforced: `"downloading"`,
`"loading"` (what the default per-record loop emits), `"embedding"`,
`"importing"`. The dataset-loading pipeline keys on the
first `"embedding"` status to swap between the download
concurrency-gate and the embed concurrency-gate ([`vtscore/datasets/load_workers.py`](../../datasets/load_workers.py)),
so service-style importers that interleave both phases should emit the
right status string at each step.

## Entry-point registration

In-tree, drop the importer in
`vtscore/datasets/importers/<your_name>/__init__.py` and expose
`IMPORTER = YourImporter()`. Out-of-tree, ship a Python package whose
`pyproject.toml` declares the entry point:

```toml
[project]
name = "vtsearch-myimporter"
version = "0.1.0"
dependencies = ["vtsearch"]  # or vtscore once it's published standalone

[project.entry-points."vtscore.importers"]
my_importer = "my_pkg.importer:IMPORTER"
```

The value `my_pkg.importer:IMPORTER` must resolve to an
already-instantiated `DatasetImporter`; typically you point straight
at the module's `IMPORTER` sentinel. After `pip install`, the importer
appears in `list_importers()`, the `/api/dataset/all-importers`
endpoint, and `python app.py --list-plugins`.

Built-in plugins win on name clashes. A third-party entry point whose
import raises is logged as a warning and kept as a tombstone - left out of
`list_importers()`, re-raising its error if `get_importer()` hands it out -
so it can't block other plugins.

## Testing pattern

Library-tier importer tests live in `tests_lib/datasets/`, beside the
importers in `vtscore/datasets/importers/`, and don't touch Flask. Use the autouse fixtures
in [`tests_lib/conftest.py`](../../../tests_lib/conftest.py) (which
reset contexts and stub all embedders) and assert the importer is
discoverable, validates its fields correctly, and populates `medias`
with the right shape.

```python
# tests_lib/datasets/test_my_importer.py
from vtscore.datasets.importers import get_importer, list_importers
from my_pkg.importer import MyImporter


class TestMyImporterRegistration:
    def test_is_discovered(self):
        # Works whether you installed via entry point or dropped into
        # vtscore/datasets/importers/<name>/.
        names = [imp.name for imp in list_importers()]
        assert "my_importer" in names

    def test_metadata(self):
        imp = get_importer("my_importer")
        assert isinstance(imp, MyImporter)
        assert imp.display_name
        assert imp.fields


class TestMyImporterRun:
    def test_populates_medias(self, tmp_path):
        imp = MyImporter()
        medias: dict[int, dict] = {}
        imp.run({"path": str(tmp_path), "media_type": "audio"}, medias)
        assert medias
        for m in medias.values():
            assert m["media_type"] == "audio"
            assert m["origin"]["importer"] == "my_importer"
```

See [`tests_lib/datasets/test_synthetic_importer.py`](../../../tests_lib/datasets/test_synthetic_importer.py)
for a complete reference covering registration, field validation, and
run behaviour without any app dependency.

## Worked example

A minimal third-party importer that pulls records from a hypothetical
JSON-line catalogue API. Each line of the catalogue has an `id`, a
public `url`, and a pre-computed embedding (perfect for the
service-style hook path, because no per-file download or embedding is
needed).

```python
# my_pkg/catalogue_importer.py
from __future__ import annotations

import json
from typing import Any

import numpy as np

from vtscore.datasets.importers.base import DatasetImporter, PluginField
from vtscore.security.url_validation import fetch_validated_url


class CatalogueImporter(DatasetImporter):
    name = "catalogue"
    display_name = "Catalogue API"
    description = "Import audio clips from a remote JSON-line catalogue."
    icon = "\U0001f5c3"  # card-index
    fields = [
        PluginField(
            key="catalogue_url",
            label="Catalogue URL",
            field_type="url",
            description="HTTPS URL of the JSON-line catalogue.",
            required=True,
        ),
    ]

    def list_records(self, field_values: dict[str, Any]) -> list[dict]:
        # field_type="url" means the framework already ran validate_url on
        # this value (SSRF guard) before run() was reached - see
        # "Framework-side normalization" in the plugin README.
        # fetch_validated_url also re-checks every redirect hop and the
        # address each socket actually connects to (DNS rebinding).
        body = fetch_validated_url(field_values["catalogue_url"])
        return [json.loads(line) for line in body.splitlines() if line.strip()]

    def fetch_record(
        self,
        record: dict,
        field_values: dict[str, Any],
        thin: bool = False,
    ) -> dict | None:
        embedding = np.asarray(record["embedding"], dtype=np.float32)
        return {
            "media_type": "audio",
            "filename": record["id"] + ".wav",
            "md5": record["md5"],
            "embeddings": {"clap": embedding},
            "embedder": "clap",
            "media_bytes": None,
            "media_path": None,
            "media_url": record["url"],
            "duration": float(record.get("duration", 0)),
            "file_size": int(record.get("size", 0)),
            "category": "",
            "custom_metadata": {"Catalogue ID": record["id"]},
        }


IMPORTER = CatalogueImporter()
```

And the `pyproject.toml` snippet:

```toml
[project.entry-points."vtscore.importers"]
catalogue = "my_pkg.catalogue_importer:IMPORTER"
```

After `pip install`, the importer is discoverable via
`vtscore.datasets.importers.get_importer("catalogue")`, runnable from
the CLI as `python app.py --autodetect --importer catalogue
--catalogue-url https://… --settings settings.json`, and the dataset
loads with one media per catalogue line (no downloads, no embedding,
just the pre-computed vectors). The actual bytes are fetched lazily
when the UI needs to play a clip.
