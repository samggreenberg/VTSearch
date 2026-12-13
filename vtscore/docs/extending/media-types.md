# Adding a `MediaType`

A media type defines how `vtscore` handles a kind of content: which
file extensions to scan for during folder imports, how to serve a clip
over HTTP, which fields to surface in the labeling UI, and which
demo datasets ship with it. Media types live as sub-packages under
`vtscore.media.<type>/` and are auto-discovered by a sentinel scan at
import time - drop a directory in, expose a `MEDIA_TYPE` sentinel from
its `__init__.py`, and the rest of the system picks it up. Embedders
and clippers for the type live alongside in the same sub-package.

**App-side counterpart:** [`docs/EXTENDING-media.md § Adding a Media
Type`](../../../docs/EXTENDING-media.md#adding-a-media-type) covers
the same machinery from the app side; this guide focuses on the
library API and the per-type sub-package convention.

## Contents

- [Why add a media type vs. a converter](#why-add-a-media-type-vs-a-converter)
- [Sub-package layout](#sub-package-layout)
- [The `MediaType` contract](#the-mediatype-contract)
- [What happens automatically](#what-happens-automatically)
- [Worked example](#worked-example)
- [Testing pattern](#testing-pattern)

## Why add a media type vs. a converter

Add a media type when the content is genuinely new - point clouds, 3D
meshes, source code, MIDI - and you need its own embedder, its own
HTTP serving, and its own UI viewer. Add a [converter](converters.md)
instead when the content is just a different surface over an existing
type: OCR text from an image, a spectrogram view of audio, a thumbnail
of a PDF page. Converters compose with existing embedders; new media
types stand alone.

A new media type is a contract on five things: identity (`type_id`,
`name`, `icon`), file import (`file_extensions`,
`folder_import_name`), HTTP serving (`media_response`), viewer
behaviour (`loops`), and content extraction
(`load_media_data`). Everything else has a useful default.

## Sub-package layout

```
vtscore/media/<your_type>/
├── __init__.py            # exposes MEDIA_TYPE, CLIPPERS and (optionally) CLEANERS sentinels
├── media_type.py          # MediaType subclass
├── clipper.py             # MediaClipper subclasses (the "default" + any tiling variants)
├── cleaner.py             # optional MediaCleaner subclasses
├── embedder_<name>.py     # one file per embedder, each exposing EMBEDDER
└── embedder_<other>.py    # additional embedders
```

The discovery scan ([`vtscore/media/__init__.py`](../../media/__init__.py))
walks every sub-package of `vtscore.media`, imports the package, and:

- registers `MEDIA_TYPE` (a single `MediaType` instance) via
  `register()`;
- registers every clipper in the `CLIPPERS` list via
  `register_clipper()`;
- registers every cleaner in the `CLEANERS` list via
  `register_cleaner()`;
- scans the sub-package for any `embedder*.py` file or `embedder*/`
  sub-package, imports it, and registers its `EMBEDDER` sentinel via
  `register_embedder()`.

Symlinked embedder files and directories are loaded via
`importlib.util.spec_from_file_location`, so a custom embedder can
live outside the source tree and be wired in by symlinking one file.

## The `MediaType` contract

`vtscore.media.base.MediaType` ([`vtscore/media/base.py`](../../media/base.py))
is an ABC. Required overrides:

| Member | Type | Purpose |
|--------|------|---------|
| `type_id` (property) | `str` | Canonical identifier - `"audio"`, `"image"`, `"text"`, `"mesh3d"` |
| `name` (property) | `str` | Human-readable label |
| `icon` (property) | `str` | SVG icon-type name resolved by the frontend |
| `file_extensions` (property) | `list[str]` | Glob patterns like `["*.obj", "*.stl"]`, matched regardless of case (list each extension once, in lower case) |
| `loops` (property) | `bool` | True for content the viewer should auto-loop (audio, video) |
| `demo_datasets` (property) | `list[DemoDataset]` | Demo entries surfaced in `/api/dataset/demo-list` |
| `load_media_data(file_path, media_bytes=None)` | `(Path, bytes \| None) -> dict` | Type-specific fields to merge into the media dict; must include `"duration"`. Use `media_bytes` when the caller passes it instead of re-reading the file |
| `media_response(media)` | `(dict) -> MediaResponse` | Framework-agnostic HTTP response payload |

Optional overrides:

| Member | Default | Purpose |
|--------|---------|---------|
| `folder_import_name` | `type_id` | Alias used by folder-style importers |
| `dir_key` | `type_id + "_dir"` | Key in pickle files for external directories |
| `pickle_extra_fields` | `[]` | Custom clip-dict keys to preserve through pickle round-trip |
| `display_metadata(media)` | base fields | Extra fields surfaced in the labeling UI; merge the base's (see the rules below the table) |
| `image_response(media)` | `None` | A *paintable image* for the media, as a `MediaResponse` - the waveform, frame, or page a grid tile shows. `None` = this type has no visual form |
| `ensure_thumbnail_bytes(media)` | cached value | Build + memoise `media["thumbnail_bytes"]` from the media's *resolvable* bytes, for media that arrived with no readable file |
| `load_demo_source(...)` | raises `ValueError` | Download and embed one of this type's `demo_datasets` entries |
| `load_thin_media_data(file_path)` | `load_media_data` minus payload keys | Display fields for a *thin* (reference) load that keeps only `media_path` |
| `load_models()` | no-op | Legacy: load inline embedding models. Embedding belongs to a registered [embedder](embedders.md), so a new type leaves it alone |
| `embed_text(text)` | `None` | Legacy: inline text embedding, same story - leave it to the embedder |
| `has_thumbnail` | `False` | Class attr: `True` when items have a browsable still (every shipped type except `text`; audio uses its waveform). It picks the VTSBrowse bin shape (square with a thumbnail, hex without; [`vtscore/projection/pyramid.py`](../../projection/pyramid.py)). In VTSearch's Train and Tune pane, a type with no viewer of its own is shown in the image viewer, painting `image_response`, when this is `True`, and as a raw embed of `media_response` otherwise |
| `converts_to` | `[]` | Class attr: embeddable `type_id`s a non-embeddable type must be converted into (first = default) |
| `importable` | `True` | Whether users import this type directly; `False` for a type that only arises from converting another |

`embeddable` is derived, not overridden: it is `True` exactly when at least
one embedder is registered for the type.

Two rules bind overrides:

- **Always merge the base `display_metadata`.** Build your type-specific
  fields first, then end with
  `result.update({k: v for k, v in super().display_metadata(media).items() if k not in result})`,
  as every shipped override does. The base supplies Category, File Size,
  the `Clip *` provenance and the "AI Caption" / "AI Tags" signpost row; a
  type that returns its own dict silently drops them.
- **Pixel types report *displayed* `width` / `height`.** Every box in the
  system (clip boxes, face boxes, a user-drawn region) is expressed
  against the picture as displayed, i.e. after EXIF orientation. Decode
  through `vtscore.media.image.decode` (`decode_bounded`,
  `decode_bounded_rgb`, `open_upright`; `upright_size()` for a
  header-only size read). `open_image()` returns the untransposed original
  and is the exception, not the default.

### Half types

Two shipped types are *half types*. `document` is **convert-out**:
importable but not embeddable, with `converts_to = ["image", "text"]`, so
a PDF must pass through `document2image` or `document2text` before it can
be searched. `face` is **convert-in**: embeddable (the `face` embedder) but not
importable (`importable = False`, empty `file_extensions`), because face
crops only ever come from the `image2face` converter. A new type that fits
either shape sets the same attributes; nothing else special-cases them.

A convert-out type's media never reach the embed stage as they are. An
import that names the conversion gets it (a `source_specs` row, a demo's
`converter`). One that names none gets the type's **default** converter,
`vtscore.converters.default_converter_for(type_id)`: the converter into
`converts_to[0]`, or into the dataset's own type when the half type can
become it. A folder scan adds that row itself
(`vtscore.datasets.importers.base.with_default_conversions`), and whatever
an importer still hands over unconverted, a plugin's `run()` listing PDFs
for one, the load pipeline converts as a chain step ahead of embedding
(`vtscore.datasets.stages.clipper.convert_unembeddable_medias`). Each output
records the recipe on its origin, so a label on page 3 resolves back to the
PDF and re-renders page 3.

### `image_response` vs. `media_response`

`media_response` serves the media's **own** bytes, which for most types are
not an image: audio is a WAV, video an MP4, a document an
`application/pdf`. Everything that shows a *picture* of a media - the grid
tile, the VTSBrowse bin popup, the labeling thumbnail,
`GET /api/medias/<id>/image`, `/api/medias/<id>/thumbnail` and the Browse
map's batched `/api/medias/thumbnails` - calls
`image_response` instead, and falls back to a placeholder when it returns
`None`.

The shipped answers: audio returns its waveform PNG, video its mid-frame,
`document` its first page rasterised, `face` the crop itself. `text` has no
visual form and keeps the `None` default; the `image` type also keeps it,
because the routes stream an image media's source bytes directly without
consulting the hook.

```python
def image_response(self, media: dict) -> MediaResponse | None:
    thumb = self.ensure_thumbnail_bytes(media)
    if not thumb:
        return None
    return MediaResponse(
        data=thumb,
        mimetype="image/png",
        download_name=f"media_{media['id']}_thumb.png",
    )
```

### `ensure_thumbnail_bytes`

`load_media_data` covers media the loader can read from a file at ingest.
Some media have no file: an **archive-member** media
([`vtscore/datasets/importers/local_archive_member/`](../../datasets/importers/local_archive_member/))
carries only `{archive path, member}` and re-derives its bytes by streaming
one tar/zip member, so it leaves import with no thumbnail at all - and every
browse tile would otherwise stream and decode a member on the request
thread. Override `ensure_thumbnail_bytes` to generate one on demand; the
background warm-up
pass in [`vtscore/datasets/thumbnail_warm.py`](../../datasets/thumbnail_warm.py)
calls it per media after a load, and the serving path calls it too - so
route the `image_response` above through it and a warmed thumbnail is
byte-identical to a lazily generated one.

Two rules bind implementations: memoise onto `media["thumbnail_bytes"]`, and
**never** retain the resolved payload on the media - keeping member bytes out
of memory is the whole point of the archive-member importer. Like every
`thumbnail_bytes` these are in-memory only; they ride along on an explicit
save and are otherwise regenerated. The default is a plain read of what is
already cached, which is the right answer for a type with no cheap way to
build one.

`MediaResponse` is a small dataclass (`data`, `mimetype`,
`download_name`) that decouples the library from Flask
([`vtscore/media/base.py`](../../media/base.py)). The app-tier
route layer converts it into a `flask.Response`; library callers can
use the same value directly.

For text-type media, use the `_resolve_media_string(media)` helper to
honour `media_string` / `media_path` / `media_url` in priority order;
for binary media, use `_resolve_media_bytes(media)`, which also derives
a lazy clip's or an archive member's bytes before falling back to
`media_path` / `media_url`. Both are inherited from `MediaType`.

## What happens automatically

After registration:

| Subsystem | Behaviour |
|-----------|-----------|
| Folder import | Files matching `file_extensions` are scanned into media dicts; the embed stage then fills vectors from the default embedder for `type_id` |
| Generic media route | `GET /api/medias/<id>/media` calls your `media_response()` |
| Demo listing | Entries in `demo_datasets` appear in `/api/dataset/demo-list` |
| Pickle round-trip | Standard fields + anything in `pickle_extra_fields` survive export/import |
| Inventory | The type appears under the `media_types` family in `gather_plugins()` |

## Worked example

A minimal `mesh3d` type that handles `.obj` and `.stl` files. No
embedder yet - that lives in its own [embedder
guide](embedders.md) - just enough to load files into a dataset and
serve them over HTTP.

```python
# vtscore/media/mesh3d/media_type.py
from __future__ import annotations

from pathlib import Path

from vtscore.media.base import MediaResponse, MediaType


class Mesh3DMediaType(MediaType):
    """3D meshes (.obj, .stl)."""

    @property
    def type_id(self) -> str:
        return "mesh3d"

    @property
    def name(self) -> str:
        return "3D Mesh"

    @property
    def icon(self) -> str:
        return "cube"

    @property
    def file_extensions(self) -> list[str]:
        return ["*.obj", "*.stl"]

    @property
    def loops(self) -> bool:
        return False

    @property
    def demo_datasets(self) -> list:
        return []

    @property
    def pickle_extra_fields(self) -> list[str]:
        # Preserve our custom vertex / face counts across pickle round-trip.
        return ["vertex_count", "face_count"]

    def load_media_data(self, file_path: Path, media_bytes: bytes | None = None) -> dict:
        raw = media_bytes if media_bytes is not None else file_path.read_bytes()
        # Toy counts (OBJ "v"/"f" lines, ASCII-STL "vertex"/"facet" lines);
        # a real impl would parse properly.
        words = [ln.split(maxsplit=1)[0] for ln in raw.decode("ascii", errors="replace").splitlines() if ln.strip()]
        vertex_count = sum(w in ("v", "vertex") for w in words)
        face_count = sum(w in ("f", "facet") for w in words)
        return {
            "media_bytes": raw,
            "duration": 0,
            "vertex_count": vertex_count,
            "face_count": face_count,
        }

    def media_response(self, media: dict) -> MediaResponse:
        data = self._resolve_media_bytes(media)
        return MediaResponse(
            data=data or b"",
            mimetype="model/obj" if media.get("filename", "").endswith(".obj") else "model/stl",
            download_name=media.get("filename", "mesh"),
        )
```

The package wiring:

```python
# vtscore/media/mesh3d/__init__.py
from vtscore.media.mesh3d.media_type import Mesh3DMediaType

MEDIA_TYPE = Mesh3DMediaType()
CLIPPERS = []  # default to no clipping; add later if useful
```

That's the full library-tier contract for a new media type. The next
time `vtscore.media` is imported, the type is registered, files
matching `*.obj` / `*.stl` are picked up by folder importers, and
`/api/medias/<id>/media` serves the raw mesh bytes with the right
MIME type. To make it useful you also need at least one
[embedder](embedders.md) and probably a default [clipper](clippers.md)
that returns the mesh unchanged.

## Testing pattern

```python
# tests_lib/media/test_mesh3d_media_type.py
from pathlib import Path

from vtscore.media import get, get_by_folder_name


class TestMesh3DRegistration:
    def test_type_is_registered(self):
        mt = get("mesh3d")
        assert mt.type_id == "mesh3d"
        assert mt.file_extensions == ["*.obj", "*.stl"]

    def test_folder_import_name(self):
        # Default: folder_import_name == type_id
        mt = get_by_folder_name("mesh3d")
        assert mt.type_id == "mesh3d"


class TestMesh3DLoad:
    def test_load_media_data_counts_vertices(self, tmp_path: Path):
        mt = get("mesh3d")
        obj = tmp_path / "cube.obj"
        obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        data = mt.load_media_data(obj)
        assert data["vertex_count"] == 3
        assert data["face_count"] == 1
        assert data["duration"] == 0
```

Follow the pattern in [`tests_lib/media/`](../../../tests_lib/media/)
for media-type tests - the autouse fixtures stub every embedder, so
your test only needs to exercise the `MediaType` itself. If your type
needs a custom test medium, add a fixture under `tests_lib/fixtures/`
mirroring the audio / image / video pattern in
[`tests_lib/fixtures/medias.py`](../../../tests_lib/fixtures/medias.py).
