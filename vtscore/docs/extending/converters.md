# Writing a `MediaConverter`

A media converter transforms a media of one type into one or more
media of a **different** type: video → image (sampled frames), audio →
image (spectrogram), audio → text (ASR), image → text (OCR), document
→ image (rendered pages). Converters unlock cross-format access -
running an image embedder over audio via a spectrogram, surfacing
searchable text behind a scanned document - without requiring new
embedders. Subclass [`MediaConverter`](../../converters/base.py),
implement `source_type`, `target_type`, and
`convert(media, params=None)`, optionally
declare user-configurable parameters via `fields`, and expose a
module-level `CONVERTER` sentinel.

**App-side counterpart:** [`docs/EXTENDING-media.md § Adding a Media
Converter`](../../../docs/EXTENDING-media.md#adding-a-media-converter)
for how converters compose with importers. This guide focuses on the
library API and third-party packaging.

## Contents

- [When to write a converter](#when-to-write-a-converter)
- [The contract](#the-contract)
- [Where the file goes](#where-the-file-goes)
- [Parameters](#parameters)
- [Entry-point registration](#entry-point-registration)
- [Worked example](#worked-example)
- [Testing pattern](#testing-pattern)

## When to write a converter

Write a converter when an existing media type already has a good
embedder for the **target** representation and you want to feed
something else through it. Examples that ship in the box:

| Built-in | Source → Target | Why it's useful |
|----------|----------------|-----------------|
| `audio2image` | audio → image | Apply SigLIP / DINOv3 over spectrograms; visualise audio patterns |
| `audio2text` | audio → text | ASR (Whisper) so audio is searchable by text content |
| `image2text` | image → text | OCR so scanned text is searchable |
| `video2image` | video → image | Sample frames as separate images — a fixed count per video, or one frame every N seconds |
| `video2audio` | video → audio | Extract the audio track for CLAP embedding |
| `document2image` | document → image | Render PDF pages as searchable images |
| `document2text` | document → text | Extract embedded text from PDFs |
| `image2face` | image → face | Crop detected faces out of images, each embedded by the face provider as it is found (`face` is a convert-in type: this is the only way media of that type arise) |

If you instead want to add a new content kind (point clouds, 3D
meshes), write a [media type](media-types.md). If you want a different
encoder for the same kind, write an [embedder](embedders.md).

## The contract

`MediaConverter` is an ABC. Required overrides:

| Member | Type | Purpose |
|--------|------|---------|
| `source_type` (property) | `str` | The `type_id` of the input media type |
| `target_type` (property) | `str` | The `type_id` of the output media type |
| `convert(media, params=None)` | `(dict, dict\|None) -> list[dict]` | Convert one media into one or more target-type dicts |

**Both parameters are part of the signature.** The abstract method is
`convert(self, media, params=None)`; a subclass that declares
`convert(self, media)` raises `TypeError` on the first conversion,
because every framework call site passes a populated `params` dict.

`name` is auto-derived as `f"{source_type}2{target_type}"` - don't
override it (the app's demo picker rebuilds the name from the type
pair). It is the registry key, so two converters with the same
source / target pair clash: a third-party one is skipped in favour of the
built-in. Keep the pairing unique.

Optional overrides:

| Member | Default | Purpose |
|--------|---------|---------|
| `display_name` | derived | Human-readable label for the chooser UI |
| `description` | `""` | One-line description |
| `summary_template` | `""` | One-line import-row preview with `{key}` placeholders for parameter values (falls back to `description`) |
| `fields` | `[]` | User-configurable parameters |

**Don't override `convert_normalized()`** - it's the framework entry
point that wraps `convert()` (see below).

### What `convert()` returns

A list of dicts (empty list if conversion fails or produces no
output). Each dict must contain at minimum:

- `"filename"` - a descriptive name (e.g. `f"{source_stem}_page1.png"`);
- the data fields expected by the target media type (`media_bytes` +
  `duration` for image/audio/video; `media_string` for text);
- any extras the target media type's `pickle_extra_fields` declares
  (e.g. `width`, `height` for images).

Two optional keys every target type keeps:

- `"custom_metadata"` - a dict of per-item rows for the labeling UI's
  metadata grid (e.g. `{"Detection Confidence": 0.98}`).
  `convert_normalized()` also copies the source media's own
  `custom_metadata` onto each output that doesn't set one.
- `"source_box"` - where the output sat in its source image, as a
  normalised `[x0, y0, x1, y1]` in `[0, 1]` of the upright frame
  (`vtscore.media.provenance.SOURCE_BOX_FIELD`). Normalise against the
  image you detected on, so a downsampled decode needs no rescaling.
  `image2face` sets it on every face crop. It persists with the dataset
  and renders as a **Source Box** row.
- `"face_landmarks"` - a face crop's five landmarks (left eye, right eye,
  nose tip, left and right mouth corners), as `[[x, y], ...]` fractions of
  the output image as stored, so a crop you turned is measured after the
  turn (`vtscore.media.provenance.FACE_LANDMARKS_FIELD`). `image2face` sets
  it on every crop whose detection had landmarks. It persists with the
  dataset and is served on `POST /api/medias/batch`; it renders no row.

`convert()` does **not** populate `id`, `embeddings`, or `md5` - those
are filled in by the caller. Don't compute embeddings inside
`convert()`; the loader pipeline embeds the produced media afterwards.

### Reporting failures

Returning `[]` is how a converter says "no output" - but a *silent*
`[]` is indistinguishable from "this file legitimately had nothing in
it", and a corpus that fails on every item leaves the user with no
idea why. So say what went wrong, **through `logging`, never
`print()`**.

`print()` writes to stdout unconditionally: it can't be levelled,
filtered, routed to a file, or silenced by the embedding application,
and one bad corpus turns into thousands of unlabelled lines
interleaved with real output. `vtscore` is a library, so that choice
belongs to the caller, not to the converter.

Take a module-level logger and use it in every failure branch:

```python
import logging

logger = logging.getLogger(__name__)
```

| Situation | Call | Why |
|-----------|------|-----|
| Optional dependency missing | `logger.warning("audio2text requires openai-whisper: pip install openai-whisper")` | Expected and actionable; the traceback adds nothing |
| A per-item conversion failed, exception in hand | `logger.error("Transcription failed on %s", filename, exc_info=True)` | Unexpected; the traceback is the diagnostic |
| An external tool failed with its own diagnostic | `logger.error("ffmpeg failed for %s: %s", filename, stderr_text)` | The tool's stderr beats our call frames; skip `exc_info` |

Two conventions that matter:

- **Pass arguments lazily** (`logger.error("... %s", filename)`), not
  as an f-string. The formatting is skipped entirely when the record is
  filtered out.
- **Don't repeat the module or class name in the message.** The logger
  is already named `vtscore.converters.audio2text`, and every formatter
  prints it. Where a message does need to name the converter (install
  advice a user will read), use the registered `source2target` name
  they see in the UI, not the Python class name.

Every in-tree converter follows this; they are the templates worth
copying.

### Reading the source bytes

Read the input through `resolve_media_bytes(media)`
([`vtscore/converters/base.py`](../../converters/base.py)), not
`media["media_bytes"]`. In full-import mode the source dict carries
inline bytes, but a reference (*thin*) import hands the converter only
`{filename, media_path}` - so a converter that reads `media_bytes`
alone silently produces nothing for every thin import. The helper falls
back to reading `media_path` and returns `None` when neither yields
bytes.

### Reading parameters

User-supplied parameters arrive in the `params` dict, and by the time
`convert()` runs the framework has already validated and default-filled
it. Every in-tree call site (importer multi-media ingestion, the
converter-folder runner, the clipper-chain runner) goes through
`convert_normalized(media, params)`, which loads `params` through the
per-plugin marshmallow schema built from your `fields` - enforcing
declared `min` / `max` ranges and `select` whitelists, raising
`ValueError` on a bad value - and then fills every missing or
empty-string key with that field's `default`.

So inside `convert()` you can index `params[key]` directly: it is a
non-`None` dict in which every declared field key is present.

`self.get_param(params, key)` remains as a thin shim for third-party
call sites that invoke `convert()` by hand rather than
`convert_normalized()`; it does the same default fallback for a
`params` that may be `None` or partial. New code should prefer
`convert_normalized()` at the call site and plain indexing in the body.

Note that the converter `params` path is **not** the `field_values`
normalization pass described in the [plugin
README](README.md#framework-side-normalization): converter params are
shape-checked against the schema, but nothing strips whitespace,
substitutes `template_vars`, or runs the URL / server-path guards. A
converter that accepts a URL or a server path must validate it itself.

Values from web requests still arrive as strings for `text` fields, so
coerce explicitly (`int(value)`, `float(value)`) where the schema
doesn't already do it for you (`number` fields load as `int` / `float`).

## Where the file goes

In-tree, converters are **flat modules** under `vtscore.converters/`:

```
vtscore/converters/<source>2<target>.py
```

The registry ([`vtscore/converters/__init__.py`](../../converters/__init__.py))
scans this directory for `.py` files (excluding `__init__.py` and
`base.py`) and registers any module-level `CONVERTER` sentinel. No
`__init__.py` edits are needed for the discovery itself - it's
filesystem-driven. The package's `__init__.py` also re-exports the
built-in converter classes (all but `Image2FaceMediaConverter`) for
`from vtscore.converters import Audio2ImageMediaConverter` callers;
a new converter needn't be added there.

Out-of-tree, ship a Python distribution with a `vtscore.converters`
entry point (see below).

## Parameters

Converters declare user-configurable knobs the same way every other
plugin family does - a list of `PluginField`s
([`vtscore/plugins/field.py`](../../plugins/field.py)) on the
class. The audio→image spectrogram converter is a good reference for
the spread of field types (select, number with min/max/step) it can
accept; see [`vtscore/converters/audio2image.py`](../../converters/audio2image.py).

Field values flow into `convert(media, params)` as a flat dict keyed by
`PluginField.key`. The multi-media import flow stores per-row
`params` alongside each `SourceSpec`, so the same converter can run
twice in one dataset with different settings (e.g. a `video2image`
that samples 30 frames per video on one row and 5 frames on another).

**Not every field type applies.** A converter's parameters are tunables
for one transformation of media it is handed, so two field features the
form-driven families offer have no converter counterpart, and no route
serves them for converters:

- **`dynamic_options`.** `get_field_options()` exists to compute a list
  from what the user has entered so far, such as a remote account's
  queues once its token is filled in. A converter's choices depend on
  the server rather than on the form (the languages its OCR engine has
  models for, say), and that is known when the converter is built, so
  compute `options` then: in the class body, or by assigning
  `self.fields` in `__init__`. A `dynamic_options` select offers only
  its static `options`.
- **`"plugin_path"`.** A converter reads the media it is handed rather
  than browsing a tree. Ship what it needs with the converter, or take a
  plain `"text"` field, which renders as a text box. A `"plugin_path"`
  field renders as a plain text box too, with no **Browse** button.

Parameters also skip the URL and path guards the form-driven families
get (see [Framework-side
normalization](README.md#framework-side-normalization)), so a converter
that takes a path or a URL must validate it itself.

## Entry-point registration

Out-of-tree converters declare a `vtscore.converters` entry point that
resolves to the instantiated `CONVERTER` sentinel:

```toml
[project]
name = "vtsearch-my-converter"
version = "0.1.0"
dependencies = ["vtsearch"]

[project.entry-points."vtscore.converters"]
audio2text_whisperx = "my_pkg.audio2text_whisperx:CONVERTER"
```

Notice the entry-point **name** can differ from the converter's
auto-derived `name`. The registry keys on the derived
`source_type`/`target_type` name, so a third-party `audio2text`
converter would clash with the built-in `audio2text` and be skipped
(with a warning). Pick a source/target pair no built-in covers, or
contribute the improvement upstream.

## Worked example

A `video2text` converter that transcribes a video's soundtrack with
OpenAI Whisper. No built-in converts video straight to text (the
in-tree path is `video2audio` then `audio2text`), so the derived name
`video2text` is free. It declares two parameters: model size and
language.

```python
# my_pkg/video2text_whisper.py
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

from vtscore.converters.base import MediaConverter, resolve_media_bytes
from vtscore.plugins import PluginField

logger = logging.getLogger(__name__)


class Video2TextWhisperConverter(MediaConverter):
    """Transcribe a video's soundtrack to text using OpenAI Whisper."""

    display_name = "Video → Text (Whisper)"
    description = "Run OpenAI Whisper ASR on each video's audio track."
    fields = [
        PluginField(
            key="model_size",
            label="Whisper model size",
            field_type="select",
            options=["tiny", "base", "small", "medium", "large"],
            default="base",
            description="Larger models are slower but more accurate.",
            required=False,
        ),
        PluginField(
            key="language",
            label="Language code",
            field_type="text",
            default="",
            placeholder="auto-detect",
            description="ISO 639-1 code (e.g. 'en', 'es'); blank = auto-detect.",
            required=False,
        ),
    ]

    @property
    def source_type(self) -> str:
        return "video"

    @property
    def target_type(self) -> str:
        return "text"

    def convert(self, media: dict[str, Any], params: dict[str, Any] | None = None) -> list[dict]:
        # convert_normalized() default-filled every declared key, so both
        # of these are present. "language" defaults to "" (auto-detect).
        model_size = params["model_size"]
        language = params["language"] or None

        # Works for thin imports too, where only media_path is set.
        media_bytes = resolve_media_bytes(media)
        if not media_bytes:
            return []

        try:
            import whisper  # noqa: PLC0415
        except ImportError:
            logger.warning("video2text requires openai-whisper: pip install openai-whisper")
            return []

        suffix = Path(media.get("filename", "video.mp4")).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(media_bytes)
            tmp_path = tmp.name
        try:
            # Whisper decodes the audio track through ffmpeg itself.
            model = whisper.load_model(model_size)
            result = model.transcribe(tmp_path, language=language)
        except Exception:
            logger.error("Transcription failed on %s", media.get("filename"), exc_info=True)
            return []
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        text = (result.get("text") or "").strip()
        if not text:
            return []

        stem = Path(media.get("filename", "video.mp4")).stem
        return [{
            "filename": f"{stem}_transcript.txt",
            "media_string": text,
            "duration": 0,
        }]


CONVERTER = Video2TextWhisperConverter()
```

The `pyproject.toml`:

```toml
[project.entry-points."vtscore.converters"]
video2text_whisper = "my_pkg.video2text_whisper:CONVERTER"
```

After `pip install`, `get_converter("video2text")` returns it (the
registry key is the derived name, not the entry-point name).

## Testing pattern

Converter tests live in `tests/converters/` (app-tier) and
Most converter tests are app-tier because they exercise the
post-load-conversion pipeline. For library-only smoke tests, drop a
file in `tests_lib/converters/`:

```python
# tests_lib/converters/test_video2text_whisper.py
import importlib.util

import pytest

from vtscore.converters import get_converter, list_converters_for_source


class TestVideo2TextWhisperRegistration:
    def test_is_discoverable(self):
        names = [c.name for c in list_converters_for_source("video")]
        assert "video2text" in names

    def test_fields_have_defaults(self):
        conv = get_converter("video2text")
        assert {f.key: f.default for f in conv.fields} == {"model_size": "base", "language": ""}

    def test_params_are_default_filled(self):
        conv = get_converter("video2text")
        # convert_normalized() validates and default-fills before convert();
        # an empty media produces no output without touching Whisper.
        assert conv.convert_normalized({"filename": "a.mp4"}, {}) == []

    def test_rejects_an_unknown_model_size(self):
        conv = get_converter("video2text")
        with pytest.raises(ValueError):
            conv.convert_normalized({"filename": "a.mp4"}, {"model_size": "gigantic"})


@pytest.mark.skipif(importlib.util.find_spec("whisper") is None, reason="openai-whisper not installed")
def test_transcribes_a_real_clip(sample_video_bytes):  # your own fixture
    conv = get_converter("video2text")
    out = conv.convert_normalized({"filename": "a.mp4", "media_bytes": sample_video_bytes}, {"model_size": "tiny"})
    assert isinstance(out, list)
```

The built-in [`tests/converters/`](../../../tests/converters/) tests
are the long-form reference - they wire converters into a full dataset
load and assert the resulting media types end up correctly in
`medias`.
