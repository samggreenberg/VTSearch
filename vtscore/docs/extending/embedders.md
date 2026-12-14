# Writing a `MediaEmbedder`

A media embedder turns a media file (or a text query) into a fixed-size
vector in some embedding space. Each embedder belongs to exactly one
media type, but a type can have multiple embedders - see the generated
roster in [`docs/ML.md` § Embedding
Models](../../../docs/ML.md#embedding-models). Embedders
are auto-discovered: any `embedder_<name>.py` file (or `embedder_<name>/`
sub-package) inside a media-type sub-package gets imported, and its
module-level `EMBEDDER` sentinel is registered. Subclass
[`MediaEmbedder`](../../media/embedder.py)
([`vtscore/media/embedder.py`](../../media/embedder.py)), implement
two abstract methods, and expose the sentinel.

**App-side counterpart:** [`docs/EXTENDING-media.md § Adding a Media
Embedder`](../../../docs/EXTENDING-media.md#adding-a-media-embedder).
This guide focuses on the library API, the lazy-load pattern, and the
batch / bulk hooks.

## Contents

- [The contract](#the-contract)
- [Where the file goes](#where-the-file-goes)
- [Lazy model loading](#lazy-model-loading)
- [Embedding hooks: single, bulk, patch](#embedding-hooks-single-bulk-patch)
- [Decoding audio: use `decode_audio`, never `librosa.load`](#decoding-audio-use-decode_audio-never-librosaload)
- [Capability flags](#capability-flags)
- [Worked example](#worked-example)
- [Testing pattern](#testing-pattern)

## The contract

`MediaEmbedder` is an ABC. Subclasses must implement:

| Member | Type | Purpose |
|--------|------|---------|
| `name` (property) | `str` | Unique registry key - `"clap"`, `"siglip"`, `"my_embedder"` |
| `media_type_id` (property) | `str` | The `MediaType.type_id` this embedder works on |
| `_load_models_impl()` | `() -> None` | Idempotent model load - override this, NOT `load_models()` |
| `_embed_media_impl(media)` | `(dict) -> np.ndarray \| None` | Embed one media dict - override this, NOT `embed_media()` |

Optional but commonly overridden:

| Member | Default | Purpose |
|--------|---------|---------|
| `display_name` | `name` | Friendlier label for the picker UI |
| `embedding_dim` | `None` | Output dimensionality, declared without loading weights. Pre-computed vectors an importer tags with this embedder are width-checked against it, and tooling and the generated inventories read it. The built-ins all declare one |
| `model_id` | `None` | The exact downloadable checkpoint (Hub repo id, or a weights URL where there is none); the portable-detector bundle names it so a third party can reproduce the embedding space |
| `is_default` | `False` | Exactly one embedder per media type should return `True` - that one is what `embedders_for_type(t)[0]` returns |
| `_embed_text_impl(text)` | `None` | Text-query hook - override this, NOT `embed_text`, which L2-normalizes the result for you. Leave the default (and set `supports_text` to `False`, whose default is `True`) to disable text-query sort; otherwise return a vector in the same space as `_embed_media_impl` |
| `description_wrappers` | `[]` | Templates with `{text}` for enriched text embedding (e.g. `["the sound of {text}"]`); `embed_text_enriched(text)` averages over them. Keep the default unless you have measured that the ensemble beats the typed query on *your* checkpoint - it is a loss on most (#3127/#3341), and a sibling model's templates are not evidence |
| `embed_batch_size` | `$VTSEARCH_EMBED_BATCH_SIZE` | Items per forward pass. Override with a smaller value for tight VRAM budgets (typically video models that stack frames per clip) |
| `_embed_media_bulk_impl(medias)` | per-item loop | Native bulk hook for service embedders or batched GPU forward passes |
| `_patch_forward_impl(media)` | `None` | For patch-capable image encoders; required when `supports_patch_regions = True` |
| `models_loaded()` | `self._model is not None` | Whether the weights are already resident. Callers that must *plan around* the load read this - the text-sort progress bar drops its model-load step entirely when it is `True`. Override it only if you hold the backbone somewhere other than `self._model` (override `loaded_backbone()` in the same breath); the default's permanent `False` is safe but wrong |

Don't override the public methods `embed_media`, `embed_text`,
`embed_media_bulk`, `load_models`, or `patch_forward` - they wrap the
`_impl` hooks with shared locking, L2-normalization, and progress
dispatch.

Report progress through `self._on_progress`, and never assign to it:
embedders are process-wide singletons and the callback is per-thread, so
redirect one load with `with self.progress_scope(cb):` and silence a
background warm-up with `with self.silent_progress():`. The full
threading and progress contract is in [`packages/media.md` §
`MediaEmbedder`](../packages/media.md#mediaembedder---mediatext--vector).

## Where the file goes

In-tree:

```
vtscore/media/<media_type>/embedder_<name>.py
```

The discovery scan ([`vtscore/media/__init__.py`](../../media/__init__.py))
looks for any file matching `embedder*.py` (or any directory matching
`embedder*/` with an `__init__.py`) inside a media-type sub-package
and registers its `EMBEDDER` sentinel. A directory named exactly
`embedders/` is the exception: it is a container, scanned by the same
rules rather than loaded as one embedder. `image/` keeps its shipped
embedders there (`vtscore/media/image/embedders/`); either location works
for a new one.

Out-of-tree, the simplest path is to symlink your `embedder_<name>.py`
into the right directory - the scan uses
`importlib.util.spec_from_file_location` so symlinked files load
cleanly. There is no `vtscore.embedders` entry-point group; embedders
are tied to a specific media-type package by directory placement, or
registered by hand from your own code with
`vtscore.media.register_embedder(YourEmbedder())`.

## Lazy model loading

Embedders are instantiated at import time but should not load model
weights until they're first needed. The pattern:

```python
class MyEmbedder(MediaEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self._model = None  # populated on first call

    def _load_models_impl(self) -> None:
        if self._model is not None:
            return  # idempotent - concurrent callers all wait on the per-class lock
        from somewhere import HeavyModel  # imports inside method = lazy
        cache_dir = embedder_load_setup(self._on_progress, "Loading MyModel weights…")
        self._model = HeavyModel.from_pretrained("…", cache_dir=cache_dir)
```

Three helpers in [`vtscore/media/load_progress.py`](../../media/load_progress.py),
re-exported from [`vtscore.media.embedder`](../../media/embedder.py) along with
everything else in that module, keep heavy loads non-blocking from the UI's
point of view:

- `embedder_load_setup(on_progress, message)` - calls
  `ensure_torch_configured()`, emits an initial progress event, and
  returns the model cache directory as a string. Use it at the top of
  every `_load_models_impl()`.
- `timed_progress(on_progress, status, message, ...)` - context
  manager that appends an elapsed-time suffix to a long-running
  import or load step every second, so the UI doesn't look frozen.
  Pass `est_modules=IMPORT_MODULE_ESTIMATES["<lib>"]` to *drive* the
  bar from the live `sys.modules` delta: it starts at 0 %, climbs as
  submodules load, and is clamped below 100 % until the import returns
  (so a still-importing step never reads as done). Without it the
  passed `current`/`total` are forwarded unchanged.
- `load_pretrained_local_first(load_fn, *args, **kw)` - tries
  `local_files_only=True` first so a slow Hub round-trip doesn't
  stall a cached model load, then falls back to a network load with
  retry / backoff for transient 5xx errors.

The framework writes downloaded weights to
`vtscore.config.MODELS_CACHE_DIR` (which honours `VTSEARCH_MODELS_DIR`,
falling back to `models/` under `vtscore.config.DATA_DIR`). Library callers running outside an app shim
should reference this constant directly:

```python
from vtscore.config import MODELS_CACHE_DIR
cache_dir = str(MODELS_CACHE_DIR)
```

Do **not** add a hardcoded `data/models/` path or invent your own
cache directory.

## Embedding hooks: single, bulk, patch

`embed_media(media)` acquires the global `_embed_lock` and dispatches
to `_embed_media_impl(media)`. The lock serialises every forward pass
across every embedder type, which prevents two CLIP models from
fighting over GPU memory.

`embed_media_bulk(medias)` is the bulk entry point. The default
`_embed_media_bulk_impl` loops over `embed_media` and emits per-item
progress through `self._on_progress("embedding", ..., i, total)` - fine
for embedders that don't batch internally. Override
`_embed_media_bulk_impl` when:

- the underlying model accepts a batch tensor and you want to fuse N
  forward passes into one;
- the source is a remote service that accepts many items per request;
- you want to issue concurrent fetches via a thread pool.

Overrides that batch internally are responsible for emitting their own
progress updates. `embed_medias(dict[int, dict])` is a sugar wrapper
that delegates to `embed_media_bulk` and returns id-keyed vectors.
Importers never call an embedder themselves: the load pipeline's embed
stage (`vtscore.datasets.stages.embedding.embed_missing`) bulk-embeds
whatever they return without a vector.

`patch_forward(media)` is for patch-based image encoders (DINOv2,
DINOv3, EUPE). Set `supports_patch_regions = True` and implement
`_patch_forward_impl(media)` returning a `PatchEmbedOutput`
([`vtscore/media/patch_embed.py`](../../media/patch_embed.py)). The
dataset loader gates on the flag - single-vector embedders leave the
default in place and the patch pipeline skips their datasets entirely.

## Decoding audio: use `decode_audio`, never `librosa.load`

Any plugin that turns audio into samples - an embedder, a clipper, a
converter, a captioner - must go through
[`vtscore.media.audio.decode.decode_audio`](../../media/audio/decode.py):

```python
from vtscore.media.audio.decode import decode_audio

samples, sr = decode_audio(source, sr=MY_SAMPLE_RATE, mono=True)
```

*source* may be a path, raw `bytes`, or a file-like object; the return is a
C-contiguous `float32` array in [-1, 1], mono-downmixed by channel mean, at
`sr` (or the native rate when `sr=None`). `offset` / `duration` (seconds)
select a window before any resampling. Failure raises `AudioDecodeError`.

Do **not** call `librosa.load`. It falls back to `audioread` for every
container `libsndfile` can't parse - which is all of AAC/M4A/MP4 - and that
fallback is removed in librosa 1.0, so those codecs would break silently.
`decode_audio` uses `soundfile` for the native formats and pipes everything
else through the bundled ffmpeg over `stdin`; only a container that needs a
seekable input (an MP4/M4A with a trailing `moov` atom) spills to a temp
file. librosa is still the right tool for *analysis*
(`librosa.effects.split`, `librosa.feature.melspectrogram`, `librosa.cqt`);
it is only `load` that is off-limits.

## Capability flags

These flags on the subclass change framework behaviour. They are
read-only properties on the base class, so override them with
`@property` rather than assigning a class attribute:

```python
@property
def supports_text(self) -> bool:
    return False
```

| Flag | Default | When to set |
|------|---------|-------------|
| `supports_text` | `True` | Set `False` for vision-only or patch-only encoders that don't have a text tower. The frontend hides text-search affordances for datasets using them. |
| `supports_patch_regions` | `False` | Set `True` for patch-based image encoders that implement `_patch_forward_impl`. The dataset loader runs the patch pass after the standard CLS pass. |
| `supports_geometric_verification` | `False` | Set `True` for structural (local-feature) encoders that implement `_local_features_forward_impl`. The dataset loader then stores a `StructuralFeatures` per image as `media["local_features"]` for the geometric re-rank, skipping media your `_embed_media_bulk_impl` already stored them on (how the shipped SIFT/VLAD embedders detect once per image). Media-agnostic by design, so an audio fingerprint backend can reuse it. |
| `supports_tiled_stage1` | `False` | Set `True` only for structural document-page encoders whose datasets should carry `media["tile_vectors"]` (`vtscore/media/structural/structural_tiles.py`); you must then override `tile_vectors_forward_bulk`. |
| `license_notice` | `None` | Non-`None` when the upstream weights carry a usage restriction (e.g. FAIR Noncommercial). The frontend surfaces this as a warning chip in the picker. |
| `eval_only` | `False` | Set `True` for a research arm: still resolvable by name through `get_embedder()`, but withheld from every picker, from the per-media-type default and from `GET /api/embedders`. |

All but `eval_only` and `supports_tiled_stage1` appear in
`MediaEmbedder.to_dict()` and the `GET /api/embedders` payload.

## Worked example

A minimal text embedder wrapping a `sentence-transformers` model. The
embedder lives alongside the existing text type (`vtscore/media/text/`)
and ships its own embedder package or symlinks in.

```python
# vtscore/media/text/embedder_minilm.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from vtscore.media.embedder import (
    IMPORT_MODULE_ESTIMATES,
    MediaEmbedder,
    embedder_load_setup,
    intercept_tqdm_progress,
    load_pretrained_local_first,
    timed_progress,
)


class TextMiniLMEmbedder(MediaEmbedder):
    """all-MiniLM-L6-v2 (sentence-transformers) - 384-dim text encoder."""

    def __init__(self) -> None:
        super().__init__()
        self._model: Any = None

    # -- Identity ------------------------------------------------------

    @property
    def name(self) -> str:
        return "minilm"

    @property
    def display_name(self) -> str:
        return "MiniLM (general text)"

    @property
    def media_type_id(self) -> str:
        return "text"

    @property
    def embedding_dim(self) -> int:
        return 384

    @property
    def is_default(self) -> bool:
        return False  # E5 stays default; this is an alternative

    # -- Model lifecycle ----------------------------------------------

    def _load_models_impl(self) -> None:
        if self._model is not None:
            return
        with timed_progress(
            self._on_progress,
            "loading",
            "Importing sentence-transformers…",
            est_modules=IMPORT_MODULE_ESTIMATES["sentence_transformers"],
        ):
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        cache_dir = embedder_load_setup(self._on_progress, "Loading MiniLM weights…")
        with intercept_tqdm_progress(self._on_progress):
            self._model = load_pretrained_local_first(
                SentenceTransformer,
                "sentence-transformers/all-MiniLM-L6-v2",
                cache_folder=cache_dir,
            )

    # -- Embedding -----------------------------------------------------

    def _embed_media_impl(self, media: dict) -> Optional[np.ndarray]:
        if self._model is None:
            self.load_models()
        text = media.get("media_string")
        if text is None and media.get("media_path"):
            text = Path(media["media_path"]).read_text(errors="replace")[:8000]
        if not text:
            return None
        return self._model.encode(text)  # embed_media() L2-normalizes it

    def _embed_text_impl(self, text: str) -> Optional[np.ndarray]:
        # Override the hook, not embed_text(): the public wrapper
        # L2-normalizes whatever this returns.
        if self._model is None:
            self.load_models()
        return self._model.encode(text)


EMBEDDER = TextMiniLMEmbedder()
```

That's the full library-side contract. Drop the file into
`vtscore/media/text/embedder_minilm.py` and the next import of
`vtscore.media` auto-discovers it. No `__init__.py` edits needed -
the per-file embedder scan handles registration.

## Testing pattern

Library tests for embedders live in `tests_lib/media/`, beside the
embedders in `vtscore/media/`. The autouse `_stub_embedding_models` fixture in
[`tests_lib/conftest.py`](../../../tests_lib/conftest.py) stubs every
built-in embedder so test runs don't download model weights;
**your test must construct your real embedder explicitly** if you
want to exercise its load path.

```python
# tests_lib/media/test_minilm_embedder.py
import numpy as np
import pytest

from vtscore.media import embedders_for_type, get_embedder


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


class TestMiniLMRegistration:
    def test_is_registered(self):
        names = [e.name for e in embedders_for_type("text")]
        assert "minilm" in names

    def test_is_not_default(self):
        emb = get_embedder("minilm")
        assert emb.is_default is False


class TestMiniLMEmbed:
    @pytest.mark.skipif(
        not _has_module("sentence_transformers"),
        reason="sentence-transformers not installed",
    )
    def test_embed_text_returns_vector(self):
        from vtscore.media.text.embedder_minilm import TextMiniLMEmbedder

        emb = TextMiniLMEmbedder()
        vec = emb.embed_text("hello world")
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (384,)
        # Normalized
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4
```

See [`tests_lib/media/test_new_embedders.py`](../../../tests_lib/media/test_new_embedders.py)
for a longer reference covering registration, capability flags, and
basic embed behaviour. Network-dependent or GPU-only paths belong
under `tests_lib/gpu/` (excluded by default; run with `-m gpu`).
