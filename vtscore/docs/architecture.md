# vtscore Architecture

This document explains how `vtscore` is structured, why each piece exists,
and how the boundary between library and application is drawn. Read
[concepts.md](concepts.md) first if the words *Media*, *Origin*, *LabelSet*,
or *Context* are unfamiliar - this doc assumes them.

## Contents

1. [System overview](#system-overview)
2. [The seven seams](#the-seven-seams)
3. [Resolution chain for "active context"](#resolution-chain-for-active-context)
4. [The CoreConfig bridge](#the-coreconfig-bridge)
5. [Plugin discovery](#plugin-discovery)
6. [Threading model](#threading-model)
7. [The no-persisted-vectors rule](#the-no-persisted-vectors-rule)
8. [Directory map](#directory-map)
9. [Import paths](#import-paths-read-before-copy-pasting)
10. [Dependency direction](#dependency-direction)

---

## System overview

`vtscore` does three things and only three things:

1. **Turn media into embeddings.** Audio, images, text, video, documents go
   in via a `MediaEmbedder`; fixed-dimensional `(D,)` numpy vectors come
   out.
2. **Train a linear SVM head on user-labelled embeddings.** Voted-good
   and voted-bad media become `(X, y)`; a `Linear(D, 1)` head plus a calibrated
   threshold comes out. See [`docs/ML.md`](../../docs/ML.md) for why the head is
   linear and where the older MLP path survives.
3. **Score new media against a trained detector.** A new dataset is loaded,
   embedded, and ranked by the detector; the top results are exported.

Everything else in the library exists to make those three flows reliable,
extensible, and reproducible:

- `vtscore.datasets` holds the data formats and loaders.
- `vtscore.embedding` and `vtscore.media` hold the per-format embedder
  implementations.
- `vtscore.training` holds the classifier-head / threshold primitives.
- `vtscore.detectors` orchestrates the full train→score→persist cycle.
- `vtscore.plugins` plus the per-family registries make every component
  swappable and third-party-extensible.
- `vtscore.state`, `vtscore.concurrency`, `vtscore.security` and
  `vtscore.config` are the runtime substrate that keeps the rest honest.

The companion `vtsearch` app wraps all of this with Flask routes, an Angular
SPA, a settings system, and per-user authentication. The library knows
nothing about any of those.

## The seven seams

Splitting `vtsearch` into a library plus an application meant cutting seven
distinct couplings between core code and app code. Every seam below was
detangled before `vtscore` could ship as a standalone package; together
they define the library's interface boundary.

| # | Seam | What used to leak | How the library decouples it |
|---|------|-------------------|-----|
| 1 | **Flask** | `flask.g` reads in `state.core` and `detectors.workflow` | Pluggable context resolvers (`register_dataset_context_resolver`, `register_detector_context_resolver`) plus the current-user resolver (`register_request_user_resolver`, backing `vtscore.state.current_user.get_current_user`); the Flask wiring lives in `vtsearch/seam_wiring.py` and `vtsearch/auth/`. |
| 2 | **Settings** | Library code read `vtsearch.settings.get_*` directly | `CoreConfig` dataclass carries every knob library code consumes; `CoreConfig.from_settings()` is the bridge the app installs via `register_core_config_builder()`. |
| 3 | **Global state** | Library code imported the `medias`, `good_votes`, … proxies | `DatasetContext` / `DetectorContext` are the library primitives; the proxies stayed app-side in `vtsearch/state_proxies.py`. |
| 4 | **Filesystem** | Hardcoded `"data/"` paths scattered around | Every path routes through `vtscore.config.DATA_DIR` (honouring `$VTSEARCH_DATA_DIR`), snapshotted into `CoreConfig.data_dir`. |
| 5 | **Plugin discovery** | Module scan over `vtsearch.<family>` package paths | Generic `PluginRegistry[T]` walks any package by name + sentinel; library families register under `vtscore.<family>` entry-point groups, app families stay `vtsearch.<family>`. |
| 6 | **Pickle compatibility** | Risk that old pickles referenced `vtsearch.*` classes | `safe_pickle_load`'s allowlist admits only plain Python containers and numpy arrays, so no saved artefact can reference an app class. |
| 7 | **Test suite** | `tests/` reached into Flask, settings, auth | `tests_lib/` holds one folder per `vtscore` package, with Flask-free fixtures; `./run-tests.sh vtscore-clean` runs them under a meta-path hook (`tests_lib/flask_blocker.py`) that refuses `flask` / `werkzeug` / `flask_smorest`. |

If you find code in `vtscore/` that violates one of these seams, it's a bug.
The one-way dependency is enforced by a test; see
[Dependency direction](#dependency-direction).

## Resolution chain for "active context"

The library is multi-context: many `DatasetContext`s and `DetectorContext`s
can be loaded at once, and any given call needs to know which one to
operate on. There is **no implicit global default** - that's the point of
the resolution chain.

For each of dataset and detector context, the resolution order is (highest
precedence first):

1. **Explicit override** via `override_detector_context(ctx)`. Used by the
   detector workflow (`vtscore/detectors/workflow.py:apply_and_retrain`)
   when it needs to swap the active detector mid-request without touching
   the request-scoped state. This step exists for detectors only - there is
   no `override_dataset_context`, because nothing has needed to swap the
   active *dataset* inside a call it doesn't own.
2. **Installed resolver hook** via `register_dataset_context_resolver(fn)`
   / `register_detector_context_resolver(fn)`. The Flask shim installs
   resolvers that read from `flask.g` - these are how route handlers see
   the dataset / detector implied by the `X-Dataset-Id` / `X-Detector-Id`
   request headers.
3. **Thread-local** set via `set_thread_dataset_context(ctx)` /
   `set_thread_detector_context(ctx)` (or their save-and-restore
   context-manager forms `thread_dataset_context` / `thread_detector_context`).
   Used by background threads spawned from a request handler (so per-thread
   state doesn't collide).
4. **The request-missing sentinel**, when a host app has registered a
   request-context predicate and the current request named no dataset /
   detector. Reads see an empty context; writes raise
   `vtscore.state.core.RequestMissingContextError` rather than silently
   polluting shared state.
5. **A process-wide empty fallback context**, for CLI and library callers
   outside any request.

Note what step 5 means: `get_active_context()` and
`get_active_detector_context()` always return a context object, never
`None`. The fallback is deliberately *empty* rather than "the first loaded
one" - but it is shared, so a library caller that skips step 3 is writing
into the same object as every other caller that skipped it. Bind a context
explicitly.

```python
# Library consumer with no Flask, no threads - just call the API directly.
from vtscore.state import (
    DatasetContext,
    register_context,
    set_thread_dataset_context,
)

ctx = DatasetContext(dataset_id="my-dataset")
register_context(ctx)
set_thread_dataset_context(ctx)   # makes ctx the active context
# … library calls now resolve to ctx
```

```python
# Override scope - beats both resolver and thread-local for the duration
# of the block.
from vtscore.state import override_detector_context

with override_detector_context(other_ctx):
    apply_and_retrain(...)  # operates on other_ctx
```

For a request-oriented host, install a resolver hook instead of binding
per thread; [integration.md](integration.md#hook-2-register__context_resolver)
shows the wiring with a `ContextVar`.

## The CoreConfig bridge

`vtscore.config.CoreConfig` is a dataclass holding every settings knob the
library actually reads:

- ML knobs: `calibrate_count`, `calibration_fraction`,
  `enrich_descriptions`, `autopilot_goal_diversity`.
- Filesystem knobs: `data_dir`, `saved_datasets_dir`, `detectors_dir`.
- Concurrency knobs: `max_concurrent_dataset_downloads`,
  `max_concurrent_dataset_embeddings`.
- Lifecycle knobs: `autofind_detectors`, `dataset_max_age_days`.
- Optional, defaulted fields: `autofind_exporter`,
  `autofind_exporter_field_values`, `autofind_cli_delete_dataset`,
  `projection_n_neighbors`,
  `projection_min_dist`, `projection_compress`, `signpost_captioner`,
  `signpost_vocab`, `signpost_labeler`, `signpost_llm_provider`,
  `signpost_llm_model`, `signpost_llm_base_url`, `default_labelset_source`, `detector_sharing_source`,
  `labelset_source_push_interval`, `beta`
  (the balance new detectors are seeded with), and the deprecated
  `hide_ingest_eta` (ignored) and `inclusion` (only `0` is accepted).

Every field without a default is required, so constructing one by hand
means passing all eleven (as below).

Library code reads one knob at a time, where it needs it, with
`vtscore.config.get_setting(name)` - the field names are the setting
names. It answers from the getter a host registered for that knob with
`register_setting_getter()`, else that field of the `CoreConfig` a
builder registered with `register_core_config_builder()` returns, else
the field's default. In the VTSearch app the getters are installed by
`register_app_setting_getters` in `vtsearch/seam_wiring.py`, one per
knob, each reading `vtsearch.settings` live for the current user - so a
read costs the one setting it asks about, not a snapshot of all of them.

**Library-only consumers install a builder** if they use anything that
reads configuration internally - detector storage
(`vtscore.detectors.store`), the dataset registry, the load pipeline and
the balance accessors (`vtscore.state.get_beta`) all call `get_setting()`
themselves. The builder is called with one positional `settings_path`
argument, so declare it even if you ignore it, and can simply return a
fixed value built once:

```python
from pathlib import Path

from vtscore.config import CoreConfig, register_core_config_builder

config = CoreConfig(
    data_dir=Path("/var/lib/myapp/data"),
    saved_datasets_dir=Path("/var/lib/myapp/datasets"),
    detectors_dir=Path("/var/lib/myapp/detectors"),
    max_concurrent_dataset_downloads=2,
    max_concurrent_dataset_embeddings=1,
    autofind_detectors=(),
    dataset_max_age_days=None,
    calibrate_count=2,
    calibration_fraction=0.5,
    enrich_descriptions=False,
    autopilot_goal_diversity=8,
)
register_core_config_builder(lambda _settings_path=None: config)
```

Pure functions that take their inputs as arguments (`train_model`,
`load_dataset_from_folder`, `embed_missing`, …) need no builder at all.
With no builder and no getters, a knob that has a `CoreConfig` default
reads it, but a required one - `detectors_dir`, `calibrate_count`, … -
raises a clear `RuntimeError`. That's intentional - silent fallback to
"some default" for where your detectors live would mask integration bugs.

`CoreConfig.from_settings()` still returns the whole bundle for a caller
that wants it (the builder's config, or one assembled from
`get_setting()`), but library code no longer calls it: it was meant to be
built once per request and passed down, and instead every caller built
one to read a field or two (#4997).

## Plugin discovery

Every plugin family in `vtscore` follows the same shape:

1. A base ABC (`DatasetImporter`, `ResultsExporter`, `MediaConverter`, …)
2. A sentinel attribute name (`IMPORTER`, `EXPORTER`, `CONVERTER`, …)
3. A `PluginRegistry[T]` constructed with that sentinel, eager by default
4. An optional `importlib.metadata` entry-point group (`vtscore.<family>`)
   that third-party packages can register under

Discovery happens at registry-construction time - by the time
`vtscore.datasets.importers.__init__` returns, every importer module in
the package has been imported, every `IMPORTER` sentinel harvested, and
every `vtscore.importers` entry point loaded. Built-ins win on name clash
(the clashing entry point is skipped with a warning). An entry point whose
own import raises is logged as a warning and registered as a *tombstone*:
it is left out of `list_*()` but `get_*()` still resolves it, and using it
re-raises the original error.

Media types, embedders, clippers and cleaners are the exception: they are
found by the `vtscore.media` sub-package scan only, with no entry-point
group.

See [packages/plugins.md](packages/plugins.md) for the full mechanics and
[extending/README.md](extending/README.md) for plugin-authoring guides.

## Threading model

The library is designed to be used from multiple threads, with these
ground rules:

- **All mutable state is RLock-protected.** The single `_state_lock` in
  `vtscore/state/primitives.py` covers `DatasetContext` and `DetectorContext`
  mutation. Using an RLock (not a plain Lock) lets one public function
  call another safely - for example `apply_label()` calls
  `add_label_to_history()` while holding the lock.
- **Registry *lookups* are deliberately outside it.** `get_context` /
  `get_detector_context` take a separate `_context_registry_lock`, held
  only across a dict operation, so asking "is this ID loaded?" never
  queues behind a long `_state_lock` holder. Writers take `_state_lock`
  first and the registry lock inside it.
- **Thread-local progress callbacks.** An embedder's progress callback is
  thread-scoped (`MediaEmbedder.progress_scope(cb)`), and
  `vtscore.concurrency.progress.set_thread_progress(cb)` binds a per-thread
  sink for long-running operations, so parallel ingestion threads report
  progress without clobbering each other.
- **Per-thread context binding.** `set_thread_dataset_context()` /
  `set_thread_detector_context()` are how background threads tell the
  library which context they're operating on. The dataset-load and
  learned-sort job managers do this automatically when they spawn workers.
- **Deterministic training.** `train_model` takes a seed (default 42).
  The production linear-SVM head is fitted by liblinear, which touches no
  global RNG; the BCE heads use a local `torch.Generator` and wrap
  `nn.Dropout` initialisation in `torch.random.fork_rng()`. Either way,
  parallel training calls don't race on the global RNG.

What the library **doesn't** do is take responsibility for serialising
your job queue. If you want to train two detectors at once, you can - but
you allocate the threads and supply the contexts.

## The no-persisted-vectors rule

Read this once and the persistence story makes sense.

**Trained model weights and embeddings live in memory only.** They are never
serialised to disk, never written to `data/settings.json`, never embedded
inside a detector JSON file, never persisted anywhere.

The reasoning:

- **Embedder version drift** would silently break everything. If a saved
  pickle held an `nn.Sequential` with weights, and the embedder model
  version changed between save and load, the dimensions would still match
  but the semantics wouldn't. By forcing every load to re-derive embeddings
  from origins against the *active* embedder, drift is impossible by
  construction.
- **Cross-machine portability** is automatic. An origin like
  `{"importer": "server_folder", "params": {"path": "/data/audio"}}` is a
  reference, not a binary. Move the labelset to another machine that has
  the same files, point it at a compatible dataset, and the detector
  retrains itself.
- **Disk usage stays small.** Detectors are JSON files of a few KB. The
  expensive embeddings are the consumer's responsibility (or they're
  rebuilt on demand).

The single exception is **dataset pickle files**, which are by design a
`(medias, embeddings)` snapshot - they *are* the dataset, not a cache.
They round-trip through `pickle.dump` / `safe_pickle_load`, with the
unpickler's allowlist preventing any non-numpy class reference. Caches
derived purely from a registered pickle's own contents - the
`<stem>.embmat.npy` / `<stem>.embids.npy` embedding-matrix sidecar written
beside it (`vtscore/embedding/matrix.py`), and the coverage atlas cached
inside the pickle itself - fall under the same exception:
they hold nothing the pickle doesn't, are validated against the live id set
on read, and cost only time to lose.

## Directory map

Top level only, plus the sub-directories a plugin author touches. Every
package has a guide in [`packages/`](README.md#package-reference).

```
vtscore/
├── __init__.py                 # __version__ (manual semver)
├── config/                     # CoreConfig, DATA_DIR / MODELS_CACHE_DIR, model IDs, runtime tunables, cuML routing
├── cli/                        # autodetect CLI, one module per stage: entry points, YAML pipeline, text/NDJSON progress
├── host/                       # the no-op achievement hook the app fills in; snapshot/restore of every host hook (for tests)
├── datasets/                   # origins, labelsets, loaders, registry, split, load pipeline
│   ├── importers/              # DatasetImporter family (IMPORTER sentinel, one sub-package each)
│   ├── sources/                # MediaSource family (SOURCE sentinel, one flat module each)
│   └── stages/                 # load-pipeline stages, e.g. stages/embedding.py (embed_missing)
├── datasource_importers/       # single-item exemplar importers (DATASOURCE_IMPORTER)
├── seed_importers/             # unlabeled seed-batch importers (SEED_IMPORTER)
├── media/                      # MediaType / MediaEmbedder / MediaClipper / MediaCleaner ABCs + registries
│   ├── audio/ image/ text/ video/            # full media types
│   ├── document/               # convert-out half type (must be converted to image/text)
│   └── face/                   # convert-in half type (produced by image2face, never imported)
├── embedding/                  # embed helpers, loader/preload, cached (N, D) matrix
├── training/                   # heads (centroid-started linear SVM; arms), thresholds, SVM, region similarity
├── detectors/                  # detector lifecycle: registry, store, training, workflow, resolver, sync
├── eval/                       # offline evaluation runners + metrics
├── converters/                 # MediaConverter family (CONVERTER sentinel, one flat module each)
├── exporters/                  # ResultsExporter family (EXPORTER sentinel)
├── labels/                     # LabelImporter + LabelsetSource families, label sync
├── plugins/                    # PluginRegistry, PluginField, normalisation, inventory
├── state/                      # DatasetContext, DetectorContext, vote / click ops, current user
├── coverage/                   # Coverage Atlas
├── projection/                 # VTSBrowse UMAP layout, tile pyramid, signposts
├── timing/                     # per-step weights behind progress bars
├── sync/                       # SyncSource[L, S] ABC
├── concurrency/                # namespace package: async jobs, memory budget, progress, the port lock
├── security/                   # namespace package: path / URL validation, safe pickle, login
├── utils/                      # hit dicts, hashing, score sanitisation, plugin file I/O, synthetic media
└── docs/                       # this directory
```

## Import paths (read before copy-pasting)

The package guides under [`packages/`](README.md#package-reference) group
symbols **by intent**, not by import path. A package's `__init__.py` is not
a re-export contract: several packages expose nothing at their root, and two
have no `__init__.py` at all (PEP 420 namespace packages). When an example
elsewhere in these docs shows a symbol without a full dotted path, this table
is the authority on where to import it from.

| Package | How to import |
|---------|---------------|
| `vtscore.config` | Package (`vtscore/config/`), everything public re-exported from its `__init__`: `from vtscore.config import CoreConfig, DATA_DIR`. (`vtscore.gpu_backends` is a deprecated alias of `vtscore.config.gpu_backends`.) |
| `vtscore.datasets` | Re-exports the loader / importer-registry / `Origin` / `LabelSet` surface. Per-dataset demo metadata helpers live in their own submodules. Media sources: `vtscore.datasets.sources` (`MediaSource`, `MediaItem`, `get_source_for_origin`, `list_media_sources`; `FetchedItem` is in `vtscore.datasets.sources.base`). |
| `vtscore.datasource_importers` | `DataSourceImporter`, `FetchedMediaItem`, `get_datasource_importer`, `list_datasource_importers`. |
| `vtscore.seed_importers` | `SeedImporter`, `SeedMediaItem`, `get_seed_importer`, `list_seed_importers`. |
| `vtscore.media` | Re-exports the ABCs (`MediaType`, `MediaEmbedder`, `MediaClipper`, `MediaCleaner`) and the registry helpers (`get`, `get_embedder`, `get_clipper`, `set_progress_callback`, …). |
| `vtscore.embedding` | Re-exports the embed / loader / matrix helpers. |
| `vtscore.training` | Re-exports `build_model` / `train_model` and the threshold helpers. `SVMClassifier` is at `vtscore.training.svm`; region helpers at `vtscore.training.region_similarity`. |
| `vtscore.detectors` | **`__init__` is a docstring only - no re-exports.** Always use the submodule: `vtscore.detectors.registry.list_detectors`, `vtscore.detectors.workflow.apply_and_retrain`, `vtscore.detectors.store`, … |
| `vtscore.eval` | Re-exports the top-level runners (`run_eval`, `run_voting_iterations_eval`, `simulate_voting_iterations`) plus `compute_metrics` and `EvalQuery`. The per-sort runners are **not** re-exported: `vtscore.eval.runner.eval_learned_sort` / `eval_text_sort`. Metric dataclasses live at `vtscore.eval.metrics`. |
| `vtscore.converters` | `get_converter`, `list_converters`, plus the built-in converter classes. |
| `vtscore.exporters` | `get_exporter`, `list_exporters`. |
| `vtscore.labels` | **Empty `__init__` - no re-exports.** Importers: `vtscore.labels.importers.get_label_importer` / `list_label_importers`. Sources: `vtscore.labels.sources.get_labelset_source` / `list_labelset_sources`. Sync: `vtscore.labels.sync`. |
| `vtscore.plugins` | `PluginBase`, `PluginField`, `PluginRegistry`, `make_plugin_registry`, `FieldType`, `FieldOption`, `EntryPointTombstone`. Inventory: `vtscore.plugins.inventory`; normalisation: `vtscore.plugins.normalize`. |
| `vtscore.state` | Contexts (`DatasetContext`, `DetectorContext`), registries, and the vote / click ops. `RequestMissingContextError` is imported from `vtscore.state.core`; the current-user resolver in `vtscore.state.current_user`. The `medias` / `good_votes` proxies are **app-side**, in `vtsearch.state_proxies`. |
| `vtscore.coverage` | `CoverageAtlas` and its constants. |
| `vtscore.projection` / `vtscore.timing` | Both re-export their public surface from `__init__` (see [packages/projection.md](packages/projection.md), [packages/timing.md](packages/timing.md)). |
| `vtscore.sync` | `SyncSource`. |
| `vtscore.concurrency` | **Namespace package (no `__init__.py`).** Always use the submodule: `vtscore.concurrency.progress.ProgressTracker`, `vtscore.concurrency.async_jobs.JobManager`, `vtscore.concurrency.memory_budget.cap_workers_by_memory`, `vtscore.concurrency.single_instance.acquire` (`vtscore.single_instance` is a deprecated alias of that last module). |
| `vtscore.security` | **Namespace package (no `__init__.py`).** Always use the submodule: `vtscore.security.pickle.safe_pickle_load` / `RestrictedUnpickler`, `vtscore.security.path_validation.validate_server_filepath`, `vtscore.security.url_validation.validate_url`. |
| `vtscore.utils` | **`__init__` is a docstring only - no re-exports.** Always use the submodule: `vtscore.utils.hashing`, `vtscore.utils.io`, `vtscore.utils.optional_deps`, `vtscore.utils.synthetic`. (`build_media_hit` and the score sentinel moved out in #5399: they are in `vtscore.datasets.labelset` and `vtscore.training.thresholds.knobs`. `vtscore.io` is a deprecated alias of `vtscore.utils.io`.) |
| `vtscore.cli` | The entry points: `autodetect_main` and its three siblings, `import_labels_into_detector`, `DetectorNotFoundError`. The stages are submodules: `vtscore.cli.pipeline`, `vtscore.cli.progress`, `vtscore.cli.resume`, … (`vtscore.cli_pipeline`, `cli_progress` and `cli_resume` are deprecated aliases of the first three). |
| `vtscore.host` | **`__init__` is a docstring only - no re-exports.** `vtscore.host.achievements.register_achievement_recorder` / `record_achievement`; `vtscore.host.seams.capture_host_seams` / `restore_host_seams` (`vtscore.achievements_hooks` and `vtscore.host_seams` are deprecated aliases of the two). |

## Dependency direction

The dependency graph is strictly one-way: `vtsearch` depends on `vtscore`,
never the reverse.

```
┌─────────────────────────────────────────────┐
│  vtsearch/  (Flask app)                     │
│  ├── routes/                                │
│  ├── settings/                              │
│  ├── auth/                                  │
│  ├── seam_wiring.py ← fills vtscore's seams │
│  └── …                                      │
└──────────────────┬──────────────────────────┘
                   │ imports
                   ▼
┌─────────────────────────────────────────────┐
│  vtscore/  (library)                        │
│  ├── config / state / plugins / sync        │
│  ├── datasets / media / embedding           │
│  ├── training / detectors / eval            │
│  ├── converters / exporters / labels        │
│  ├── datasource_importers / seed_importers  │
│  ├── coverage / projection / timing         │
│  ├── concurrency / security / utils         │
│  └── cli / host                             │
└─────────────────────────────────────────────┘
```

The app uses six categories of hooks to inject app-side behaviour into
the library without the library knowing (`vtscore/host/seams.py` keeps the
complete list of host seams; `register_plugin_family` is deliberately not
one of them, since the library registers its own families through it too):

1. **Context resolvers** - `register_dataset_context_resolver`,
   `register_detector_context_resolver`, plus
   `register_request_context_predicate` (the "inside a request?" test the
   request-missing sentinel needs). Wired in `vtsearch/seam_wiring.py`.
2. **Setting getters** - `register_setting_getter`, one per knob, plus
   `register_settings_path_redirect` for the CLI's `--settings`. Map
   `vtsearch.settings` to the knobs `get_setting()` reads. Wired in
   `vtsearch/seam_wiring.py`. (A library-only consumer answers the same reads
   with a `register_core_config_builder` builder instead.)
3. **Plugin families** - `register_plugin_family(provider)`. Lets
   the app contribute `settings_importers`, `settings_exporters`,
   `settings_sources` to the registry that library tools (like
   `python app.py --list-plugins`) enumerate. The family key comes off
   the `FamilyProvider` object itself; there is no separate positional.
   Wired in `vtsearch/seam_wiring.py`.
4. **Current-user resolver** - `register_request_user_resolver`. Tells
   `vtscore.state.current_user.get_current_user()` how to read the
   *request-scoped* user; `vtsearch/auth/` wires it to `flask.g.user` at
   import time. Below it sit the thread-local (`thread_user`) and the
   `"default"` fallback, both Flask-free. Its companion,
   `vtscore.security.login.set_login_provider(provider)`, is not a hook so
   much as a plain registry: it decides *where* that user's data lives and
   therefore whether file access is confined at all (see
   [`packages/security.md`](packages/security.md)). Only the providers that
   read `flask.session` / request headers stay app-side in `vtsearch/auth/`.
5. **Achievement recorders** -
   `vtscore.host.achievements.register_achievement_recorder(event, fn)`
   for the `vote` / `dataset_load` / `detector_import` / `find` events the
   library raises. The counters are per-user settings state, so the
   recording itself lives in `vtsearch.achievements`. Wired in
   `vtsearch/seam_wiring.py`.
6. **Setting persisters** - `vtscore.state.register_setting_persister(key, fn)`
   (the balance and the calibration knobs) and
   `vtscore.datasets.load_pipeline.register_last_embedder_persistence_hook(fn)`
   hand a preference the library changed back to the host to save. Wired in
   `vtsearch/seam_wiring.py`.

If you're embedding `vtscore` in your own application, you'll typically
install your own variants of the first two and the fourth -
[integration.md](integration.md) shows how. None of them is required -
the library has working defaults for all six (no context, no
`from_settings()` builder, no app-side plugin families, every user is
`"default"`, achievement events that no-op, and preference changes that stay
in memory).

**The dependency direction is enforced by a test.**
`tests_lib/meta/test_library_layering.py` walks the AST of every
`vtscore` module and fails on any `import vtsearch`, at any nesting
depth - including lazy function-level imports, which import cleanly and
only break at call time in a Flask-free deployment. A short allowlist
there carries the two remaining optional `try`/`except`-guarded imports
with their rationale; add a hook rather than another exemption.
