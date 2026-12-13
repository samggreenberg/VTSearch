# `vtscore.detectors` - Detector lifecycle, training, and labelset materialisation

A **detector** in vtscore is the trained classifier you search with: a
linear SVM head plus a calibrated threshold plus a `LabelSet`. This package
owns the resolve → embed → train pipeline that turns origin trails into
a trained model, the on-disk JSON store that persists the labelset
(never weights), the registry that tracks every detector the user has
created, and a separate labeling-session analyzer that caches per-step
models so the stopping-condition UI can answer "should I keep voting?"
without retraining.

The generic ML primitives this package builds on live in
[`vtscore.training`](training.md). The embedding façades it uses to turn
origins into vectors live in `vtscore.embedding`.

## Contents

Every module in the package, grouped by what it is for.

**Storage and identity**

| Module                                       | Concern                                                             |
|----------------------------------------------|---------------------------------------------------------------------|
| `vtscore/detectors/registry.py`              | Persistent registry of detector entries (one JSON manifest)         |
| `vtscore/detectors/import_record.py`         | The record of the label importer that created a detector            |
| `vtscore/detectors/store.py`                 | Low-level per-detector JSON file I/O                                |
| `vtscore/detectors/label_vector_cache.py`    | A registered detector's label vectors on disk, with age-off         |
| `vtscore/detectors/embedder_type.py`         | Resolve and validate a detector's immutable embedder *type*         |
| `vtscore/detectors/input_spec.py`            | Clipper input-spec extraction and matching                          |

**Training and scoring**

| Module                                       | Concern                                                             |
|----------------------------------------------|---------------------------------------------------------------------|
| `vtscore/detectors/training.py`              | `train_and_threshold`, `train_and_score`, `train_detector_from_origins` |
| `vtscore/detectors/training_snap.py`         | Which embedding space a snapshot trains and scores in; the patch gate |
| `vtscore/detectors/training_scoring.py`      | `scoring_rows_for_snap`, `score_rows_with_model`, `score_media_with_model` |
| `vtscore/detectors/training_votes.py`        | A vote's training rows: `pool_box_from_media`, `bad_negative_vecs`  |
| `vtscore/detectors/training_calibration.py`  | The bag-aware fold context, the Train/Calibrate split, the line     |
| `vtscore/detectors/labelset_training.py`     | Train and score from the saved labelset (cross-dataset)             |
| `vtscore/detectors/labelset_embeddings.py`   | Resolve the labelset into the label-embedding caches                |
| `vtscore/detectors/labelset_borrow.py`       | Borrow a label's stored vectors from the other loaded datasets      |
| `vtscore/detectors/labelset_vector_cache.py` | One labelset pass's reads and writes of the label-vector cache      |
| `vtscore/detectors/labelset_matrix.py`       | Training rows from those caches; which labelled media a snap holds  |
| `vtscore/detectors/labelset_structural.py`   | Cross-dataset local features and the labelset's structural re-rank  |
| `vtscore/detectors/labelset_heads.py`        | The heads the label quota gives: the Goods' centroid, a typed query |
| `vtscore/detectors/learned_sort.py`          | Learned-sort orchestration: resolve labelset → train → score → reconcile |
| `vtscore/detectors/model_loading.py`         | Resolve a detector's scoring model, training it on demand           |
| `vtscore/detectors/workflow.py`              | `apply_and_retrain` - combined "apply labels + retrain" entry       |
| `vtscore/detectors/labeling_progress.py`     | Per-step model cache + stopping-condition metrics                   |
| `vtscore/detectors/cost_trend.py`            | The Smart indicator's arithmetic (shared with the eval harness)     |
| `vtscore/detectors/stability.py`             | The Stable indicator's arithmetic (shared with the eval harness)    |
| `vtscore/detectors/evidence_coverage.py`     | Labelset-kNN evidence coverage - decision support without an atlas  |
| `vtscore/detectors/evidence_baseline.py`     | The Evidence verdict's training baseline, stamped onto the detector |
| `vtscore/detectors/training_domain.py`       | Which dataset a detector's labels were cast on, and its record      |
| `vtscore/detectors/domain_summary.py`        | The training dataset's summary the detector carries, and its anchors resolved |
| `vtscore/detectors/line_verdicts.py`         | A finished Test mode verdict, kept on the detector JSON             |
| `vtscore/detectors/balance.py`               | The detector's balance (beta), kept on the detector JSON            |
| `vtscore/detectors/label_quota.py`           | The label quota: which detector a labelset's counts give            |
| `vtscore/detectors/centroid_head.py`         | The Goods' centroid head served under the quota                     |
| `vtscore/detectors/query_head.py`            | A typed-query detector's head, and its query as a trained head's prior |

**Labels: resolving, syncing, restoring**

| Module                                       | Concern                                                             |
|----------------------------------------------|---------------------------------------------------------------------|
| `vtscore/detectors/resolver.py`              | Origin → file → embedding pipeline + pluggable resolvers            |
| `vtscore/detectors/labelset_elements.py`     | Stable element IDs, per-element views                               |
| `vtscore/detectors/labelset_ops.py`          | Single entry point onto the detector-labelset operations surface    |
| `vtscore/detectors/labelset_rename.py`       | Move / rewrite labelset source files when a detector is renamed     |
| `vtscore/detectors/label_sync.py`            | Sync current votes back into the on-disk labelset                   |
| `vtscore/detectors/label_restoration.py`     | Restore saved labels into the active dataset                        |
| `vtscore/detectors/dataset_sync.py`          | Rehydrate cid-keyed vote state on dataset switch                    |
| `vtscore/detectors/embedder_sync.py`         | Re-embed a loaded detector's labels when the dataset's space changes |
| `vtscore/detectors/media_seeding.py`         | Seed good votes from a detector's example media files               |

**Consumers of a trained detector**

| Module                                       | Concern                                                             |
|----------------------------------------------|---------------------------------------------------------------------|
| `vtscore/detectors/converter_routing.py`     | Route media through converters for CLI autodetect scoring           |
| `vtscore/detectors/portable_bundle.py`       | Build a standalone, portable detector bundle for transfer           |
| `vtscore/detectors/positives_browse.py`      | Ephemeral browse context over a detector's positive labels          |

The package `__init__.py` is intentionally minimal - every public name
is imported from the submodule it lives in.

---

## What a detector is

A detector on disk is a JSON file at
`<get_setting("detectors_dir")>/<slug>.json` containing:

```json
{
  "name": "Crying babies",
  "media_type": "audio",
  "input_spec": {"clipper": "sound_tiling", "clipper_params": {"duration": "2.0"}},
  "labelset": {
    "labels": [
      {
        "label": "good",
        "origin": {"importer": "server_folder", "params": {"path": "/data/esc50"}},
        "origin_name": "1-187207-A-20.wav",
        "filename": "1-187207-A-20.wav",
        "md5": "5d41402abc4b2a76b9719d911017c592",
        "region_box": null
      },
      ...
    ]
  }
}
```

It contains **no weights, no embeddings, no scores**. On every load,
weights are re-derived: each `LabeledElement.origin` is resolved to a
file via an importer or media source, embedded with the active media
type's embedder, and the resulting `(X_list, y_list)` is fed into
`train_and_threshold`. The trained head + threshold live in
`DetectorContext.model` / `.threshold` until the process ends or the
labelset changes. Changing the labels does not drop the head.
Instead, every writer of `.model` stamps `.model_labels_sig` with
`model_loading.labelset_signature` of the labels it trained from, and
`resolve_or_train_detector` (Find, AutoFind, the portable export)
reuses the head only while `model_loading.cached_head_is_current` says
the saved labelset still has that signature (sorted `(label,
stable_element_id, region_box)` triples). No weights are ever persisted -
see [`concepts.md`](../concepts.md) - which is also why
`vtscore.security.pickle`'s allow-list contains no torch types.

---

## Registry

`vtscore/detectors/registry.py` maintains a JSON manifest at
`vtscore.config.DATA_DIR / "detector_registry.json"` (`REGISTRY_PATH`).
Each entry is a flat dict with `id` (uuid hex), `name`, `media_type`,
`num_training`, `text_query`, `media_example`, `examples`, `created_by`,
`created_at`, `embedder`, `embedder_type`, `readers`, and `imported` (how a
label importer created it, or `None`; built by `import_record.py`); once its
labels change it also carries `last_trained_at` and `trained_on`, the ids of the
datasets it holds labels from. `record_detector_training(detector_id,
num_training, *, dataset_id="", labeled_in_dataset=True)` stamps all
three: a writer that composed its labels against one dataset passes its
id, which stays listed while the detector holds labels there.
`register_detector(*, name, media_type, ...)` is keyword-only and
returns the new entry. Mutation is
guarded by a module-level `RLock`; reads return deep copies so callers
can mutate freely without races.

```python
from vtscore.detectors import registry

entry = registry.register_detector(name="Crying babies", media_type="audio",
                                    text_query="a baby crying", created_by="alice")
registry.update_detector(entry["id"], num_training=12)
registry.unregister_detector(entry["id"])
```

CRUD: `list_detectors`, `get_detector`, `register_detector`,
`unregister_detector`, `rename_detector`, `update_detector`,
`record_detector_training`, `find_by_name`. Loaded-set tracking:
`add_loaded_detector_id` / `remove_loaded_detector_id` /
`is_detector_loaded` / `get_loaded_detector_ids`. Mode flag:
`is_find_mode` / `set_find_mode`. Access control:
`can_user_access_detector`, `is_detector_owner`,
`list_detectors_for_user`, and `update_detector_readers` (returns a
`ReadersUpdate`; see [security.md](security.md#readers-updates)) with its
`(ok, err)` form `set_detector_readers`. Test reset: `reset_for_tests`.
`unregister_detector` also deletes the detector's
[label-vector cache](#label-vector-cache), and `record_vector_cache_summary`
keeps that cache's summary on the entry under `VECTOR_CACHE_KEY`
(`"vector_cache"`).
Names: `detector_name_taken(name, *, own_path=None, exclude_id="")` is the
collision rule (two names collide when they resolve to one labelset file, or
an entry already holds the name), and `free_detector_name(base)` suffixes
`" (2)"`, `" (3)"`, ... until one is free - how a received or forked copy is
named without overwriting anything.

### Sharing state

Detector sharing (`vtscore.labels.sharing`; see
[labels.md](labels.md#sharing)) keeps its state on the entry. `sync_mode` is
`SYNC_MODE_LOCAL` (`"local"`, also an entry with no key), `SYNC_MODE_LINKED`
(`"linked"`: a received, read-only mirror of someone else's container) or
`SYNC_MODE_FORKED` (`"forked"`: `local` in every rule, with `forked_from`
provenance). `sync_mode_of(entry)` and `is_linked(entry)` read it;
`register_detector` takes `sync_mode`, `labelset_source` and `forked_from`.
Everything about the container lives inside the entry's `labelset_source`
binding (`remote_ref`, `remote_owner`, `last_synced`, `integrity`,
`sync_error`), so the reference and the source it belongs to cannot come
apart; `vtscore.labels.binding.sharing_binding(entry)` returns it.
`update_sharing_binding(detector_id, remote_ref, **changes)` records state
on it as work finishes - an owner push's `sync_error` / `last_synced`
([labels.md](labels.md#roles)), a refresh's `integrity` - merged under the
registry's read-modify-write into the binding as it is on disk, and only
while it still names `remote_ref`, so a concurrent rename or unshare is not
undone. It returns the stored binding, or `None` when it no longer names
that container.

### Find mode

When the user runs Find on a detector against a different dataset
(`is_find_mode() == True`), that detector's vote dicts contain scoring
hits, not real training labels. `vtscore/detectors/label_sync.py` checks
`is_find_mode()` and silently skips the labelset write so the detector's
saved training data is not overwritten.

Despite living in `registry.py`, the flag is **per-detector state**
(`DetectorContext.find_mode`), not a process global: `is_find_mode()` /
`set_find_mode()` read and write the active detector context. A scoring
pass on one detector must never block vote syncing on another, and
switching detectors must not inherit the previous one's find state.
`set_find_mode` is a no-op when no real detector is active - the empty
and request-missing sentinel contexts have no labelset to protect.

---

## Store

`vtscore/detectors/store.py` is the on-disk detector layer.
`get_detectors_dir()` reads `get_setting("detectors_dir")`.

The public pair is `save_detector` / `load_detector`:

```python
from vtscore.datasets.labelset import LabelSet
from vtscore.detectors.store import load_detector, save_detector

path = save_detector("dog barks", labelset, media_type="audio")  # also: embedder_type=, extra=
# → <detectors_dir>/dog_barks.json

data = load_detector("dog barks")          # parsed dict, or None if absent
labelset = LabelSet.from_dict(data["labelset"])
```

`save_detector` writes `{"name", "media_type", "labelset"}` (plus
`embedder_type` when given, plus anything passed as `extra=`), replacing any
existing file for the same slug - merge first if you mean to add. It writes
the file and nothing else: a detector that should appear in the app's
dashboard also needs a `vtscore.detectors.registry.register_detector(...)`
entry, and deleting one means removing both.

Underneath, `_detector_path(name)` slugifies via
`re.sub(r"[^a-z0-9_-]+", "_", name.lower())` (truncating past 190 chars with
a content hash appended so long names can't collide) and appends `.json`.
`_read_detector(path)` returns the parsed dict or `None`.
`_write_detector(path, data)` writes atomically via a per-writer tempfile +
`os.fsync` + `os.replace`. Despite the leading underscores these are the
path-level API the rest of the package (and `vtscore.cli`) calls.

### The read-only guarantee

A received (`linked`) detector's name and labelset change only through a
refresh. `_write_detector` and `queue_detector_write` both refuse a write that
would change either for a linked entry (found by the file's name or path) and
raise `DetectorReadOnlyError` (`detector_id`, `name`, `owner`) - the queue
synchronously, before queueing anything. A write that leaves both as they are
on disk goes through, so thresholds, the balance, kept test verdicts and the
training-domain summary stay writable and a linked detector still trains its
head in RAM from its labels. The receive and refresh paths write inside
`allow_linked_write()`, a thread-scoped, nestable context. The app maps the
error to a 409 with `error_code: "detector_read_only"`, and its mutating routes
check before any side effect, since a vote lands in RAM before the file
follows.

### Kept test verdicts

`vtscore/detectors/line_verdicts.py` (#4526) keeps a finished Test mode
verdict ([`LineTest`](training.md#the-test-sample-linetest-linebudgets-line_phase-found_words))
in the detector JSON under `TEST_VERDICTS_KEY` (`"test_verdicts"`), a list
newest first, one entry per tested dataset:

```python
from vtscore.detectors.line_verdicts import LineTestVerdict, labels_digest, put_verdict, read_verdicts

verdict = LineTestVerdict.from_test(test, dataset_id=ds_id, dataset_name="drawings-new",
                                    labels_digest=labels_digest(labelset))
put_verdict(data, verdict)              # replaces any earlier verdict for ds_id
read_verdicts(data)                     # newest first; malformed entries skipped
```

An entry holds the dataset's id and name, `tested_at`, the balance, the line's
count and the corpus's size, each pick as `{"id", "label", "band"}`, and the
precision, recall and F-beta ranges: ids, labels and numbers, never a score or
a weight. Two digests make it checkable without either:

- `labels_digest(labelset)` digests `labelset_signature`, the identity
  `cached_head_is_current` reuses a head by. `verdict.stale(current)` is true
  once the detector's labels no longer match, which is what any retrain is; a
  verdict whose `labels_digest` is `None` (finished after the test set was
  folded in) is stale from the start. Staleness is derived on read, so no
  writer of the labelset has to remember to mark it.
- `ranking_digest(ids, line_count)` frames the ranking the picks came from;
  `verdict.kept_labels(ids, line_count)` returns the picks only on that
  ranking and line, for `LineTest.start(labels=...)` to resume from.

`keep_verdict(det_ctx, test, dataset_id=, dataset_name=)`,
`kept_verdict(det_ctx, dataset_id)` and `forget_verdict(det_ctx, dataset_id)`
read and write the active detector's file under `label_sync_write_lock` and
re-point its cached labelset afterwards, so the write does not rehydrate a live
Find session. `verdict_summaries(data, latest_only=False)` is what a reader
shows: the ranges, the *found* words and the stale mark against the labelset
in the same file, the picks left on disk.

### The kept balance

`vtscore/detectors/balance.py` (#4665) keeps the detector's **balance**,
F-beta's beta, as a top-level `BETA_KEY` (`"beta"`) in its JSON. The app asks
for it when the detector is created, and the Threshold control moves it, so
Autopilot (which has no control of its own) runs at the balance the user
chose.

```python
from vtscore.detectors.balance import keep_beta, stored_beta, valid_beta

stored_beta(data)          # the kept balance, or None (none kept, or outside [0.25, 4])
valid_beta("4")            # 4.0; None for a non-number, a bool, NaN or out of range
keep_beta(det_ctx, 0.25)   # write it into the active detector's file; True when it changed
```

`keep_beta` writes under `label_sync_write_lock` and re-points the cached
labelset afterwards, as `keep_verdict` does; never call it holding
`vtscore.state.core._state_lock`. `detector_stored_beta(detector_id)` reads a
registered detector's. A detector that keeps none takes the user's balance;
see `vtscore.state.detector_beta` ([state.md](state.md)).

---

## Label-vector cache

`vtscore/detectors/label_vector_cache.py` (#5762) keeps a registered
detector's label vectors on disk, so they can be read back instead of
resolved from origins and embedded again. It is the one place vectors are
written beside a detector, under the second exception to the "No Persisted
Vectors or MLPs" rule in `CLAUDE.md`; why it is shaped as it is comes
[below](#why-it-is-shaped-this-way).

An entry is one labelset element (`stable_element_id`) in one concrete
embedder, and holds up to three parts, each exactly as computed, dtype
included: the training vector with the `region_box` it is final for, a patch
detector's score-row stack, and a structural detector's local features. A hit
is bit-identical to what was written.

```
<detectors_dir>/vector_cache/<detector id>.lock
<detectors_dir>/vector_cache/<detector id>/<embedder>/manifest.json
<detectors_dir>/vector_cache/<detector id>/<embedder>/<element hash>.npz
```

- **Keyed by registry id**, never the name slug, so `rename_detector` moves
  nothing. A detector that is not in the registry gets no cache: a write
  returns `0`.
- **Per embedder.** Each embedder has its own manifest (`created_at`,
  `expires_at`, `dim`), so two embedders' caches age off on their own dates.
- **No pickle.** Entries are `.npz` files read with `allow_pickle=False`,
  written atomically under the detector's cross-process `file_lock`.
- **Validated on read.** An entry whose stored element id, embedder or vector
  width disagrees, or that cannot be read, is deleted and misses. A cache
  whose width is not the live `dim`, or whose `expires_at` has passed, is
  deleted whole.
- **Age-off.** `expires_at` is the first write's time plus the
  `max_age_days` the caller passes (`None` is never); later writes and reads
  do not extend it, and a write after it passed starts a new cache.
- **Deleted with the detector.** `unregister_detector` calls
  `delete_cache`.

```python
from vtscore.detectors import label_vector_cache as cache

cache.write_vectors(det_id, "dinov3_vitb16", {eid: (vec, box)}, dim=768, max_age_days=30)
cache.write_score_rows(det_id, "dinov3_vitb16", {eid: rows}, dim=768, max_age_days=30)
hits = cache.read_entries(det_id, "dinov3_vitb16", element_ids, dim=768)  # {eid: CachedLabelEntry}
cache.prune(det_id, live_element_ids)   # entries no longer in the labelset, every embedder
cache.delete_expired(det_id)            # aged-off embedders' caches; the detector stays
```

### How the labelset passes use it

`vtscore/detectors/labelset_vector_cache.py` (#5763) is the cache as one
labelset pass sees it. `populate_label_embeddings` and
`populate_label_local_features` build a `LabelVectorDiskCache` for the pass's
keying embedder and consult it after the dataset being scored and the other
loaded datasets, before an origin file; see
[`populate_label_embeddings`](#populate_label_embeddingsdet_ctx-labelset--media_type-snap-on_progressnone).
Those two come first so a label they hold keeps the vector they hold: the
cache changes when a vector is computed, never what it is.

- **Addressed by `DetectorContext.label_cache_id`**, never `detector_id`.
  The detector Load sets it to the registry id, so a re-embed and a learned
  sort on the loaded context use it too. Find's, AutoFind's and portable
  export's throwaway contexts keep `detector_id` empty (so
  `record_detector_embedder` stays a no-op) and set `label_cache_id` to the
  registry id (`cache_id_for_registry_id`). The CLI sets it when the
  detector's name maps to a registry entry in the same data directory
  (`cache_id_for_detector_name`). A context without one, the eval harness's
  and a bare test context included, neither reads nor writes.
- **Reads are lazy.** An element's entry is read the first time a label
  misses the loaded datasets, once per pass.
- **Writes are batched and deduplicated.** A part is written only when the
  cache does not already hold it bit for bit, so a label the scored dataset
  holds is written once, not on every pass. A training vector is written
  only when it is final for the element's own box, so a failed patch pool
  is retried rather than kept. A pass that ends early (cancelled, or an
  error) still writes what it resolved.
- **Pruned when a pass completes**: entries of elements no longer in the
  labelset go, in every embedder.
- **Stamped from the host's age-off.** A new cache's `expires_at` is set
  from `get_setting("dataset_max_age_days")`.
- **Never fails a pass.** A cache that cannot be read or written is logged
  and the pass carries on without it.

`cached_vector_element_ids(detector_id, element_ids)` answers which labels
have a cached vector in any embedder; `POST /api/find/check-labels` counts
those as resolved instead of fetching and embedding them.

`write_local_features` takes `StructuralFeatures`, and
`CachedLabelEntry.local_features` gives them back. `dim` is the embedder's
vector width (`vtscore.embedding.binding.expected_dim_for_embedder`), or
`None` for an embedder that declares none: a read then only checks each entry
against its manifest. Each write, prune and delete stores
`cache_summary(det_id)`, per embedder `{"expires_at", "entries"}`, on the
registry entry.

### Age-off in the app

A read deletes an aged-off cache and misses. `GET /api/detectors/registry`
also sweeps them, as `GET /api/datasets/registry` unregisters an expired
dataset: the registry summary says whether any embedder's date has passed,
so a listing calls `delete_expired` only for a detector that has one. Each
listed detector carries `vectors_cached` and `vectors_expires_at` (its own
embedder's date, else the earliest), which the Dashboard's detector
**Age-Off** column shows, under the same `dataset_max_age_days` gate as the
dataset column. A detector is then *cold* (nothing cached: a Load embeds),
*warm* (vectors on disk, not in memory: a Load reads them) or *loaded*.

### Why it is shaped this way

A label the loaded datasets do not hold goes down the origin path: an
importer fetch and one or two forward passes each (a patch label needs its
training vector and its score-row stack, a structural label its local
features). A few dozen of those, one after another, take minutes, and without
a disk cache nothing survives an Unload or a restart, while Find, AutoFind,
export and the CLI start cold on every run. A dataset never pays this, because
its vectors live in its pickle.

- **Age-off removes the vectors, never the detector.** A detector's labels are
  the user's work and hold no vectors; datasets age off to limit how long
  vectors sit on disk, and dropping the cache meets that goal. There is one
  setting, the server's `dataset_max_age_days`, with no detector-specific
  one, and a date is fixed when a cache starts: use does not renew it.
- **Heads, thresholds and calibration stay in memory.** Training on a few
  dozen cached vectors is quick, so persisting a head would gain little.
- **Per embedder.** A detector that meets a dataset whose embedder of its type
  differs re-embeds in that embedder (`maybe_start_label_reembed`, in
  `embedder_sync.py`). Each embedder keeps its own cache, so switching back
  costs nothing, and each ages off on its own date.
- **Size.** The score-row stack dominates: a DINOv3 patch label is 197 rows of
  768, about 300 KB at float16 or 600 KB at float32, so a 50-label patch
  detector needs 15 to 30 MB; a 50-label SigLIP detector needs under 1 MB.
- **Not done:** one store shared by every detector (two detectors that label
  the same media each cache it; deduplicate only if disk use becomes a
  problem); reading vectors out of an unloaded `trained_on` dataset's pickle
  (unpickling a whole dataset costs more than embedding a few dozen labels);
  and freshness checks beyond the width, which datasets do not make either.
  Making the origin path itself faster is
  [`scalability.md` § S11](../../../docs/plans/scalability.md#s11-cross-dataset-label-population--serial-io-on_labels).

---

## Training

`vtscore/detectors/training.py` consolidates the canonical detector
training pipeline. Three public entry points cover three different
contexts. Its stages live in four sibling modules, each reading only the
ones above it: `training_snap` (which embedding space a snapshot trains and
scores in), `training_scoring` and `training_votes` (scoring a snapshot, and
the training rows a vote contributes), then `training_calibration` (the
fold context, the split, and the line). Their public names are re-exported
from `vtscore.detectors.training`, so import from there.

### `train_and_threshold(X_list, y_list, snap=None, embedder_name=None, det_ctx=None, ...)`

`vtscore/detectors/training.py`. The canonical pipeline used by
every detector route (further keyword arguments - `groups`,
`score_rows`, `voted_ids`, `haystack`, `haystack_rows` - carry region
bags and a scoring population that differs from *snap*):

1. K-fold calibration via `calibration_folds` (or `calibration_folds_cached`
   with a `det_ctx`; respects the `calibrate_count` and `calibration_fraction`
   settings), giving both the cross-calibration cut and the fold models.
2. Full-data model via `train_model(hidden_dim=LINEAR_SVM_PRIOR_HEAD)`. The
   operating point never reaches the model: only the cut in step 3 reads it.
3. The line, whenever a media snapshot is provided (the haystack it is fitted
   on; `_fused_threshold`). Without one, the cross-calibration cut ships alone.

Returns `(model, threshold)`. The function reads the balance of `det_ctx`
(`detector_beta(det_ctx)`, the detector's own, #4665; `line_knobs`, the
active detector's, with no `det_ctx`), `get_calibrate_count`, and
`get_calibration_fraction` from `vtscore.state`; those getters read
`vtscore.config.get_setting`, and `calibrate_count` is a required setting,
so library consumers running outside an app must register a
`register_core_config_builder` provider.
Passing `det_ctx` caches the fold orderings and the fitted estimator on it so
a later re-cut can re-derive the threshold without retraining. It also parks
the ranking the line keeps a set of (`line_ranking`, #4272). It no longer
builds the #4220 estimate (#4362), so `precision_floor_cache` stays `None`.
Every retrain also fits the **labels line** (#4452,
[training.md](training.md#the-labels-line-fit_labels_line-labelsline)) and
parks it as `det_ctx.labels_line`. Under a balance the threshold is that
line's cut at the balance; with no balance, or no class model even in-sample
(one class), it is the fold-anchored Inclusion 0 cut, and with no usable folds
the schedule blend (`calculate_safe_threshold`).
`calibrating_groups` is deprecated and ignored (#4362): it chose the votes
that estimate could use as evidence. Leave it unset; passing it emits a
`DeprecationWarning`.

### `train_and_score(...)`

`vtscore/detectors/training.py`:
`train_and_score(clips_dict, good_votes, bad_votes, inclusion_value=None,
calibrate_count=2, calibration_fraction=None, vote_region_boxes=None,
det_ctx=None, beta=None)`. Vote-aware online trainer; returns
`(results, threshold, model)`. *beta* is the balance to cut at, F-beta's beta
in `[0.25, 4]` (`None`: no balance, the Inclusion 0 cut). *inclusion_value*
is **deprecated** (#4269): leave it unset; `0` is accepted with a
`DeprecationWarning` and any other value raises `ValueError`.

- `results` - list of `{"id": cid, "score": rounded_float, "best_region": [...]?}`
  dicts, sorted by raw score descending.
- `threshold` - the operating point: the line `train_and_threshold` draws
  (above), or a document dataset's structural line (`maybe_structural_rerank`).
- `model` - the trained `nn.Sequential` (or `None` when training was
  not possible).

The function is the per-vote hot path:

- `vtscore/detectors/training_votes.py::_build_vote_xy` gathers
  `(X_list, y_list, groups, score_rows)` from the votes. A good vote with
  a `region_box` on a media with a stored `patch_grid` trains on the
  nearest patch (`pool_box_from_media` →
  `vtscore.media.patch_embed.nearest_patch_to_box`); bad votes expand
  via `bad_negative_vecs` (the image vector, plus every raw patch on a
  patch dataset).
- The cross-calibration folds always train: the fold-anchored
  population estimator needs them. A degenerate path leaves
  `NO_GOOD_THRESHOLD` ("admit nothing") as the cut.
- `vtscore/detectors/training_scoring.py::_score_all_media` is **the** definition
  of a media's score: `scoring_rows_for_snap` (patch rows on a region
  dataset, else the cached `(N, D)` matrix from
  `vtscore.embedding.matrix.get_embedding_matrix_for_snap`) composed with
  `score_rows_with_model` (max-pool per media, keeping the winning
  region index). Online voting, Find, the threshold estimator and CLI
  autodetect all score through it.

```python
from vtscore.detectors.training import train_and_score

results, threshold, model = train_and_score(
    clips_dict=snap,
    good_votes={1: None, 5: None},
    bad_votes={2: None, 7: None},
    calibrate_count=2,
    calibration_fraction=0.5,
)
```

### Origin-based helpers

| Function                                                  | Behaviour                                                            |
|-----------------------------------------------------------|----------------------------------------------------------------------|
| `train_detector_from_origins(good_origins, bad_origins, inclusion, media_type, embedder_name, calibrate_count=2, calibration_fraction=None)` | Resolve every entry to a file, embed with the named embedder, train. `embedder_name` is required - pass the embedder the detector was originally trained with so re-derived vectors don't drift onto the media type's default. Returns `(weights_dict, threshold)` or `(None, 0.5)` on insufficient data. |
| `collect_media_origins(media_ids, snap)` | Extract `origin / origin_name / filename / md5` for every cid that appears in `snap`. |
| `serialize_weights(model)` | In-memory `state_dict` dump via `tensor.tolist()` (for transport, e.g. the portable bundle - never persisted). Round-trips through `vtscore.training.mlp.build_model_from_weights`. |
| `validate_good_bad_split(y_list)` | Precondition; raises `ValueError` when either class is empty; returns `(n_good, n_bad)`. |

---

## Workflow

`vtscore/detectors/workflow.py` is a single function:

```python
def apply_and_retrain(
    detector_id: str,
    det_ctx: DetectorContext,
    new_entries: list[dict],
    detector_name: str,
) -> tuple[int, bool]:
```

It is the combined "apply external labels and retrain the detector"
entry point. Used by the label-import route and the labelset-source
sync flow:

1. Resolves every label entry against the current dataset's medias
   (via `build_media_lookup` + `resolve_media_ids`).
2. Calls `apply_label(cid, label)` for each match - votes show up in
   the UI like the user just cast them.
3. Calls `sync_labels_to_loaded_detector()` so the on-disk labelset
   captures the new votes.
4. Retrains the head via `train_and_score` when both polarities have
   labels, stores the model and threshold on `det_ctx`, and snapshots
   the voted medias into `det_ctx.training_medias`.

Returns `(resolved_count, trained_bool)`.

The key implementation detail is the **context-override pattern** at
the top:

```python
with override_detector_context(det_ctx):
    snap = snapshot_medias()
    ...
```

`override_detector_context` lives in `vtscore.state.core` and pushes
`det_ctx` to the top of the detector-context resolution chain for the
duration of the block. Inside, every call that reads the "active"
detector context (the `good_votes` / `bad_votes` proxies, the label-
sync helpers) sees `det_ctx`, regardless of whether the caller is
inside a Flask request, a background thread, or a test. Library
consumers that don't have Flask installed get this for free - the
proxies fall through to the context-override stack before they look at
`flask.g`.

---

## Origin resolution

`vtscore/detectors/resolver.py` turns an `Origin` (importer name +
params) into a file on disk and then an embedding. Two pluggable
resolver protocols sit at the top:

```python
@runtime_checkable
class SourceResolver(Protocol):
    def __call__(self, stack: ExitStack, origin: dict, origin_name: str,
                 filename: str) -> Path | None: ...

@runtime_checkable
class ImporterResolver(Protocol):
    def __call__(self, origin: dict, origin_name: str,
                 filename: str) -> Path | None: ...
```

Both resolvers are bound to a default implementation at import time:
`_default_source_resolver` delegates to
`vtscore.datasets.sources.get_source_for_origin` (registering
`source.cleanup` on the caller's `ExitStack`), and
`_default_importer_resolver` delegates to
`vtscore.datasets.importers.get_importer` + `importer.resolve_file`.
Those two packages are imported directly at the top of the module, so a
broken install fails loudly at import rather than degrading into "every
label fails to resolve".

`register_source_resolver(fn)` and `register_importer_resolver(fn)`
replace those defaults, and may be called at any point — the dispatch
reads the module global on every resolution. Library callers that want
to extend resolution (e.g. fetch from a private CDN before falling
through to importers) plug in here; returning `None` from a source
resolver falls through to the importer resolver, and then to the
generic `params["path"]` fallback. There is no `unregister_*`
counterpart: a replacement is permanent for the life of the process.

### Public surface

```python
from vtscore.detectors.resolver import (
    resolve_file_context, resolve_file_from_origin,
    embed_file, resolve_label_embeddings, ResolvedLabels,
)

with resolve_file_context(origin, origin_name, filename) as path:
    if path is not None:
        emb = embed_file(path, media_type="audio")
```

| Function                                                             | Behaviour                                                          |
|----------------------------------------------------------------------|--------------------------------------------------------------------|
| `resolve_file_context(origin, origin_name="", filename="")`          | **Context manager** - must wrap any code that reads the file. Some sources (`http_archive` cache misses) materialise files in a tempdir they own; the `ExitStack` keeps that tempdir alive until the `with` block exits. |
| `resolve_file_from_origin(origin, origin_name="", filename="")`      | One-shot convenience. Safe for `path.exists()` checks; unsafe for any call that may garbage-collect the source. |
| `embed_file(file_path, media_type, embedder_name="", *, extra_fields=None)` | Pick the embedder for the media type (named, else first registered) and call `embedder.embed_media(media_from_path(...))`, with `extra_fields` merged into that media dict (a video unit's `clip_start` / `clip_end` / `clip_box`). Returns the vector or `None`. |
| `resolve_label_embeddings(labels, media_type, progress_callback=None, *, embedder_name="")` | Batch entry point. Returns `ResolvedLabels`.            |

`ResolvedLabels` is a dataclass with `embeddings`, `labels`,
`resolved_count`, `total_count`, `missing_entries` plus the
`available_fraction` and `has_good_and_bad` properties.

Three synthetic origin types are special-cased: `dupe_set` (tries each
member origin in turn), `converter` (reconstructs a parent origin
from `parent_importer` / `parent_path` / `parent_url` params and
recurses), and `example_media` (the detector-exemplar sentinel, resolved
to its `example_media_dir()` byte-cache file under the same traversal
confinement the seeding path applies). Clipped origins - audio `clip_start`/`clip_end`, image
`clip_box`, text `clip_index`, video `clip_start`/`clip_end`/`clip_box`, and
origin-stored clipper chains - are handled transparently: the chain is
replayed on the resolved source file via
`vtscore.datasets.clipper_chain.replay_chain_on_file` before embedding. A
video unit is never cut: it is embedded from the source file with its window
and box passed to the embedder, as the dataset embedded it.

---

## Labelset materialisation

The detector's saved labelset is dataset-agnostic - every element is
keyed by origin / md5. At load time, the labelset has to be resolved
into a concrete embedding cache so the head can train. This is what
`labelset_training.py` and its helper modules do, and it's why one
labelset trained on dataset A can score dataset B. The two training entry
points live in `labelset_training.py`, which re-exports every public name
of the helpers, so `labelset_training.X` still resolves for each of them.

### `populate_label_embeddings(det_ctx, labelset, *, media_type, snap, on_progress=None)`

`vtscore/detectors/labelset_embeddings.py`. For each element in the
labelset, ensure `det_ctx.label_embeddings[stable_element_id(elem)]` is
populated:

1. If the element resolves to a cid in the active `snap`, reuse
   `media_embedding(snap[cid])` (zero I/O). Region-voted elements re-pool
   from the source `patch_grid` every pass - the cache is keyed by
   stable element id (origin/md5), intentionally stable across region
   edits.
2. Otherwise, if it resolves in another loaded dataset, make the same read
   there (`labelset_borrow.LoadedDatasetBorrow`, zero I/O). The gate is the
   concrete embedder name the pass keys on: a vector is borrowed only from
   `media["embeddings"][name]`, and a `patch_grid` only from a media whose
   patch slot is that embedder, so a `clip` dataset never lends to a
   `siglip` pass. A boxed label on a patch detector is borrowed only when the
   grid yields its patch. The detector's registry `trained_on` datasets are
   tried first. The score-row stack and a structural detector's local
   features (`populate_label_local_features`) borrow the same way.
3. Otherwise, when `det_ctx.label_cache_id` names a registered detector,
   read the vector its [label-vector cache](#label-vector-cache) holds for
   the element in this embedder, final for the element's own `region_box`
   (`labelset_vector_cache.LabelVectorDiskCache`). The score-row stack and
   the local features read the cache the same way.
4. Otherwise, resolve the element's origin to a file via
   `resolve_file_context` and embed it with the active dataset's
   embedder.
5. Cache the result on `det_ctx.label_embeddings`, and write every vector
   steps 1, 2 and 4 produced to the label-vector cache when it does not
   hold it already.

If the active dataset's embedder name differs from
`det_ctx.embedder`, the cache is cleared first - mixing vectors from
two embedders into one head produces garbage.

Returns the number of elements with a cached vector after the pass.

### `build_xy_from_labelset(det_ctx, labelset)`

`vtscore/detectors/labelset_matrix.py`. Walk the labelset
elements (filtering to `good` / `bad`), look up each cached embedding,
and return `(X_list, y_list, groups, score_rows)` - the same shape
`_build_vote_xy` produces for live votes.

### `train_from_labelset(det_ctx, labelset, *, media_type, snap, haystack_for=None, on_progress=None, text_query="")`

`vtscore/detectors/labelset_training.py`. Populate the cache,
build `(X, y)`, store a detector on `det_ctx.model` / `det_ctx.threshold`,
and stamp `det_ctx.model_labels_sig` with the labelset's signature.
Which detector follows the **label quota** (#4643, below): with no Good
that resolved it returns `False`; under `GOOD_QUOTA` Goods or
`BAD_QUOTA` Bads, and under a Good with `DRY_BAD_QUOTA` Bads, it stores the
Goods' centroid head (`install_centroid_head`); with either quota met it runs
`train_and_threshold`.  With *text_query* (the detector's typed query,
`detector_text_query`), it stores that query's head instead of nothing or the
centroid until a quota is met (`install_query_head`, #4758), its line drawn
on the haystack, and past the quota while the query holds (`query_holds`,
#4736, below); a haystack with no text slot falls back to those.
`haystack_for(embedder_name)` may return a `Haystack` to
fit the line's corpus side on a different population than *snap* (the
CLI uses it for converted / re-clipped scoring sets); the class model the
line is cut from comes from the labels either way (#4452), and the
centroid's line (or a typed query's) is cut on that population.

### `labelset_train_and_score(det_ctx, labelset, *, media_type, clips_dict, inclusion_value=None, calibrate_count=2, calibration_fraction=None, rows=None, on_progress=None, beta=None, label_quota=False, text_query="")`

`vtscore/detectors/labelset_training.py`. Like `train_and_score`
but trains on the full labelset (cross-dataset labels) and scores only
the active `clips_dict`. Returns the same `(results, threshold, model)`
tuple. *inclusion_value* is deprecated the same way. `label_quota=True`
applies the label quota as `train_from_labelset` does - a cold Find
passes it, with the detector's *text_query*, which gives that query's head
under the quota (#4758) and while it holds (#4736); the Train view's learned
sort, the sort the user labels on, does not, so it defaults to `False`.

### The label quota and the Goods' centroid (#4643)

`vtscore/detectors/label_quota.py` and `vtscore/detectors/centroid_head.py`.
A labelset gives a detector by its counts alone: `TIER_NONE` with no Good,
`TIER_CENTROID` under `GOOD_QUOTA` (3) Goods or `BAD_QUOTA` (4) Bads -
Autopilot's own quorum - and `TIER_TRAINED` once both are met, or once a Good
has `DRY_BAD_QUOTA` (16) Bads beside it (#4731: what Autopilot's Good walk leaves
when it runs dry). `label_quota(n_good, n_bad, *, dry_bad_quota=DRY_BAD_QUOTA)`
and `labelset_quota(labelset)` return a `LabelQuota` (`tier`, `goods_owed`,
`bads_owed`, `as_dict()`, which reports `dry_bad_quota` too; `dry_bad_quota=None`
is the pre-#4731 rule, for the eval harness);
`served_quota(model, labelset)` is what the app's responses report; it reads
the tier off the model, so it also reports `TIER_QUERY` (`"query"`, #4758)
for a typed query's head, which the counts alone never give. It adds
`hold_labels` (`QUERY_HOLD_LABELS`) and `hold_owed`: on a typed query's head
whose labels meet the quota, the hold below is why, and `hold_owed` is the
labels still owed to it (`0` otherwise, #4889).
`query_holds(n_good, n_bad, *, patch_space, hold=None)` is the
typed query's hold (#4736): on a known single-vector space (`patch_space`
`False`, from `training_calibration._patch_space_for`) a typed-query detector keeps its
query's head past the quota until its labels number *hold*, which defaults to
`QUERY_HOLD_LABELS` read at call time. That is 0 since #5556, so the app hands
over at the quota on every space; an eval arm passes another *hold*.
A patch space, or an embedder the registry does not know, has no hold.
`_query_tier` and `cached_head_is_current` read it, and the learned-sort
payload reports it as `query_hold`, so the Train view keeps the text sort on
screen while Autopilot asks from the head.
`query_missed(n_good, n_bad, *, patch_space)` is the typed query's miss
(#4800): on a known patch space (`patch_space` `True`), under the quota with a
Good but fewer than `GOOD_QUOTA` and at least `QUERY_MISS_BADS` (1) Bads (a Bad
before the Goods quota), a typed-query detector gives the Goods' centroid in place of its
query. `_query_tier` reads it (the centroid only where a Good resolved), and
`cached_head_is_current` takes a cached centroid there and refuses a cached
query head. `served_quota` reports such a detector's tier as `centroid`.

The centroid is `fit_centroid_head(goods, score, *, rule=None, beta=None,
line_mask=None)`: the unit mean of the L2-normalised Good vectors, as a
`Linear(D, 1)` scoring `CENTROID_LOGIT_SCALE * (cosine - cut)`, where the cut
is `centroid_cut`'s line over the max-pooled cosines on the corpus `score`
scores, at the balance (`CENTROID_LINE_RULE`, #4732/#4759/#4783), counting
the media `line_mask` flags (the unvoted ones in the app, #4779). The
threshold is `CENTROID_THRESHOLD` (0.5); `fit_centroid` also returns the
`CentroidLine` a balance change redraws. `is_centroid_head(model)` tells it
from a trained head.

`vtscore/detectors/query_head.py` (#4758) is a typed-query detector's head:
`fit_query_head(query_vec, score, *, beta, embedder, text)` builds the same
`Linear(D, 1)` over the query's unit vector with the text sort's own line
(`centroid_cut(rule="text")`, which is `text_sort_cuts`' display line) over
every media scored, in the snapshot's text slot (`text_embedder_for_snap`).
`is_query_head`, `query_head_embedder` and `query_head_text` read it;
`is_quota_head` is true of either quota head; `head_score_embedder(model,
default)` is the space a scorer builds rows in; `detector_text_query(det_data)`
is the query a detector was made from (the Train view's re-sort prompt replaces
it, #4801); `embed_detector_query` embeds it as the
text sort does. The same query is a trained head's second prior (#4859):
`typed_query_prior_applies(embedder)` is true on a known single-vector space
whose own text tower embeds into it, and `typed_query_prior_vector(text,
embedder, media_type)` is the direction the training entry points fit within
`vtscore.training.svm_prior.typed_query_prior` of.

---

## Element identity (cross-dataset label restore)

`vtscore/detectors/labelset_elements.py` handles per-element identity
in the labelset detail view. The right pane in label/train mode is
*labelset-driven* - each row is a `LabeledElement` from the JSON
file, not a cid - so the frontend needs a stable id per element plus
a way to map elements back to the currently-loaded dataset.

| Function                                                       | Behaviour                                                            |
|----------------------------------------------------------------|----------------------------------------------------------------------|
| `stable_element_id(elem)`                                      | SHA-1 of `element_key(elem)` (origin / md5) truncated to 16 hex chars; stable across label flips |
| `find_element_by_id(elements, target_id)`                      | Linear scan; returns `(idx, elem)` or `None`                         |
| `resolve_current_dataset_cid(elem, lookups=None)`              | Match against the active dataset by origin + name, then md5; never triggers file resolution. Pass prebuilt `lookups` when resolving many |
| `resolve_element_to_path(elem)`                                | Context manager yielding the on-disk path via `resolve_file_context`; required for previewing labelset entries from datasets that aren't loaded |
| `build_element_view(elem, *, media_type, click_times, learned_scores, lookups=None)` | Serialise one element to the right-pane row shape   |
| `build_labels_detail(detector_data)`                           | Response body for the labels-detail view; splits into `good` / `bad` lists |
| `apply_element_vote_in_data(detector_data, target_id, target, *, provenance=None)` | Toggle semantics mirror `toggle_vote`: same vote → remove, opposite → flip. Returns `(changed, updated_element_or_None, action)` |

---

## Sync helpers

### `label_sync.sync_labels_to_loaded_detector()`

Persist current votes into the loaded detector's labelset on disk.
Called automatically after each vote. The sync is **non-destructive
across datasets**: existing labelset entries whose origin doesn't
match anything in the current dataset are preserved verbatim;
entries matching current-dataset media are reconciled against the
active votes (replaced, flipped, or removed). Skipped entirely when
`is_find_mode()` is True - find-mode votes are scoring hits on a
different dataset and don't belong in the training set. A received
(`linked`) detector is never written from votes either: re-composing its
labelset could change an item's origin without any label changing. When
the votes assert a label its file does not hold, the sync raises
`DetectorReadOnlyError` instead.

### `label_sync.label_sync_write_lock`

The lock that serialises every read → merge → write pass over a
detector JSON file. It is public because the contract binds callers
outside this module: **if you do your own RMW of a detector JSON, hold
this lock across the whole pass**, or a concurrent sync merges against
a stale base and one side's just-written entries are lost. (The write
itself is atomic via `os.replace`, but atomicity doesn't serialise a
read-modify-write.) Acquire it *before* `_state_lock` - every existing
taker does, so that ordering is what keeps the pair cycle-free. The
app's four detector-JSON route writers and
`sync_labels_to_loaded_detector` are the in-tree takers.

### `label_sync.merge_labelsets_across_datasets(existing_ls, current_ls, current_dataset_medias)`

Merge a freshly-composed per-dataset labelset into the cross-dataset
one already on disk, and the companion to the lock above: a writer that
composes a labelset from the active dataset's votes wants this to
reconcile it. Existing entries that resolve to a media in
*current_dataset_medias* are dropped (they are re-emitted by
`current_ls`, the authoritative record of what the user voted there);
entries that resolve to nothing were accumulated under other datasets
and are kept verbatim. Ownership is decided by the same origin-or-md5
resolution `restore_labels_from_detector` uses, so an element that
becomes a vote on load is one `current_ls` re-emits. Duplicate
identities in the result are collapsed, first occurrence winning.
*current_dataset_medias* must be the snapshot *current_ls* was composed
from, so the two halves can't straddle a dataset switch.

Both names are re-exported from
[`vtscore.detectors.labelset_ops`](../../detectors/labelset_ops.py);
prefer importing them from there with the rest of the surface.

### `label_restoration.restore_labels_from_detector(det_data)`

Take a detector-JSON dict, resolve every labelset element against the
active dataset, and apply matching votes silently
(`apply_label(..., silent=True)`). Two-pass matching:

1. **Fast** - `(origin, origin_name)`, then md5, then origin_name
   fallback (via `build_media_lookup` + `resolve_media_ids`).
2. **Slow** - for unresolved entries, materialise the origin file via
   `resolve_file_context`, compute its md5, and check the md5 lookup
   again. This is what makes cross-dataset label restore work: a
   detector trained on dataset A still restores labels when you load
   dataset B if both share the same underlying files.

The votes it leaves are recorded as the detector's `label_history_base`:
the history records none of them, but every learned sort trains on them,
so the labeling-session analyzer replays the history on top of them.

Returns the number of labels restored.

### `dataset_sync.ensure_votes_match_active_dataset()`

Rehydrate per-dataset detector state on dataset switch. No-op unless
the dataset id or labelset file mtime has changed since the detector
last saw it. When triggered, clears `good_votes` / `bad_votes` /
`label_history` / etc., replays `restore_labels_from_detector`, drops the
pair's labeling-session cache (`drop_progress_cache`), and
caches the parsed labelset + mtime so subsequent requests within the
same `(dataset_id, file_mtime)` tuple are no-ops.

### `media_seeding.labeled_elements_from_examples(examples)`

Turn a detector's media examples into `good` `LabeledElement`s at create
time, so a supplied exemplar is a *label* and not just a hint. Origin
is the example's validated durable origin when it has one, else the
`example_media` sentinel; `md5` is filled in from the byte cache when the
file is still there. Being origin-keyed, the resulting labels are
dataset-agnostic: an `https://` exemplar survives against an all-local
dataset. `merge_examples_into_labelset(existing, examples)` is the additive
variant used when examples are replaced on an existing detector.

### `media_seeding.seed_good_votes_from_examples(examples)`

Seed good votes from a detector's `media_example` list. Each
`{"type": "media", "value": filename}` entry is read from
`vtscore.security.path_validation.example_media_dir()` (the current user's
`example_media/`); matching media (by md5) get a good vote
in place, non-matching files are embedded, inserted with an
`example_media` origin, then voted. Path traversal is guarded by
`file_path.resolve().relative_to(server_media_dir.resolve())`. Returns
the number of good votes applied.

---

## Labeling-session analyzer

`vtscore/detectors/labeling_progress.py` is the per-step model cache
and stopping-condition metrics behind the "should I keep voting?"
indicators. It is unrelated to `vtscore.concurrency.progress`
(operation progress bars); see
[`concurrency.md`](concurrency.md#two-kinds-of-progress).

All cache state lives in `_ProgressCache` instances held in `_caches`, an
LRU map keyed by `(dataset_id, detector_id)` and bounded at
`_MAX_CACHED_PAIRS` (3). Each cache carries
`steps` (one entry per label-history step with
`model` / `threshold` / `good_ids` / `bad_ids` / `stability` / `diversity`),
`good_ids` / `bad_ids` (running label sets, starting from `base`, the detector's
`label_history_base`: the labels restored from its labelset, which the history
does not record), `prev_snapshot` and `prev_beta`
(the last model-bearing step's scores over the unlabeled pool with its cut and
ambiguity band, and the balance that cut was drawn at: the Stable baseline),
`coverage_atlas` (the per-step replay of coverage evidence),
`status_snapshot` (the last full `/api/labeling-status` payload),
`live_models` (models injected by `train_and_score` during sorting, keyed by
`(frozenset(good), frozenset(bad))`; the module's only source of models) and
`smart_memo` (the memoised Smart status).

A single `threading.RLock` (`_progress_lock`) protects the map and every
field inside it. Keying by the pair is a correctness requirement: a
shared slot would replay one detector's history onto another's labels.
Every entry point resolves its cache through the active
`(dataset_id, detector_id)` key (`_active_cache()` / `_ensure_cache`).

### Public API

| Function                                        | Behaviour                                                              |
|-------------------------------------------------|------------------------------------------------------------------------|
| `clear_progress_cache()`                        | Drop *every* cached pair. Call when votes are cleared, medias change, etc. |
| `drop_progress_cache(dataset_id, detector_id)`  | Drop one pair's cache, as a rehydrate does when it restarts that pair's label history |
| `invalidate_progress_cache_from(media_id)`      | Truncate the active pair's cache to just before `media_id` first appeared (vote-flip case) |
| `inject_live_model(good, bad, model, threshold, *, smart_threshold=None, beta=None)`| Register a model produced by `train_and_score` so the cache can reuse it; `beta` is the balance `threshold` was drawn at, so Stable never compares detectors across two balances' lines; `smart_threshold` is deprecated and ignored (#5134). A model that lands after its step was built without one rewinds the cache to that step, so the next advance gives it the model (#5773); only the modelless steps after the last model-bearing one are rewound, so the Stable baseline is unchanged |
| `recreate_model_at_time(clips_dict, label_history, time_index)` | Return `(model, threshold, good_ids, bad_ids)` for step `time_index` |
| `calculate_fbeta_over_time(..., beta=None)`     | Per-step best F-beta on current votes at the session's balance (Smart's points) |
| `calculate_prediction_stability_over_time(...)` | Per-step raw and confident flip counts on unlabeled medias             |
| `calculate_diversity_level_over_time(...)`      | Per-step coverage-atlas coverage                                        |
| `compute_labeling_status(..., span_info=None, beta=None)` | Aggregate red / yellow / green status for the Smart / Stable / Span indicators |
| `analyze_labeling_progress(...)`                | Run the three "over-time" functions and bundle the result              |
| `cached_indicator_history(metric, ...)`         | Read one metric's history **without** advancing the cache; returns `(history, complete)` |

### Smart / Stable / Span statuses

`compute_labeling_status` returns three indicators:

- **Smart** - re-scores the 10 most recent detectors on the current votes and
  reads each one's best F-beta over every cut, at the session's balance (F1 with
  none; `best_fbeta`, `smart_beta`). It fits a linear regression slope over those
  10 points; green when the relative slope is below `+0.015` (F-beta has stopped
  rising) **or** when the slope is within two standard errors of zero, i.e. the
  window's step-to-step scatter explains it (a plateaued F-beta is flat on
  average but noisy between retrains). The arithmetic lives in
  `vtscore.detectors.cost_trend` (`rising_status_from_scores`), which the eval
  harness calls too. Cut-free, so one window never mixes models cut under
  different rules. Until #5134 each point was the detector's FPR + FNR at its
  own Inclusion 0 cut (`smart_cut`, #4243), green once it stopped falling; that
  rule is the eval's `cost` arm now.
- **Stable** - prediction flips between successive detectors, counted over
  the still-unlabeled pool with the *whole* pool as denominator. Only
  **confident** flips count against it - items that sat clear of the cut
  (outside an ambiguity band of a quarter of the scores' standard deviation)
  under both detectors; an item wobbling across the cut is boundary noise.
  Green when the recent 10-step average of confident flips is below 0.5% of
  the pool, no single step reached 1%, and the raw flip rate has stopped
  falling. Green with the raw rate still above 0.5% sets `plateau: true`:
  the detector has stopped improving but the pool has an ambiguous fringe
  the embedding cannot resolve. Each detector is read at the line it was
  served with, so the first detector served at a new balance starts the
  comparison afresh: a balance change moves the line with no detector
  changing its mind (issue #4745). The arithmetic lives
  in `vtscore.detectors.stability`, which the eval harness calls too.
- **Span** - coverage-atlas coverage: the number of consecutive
  evidence-bearing nodes in BFS order. Green at
  `get_setting("autopilot_goal_diversity")` nodes (capped at
  the atlas's total node count; the app's default setting is 40), yellow
  at 10, red below. Computed from the `span_info` the caller passes in
  rather than from the per-step model cache, so it stays cheap.

`compute_labeling_status` advances the per-step cache, which can retrain
heads and run a forward pass over every unlabeled media - it is the
heavy path. `cached_indicator_history` is the cheap read: it returns
`complete=False` with an empty history rather than doing that work, and
the caller falls back to an async job (the app uses its eval
train-and-score job).

Each color comes with a `reason` string the UI displays as a tooltip.

---

## Input spec

`vtscore/detectors/input_spec.py` is a small helper module that
records, exports, and compares the clipper a detector was trained on,
so the CLI can re-clip a dataset whose clipping doesn't match.

```python
def extract_input_spec_from_medias(medias) -> dict | None: ...
def build_detector_meta(detector_data, *, threshold=None) -> dict: ...  # threshold: deprecated, ignored
def apply_detector_meta(detector_data, detector_meta, *, labels_held=0) -> bool: ...
def clipper_matches(detector_spec, dataset_spec) -> bool: ...
def resolve_clipper_spec(name, params=None) -> dict: ...
```

An `input_spec` is `{"clipper": "sound_tiling", "clipper_params": {"duration": "2.0"}}`
or `None`. Detectors with no input spec accept any dataset (legacy
behaviour). The `detector_meta` block is what travels with a labelset
through a `LabelsetSource`, so a downstream consumer can reproduce the
training clipper without reading the detector JSON. It holds `media_type`
and `input_spec`, which describe the input format, and the detector's
training-domain summary under `training_domain_summary` when it records one
(#5571), so the receiver's overlap check has its reference. The summary is
the one measurement it carries: it names the embedder and vector width that
drew it, a reader in any other refuses it, and nothing trains on it. The
training-dataset pointer stays behind, since it names a dataset of the
sending instance. It no longer carries the live head's `threshold` (#5131), a
number from one embedder's space and one trained head that means nothing to a
receiver, which trains its own; `build_detector_meta`'s `threshold` keyword is
accepted with a `DeprecationWarning` and ignored. `apply_detector_meta`
still ignores a `threshold` arriving from an older server, and keeps an
incoming summary only as `adopt_domain_summary` allows (below).

`vtscore/detectors/domain_summary.py` holds the receiving half:

```python
def adopt_domain_summary(detector_data, detector_meta, *, labels_held=0) -> bool: ...
def adopt_domain_summary_on_file(path, detector_meta, *, det_ctx=None, labels_held=0) -> bool: ...
def count_imported_labels(label_entries) -> int: ...
```

`adopt_domain_summary` stores the summary an imported labelset's
`detector_meta` carries on a detector, unchanged, when the detector has no
training dataset of its own (no summary and no pointer), or its own is the
same dataset. Otherwise the detector keeps its own; two summaries are never
merged. Every import path calls it: a `LabelsetSource` pull (through
`apply_detector_meta`), the app's New detector › Trained and label imports
(through `LabelImporter.run_labelset`), and the CLI's `--import-labels-into`.
`adopt_domain_summary_on_file` does the same to a detector file under the
detector-JSON write lock. `labels_held`, the import's Good / Bad labels
(`count_imported_labels`), is recorded beside the summary as the detector's
own training-dataset pointer to the summarised dataset, when it has none
(#5572): the overlap check then weighs the summary at the labels that came
with it, so the receiver's own votes on another dataset win once they
outnumber those. A pointer already there is left alone, since a labelset
source the detector syncs with sends back every label it holds.

`vtscore/detectors/training_domain.py` also records where an import put the
labels' media (#5572):

```python
INGESTED_LABELS_KEY = "labels_ingested"
def record_ingested_labels(detector_data, dataset_id, entries) -> bool: ...
def record_ingested_labels_on_file(path, dataset_id, entries, *, det_ctx=None) -> bool: ...
def recorded_ingests(detector_data) -> dict[str, list[dict]]: ...
def count_labels_held(labelset, ctx, *, ingested=None) -> int: ...
def labels_held_by_dataset(labelset, contexts, *, ingested=None) -> dict[str, int]: ...
```

An import run with a dataset active copies the media its labels name into
that dataset, so the dataset holds every label without one having been cast
there. `record_ingested_labels` keeps, per dataset, the entries whose media
were copied in, named by origin and MD5 like a labelset's elements (never a
vector), and `count_labels_held` given that dataset's entries does not count
a label naming only copied-in media. A label on the dataset's own media still
counts.

`resolve_clipper_spec` turns a clipper choice into an input spec, the way the
CLI's clipper override (`--override-clipper`, #5282) takes one. It refuses an
unknown clipper, a parameter the clipper does not declare, and a value its
`with_params` rejects, each with a `ValueError` naming the problem. The spec it
returns carries every effective parameter as a string, the shape
`extract_input_spec_from_medias` reads off a dataset clipped with the same
settings, so `clipper_matches` compares the two exactly.

---

## Invariants worth restating

- **Labelset is the only persisted form.** Detector JSON files store
  `LabeledElement` lists; never weights, never embeddings, never
  scores. Every load re-derives the head from origins. A kept test
  verdict sits beside the labelset as ids, labels and range numbers, and
  is checked against the labels by digest, not by any stored vector.
  The one copy of label vectors on disk is the
  [label-vector cache](#label-vector-cache): keyed by registry id, checked
  on every read, aged off and deleted with the detector, and never more
  than a shortcut past re-deriving them.
- **Origins are stable across datasets.** `stable_element_id` is
  computed from origin / md5 fields, so the same training label
  identifies the same source file no matter which dataset is loaded.
- **A cached head is reused only for the labels it was trained on.**
  Whatever stores `DetectorContext.model` also stores
  `model_labels_sig`. A consumer that short-circuits on the cached head
  checks `cached_head_is_current` against the labelset it just read,
  and retrains when the check fails.
- **Resolver is pluggable.** `register_source_resolver` and
  `register_importer_resolver` let library consumers extend file
  resolution without modifying the package.
- **Threading.** The registry, store writer and labeling-progress cache use `RLock`;
  detector-JSON read-modify-writes serialise on `label_sync_write_lock`. `train_and_score` and `train_from_labelset` honour the
  thread-safe RNG behaviour of `train_model`. The
  `override_detector_context` pattern in `workflow.apply_and_retrain`
  is the canonical way to bind a context for the duration of a
  background-thread operation.

---

## Cross-references

- [`training.md`](training.md) - the heads, cross-calibration and threshold estimators this package calls.
- [`state.md`](state.md) - `DetectorContext`, vote proxies and `override_detector_context`.
- [`datasets.md`](datasets.md#domain-objects) - `Origin`, `LabeledElement`, `LabelSet`.
- [`embedding.md`](embedding.md) - vector access, binding and the cached matrix used for scoring.
- [`cli.md`](cli.md) - the autodetect pipeline that trains detectors headlessly.
