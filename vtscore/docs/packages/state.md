# `vtscore.state`

The runtime state package. Every loaded dataset and every loaded detector
gets its own context object that bundles the mutable data structures
operating on it - votes, label history, click times, the cached embedding
matrix, the coverage atlas, the trained head, the calibrated threshold.
The package also owns the resolution chain that picks which context is
"active" for the current call (host request, background thread, or test
harness), the helpers that operate on the active context, and the
process-wide registries that map IDs to contexts. Everything is
protected by a single re-entrant lock; there is no implicit global
"active" pointer.

## Contents

| Module | Concern |
|--------|---------|
| `vtscore/state/core.py` | The context system's import path: re-exports every public name from the seven modules below, plus `is_request_missing_context`, the scalar accessors and `with_dataset_context` / `with_detector_context` |
| `vtscore/state/primitives.py` | `_state_lock`, `_context_registry_lock` and their ordering rule, `DatasetNotLoadedError` / `DetectorNotLoadedError` / `RequestMissingContextError`, the frozen containers |
| `vtscore/state/resolution.py` | The host hooks (`register_request_context_predicate`, `register_*_context_resolver`) and the shared thread-local |
| `vtscore/state/dataset_context.py` | `DatasetContext`, `MediasDict` |
| `vtscore/state/detector_context.py` | `DetectorContext` |
| `vtscore/state/dataset_registry.py` | The loaded-dataset registry, the dataset request-missing sentinel, `get_active_context`, `thread_dataset_context` |
| `vtscore/state/detector_registry.py` | The detector mirror of the above, plus `override_detector_context`, `loaded_detector_contexts`, `invalidate_loaded_detector_models` |
| `vtscore/state/detector_lines.py` | A detector's line re-derived from its cached estimators: `recut_detector_threshold`, `recompute_detector_thresholds`, `detector_balance_state`, `detector_acquisition_threshold`, `human_voted_ids`, `user_beta` |
| `vtscore/state/votes.py` | Vote / label operations, click-time ordinals (`assign_click_time`, `remove_click_time`, `get_vote_click_times`), label history, text-sort suggestions, learned scores, the Find queue |
| `vtscore/state/clicks.py` | Deprecated alias for `vtscore.state.votes` (#5399) |
| `vtscore/state/coverage.py` | Build / restore / mutate the active dataset's coverage atlas |
| `vtscore/state/media_lookup.py` | Origin / MD5 / name lookup tables, cached per context; exact-duplicate collapsing |
| `vtscore/state/sort_results_cache.py` | Process-global cache of full sorted result lists for windowed paging |
| `vtscore/state/current_user.py` | Flask-free half of user identity: resolver hook + thread-local user |
| `vtscore/state/__init__.py` | Public re-exports, the setting-persistence hooks, and the cross-cutting `snapshot_medias` / `clear_all` helpers |
| `vtscore/state/coverage_atlas.py`, `vtscore/state/near_dupes.py` | **Deprecated** aliases that warn on import; use `vtscore.coverage` and `vtscore.media.near_dupes` |

`vtscore.state` re-exports the contexts, registries, resolver setters,
vote / click / coverage / lookup helpers (and `collapse_near_duplicates`,
`phash_image`, `simhash_text`). **Not** re-exported - import from the
submodule: the request-missing tier (`register_request_context_predicate`,
`is_request_missing_*`, `RequestMissingContextError` in `core`), the
line and balance helpers in `core` (`recut_detector_threshold`,
`recompute_detector_thresholds`, `user_beta`, `detector_balance_state`,
`human_voted_ids`), everything in `sort_results_cache` and `current_user`.
Import from `vtscore.state.core` rather than from the module that defines a
name: `core` is the stable path, and the split behind it is free to move.

- [The two context classes](#the-two-context-classes)
- [The resolution chain](#the-resolution-chain)
- [Context registries](#context-registries)
- [Resolver hooks (app integration)](#resolver-hooks-app-integration)
- [Scoped overrides and `with_*_context`](#scoped-overrides-and-with__context)
- [Vote operations](#vote-operations)
- [Click times](#click-times)
- [Coverage atlas](#coverage-atlas)
- [Media lookup](#media-lookup)
- [Sorted-result window cache](#sorted-result-window-cache)
- [Current user](#current-user)
- [Setting-persistence hooks](#setting-persistence-hooks)
- [Thread-safety invariants](#thread-safety-invariants)
- [Cross-references](#cross-references)

---

## The two context classes

`DatasetContext` and `DetectorContext` live in `vtscore/state/dataset_context.py`
and `vtscore/state/detector_context.py`, and are imported from `vtscore.state`
or `vtscore.state.core`.
Both use `__slots__` so accidentally shadowing an attribute raises
immediately. Every field is in-memory only; datasets persist via pickle,
detectors via labelset JSON (origins + labels only, never model weights -
see [architecture.md](../architecture.md#the-no-persisted-vectors-rule)).

### `DatasetContext`

Per-dataset mutable state. One context per loaded dataset.

| Attribute | Type | Description |
|-----------|------|-------------|
| `dataset_id` | `str` | Registration key |
| `medias` | `MediasDict` | `cid -> media dict` for every loaded item; a `dict` subclass that bumps `media_revision` on every structural mutation |
| `media_revision` | `int` (read-only) | Monotonic counter advanced on every `medias` mutation; the matrix caches key on it |
| `coverage_atlas` | `CoverageAtlas \| None` | Hierarchical partition of the embeddings with per-class evidence counts (built at load, or lazily for large datasets) |
| `dataset_display_name` | `str \| None` | UI-overridable name |
| `merge_near_duplicates` | `bool` | Transient create-time flag: run the extra near-duplicate collapse after MD5 dedup |
| `_emb_matrix_ids` / `_emb_matrix` / `_emb_matrix_revision` | | Cached `(N, D)` contiguous float32 embedding matrix, the sorted media-ID list it corresponds to, and the `media_revision` it was built at |
| `_uniform_primary` / `_uniform_primary_revision` | | Cached "primary embedder shared by every media" answer, keyed on `media_revision` |
| `_emb_sidecar_disabled` | `bool` | One-way latch: once an in-place vector rewrite happens, this context never reads the on-disk matrix sidecar again |
| `_region_matrix*` | | The same cache expanded to one row per `(media, region)` pair, for patch-region embedders |
| `_origin_key_index` / `_md5_index` / `_name_index` / `_lookup_index_revision` | | Cached `build_media_lookup` tables, keyed on `media_revision` |
| `_cluster_tree` / `_cluster_job_id` | | The [tree of groups](projection.md#the-tree-of-groups) with the live ids it was last checked against, and the job a view was told to wait on (`_subset_cluster_*` for the subset layout's). Only `cluster_service` touches them |
| `_projection` / `_pyramids` / `_full_job_id` | | VTSBrowse: the frozen UMAP layout, per-bin-shape tile pyramids, and the in-flight build job |
| `_subset_*` | | The same three, for an ephemeral subset layout (e.g. a Find run's positives) |
| `_region_labels` / `_subset_region_labels` / `_relabel_job_id` | | VTSBrowse region signposts for each layout, plus the in-flight relabel job |
| `_text_embedder` / `_patch_embedder` / `_structural_embedder` / `_binding_explicit` | | Role-typed embedder binding - embedder **names** only, never vectors |
| `_blur_overrides` / `_blur_overrides_revision` / `_blurred_ids` | | Blur state (`vtscore.datasets.blur_state`): the Blur / Unblur overrides `{media_id: bool}`, read from the `<stem>.blur.json` sidecar on first use and replaced on each write, a counter of those writes, and the cached set of ids whose effective state is blurred |

The private fields are caches and bookkeeping; treat the first block of
the table as the supported surface. See
[`projection.md`](projection.md) for the VTSBrowse fields and
[`embedding.md`](embedding.md) for the binding.

The cached matrix is rebuilt lazily by
`vtscore.embedding.matrix.get_embedding_matrix` and reused across
cosine sort, detector scoring, and coverage-atlas construction so the library
doesn't rebuild an `(N, D)` matrix per call. Cache validity is a single
`media_revision` compare, so a mutation that changes vectors without
changing the id set still invalidates it. An in-place vector rewrite
(which `MediasDict` cannot see) must bump the counter via
`vtscore.embedding.matrix.invalidate_embedding_matrix(ctx)` or
`ctx.bump_media_revision()`. `clear_medias()` drops both the matrix and
the coverage atlas.

### `DetectorContext`

Per-detector mutable state. Vote state, training artefacts, and the
trained head live here - never on `DatasetContext`. One detector can be
trained on labels collected against many datasets; the labelset is the
canonical persisted form.

| Attribute | Type | Description |
|-----------|------|-------------|
| `detector_id` / `name` / `media_type` / `embedder` | `str` | Identity fields |
| `embedder_type` | `str` | Immutable embedder *type* (single-vector / patch / structural) the detector was created against |
| `label_cache_id` | `str` | The registry id whose on-disk label-vector cache the labelset passes read and write, or `""` for none; kept apart from `detector_id`, which throwaway contexts leave empty ([detectors.md](detectors.md#how-the-labelset-passes-use-it)) |
| `good_votes` / `bad_votes` | `dict[int, None]` | Set-shaped vote dicts |
| `label_history` | `list[tuple[int, str, float]]` | `(media_id, label, timestamp)` events |
| `label_history_base` | `tuple[frozenset[int], frozenset[int]]` | Good and bad ids in force before the first event: the labels restored silently from the labelset |
| `vote_click_times` | `dict[int, int]` | Ordinal assigned at vote time |
| `vote_region_boxes` | `dict[int, tuple[float, float, float, float]]` | Optional box per good vote |
| `vote_provenance` | `dict[int, dict]` | Optional surfacing context per vote (see `vtscore/datasets/vote_provenance.py`) |
| `click_counter` | `int` | Monotonically-increasing ordinal source |
| `find_mode` | `bool` | The in-memory votes are Find scoring output, not training labels - blocks label sync |
| `last_learned_scores` | `dict[int, float]` | Most recent `train_and_score` output |
| `textsort_suggestions` | `list[str]` | LRU of recent text-sort queries |
| `find_initial_labels` | `dict[int, str]` | Labels the detector applied during a Find run |
| `verified_ids` | `dict[int, None]` | IDs the human explicitly verified this Find session |
| `find_scores` | `dict[int, float]` | Frozen per-item score, so a balance change re-thresholds without re-scoring |
| `find_eval_stale` | `bool` | The labelset changed since this Find evaluation was scored |
| `training_medias` | `dict[int, dict[str, Any]]` | Voted medias with embeddings |
| `label_embeddings` | `dict[str, np.ndarray]` | `stable_element_id -> embedding`, built from origins |
| `label_embedding_regions` | `dict[str, tuple \| None]` | The region each cached `label_embeddings` entry was pooled from - detects a region edit |
| `label_local_features` | `dict[str, StructuralFeatures]` | Cross-dataset local features for structural detectors |
| `label_negative_regions` / `label_score_regions` | `dict[str, list[np.ndarray]]` | Per-element patch stacks on patch datasets (flooded negatives; full score rows) |
| `model` | `torch.nn.Sequential \| None` | Trained head (process-lifetime only) |
| `model_labels_sig` | `tuple \| None` | Signature of the labels `model` was trained on, so a stale head is detected |
| `structural_verification_cache` | `VerificationCache \| None` | Structural detectors on a tiled dataset: every (template, page) geometric fit, reused across retrains (#3928) |
| `threshold` | `float` | Calibrated decision threshold |
| `labelset_good_count` / `labelset_bad_count` | `int` | Counts from the on-disk labelset (cross-dataset) |
| `votes_dataset_id` | `str` | Dataset ID the cid-keyed dicts are valid against |
| `cached_labelset` | `LabelSet \| None` | Parsed labelset, reused across requests |
| `cached_labelset_mtime` / `cached_labelset_media_type` | `float` / `str` | Mtime and media type of the JSON the cache was built from |
| `labelset_source` | `dict \| None` | An in-memory labelset-source binding (library callers); a registered detector's binding lives on its registry entry. See [labels.md](labels.md#binding) |
| `calibration_cache` | `tuple[Any, CalibrationFolds, tuple[tuple[int, ...], ...]] \| None` | Fingerprint → per-fold held-out scores and models, plus the training row behind each held-out score. Deliberately *excludes* the operating point, so a re-cut at another balance or inclusion re-runs only the cheap cut |
| `anchored_cut_cache` | `FoldAnchoredCut \| None` | The fold-anchored population estimator behind the current threshold |
| `precision_floor_cache` | `None` | Retired (#4362): always `None`, kept so an out-of-tree reader sees "no estimate" rather than an `AttributeError` |
| `line_ranking` | `LineRanking \| None` | The ranking the last retrain scored (or the head the label quota gave, on the corpus its line was drawn on, #5048), sorted, with the trainer's voted items marked: the balance's state counts the unvoted items of it the line keeps, and the spot check draws its bands from it |
| `precision_check` / `precision_check_run` | `SpotCheck \| None` | The balance's last finished spot check (kept across retrains; its ranges go `stale`) and the one running now |
| `check_ended_votes` | `int \| None` | The vote total when the last spot check ended, finished or closed: once it is set the weak-separation prompt no longer fires (`weak_check_due`, #4909), and Autopilot's check before Done counts its cooldown from it (`done_check_due`) |
| `gate_passed` | `frozenset[int] \| None` | A structural detector's line: the items the verification gate passed on the last re-rank (#4505), counted by the balance in place of `line_ranking` |
| `line_test` | `LineTest \| None` | Test mode's sample running on this detector's Find session, or the last finished one ([training.md](training.md#the-test-sample-linetest-linebudgets-line_phase-found_words)) |
| `labels_line` | `LabelsLine \| None` | The line the labels imply, fitted by the last retrain (#4452): a balance change re-cuts it without a retrain |
| `centroid_line` | `CentroidLine \| None` | The line of a head the label quota gives (the Goods' centroid, #4732, or a typed query, #4758), redrawn at a new balance on the same scores; read only while `model` is such a head |
| `beta` / `beta_seeded` | `float \| None` / `bool` | The detector's balance and whether it has been seeded yet (see [Setting-persistence hooks](#setting-persistence-hooks)) |

Everything in this table is in-memory only. `model`,
`label_embeddings`, `label_local_features`
and the region stacks are all re-derived from the labelset's origins on
the next process start. The one on-disk copy of any of them is a registered
detector's label-vector cache, which holds `label_embeddings`, region-stack
and `label_local_features` entries by registry id, with age-off, so they can
be read back instead of re-derived; `model` and the rest stay in memory
([detectors.md](detectors.md#label-vector-cache)).

The two-tier `(good_votes, bad_votes)` + `(labelset_good_count,
labelset_bad_count)` arrangement is what lets a detector trained on
dataset A stay trainable when the user switches to dataset B: the cid
dicts only count labels for media in the currently-loaded dataset, while
the labelset counts include every labelled element regardless of which
dataset's origins they came from.

### Votes are `dict[int, None]`, not sets

`good_votes` and `bad_votes` look like sets but are typed as
`dict[int, None]`. Add a vote with `votes[cid] = None`, remove with
`votes.pop(cid, None)`, test with `cid in votes`. Dicts preserve
insertion order so the vote sequence round-trips through JSON without a
separate ordering field. **Never** call `votes.add()` or
`votes.remove()` - that will `AttributeError` and indicates the caller
is treating the dict as a set.

---

## The resolution chain

The library never carries a global "currently active" pointer. Helpers
that operate on "the" active context walk the chain in
`get_active_detector_context` (`vtscore/state/detector_registry.py`); the
dataset side (`get_active_context`, `vtscore/state/dataset_registry.py`) is
identical minus the forced-override tier.
Highest precedence wins.

| Tier | Source | How it's set | Lifetime |
|------|--------|--------------|----------|
| 1 | Forced override (detector only) | `override_detector_context(ctx)` context manager | Block scope |
| 2 | Request resolver | `register_dataset_context_resolver(fn)` / `register_detector_context_resolver(fn)` | Process lifetime; usually reads `flask.g` |
| 3 | Thread-local | `set_thread_dataset_context(ctx)` / `set_thread_detector_context(ctx)` | Thread lifetime |
| 4 | Request-missing sentinel | Returned when `register_request_context_predicate(fn)`'s predicate is true | Per call |
| 5 | Empty fallback | The module-level `_empty_*_context` | Always present |

Neither accessor ever returns `None`. The bottom two tiers differ in what
they do on a **write**:

- The **empty fallback** is the library/CLI case - no host app, no
  request. Reads see empty containers rather than a `NoneType` error, and
  writes land in it harmlessly.
- The **request-missing sentinel** is the "inside a request that never
  identified a dataset/detector" case. A host registers a predicate such
  as `flask.has_request_context`, so a request that names no
  dataset/detector gets a *frozen* context: reads see
  empty containers, and any mutation raises `RequestMissingContextError`
  instead of silently polluting the process-wide empty context for every
  other caller. Library-only consumers never see this tier, because the
  default predicate returns `False`.

```python
from vtscore.state import get_active_context, get_active_detector_context

ds_ctx = get_active_context()             # never returns None
det_ctx = get_active_detector_context()   # never returns None
```

`vtscore.state.core.is_request_missing_context(ctx)` (and its per-side variants
`is_request_missing_dataset_context` / `is_request_missing_detector_context`)
tells the two apart when a caller wants to degrade gracefully rather than
let the write raise.

---

## Context registries

Two process-wide registries map each loaded ID to its context. These are
different from the on-disk dataset registry in
`vtscore.datasets.registry`, which tracks `.pkl` files available on disk
- a dataset can be on-disk-registered but not loaded (no context).

| Function | Side | Description |
|----------|------|-------------|
| `register_context(ctx)` | dataset | Add by `ctx.dataset_id` |
| `unregister_context(id)` | dataset | Remove and return, or `None` |
| `get_context(id)` | dataset | Look up, or `None` |
| `list_loaded_dataset_ids()` | dataset | All registered IDs |
| `clear_all_contexts()` | dataset | Drop every context (tests) |
| `register_detector_context(ctx)` | detector | Add by `ctx.detector_id`; also clears labeling-progress cache |
| `unregister_detector_context(id)` | detector | Remove and clear the progress cache |
| `get_detector_context(id)` | detector | Look up, or `None` |
| `list_loaded_detector_ids()` | detector | All registered IDs |
| `loaded_detector_contexts()` | detector | Snapshot of every registered context |
| `clear_all_detector_contexts()` | detector | Drop every context (tests) |
| `rekey_dataset_context(old, new)` | dataset | Move an entry to a new ID (returns whether one moved) |

```python
from vtscore.state import DatasetContext, register_context, get_context

register_context(DatasetContext("ds_a"))
assert get_context("ds_a").dataset_id == "ds_a"
assert get_context("nope") is None
```

`unregister_*` also clears the thread-local pointer if it happened to
point at the context being removed.

**The lookups are lock-free with respect to `_state_lock`.** Registry
membership - which IDs are loaded - is guarded by its own
`_context_registry_lock`, held only across a dict get/set/pop and never
while calling out, so `get_context` / `get_detector_context` /
`list_loaded_*` answer immediately even while a vote or a dataset load
holds `_state_lock` - which matters to a host that resolves a context
id on every request. Writers take `_state_lock` first and the registry lock inside it; that
ordering is one-way, and nothing may take `_state_lock` while holding
the registry lock. Anything that re-keys or drops an entry must go
through these functions (`rekey_dataset_context` exists for that reason)
rather than touching `_contexts` directly, or the readers lose their one
source of truth.

---

## Resolver hooks (app integration)

`vtscore` must not import a web framework, so a host installs a
request-aware resolver (VTSearch's reads the request's context headers
out of `flask.g`). The hooks are defined in `vtscore/state/resolution.py` and
re-exported from `vtscore.state.core`:

```python
from vtscore.state.core import (
    register_dataset_context_resolver,
    register_detector_context_resolver,
)
import flask

def _flask_dataset_resolver():
    if not flask.has_request_context():
        return None
    return getattr(flask.g, "dataset_context", None)

register_dataset_context_resolver(_flask_dataset_resolver)
```

Library-only consumers leave the default resolver in place
(`_default_context_resolver()` returns `None`) and use the thread-local
tier. A consumer running library code from a worker thread scopes it
with `thread_dataset_context(ctx)` / `thread_detector_context(ctx)`, which
restore the previous thread-local on exit (or calls
`set_thread_*_context(ctx)` at the start and `set_thread_*_context(None)`
at the end). There is no
"unregister resolver" - installing a new one replaces the previous.

Each `register_*` call *rebinds* a module global in
`vtscore.state.resolution`, which the resolution chain reads at call time.
Code that reads or restores the installed hook directly (as
`vtscore.host.seams` does for tests) must go through that module
(`resolution._dataset_context_resolver`), never a `from … import` copy, and
not through `vtscore.state.core`, which deliberately does not re-export the
three globals.

---

## Scoped overrides and `with_*_context`

### `override_detector_context(ctx)`

A context manager that forces `get_active_detector_context()` to return
`ctx` regardless of resolver / thread-local. Lives at the top of the
chain (tier 1). Used by `vtscore/detectors/workflow.py` so the
apply-and-retrain flow works whether the caller is inside a Flask
request or a background thread.

```python
from vtscore.state.core import override_detector_context

with override_detector_context(other_detector_ctx):
    apply_label(media_id=42, label="good")
# Resolution chain restored on exit.
```

There is no analogous override for datasets - the thread-local plus
`with_dataset_context` has been sufficient.

### `with_dataset_context(dataset_id)` / `with_detector_context(detector_id)`

Lookup-by-ID context managers that read from the registry, push onto the
thread-local, return the context from `__enter__`, and restore on exit.
They raise `ValueError` if the ID is not registered.

```python
from vtscore.state import with_dataset_context, with_detector_context

with with_dataset_context("ds_a"):
    with with_detector_context("det_x"):
        # both contexts are active inside the block
        ...
```

These are **not** thread-safe - they mutate the calling thread's
thread-local only.

---

## Vote operations

All vote helpers operate on the active `DetectorContext`. They resolve
the context themselves via `get_active_detector_context()` so the caller
does not need to thread it through every call. Each helper acquires
`_state_lock` for its whole check-then-modify sequence.

Everything below lives in `vtscore/state/votes.py`.

| Function | Description |
|----------|-------------|
| `set_vote(cid, target, region_box=None, *, count_streak=True, provenance=None) -> (old, new, click_time)` | **The primary entry point.** Set the vote to an absolute `"good"` / `"bad"` / `"none"` |
| `toggle_vote(cid, vote, region_box=None)` | Thin wrapper over `set_vote`: un-votes when already `vote`, else sets it |
| `clear_votes()` | Drop all votes, history, click times, region boxes |
| `apply_label(cid, label, *, silent=False, region_box=None, record_achievement=True, count_streak=True, provenance=None)` | Set label unconditionally (for imports). `silent=True` skips history + atlas evidence |
| `apply_label_with_click_time(cid, label, *, provenance=None)` | Same as `apply_label` but assigns a click-time ordinal |
| `apply_labels_bulk_with_click_time(labels, replace_all=False, *, record_achievement=True, preserve_verified=False)` | Apply many labels under a single lock acquisition; returns the IDs skipped because they were verified (empty unless `preserve_verified`) |
| `add_label_to_history(cid, label)` | Append `(cid, label, time)` to `label_history` |
| `add_textsort_suggestion(text)` / `get_textsort_suggestions()` | LRU of recent queries |
| `update_learned_scores(scores)` / `get_learned_scores()` | Cache last `train_and_score` output |
| `set_find_initial_labels(labels)` / `get_find_initial_labels()` | Snapshot of detector-assigned labels |
| `set_find_scores(scores)` / `get_find_scores()` | The raw scores a Find run produced |
| `find_queue_ids(label_filter)` | Find-run IDs in score order: `"unverified_good"` (the above-cut items not yet verified) or `"good"` (verified Goods, then those); `[]` for any other filter |
| `find_boundary_next(side, exclude=None) -> dict` | The next unverified item just above / below the Find cut |
| `rethreshold_unverified_find_items()` | Re-apply the detector's cut to Find items the user hasn't verified |

### Absolute targets, not toggles

`set_vote(cid, target)` is the one to call. It is **idempotent**: setting
the target equal to the current state appends nothing to `label_history`,
credits no achievement counter, and assigns no new click-time. That
matters because two browser tabs holding a stale view would otherwise
each send a "toggle" and inflate the counters; an absolute target makes
the stale duplicate collapse into a no-op on the server.

`toggle_vote(cid, vote)` is kept for in-process callers that want the
"clicking the same button un-votes" affordance. It computes the target
and delegates, so all the correctness rules are shared.

State transitions:

- Target equals current → no-op (under `toggle_vote`, clicking the
  current label computes target `"none"`, i.e. un-vote).
- `"none"` on a labelled item → remove the vote, its click time and its
  atlas evidence.
- Opposite label → flip.
- Either change to a labelled item invalidates the labeling-progress cache
  **from the point where this media first appeared in the training data**.
  Earlier cached steps (whose models never included it) are preserved.
- No prior vote → apply, assign click-time, count as atlas evidence.

`provenance` is recorded only on a state change, so a stale re-apply
cannot rewrite it.

```python
from vtscore.state import set_vote, toggle_vote

set_vote(42, "good")                                    # good, whatever it was
set_vote(42, "good")                                    # idempotent no-op
set_vote(42, "good", region_box=(0.1, 0.1, 0.5, 0.5))   # good, with a region
set_vote(42, "none")                                    # un-vote

toggle_vote(42, "good")                                 # add good
toggle_vote(42, "good")                                 # remove (toggle off)
```

The `region_box` argument is normalised `(x0, y0, x1, y1)` in [0, 1] and
is only honoured when the target is `"good"` (bad votes are always
image-level). It is the hook patch-region image detectors use.

### Bulk apply with `replace_all`

`apply_labels_bulk_with_click_time(labels, replace_all=True)` clears any
pre-existing votes for IDs **outside** the bulk list before applying. A
detector trained on dataset A holds A's media IDs in its context, and
applying a fresh label list on dataset B must not leak those stale IDs.

---

## Click times

In `vtscore/state/votes.py`: a thin wrapper around `DetectorContext.click_counter` and
`DetectorContext.vote_click_times`. `assign_click_time(cid)` bumps the
counter and stores the new value under `cid`; `remove_click_time` drops
the entry; `get_vote_click_times` returns a copy.

```python
from vtscore.state import assign_click_time, get_vote_click_times

assign_click_time(42)   # returns 1
assign_click_time(99)   # returns 2
get_vote_click_times()  # {42: 1, 99: 2}
```

Click times are used by the labeling-session analyzer
(`vtscore.detectors.labeling_progress`) to recreate the model at each
point in the labeling history.

---

## Coverage atlas

A hierarchical k-means partition of a dataset's embeddings, used to pick
the next maximally-diverse training sample and to answer "has this
region been exercised?". The atlas lives on
`DatasetContext.coverage_atlas`, and `vtscore/state/coverage.py` holds the
helpers below that build and mutate it.

The **structure itself** is a separate package,
[`vtscore.coverage`](coverage.md) - a pure algorithm that holds no state and
takes no lock. What it keeps per node (evidence channels, mean-centered
geometry, vMF moments, calibrated typicality) is documented there, which
is why `coverage_atlas_label(cid, good)` takes a polarity.

| Function | Description |
|----------|-------------|
| `build_coverage_atlas(media_dict=None, on_progress=None)` | Build over the active dataset (or *media_dict*); replays the active detector's votes |
| `build_coverage_atlas_for_context(ctx, on_progress=None)` | Build on a specific (possibly inactive) context; replays nothing |
| `build_coverage_atlas_serializable(medias, on_progress=None)` | Build and return the cache payload only; touches no context |
| `restore_coverage_atlas_from_cache(ctx, cached)` | Adopt a pickle-cached atlas onto *ctx*; `False` when it doesn't match |
| `resync_coverage_atlas_to_detector(ds_ctx, det_ctx)` | Clear evidence and replay *det_ctx*'s votes (caller holds `_state_lock`) |
| `get_coverage_atlas()` | Active dataset's atlas, or `None` |
| `coverage_atlas_next_sample(scores=None, threshold=None)` | Surprise-maximising element of the first evidence-free node |
| `coverage_atlas_label(cid, good)` / `coverage_atlas_unlabel(cid)` | Count / uncount one item's evidence |
| `should_auto_build_coverage_atlas(n)` | Whether a dataset of *n* items builds its atlas at load |

`build_coverage_atlas_for_context` is the variant parallel dataset
loading uses - the new dataset is not yet active, so the helper must
operate on the passed-in `ctx` directly. A fresh context has no votes,
so unlike `build_coverage_atlas` it replays nothing.

Both builders run the k-means fit outside `_state_lock`. They snapshot
the medias and `media_revision` under the lock, fit without it, and take
it again only to install the atlas (and, for `build_coverage_atlas`, to
replay the votes). If the dataset's medias changed during the fit, the
atlas is discarded and the build retried once from a fresh snapshot; if
they change during the retry too, the dataset keeps its current atlas.
An explicit `media_dict` is installed without that check.

`coverage_atlas_next_sample` accepts an optional `scores` dict
(typically `DetectorContext.last_learned_scores`). When supplied, the
picker looks at the node's median score: above the threshold it returns
the **lowest**-scored element (likely a surprise miss in a mostly-good
region); below, the **highest**-scored element (likely a surprise hit in
a mostly-bad region).

### Build cost and the auto-build threshold

Hierarchical k-means over millions of vectors costs minutes and
gigabytes, so datasets larger than `COVERAGE_ATLAS_AUTO_THRESHOLD`
(50,000 items) do **not** build the atlas at load;
`should_auto_build_coverage_atlas(n)` is the predicate. Everything
downstream degrades gracefully to score-only sampling when
`get_coverage_atlas()` returns `None`; a host can build it on demand.

The atlas is *derivable* state - a pure function of the medias' vectors -
so caching it inside the dataset pickle is allowed under the same
reasoning that lets the pickle hold the vectors themselves. That is what
`build_coverage_atlas_serializable` / `restore_coverage_atlas_from_cache`
are for. Restore is refused unless the cached vector-id set matches the
loaded medias exactly, so a remapped, deduplicated or partially-dropped
media set (or an older cache format) falls through to a rebuild rather
than adopting a stale partition.

---

## Media lookup

Pure helpers in `vtscore/state/media_lookup.py` for mapping label
entries onto media IDs. Each function takes the media dict explicitly
except `get_dupe_count`, which falls back to the active context.

| Function | Description |
|----------|-------------|
| `build_media_lookup(media_dict)` | Build `(origin_lookup, md5_lookup, name_lookup)` tables |
| `resolve_media_ids(entry, origin_lookup, md5_lookup, name_lookup=None)` | Union of media IDs matched by origin+name and MD5 |
| `find_missing_entries(entries, origin_lookup, md5_lookup, name_lookup=None)` | Labels with no matching media |
| `build_md5_lookup(media_dict)` | The MD5 table alone, when the other two aren't needed |
| `cached_media_lookups(ctx=None)` / `cached_md5_lookup(ctx=None)` | The same tables, memoised on the context and keyed on `media_revision` |
| `collapse_duplicates(media_dict, on_progress=None)` | Merge same-MD5 media into a single `dupe_set` entry |
| `get_dupe_count(media_dict=None)` | Count `dupe_set`-origin medias |
| `next_media_id(media_dict)` | One past the current max cid |

Prefer the `cached_*` variants on any request path. Building the tables
is O(N) with a `json.dumps` per origin, and label import/export and
learned sort resolve label entries against the active dataset on every
call. The cache invalidates itself
whenever `media_revision` advances, so it can never serve a table built
against a different media set.

The lookup tables are origin-keyed first, MD5-keyed second, name-keyed
third. The fallback to name-keyed matching **only** triggers when the
entry has neither an origin+name pair nor an MD5 - matching by basename
alone on a partial origin would falsely apply a label whenever an
unrelated dataset happens to contain a file with the same basename.

```python
from vtscore.state import build_media_lookup, resolve_media_ids, get_active_context

origin_lu, md5_lu, name_lu = build_media_lookup(get_active_context().medias)
matches = resolve_media_ids(
    {"origin": {...}, "origin_name": "foo.wav", "md5": "abc..."},
    origin_lu, md5_lu, name_lu,
)
```

`collapse_duplicates` rewrites the representative media's `origin` to a
synthetic `"importer": "dupe_set"` origin whose `members` list records
each duplicate's original provenance, then deletes the non-representative
entries.

*Near*-duplicate collapsing - the perceptual-hash pass that catches
re-encoded and reformatted copies - lives in `vtscore.media.near_dupes`
(re-exported here): see [`media.md`](media.md#near-duplicate-collapsing).

---

## Sorted-result window cache

`vtscore/state/sort_results_cache.py` holds a process-global,
LRU-bounded `SortResultsCache`. A sort ranks the *whole* dataset, but at
100k / 1M items the ordered list must not ship to the browser in one
response. The caller stashes the full descending list, hands back an
opaque `sort_token`, and the client pages deeper windows with it. Import
from `vtscore.state.sort_results_cache` (not re-exported).

| Name | Description |
|------|-------------|
| `SORT_WINDOW_THRESHOLD` (20,000) | Below this the full ranking is transmitted unchanged; at or above it, windowing engages |
| `SORT_WINDOW_HEAD` (500) / `SORT_WINDOW_TAIL` (200) | Above-threshold rows, and past-boundary context rows, in the initial window |
| `initial_window_end(total, above_threshold)` | End index (exclusive) of that initial window |
| `result_score(result)` / `count_above_threshold(results, threshold)` | Read a row's score under either key; count rows at or above a cut |
| `SORT_CACHE_MAX_ROWS` (8,000,000) | Cap on the rows the cache holds across all its rankings; the newest is kept even when it alone is longer |
| `SortResultsCache(max_entries=8, max_rows=SORT_CACHE_MAX_ROWS)`, `.store(...)` / `.page(...)` | LRU of full lists, bounded by count and by total rows: stash one and mint a token; page into a stored one |
| `.derived(token, key, build, *, dataset_id=None)` / `.forget_derived(token, key)` | A view built once over a stored list (`build(results)`, given the rows as a fresh list of dicts) and kept with it, evicted with it; the app keeps Collapse to photos' grouping here (#4751) |
| `.redraw(token, beta, *, dataset_id=None)` | Redraw a stored text or example sort's line at another balance through the `RedrawableLine` passed to `.store(..., line=)` (#4760); the ranking does not move |
| `sort_results_cache` | The process-wide instance |

Only the lightweight ranking rows (`{"id", "score"}` or
`{"id", "similarity"[, "best_region"]}`) are cached - never embeddings
or weights, and nothing is serialised. A ranking is held as columns, not
a dict per row (#5012): an int64 id and a float64 score a row, plus, on a
region sort, an index into a table of the distinct boxes. That is 16
bytes a row (20 with boxes) against about 250 for a dict. `page` builds
dicts for the window it returns, equal to the rows stored, with keys in
the order `id`, score key, `best_region`. A row with any other key or
value type is kept whole, so it comes back as stored. Because `store`
copies the rows, the caller may change its list afterwards. Scores stay
float64, so the cache counts rows at a line exactly as
`count_above_threshold` does.

The token doubles as a **sort-generation** token: a re-sort mints a fresh
one, so a client holding an old token either reads its own consistent
(if stale) list or gets a 404 and refetches from the top. It can never
page into a *newer* ranking by accident.

---

## Current user

`vtscore/state/current_user.py` (not re-exported) is the framework-free
half of "who is this work being done for?". Same shape as the context
resolvers: the library defines the hook, a host installs a request-aware
implementation. [`security.md`](security.md#login-providers) maps the
username to a data directory.

| Function | Description |
|----------|-------------|
| `get_current_user()` | Registered resolver → thread-local → `DEFAULT_USER` (`"default"`) |
| `register_request_user_resolver(fn)` / `reset_request_user_resolver()` | Install / restore the request-scoped resolver |
| `set_thread_user(username)` / `get_thread_user()` / `thread_user(username)` | Thread-local tier, including a context-manager form |

---

## Setting-persistence hooks

Some library helpers - `get_beta`, `set_beta`, `set_calibrate_count`,
`set_calibration_fraction` - read or write
user-pref values that a **host** owns. The library exposes the hook
surface; the host installs the persistence callbacks. With none installed,
`set_beta` moves only the in-memory balance (and a registered detector's
JSON, below), and `set_calibrate_count` / `set_calibration_fraction` change
nothing their getters (`get_calibrate_count()`, `get_calibration_fraction()`)
read, since those read `get_setting()`.

```python
# vtscore/state/__init__.py
KNOWN_SETTING_KEYS = frozenset({"beta", "calibrate_count", "calibration_fraction"})

def register_setting_persister(key: str, fn: Callable[[Any], None]) -> None:
    """Install the persister for *key*, which must be in
    KNOWN_SETTING_KEYS; the retired ``"inclusion"`` warns and never fires;
    anything else raises ValueError."""
```

A host wires it at startup:

```python
from vtscore.state import register_setting_persister

register_setting_persister("beta", my_settings.save_beta)
```

`get_beta()` is the active detector's **balance**, F-beta's beta in
`[0.25, 4]` (#4413), and `detector_beta(ctx)` any context's. Each seeds its
first read from the balance the detector keeps on its JSON (#4665;
[`vtscore.detectors.balance`](detectors.md): `stored_beta(data)`, top-level
`beta`), else from `get_setting("beta")` (see [config.md](config.md)),
the user's balance. A context the registry cannot name (a throwaway that
trains a cold detector, the CLI's name-keyed one) is seeded by its caller
from the JSON it holds, `seed_detector_beta(ctx, data)`, and
`train_and_threshold(det_ctx=...)` cuts at that context's own balance, not the
active detector's. `user_beta()` is the user's balance, `None` when no
settings builder is registered. `set_beta` writes the active detector's
balance into its JSON (`keep_beta`) as well as persisting the `"beta"`
setting. The line is the labels' cut at that beta (#4452; the retrain
parks it as `DetectorContext.labels_line`), and `set_beta` moves the active
detector's line there with no retrain (`recut_detector_threshold(ctx, beta=...)`, through
`recompute_detector_thresholds(beta)`) and, in Find mode, re-splits the
unverified items. `line_knobs()` (`{"beta": b}`) is what every retrain and
re-cut passes on. `detector_balance_state(ctx, beta)` is the state every
response carries beside the line, and `human_voted_ids(ctx)` names the votes
a candidate excludes (the verified items in Find mode, the vote dicts
otherwise).

**Inclusion is retired as a user preference** (#4269). `get_inclusion()` is
deprecated and always returns `0`; `set_inclusion()` accepts only `0`, with a
`DeprecationWarning`, and raises `ValueError` for anything else, as does
`recompute_detector_thresholds_for_inclusion()`. Registering an `"inclusion"`
persister warns and never fires. Inclusion survives as the internal unit the
threshold machinery measures cuts in (`recut_detector_threshold(ctx, inclusion_value)`).

Cross-cutting helpers shipped at the package level: `snapshot_medias()`
(shallow copy under the lock), `get_media(cid)`, `clear_medias()`,
`clear_all()`, `get_dataset_display_name()` / `set_dataset_display_name()`.

---

## Thread-safety invariants

- **One re-entrant lock** (`vtscore/state/primitives.py`,
  `_state_lock = threading.RLock()`) guards every mutation across both
  context registries, every per-context dict, the coverage atlas, and
  the setting cache. RLock so that compound operations like
  `clear_all()` don't deadlock.
- **One narrow lock beside it.** `_context_registry_lock` (a plain
  `Lock`) guards *only* the two registry dicts' membership, so a lookup
  never waits on a long `_state_lock` holder - see [Context
  registries](#context-registries). It is always innermost: take it
  under `_state_lock`, never the reverse.
- **`__slots__` on both contexts** prevents accidental attribute
  shadowing. Adding a new field requires editing `__slots__`.
- **No global "active" pointer.** The resolver/thread-local/empty
  fallback chain means there is no module-level "current" variable that
  one thread could clobber for another.
- **Empty fallback never raises.** `get_active_context()` with nothing
  registered returns an empty `DatasetContext`, not `None`.
- **Vote dicts are `dict[int, None]`, not sets.** Use
  `votes[cid] = None`; `votes.pop(cid, None)`; `cid in votes`.

For the long-running-operation progress trackers used while these
contexts are being mutated, see [`concurrency.md`](concurrency.md).

---

## Cross-references

- [`architecture.md`](../architecture.md#resolution-chain-for-active-context) - the resolution chain in context.
- [`concurrency.md`](concurrency.md) - the job and progress infrastructure that drives long-running operations on these contexts.
- [`detectors.md`](detectors.md#training) - `train_and_threshold`, which caches fold orderings, the fitted estimator and the labels line on a `DetectorContext`.
- [`../integration.md`](../integration.md#the-three-integration-hooks) - installing the context resolvers and setting persisters from a host app.
- [`docs/ARCHITECTURE.md`](../../../docs/ARCHITECTURE.md#state-management) - the app-tier proxy objects, settings tiers and `X-Dataset-Id` / `X-Detector-Id` routing layered over these contexts.
