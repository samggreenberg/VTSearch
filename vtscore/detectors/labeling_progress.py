"""Labeling-session analyzer: per-step model cache and stopping-condition metrics.

Caches the detectors the app actually trained, plus their stability metrics,
per labelling step, so repeated queries (the progress button, the
auto-indicator) never recompute what is already known.

Only the shipped detector is ever measured (issue #3757)
-------------------------------------------------------
A step carries a model **only** when the app trained one for exactly that
label set - i.e. a learned sort ran and ``inject_live_model`` handed its head
and threshold over.  Every other step carries ``model=None`` and contributes
no point to the Smart curve and no entry to the Stable series.

That leaves gaps, and the gaps are the honest answer.  This module used to
fill them by training a *stand-in* of its own: a linear SVM over the
labelset's image-level vectors with an in-sample threshold.  On a patch
dataset that is a different detector from the shipped one, which trains each
Good vote on its boxed patch and floods every Bad vote's whole row stack, and
scores a media by the **max** over those rows.  Because a learned sort is
coalesced when votes outrun it (one job at a time, one pending slot - see
:class:`~vtscore.concurrency.async_jobs.JobManager`), roughly every other step
got a real model and the rest got a stand-in, so the plotted curve alternated
between two unrelated model families and read as a detector violently
changing its mind.  Worse, Smart and Stable gate Autopilot's phase machine, so
the stand-ins steered the run as well as the picture.

The same rule fixes the geometry, which is the other half of #3757: a model is
now scored the way it is *served*, over
:func:`~vtscore.detectors.training.scoring_rows_for_snap` rows with a
segmented max-pool, rather than over image-level vectors it was never fitted
on.  Both the Smart eval set and the Stable comparison pool go through that
one definition, so neither can drift from what the user's ranking shows.

Cache shape
-----------
All cache state lives in :class:`_ProgressCache` instances held in ``_caches``,
an LRU-bounded map keyed by ``(dataset_id, detector_id)``.  Every entry
point opens with ``cache = _active_cache()`` (or ``_ensure_cache``, which
returns one) under ``_progress_lock`` and works through that object.  Keying by
the pair is a correctness requirement, not a convenience: without it one
detector's history gets replayed onto another's accumulated label sets, and one
detector's models get served as another's Smart / Stable indicators (issue
#2914).

Unrelated to :mod:`vtscore.concurrency.progress`, which is the
infrastructure for tracking and cancelling long-running operations
(``ProgressTracker`` and the dataset/sort/eval/find singletons).  The
two modules used to share the ``progress.py`` name; this one was
renamed to make the distinction obvious.

Lock ordering (audit M1)
------------------------
``_progress_lock`` is acquired strictly *outside* ``vtscore.state.core._state_lock``.
Every callsite that needs to invalidate or clear the cache after a
state-lock'd mutation must release ``_state_lock`` before invoking a
function in this module.  Conversely, code inside ``_progress_lock`` must
not call into anything that acquires ``_state_lock`` - including helpers
on ``DatasetContext`` / ``DetectorContext`` that take the state lock,
and any of the resolve-context-then-mutate functions in
:mod:`vtscore.state.votes` / :mod:`vtscore.state.coverage`.  Holding
both locks in the opposite order would establish a cross-module cycle
and could deadlock.

That ordering is why the score rows this module measures over are built by the
*caller*, outside the lock, and passed in: :func:`_build_pool` and
:func:`_build_eval_rows` both reach the embedding-matrix layer, which takes
``_state_lock``.  :func:`_advance_cache` is the wrapper that does the dance.
"""

from __future__ import annotations

import threading
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from vtscore.concurrency.async_jobs import check_job_cancelled
from vtscore.detectors.cost_trend import (
    MIN_PER_CLASS,
    SMART_MIN_POINTS,
    SMART_WINDOW,
    best_fbeta,
    rising_status_from_scores,
    smart_beta,
)
from vtscore.detectors.stability import (
    HardDryRun,
    ScoredSnapshot,
    goods_minimum,
    stability_entry,
    stable_status_from_entries,
)
from vtscore.embedding.media_vectors import media_embedding

if TYPE_CHECKING:
    import torch.nn as nn

    from vtscore.detectors.training import ScoringRows

# ---------------------------------------------------------------------------
# Per-(dataset, detector) cache
# ---------------------------------------------------------------------------


@dataclass
class _ProgressCache:
    """Everything cached for one ``(dataset_id, detector_id)`` pair.

    Each entry in ``steps`` corresponds to one index in ``label_history`` and
    stores the model, threshold, label sets, and stability result for that step.
    ``good_ids`` / ``bad_ids`` track the running label sets so the next step
    only needs to apply a single delta.  They start from ``base``, the
    detector's ``label_history_base``: the labels restored from its labelset,
    which the history never records but every learned sort trains on.  Without
    them the running sets never equal the votes a sort was keyed by, so no step
    ever finds its model, and a detector that started with labels had no Smart
    or Stable at all (#5358).

    Every input a cache is built from is resolved *per request* from the
    ``X-Dataset-Id`` / ``X-Detector-Id`` headers (``label_history``,
    ``good_votes`` / ``bad_votes`` via the detector context; ``clips_dict`` and
    the coverage atlas via the dataset context).  Multiple detectors stay loaded
    at once and the UI switches between them freely - re-selecting an *already
    loaded* detector never goes through ``register_detector_context`` /
    ``unregister_detector_context``, so those clears do not cover the switch.
    Keying the cache by the pair is what stops one detector's history being
    replayed on top of another's accumulated label sets, or one detector's
    models being served as another's Smart / Stable indicators (issue #2914).
    """

    key: tuple[str, str]

    #: ``(good ids, bad ids)`` in force before the first history event.
    base: tuple[frozenset[int], frozenset[int]] = (frozenset(), frozenset())
    steps: list[dict[str, Any]] = field(default_factory=list)
    good_ids: set[int] = field(default_factory=set)
    bad_ids: set[int] = field(default_factory=set)
    #: The last model-bearing step's scores over the still-unlabeled pool, with
    #: its cut and ambiguity band - the baseline the next step's detector is
    #: compared against for the Stable indicator.
    prev_snapshot: Optional[ScoredSnapshot] = None
    #: The balance ``prev_snapshot``'s cut was drawn at (F-beta's beta; ``None``
    #: for a caller with no balance).  A detector served at another balance
    #: restarts the chain instead of being compared across two lines (#4745).
    prev_beta: Optional[float] = None
    coverage_atlas: Any = None  # CoverageAtlas | None

    #: Last fully-computed ``/api/labeling-status`` payload (minus the transient
    #: ``stale`` flag).  ``compute_labeling_status`` refreshes it on every full
    #: compute; the route returns it immediately to pollers while a background
    #: worker advances the per-step cache, so the 2 s poll never blocks on a
    #: head retrain (issue #2397).
    status_snapshot: Optional[dict[str, Any]] = None

    #: Live models injected by ``train_and_score`` during sorting.  Keyed by
    #: ``(frozenset(good_ids), frozenset(bad_ids))`` so that ``_ensure_cache``
    #: can look up the actual model that was used at each label step.  Per-pair
    #: because the lookup is by labelset alone, so a model must not outlive the
    #: detector it was trained for.
    #:
    #: This is the **only** source of models in this module: a step whose label
    #: set never had a sort run against it stays modelless rather than being
    #: filled with a locally-trained stand-in (see the module docstring).
    #:
    #: Each value is ``(model, threshold, beta)``: the line the model was served
    #: with, and the balance the line was drawn at (#4745).  Smart reads no cut
    #: since #5134, so the cut it scored at (#4243) is no longer kept.
    live_models: dict[tuple[frozenset[int], frozenset[int]], tuple[Any, float, Optional[float]]] = field(
        default_factory=dict
    )

    #: Memoised Smart status, as ``(key, status)``.  ``_compute_smart_status``
    #: re-scores the whole recent-model window against the current labelset -
    #: forward passes over every labelled media's score rows - which is far too
    #: expensive to repeat on each 2 s ``/api/labeling-status`` poll when
    #: nothing has changed.  The key covers everything the status reads, so a
    #: hit is exactly the answer a recompute would produce.
    smart_memo: Optional[tuple[Any, dict[str, Any]]] = None

    def reset_to_base(self) -> None:
        """Set the running label sets to the base: their state before any step is replayed."""
        self.good_ids = set(self.base[0])
        self.bad_ids = set(self.base[1])


# Caches keyed by ``(dataset_id, detector_id)``, most-recently-used last.
# Bounded so that a session cycling through many detectors cannot grow without
# limit; the LRU victim is simply rebuilt on demand if it is selected again.
_caches: OrderedDict[tuple[str, str], _ProgressCache] = OrderedDict()

# How many ``(dataset, detector)`` pairs stay warm at once.  Small on purpose:
# each cache holds the app's trained head for every label-history step that had
# a sort, plus a ``prev_snapshot`` of scores over the scored pool, so the point is
# to keep an A-to-B-and-back detector toggle from throwing away work, not to
# cache everything a long session ever touched.
_MAX_CACHED_PAIRS = 3

# Reentrant lock protecting ``_caches`` and every field of every cache in it.
# An RLock, so a helper that takes it cannot deadlock a caller already holding it.
_progress_lock = threading.RLock()

# How many models back the Smart trend regresses.  Counted in *models*, not in
# label-history steps: most steps carry none (see the module docstring), so a
# step-counted window would silently shrink to a handful of points - or to
# fewer than the three the regression needs - exactly when sorts are slowest
# and the coalescing is heaviest.  The width itself is the shared rule's
# (:mod:`vtscore.detectors.cost_trend`), which the harness reads too.
_SMART_WINDOW_MODELS = SMART_WINDOW

# How long :func:`cached_indicator_history` will wait for ``_progress_lock``
# before declaring the cache unreadable.  Long enough to ride out the brief
# holds taken by status reads, short enough that a click landing mid-build
# falls through to the async job instead of hanging on it.
_CACHE_READ_LOCK_TIMEOUT = 0.25


def _active_cache_key() -> tuple[str, str]:
    """Return ``(dataset_id, detector_id)`` for the current execution context.

    Read *without* acquiring ``_state_lock``: this runs under ``_progress_lock``
    (see the lock-ordering note at module top), which forbids taking
    ``_state_lock`` while held.  Neither ``get_active_context()`` nor
    ``get_active_detector_context()`` takes a lock - both resolve from the
    request-scoped resolver or a thread-local - so the read is safe.  In the
    ``/api/labeling-status`` background worker both contexts are bound
    thread-locally by ``JobManager``, so the worker resolves the same key the
    request thread did.

    Falls back to ``("", "")`` when resolution fails (e.g. a request naming an
    unloaded detector, whose resolver raises); such a caller cannot reach a
    usable ``label_history`` anyway.  That fallback is a key like any other, so
    two such callers share one (empty) cache rather than corrupting a real
    detector's.
    """
    try:
        from vtscore.state.core import get_active_context, get_active_detector_context  # noqa: PLC0415

        return (get_active_context().dataset_id, get_active_detector_context().detector_id)
    except Exception:
        return ("", "")


def _active_history_base() -> tuple[frozenset[int], frozenset[int]]:
    """The active detector's ``label_history_base``, or an empty base when none resolves.

    Read without ``_state_lock``, as :func:`_active_cache_key` reads: the field
    is a tuple of frozensets that is only ever replaced whole, so the read sees
    one base or the next, never half of one.  A base replaced after this read
    comes with a fresh history, and the rehydrate that replaces it drops this
    pair's cache (:func:`drop_progress_cache`), so a cache never outlives it.
    """
    try:
        from vtscore.state.core import get_active_detector_context  # noqa: PLC0415

        return get_active_detector_context().label_history_base
    except Exception:
        return (frozenset(), frozenset())


def _active_cache() -> _ProgressCache:
    """Return the cache for the active ``(dataset, detector)`` pair.

    Creates it on first use and marks it most-recently-used, evicting the LRU
    victim once more than :data:`_MAX_CACHED_PAIRS` pairs are warm.  Must be
    called with ``_progress_lock`` held.

    This is what makes the old identity-stamp invariant structural.  Cache
    state used to live in module globals guarded by a ``_bind_cache_identity()``
    call that every entry point had to remember to make first, or it would
    serve detector A's models as detector B's (issue #2914) - an invariant
    nothing enforced.  Now the only way to reach cache state at all is through
    the key, so a new entry point cannot forget.
    """
    key = _active_cache_key()
    cache = _caches.get(key)
    if cache is None:
        cache = _ProgressCache(key=key, base=_active_history_base())
        cache.reset_to_base()
        _caches[key] = cache
    _caches.move_to_end(key)
    while len(_caches) > _MAX_CACHED_PAIRS:
        _caches.popitem(last=False)
    return cache


def clear_progress_cache() -> None:
    """Drop every cached pair's progress data.

    Must be called whenever votes are cleared or medias change so that stale
    models are not reused.

    Deliberately global rather than scoped to the active pair: the callers
    (``clear_votes``, ``clear_medias``, ``register_detector_context`` /
    ``unregister_detector_context``) each invalidate *at least* the active
    pair, and some - a dataset's medias changing - invalidate every pair over
    that dataset.  Clearing everything is the
    conservative reading and costs only a rebuild.  What the per-pair keying
    buys is the path that does *not* come through here: switching between two
    already-loaded detectors, which no longer throws either one's work away.
    """
    with _progress_lock:
        _caches.clear()


def drop_progress_cache(dataset_id: str, detector_id: str) -> None:
    """Drop the one ``(dataset_id, detector_id)`` pair's progress data, if cached.

    For a detector whose votes were re-derived on that dataset: its label
    history and ``label_history_base`` start over, so steps replayed from the
    old history describe nothing, and a cache that still covered as many events
    as the new history holds would read as fresh (#5358).  Every other pair's
    cache is still good, so unlike :func:`clear_progress_cache` this keeps them.

    Must be called without ``_state_lock`` held (see the lock-ordering note in
    the module docstring).
    """
    with _progress_lock:
        _caches.pop((dataset_id, detector_id), None)


def invalidate_progress_cache_from(media_id: int) -> None:
    """Truncate the active pair's progress cache to just before *media_id* first appeared.

    Called when a vote switches polarity (good→bad or bad→good).  Steps
    before the media was first labeled are still valid - their models never
    included this media in training data.  Only steps from the first
    appearance onward are discarded so they can be retrained and their
    stability/evaluation metrics recomputed.

    Scoped to the active pair: a polarity flip on one detector says nothing
    about another's cache.
    """
    import logging  # noqa: PLC0415

    from vtscore.concurrency.stalls import timed_lock  # noqa: PLC0415

    # Runs inline in the vote request; a long wait here is the vote queued
    # behind the labeling-status worker's replay (issue #3853).
    with timed_lock(_progress_lock, "_progress_lock/invalidate"):
        cache = _active_cache()

        # Find the first cached step that includes media_id in its training data.
        truncate_at = None
        for i, step in enumerate(cache.steps):
            if media_id in step["good_ids"] or media_id in step["bad_ids"]:
                truncate_at = i
                break

        if truncate_at is None:
            # Media never appeared in any cached step.  Still need to clear
            # live models - they may have been injected by learned-sort
            # without building the progress cache.
            cache.live_models.clear()
            return

        # Every discarded step is one the worker replays (scoring the whole
        # pool per model-bearing step) under this same lock, so the size of
        # the truncation is the size of the stall it can cause.
        logging.getLogger(__name__).info(
            "progress cache truncated at step %d of %d (media %d relabeled); %d steps to replay",
            truncate_at,
            len(cache.steps),
            media_id,
            len(cache.steps) - truncate_at,
        )

        # Keep steps [0, truncate_at); discard the rest.
        _rewind_steps(cache, truncate_at)

        if not cache.steps:
            # truncate_at == 0: media was present from the very first step - in
            # the base, or the first event - so the whole prefix is gone and the
            # replay starts again from the base.  No cached step remains to
            # source the Smart / Stable indicators from, so drop the stale
            # snapshot (parity with the old step-0 full-clear path).
            cache.status_snapshot = None

        # Reset the stability prediction chain - it will restart from the
        # truncation point when _ensure_cache replays the remaining history.
        cache.prev_snapshot = None

        # Clear live models - some may have been trained with the old label.
        cache.live_models.clear()


def _rewind_steps(cache: _ProgressCache, t: int) -> None:
    """Drop *cache*'s steps from *t* on, so the next advance replays them.

    The running label sets go back to the surviving prefix's last step, or to
    the base when no step survives, and the Smart memo goes with the steps it
    was computed over.  The coverage-atlas overlay is rewound and the surviving
    labels replayed onto it, rather than the atlas being nulled, which would
    force a full hierarchical k-means rebuild on the next
    ``/api/labeling-status`` poll and starve the request pool at scale.  The
    structure is unchanged - only labels moved - so the atlas object survives.

    The Stable baseline (``prev_snapshot``) and the live models are the
    caller's to keep or drop.  Must be called with ``_progress_lock`` held.
    """
    del cache.steps[t:]
    if cache.steps:
        last = cache.steps[-1]
        cache.good_ids = set(last["good_ids"])
        cache.bad_ids = set(last["bad_ids"])
    else:
        cache.reset_to_base()
    cache.smart_memo = None
    if cache.coverage_atlas is not None:
        cache.coverage_atlas.reset_labeled()
        for mid in cache.good_ids | cache.bad_ids:
            if mid in cache.coverage_atlas.vector_to_leaf:
                cache.coverage_atlas.label(mid, good=mid in cache.good_ids)


def _reopen_step_for_late_model(cache: _ProgressCache, key: tuple[frozenset[int], frozenset[int]]) -> None:
    """Rewind *cache* to the step a just-injected model belongs to, when that step was built without it (#5773).

    A step looks its model up once, when the ``/api/labeling-status`` worker
    builds it, and the worker builds a step as soon as its vote is in the
    history: the 2 s poll does not wait for the learned sort that vote set off.
    A sort that outlives the poll - a big labelset, or a detector carried over
    from another dataset, which trains on every dataset's labels - therefore
    landed after its step was already built without a model, and nothing looked
    again.  Every step of such a session stayed empty, so Smart and Stable never
    had a point and Autopilot never left Refine Boundary, while a slower hand
    (whose poll eases off between votes) got its models.

    Only the tail is reopened: the steps after the last one that carries a
    model.  Every step there is modelless, so ``prev_snapshot`` is still the
    baseline the first model in the replay is compared against, and the Stable
    chain comes out as if the model had landed in time.  A modelless step
    *before* the last model-bearing one stays a gap: replaying it would re-run
    detectors already compared against each other without the baseline they
    were compared against.  Sorts finish in the order they start, so a model
    landing that late is one the next sort has already superseded.

    Must be called with ``_progress_lock`` held.
    """
    steps = cache.steps
    tail = next((t + 1 for t in range(len(steps) - 1, -1, -1) if steps[t]["model"] is not None), 0)
    good, bad = key
    for t in range(tail, len(steps)):
        if frozenset(steps[t]["good_ids"]) == good and frozenset(steps[t]["bad_ids"]) == bad:
            _rewind_steps(cache, t)
            return


def inject_live_model(
    good_votes: dict[int, None],
    bad_votes: dict[int, None],
    model: nn.Sequential,
    threshold: float,
    *,
    smart_threshold: Optional[float] = None,
    beta: Optional[float] = None,
) -> None:
    """Register a live model from ``train_and_score`` for progress-cache reuse.

    Called by the learned-sort route after each live training run.  The model
    is stored on the active pair's cache, keyed by its label set, so
    ``_ensure_cache`` can look it up instead of retraining from scratch.  When
    the step for that label set was already built without a model (the sort
    outlived the status poll), the cache is rewound to it so the next advance
    gives it the model (#5773, :func:`_reopen_step_for_late_model`).

    *threshold* is the line the model was served with.  *smart_threshold* is
    deprecated and ignored: Smart reads each model's best F-beta over every cut
    since #5134, so the cut it used to score at (#4243) has nothing to do.

    *beta* is the balance *threshold* was drawn at (F-beta's beta; ``None``
    for a caller with no balance).  Stable compares successive detectors only
    at one balance: a balance change moves the line with no detector changing
    its mind, so the first detector served at a new balance restarts the
    comparison rather than counting every item between the two lines as a
    flip (#4745).
    """
    from vtscore.concurrency.stalls import timed_lock  # noqa: PLC0415

    key = (frozenset(good_votes), frozenset(bad_votes))
    # The learned-sort thread parks its model here; if the labeling-status
    # worker is mid-replay the sort result waits on it (issue #3853).
    if smart_threshold is not None:
        warnings.warn(
            "inject_live_model(smart_threshold=...) is deprecated and ignored: Smart reads each model's best "
            "F-beta over every cut since #5134.",
            DeprecationWarning,
            stacklevel=2,
        )
    with timed_lock(_progress_lock, "_progress_lock/inject_live_model"):
        cache = _active_cache()
        cache.live_models[key] = (model, threshold, beta)
        _reopen_step_for_late_model(cache, key)


def _active_context_atlas() -> Any:
    """Return the active dataset context's coverage atlas, or ``None``.

    Read *without* acquiring ``_state_lock``: this runs under ``_progress_lock``
    (see the lock-ordering note at module top), which forbids taking
    ``_state_lock`` while held.  ``get_active_context()`` itself takes no lock,
    and the atlas it returns is only ever *read* here (its structure is
    immutable once built), so the lock-free read is safe - at worst a stale
    reference fails the id-set match below and we fall back to a fresh build.
    In the ``/api/labeling-status`` background worker the dataset context is
    bound thread-locally by ``JobManager``, so this resolves the right atlas.
    """
    try:
        from vtscore.state.core import get_active_context  # noqa: PLC0415

        return get_active_context().coverage_atlas
    except Exception:
        return None


def _build_coverage_atlas(clips_dict: dict[int, dict[str, Any]]) -> Any:
    """Build a CoverageAtlas from clip embeddings, or ``None`` if no embeddings.

    When the active dataset context already holds an atlas over *exactly* this
    id set, its hierarchical-k-means structure is identical to what a rebuild
    would produce, so we :meth:`~CoverageAtlas.structural_clone` it (sharing the
    node table by reference, fresh label overlay) instead of re-fitting under
    ``_progress_lock`` - which otherwise starves the request pool at N in the
    few-thousands on every polarity-flip invalidate.
    """
    vectors: dict[int, np.ndarray] = {
        cid: np.asarray(media_embedding(media), dtype=np.float32)
        for cid, media in clips_dict.items()
        if media_embedding(media) is not None
    }
    if not vectors:
        return None

    ctx_atlas = _active_context_atlas()
    if ctx_atlas is not None and ctx_atlas.vector_to_leaf.keys() == vectors.keys():
        return ctx_atlas.structural_clone()

    from vtscore.coverage.atlas import CoverageAtlas, auto_max_depth  # noqa: PLC0415

    # Cap the depth exactly as every other build site does
    # (``build_coverage_atlas`` / ``build_coverage_atlas_for_context``).
    # Omitting it left this fallback on ``COVERAGE_ATLAS_MAX_DEPTH``, so the
    # atlas built here was *deeper* - and cost many more k-means fits - than
    # the context atlas it stands in for.  That is the whole cost of a cold
    # progress-cache build on a dataset large enough to skip the load-time
    # atlas build, and it runs under ``_progress_lock``.
    return CoverageAtlas(vectors, k=3, max_depth=auto_max_depth(len(vectors), k=3))


def _apply_label_event(cache: _ProgressCache, media_id: int, label: str) -> bool:
    """Update *cache*'s running good/bad ID sets for one label event.

    Returns ``True`` if *media_id* was already labeled before this event.
    """
    was_labeled = media_id in cache.good_ids or media_id in cache.bad_ids
    if label == "unlabel":
        cache.good_ids.discard(media_id)
        cache.bad_ids.discard(media_id)
    elif label == "good":
        cache.bad_ids.discard(media_id)
        cache.good_ids.add(media_id)
    else:
        cache.good_ids.discard(media_id)
        cache.bad_ids.add(media_id)
    return was_labeled


def _sync_coverage_atlas(
    cache: _ProgressCache, media_id: int, label: str, was_labeled: bool
) -> Optional[dict[str, Any]]:
    """Mirror a label event onto the coverage atlas and return level info."""
    atlas = cache.coverage_atlas
    if atlas is None:
        return None
    if label == "unlabel":
        # Only unlabel on the atlas when the item is no longer labeled at all
        # (guards against good→bad re-labels going through "unlabel").
        if was_labeled and media_id not in cache.good_ids and media_id not in cache.bad_ids:
            if media_id in atlas.vector_to_leaf:
                atlas.unlabel(media_id)
    else:
        if media_id in atlas.vector_to_leaf:
            atlas.label(media_id, good=label == "good")
    return {
        "num_labels": len(cache.good_ids) + len(cache.bad_ids),
        "diversity_level": atlas.coverage_level(),
        "depth": atlas.total_nodes,
    }


@dataclass
class _ScoredPool:
    """The rows every stability pass scores, and the ids they belong to.

    ``rows`` is exactly what a learned sort scores the same snapshot over -
    :func:`~vtscore.detectors.training.scoring_rows_for_snap` output, image-level
    row plus every raw patch on a patch dataset, one row per media otherwise -
    so a step's predictions here are the predictions the user's ranking showed.
    ``id_set`` is carried alongside for O(labels) unlabeled counting.

    On the active dataset the underlying matrix is the one
    :func:`~vtscore.embedding.matrix.get_region_matrix_for_snap` already caches
    on the :class:`~vtscore.state.core.DatasetContext`, so holding this costs no
    memory beyond what the sort path holds anyway - which is also the bound on
    what a stability pass can cost: one scoring pass over rows the app scores on
    every sort, run once per step that has a model, i.e. once per sort.
    """

    rows: "ScoringRows"
    id_set: set[int]


def _detector_score_embedder(clips_dict: dict[int, dict[str, Any]]) -> Optional[str]:
    """The embedder the active detector trains and scores in, or ``None``.

    Delegates to :func:`~vtscore.detectors.training.detector_score_embedder`, the
    same resolver ``train_and_score`` uses, so the rows built here land in the
    space the cached heads were fitted in.  Falls back to ``None`` - "read each
    media's primary vector" - when no detector context resolves, which is the
    same fallback a detector with no chosen primary already gets.
    """
    from vtscore.detectors.training import detector_score_embedder  # noqa: PLC0415

    try:
        from vtscore.state.core import get_active_detector_context  # noqa: PLC0415

        det_ctx = get_active_detector_context()
    except Exception:
        det_ctx = None
    return detector_score_embedder(det_ctx, clips_dict)


def _build_pool(clips_dict: dict[int, dict[str, Any]]) -> _ScoredPool:
    """Build the stability pool for *clips_dict*.

    **Must be called without** ``_progress_lock`` **held**: it reaches
    :func:`~vtscore.embedding.matrix.get_region_matrix_for_snap`, which takes
    ``_state_lock``, and this module's lock ordering forbids that nesting (see
    the module docstring).  Every caller therefore builds the pool first and
    hands it to :func:`_ensure_cache`.
    """
    from vtscore.detectors.training import scoring_rows_for_snap  # noqa: PLC0415

    rows = scoring_rows_for_snap(clips_dict, _detector_score_embedder(clips_dict))
    return _ScoredPool(rows=rows, id_set=set(rows.ids))


def _build_eval_rows(
    clips_dict: dict[int, dict[str, Any]],
    current_good_votes: dict[int, None],
    current_bad_votes: dict[int, None],
) -> Optional[tuple["ScoringRows", list[float]]]:
    """Build the evaluation rows and labels from the current votes.

    Returns ``(rows, labels)`` aligned on ``rows.ids``, or ``None`` when there
    is nothing usable to evaluate against.  Built once and reused by every model
    in a window, so all points of the Smart indicator's slope regression share
    one eval set.

    The rows are the labelled media's **scoring** rows, not their image-level
    vectors: a production head is served by max-pooling over that stack, and a
    patch head is fitted on a Good vote's boxed patch and against every row of a
    Bad vote, so measuring it on image-level vectors alone scores it on a
    geometry it was never fitted for - half of issue #3757.  Media with no
    usable vector in the detector's space are dropped by
    :func:`~vtscore.detectors.training.scoring_rows_for_snap` rather than being
    fatal, and the labels follow the surviving ids.

    **Must be called without** ``_progress_lock`` **held** - see
    :func:`_build_pool`.
    """
    from vtscore.detectors.training import scoring_rows_for_snap  # noqa: PLC0415

    labels: dict[int, float] = {}
    for cid in current_good_votes:
        labels[cid] = 1.0
    for cid in current_bad_votes:
        labels[cid] = 0.0

    subset = {cid: clips_dict[cid] for cid in labels if cid in clips_dict}
    if not subset:
        return None

    rows = scoring_rows_for_snap(subset, _detector_score_embedder(clips_dict))
    if not rows.ids:
        return None
    return rows, [labels[cid] for cid in rows.ids]


def _compute_step_stability(
    cache: _ProgressCache,
    model: nn.Sequential,
    threshold: float,
    pool: Optional[_ScoredPool],
    t: int,
    num_labels: int,
    beta: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Compute prediction stability by comparing to the previous step's scores.

    Scores *pool* the way the detector is served - one forward pass over its
    score rows, max-pooled per media (:func:`score_rows_with_model`) - so a flip
    means an item the user would have seen move across the cut, not an item a
    differently-shaped scorer would have.  The counting itself is
    :func:`vtscore.detectors.stability.stability_entry`, shared with the eval
    harness: a raw flip count and a *confident* one (items that sat clear of the
    cut under both detectors), each over the whole pool as denominator.

    The comparison is against the previous **model**, which is not necessarily
    the previous step: steps whose label set no sort ran against carry no
    detector, so nothing moved across them.  One entry therefore covers one
    retraining, however many votes the sort was coalesced over.

    *pool* is ``None`` only when the caller decided no step could carry a model
    and a sort injected one in the meantime.  There is then nothing to score, so
    the chain is dropped and restarted at the next step rather than comparing
    against a baseline this step cannot itself refresh.

    *beta* is the balance *threshold* was drawn at.  A baseline drawn at
    another balance is not compared against: each snapshot reads its items at
    its own line, so every item between the two balances' lines would count as
    a flip although no detector changed its mind (#4745).  This snapshot
    becomes the baseline instead, as after a gap.  A line moving with the
    labels under one balance still counts, since that is movement the user
    sees.
    """
    from vtscore.detectors.training import score_rows_with_model  # noqa: PLC0415

    if pool is None:
        cache.prev_snapshot = None
        return None

    labeled_ids = cache.good_ids | cache.bad_ids
    # Labels are few relative to the pool, so count the overlap from the
    # labelset rather than rescanning the pool.
    num_pool = len(pool.rows.ids)
    num_unlabeled = num_pool - sum(1 for cid in labeled_ids if cid in pool.id_set)

    if num_unlabeled <= 0 or not pool.rows.ids:
        return {
            "time_index": t,
            "num_labels": num_labels,
            "num_flips": 0,
            "num_confident_flips": 0,
            "num_unlabeled": 0,
            "num_pool": num_pool,
        }

    # Score the whole pool in one pass and drop the currently-labeled ids
    # afterwards.  Scoring the handful of extra (labeled) media is far cheaper
    # than re-materialising a per-step row stack of the unlabeled subset.
    scores, _best_rows = score_rows_with_model(model, pool.rows)
    snapshot = ScoredSnapshot.from_scores(
        {cid: score for cid, score in zip(pool.rows.ids, scores, strict=True) if cid not in labeled_ids},
        threshold,
    )

    stability: Optional[dict[str, Any]] = None
    if cache.prev_snapshot is not None and cache.prev_beta == beta:
        stability = {
            "time_index": t,
            "num_labels": num_labels,
            **stability_entry(cache.prev_snapshot, snapshot, num_pool),
        }
    # else: no prior scores to compare, or a baseline drawn at another
    # balance - leave stability as None.

    cache.prev_snapshot = snapshot
    cache.prev_beta = beta
    return stability


def _resolve_step_model(
    cache: _ProgressCache,
    pool: Optional[_ScoredPool],
    t: int,
    num_labels: int,
    good_ids: list[int],
    bad_ids: list[int],
    prev: Optional[dict[str, Any]],
) -> tuple[Optional[nn.Sequential], Optional[float], Optional[dict[str, Any]]]:
    """Resolve the model, its threshold, and stability for one cache step.

    Reuses the previous step's model when the training data is unchanged;
    otherwise takes the model ``train_and_score`` injected for this exact label
    set, and **leaves the step modelless when there isn't one**.  Returns
    ``(model, threshold, stability)``: the served line.

    There is deliberately no fallback that trains something here.  A model this
    module fitted for itself is not the detector the user is building - on a
    patch dataset it is not even the same shape of detector - so plotting it
    beside the real ones produced the alternating Smart curve of issue #3757 and
    fed Autopilot's phase machine a mix of the two.  A gap is the honest answer,
    and the curve is plotted against label count, so a gap reads as a gap.
    """
    # Check whether the training data actually changed compared to the
    # previous step.  If the good/bad ID sets are identical, the model
    # would be the same - skip the stability recording so the line graph and
    # Stable indicator only reflect genuine model updates.
    training_data_changed = (
        prev is None or set(good_ids) != set(prev["good_ids"]) or set(bad_ids) != set(prev["bad_ids"])
    )

    if not training_data_changed:
        # Reuse previous model - no new stability entry.
        if prev is None:
            return None, None, None
        return prev["model"], prev["threshold"], None

    live = cache.live_models.get((frozenset(cache.good_ids), frozenset(cache.bad_ids)))
    if live is None:
        # No sort ran against this label set, so the app never had a detector
        # here.  The prediction baseline is deliberately *kept*: Stable measures
        # movement between successive detectors, and nothing moved across a gap
        # in which no detector existed.  Dropping it would mean that a session
        # whose sorts are coalesced onto every other vote - the exact shape of
        # issue #3757 - never has two adjacent model-bearing steps, produces no
        # stability entries at all, and leaves the indicator stuck on "not
        # enough history" forever, which also stops Autopilot ever finishing.
        return None, None, None

    model, threshold, beta = live
    stability = _compute_step_stability(cache, model, threshold, pool, t, num_labels, beta)
    return model, threshold, stability


def _ensure_cache(
    clips_dict: dict[int, dict[str, Any]],
    label_history: list[tuple[int, str, float]],
    pool: Optional[_ScoredPool] = None,
) -> _ProgressCache:
    """Bring the active pair's cache up to date with *label_history*.

    Only computes steps that are not yet cached.  Returns the cache, so callers
    never have to re-resolve it.

    *pool* is the stability pool, built by the caller **outside** this module's
    lock (see :func:`_build_pool`); ``None`` means the caller established that
    no step could carry a model, and any step that turns out to have one records
    no stability entry rather than reaching for ``_state_lock`` from here.

    Must be called with ``_progress_lock`` held.
    """
    cache = _active_cache()

    start = len(cache.steps)
    if start >= len(label_history):
        return cache  # already up to date

    if cache.coverage_atlas is None:
        cache.coverage_atlas = _build_coverage_atlas(clips_dict)
        # A freshly built (or cloned) atlas starts with an empty label overlay.
        # Seed it with the labels already in the running ID sets so
        # coverage_level() is correct before the history replay below runs: at
        # first build that is the base, the restored labels the Span light's
        # atlas carries too (``resync_coverage_atlas_to_detector``).  Invalidate
        # rewinds and replays its atlas in place rather than nulling it, so this
        # branch no longer runs mid-history.
        if cache.coverage_atlas is not None:
            for mid in cache.good_ids | cache.bad_ids:
                if mid in cache.coverage_atlas.vector_to_leaf:
                    cache.coverage_atlas.label(mid, good=mid in cache.good_ids)

    for t in range(start, len(label_history)):
        # Each step may run a scoring pass; honour a cancel of the owning eval
        # job here so a long history doesn't run to completion after cancel.
        # The partially-built cache is a valid prefix (steps 0..t-1), so the
        # next run resumes cleanly from ``len(cache.steps)``.  No-op outside a
        # job (see ``async_jobs.check_job_cancelled``).
        check_job_cancelled()
        media_id, label, _ = label_history[t]

        was_labeled = _apply_label_event(cache, media_id, label)
        diversity_info = _sync_coverage_atlas(cache, media_id, label, was_labeled)

        good_ids = list(cache.good_ids)
        bad_ids = list(cache.bad_ids)
        num_labels = len(good_ids) + len(bad_ids)

        prev = cache.steps[-1] if cache.steps else None
        model, threshold, stability = _resolve_step_model(cache, pool, t, num_labels, good_ids, bad_ids, prev)

        cache.steps.append(
            {
                "model": model,
                "threshold": threshold,
                "good_ids": good_ids,
                "bad_ids": bad_ids,
                "stability": stability,
                "diversity": diversity_info,
            }
        )

    # Any Smart status memoised before this advance was computed over a shorter
    # step list, so it no longer describes the cache.
    cache.smart_memo = None
    return cache


def _advance_cache(
    clips_dict: dict[int, dict[str, Any]],
    label_history: list[tuple[int, str, float]],
) -> _ProgressCache:
    """Bring the active pair's cache up to date, building its pool off-lock.

    The lock dance is the point: :func:`_build_pool` must run **outside**
    ``_progress_lock`` (it takes ``_state_lock``, and the ordering is fixed the
    other way), while :func:`_ensure_cache` must run **inside** it.  So the
    state is sampled under the lock, the pool is built between the two holds,
    and ``_ensure_cache`` re-derives everything it needs from the live cache -
    a concurrent advance in the gap costs nothing but a redundant pool.

    The pool is skipped entirely when the cache holds no live models, because
    then no step can resolve one and nothing will be scored.  That is the
    common cold-start shape - a session that has loaded a dataset and voted but
    not yet sorted - and it keeps the first poll off the whole-dataset matrix
    build.
    """
    with _progress_lock:
        cache = _active_cache()
        behind = len(cache.steps) < len(label_history)
        needs_pool = behind and bool(cache.live_models)

    from vtscore.concurrency.stalls import PhaseClock, timed_lock  # noqa: PLC0415

    # Every step replayed here that carries a model scores the whole pool, and
    # the replay holds ``_progress_lock`` throughout - so a long replay (a
    # polarity flip truncating a long history) is felt by every caller that
    # touches the lock.  The breakdown is logged only when slow (issue #3853).
    clock = PhaseClock("labeling_status_advance", history=len(label_history), corpus=len(clips_dict), pool=needs_pool)
    pool = _build_pool(clips_dict) if needs_pool else None
    clock.mark("build_pool")

    with timed_lock(_progress_lock, "_progress_lock/advance"):
        clock.mark("lock_wait")
        before = len(_active_cache().steps)
        cache = _ensure_cache(clips_dict, label_history, pool)
        clock.mark("replay")
    clock.finish(steps=len(cache.steps) - before)
    return cache


# ---------------------------------------------------------------------------
# Helper: evaluate cached models against a label set
# ---------------------------------------------------------------------------


def _score_step(
    step: dict[str, Any],
    eval_rows: "ScoringRows",
    eval_labels: list[float],
    beta: float,
    t: int,
) -> dict[str, Any]:
    """Score one cached step against the evaluation set (forward pass only).

    Returns the step's Smart point: ``fbeta``, the model's best F-*beta* on the
    current votes over every cut through its scores
    (:func:`~vtscore.detectors.cost_trend.best_fbeta`, issue #5134).  Cut-free,
    so every model in a window is scored the same way whatever rule its served
    line came from.  The caller guarantees ``step["model"]`` is not ``None``.

    Scoring goes through :func:`~vtscore.detectors.training.score_rows_with_model`,
    the same call the sort path makes, so a media's score here is the max over
    the rows the detector is actually served on.  The F-beta arithmetic is
    shared with the eval harness
    (``vtscore.eval.step_trainers._labelset_window_readings``) so the Smart
    indicator a study measures is the one the app shows.
    """
    from vtscore.detectors.training import score_rows_with_model  # noqa: PLC0415

    scores, _best_rows = score_rows_with_model(step["model"], eval_rows)

    return {
        "time_index": t,
        "num_labels": len(step["good_ids"]) + len(step["bad_ids"]),
        "fbeta": round(best_fbeta(scores, eval_labels, beta), 4),
    }


def _model_step_indices(cache: _ProgressCache) -> list[int]:
    """Indices of the cached steps that carry a model the app actually trained."""
    return [t for t, step in enumerate(cache.steps) if step["model"] is not None]


def _eval_cached_models(
    cache: _ProgressCache,
    eval_set: Optional[tuple["ScoringRows", list[float]]],
    indices: Optional[list[int]] = None,
    beta: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Score *cache*'s models against the current labelset (forward passes only).

    Returns one Smart point per cached step in *indices* (every model-bearing
    step when ``None``): each model's best F-beta on the current votes at
    *beta*, the session's balance (F1 with none,
    :func:`~vtscore.detectors.cost_trend.smart_beta`; issue #5134).  Every model
    is read at the one beta, whatever balance it was served at, so the window's
    points stay comparable when the user moves the balance.  Steps with no model
    contribute nothing: the app never had a detector at that label count, so
    there is no accuracy to report there - see the module docstring.  *eval_set*
    comes from :func:`_build_eval_rows`, built by the caller outside
    ``_progress_lock``; ``None`` means there is nothing to measure against and
    the series is empty.
    """
    if eval_set is None:
        return []
    eval_rows, eval_labels = eval_set
    b = smart_beta(beta)

    if indices is None:
        indices = _model_step_indices(cache)

    return [_score_step(cache.steps[t], eval_rows, eval_labels, b, t) for t in indices]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _ignored_inclusion(where: str, inclusion_value: Optional[int]) -> None:
    """Warn that *where*'s ``inclusion_value`` is ignored (#4361).

    It used to key the progress cache, but nothing the cache holds depends on
    an inclusion: Smart reads each model's best F-beta over every cut (#5134),
    and the models, lines and Stable entries are the ones the app served.  The
    argument stays accepted so an out-of-tree caller keeps working, and every
    value gives the same answer.  ``None`` is "not given" and passes silently.
    """
    if inclusion_value is None:
        return
    warnings.warn(
        f"{where}(inclusion_value=...) is deprecated and ignored: Smart reads no inclusion, "
        "and the progress cache no longer keys on one.",
        DeprecationWarning,
        stacklevel=3,
    )


def recreate_model_at_time(
    clips_dict: dict[int, dict[str, Any]],
    label_history: list[tuple[int, str, float]],
    time_index: int,
    inclusion_value: Optional[int] = None,
) -> tuple[Optional[nn.Sequential], Optional[float], list[int], list[int]]:
    """Return the cached model for a given labelling step.

    The model is the one the app trained for that step's label set, or ``None``
    when no sort ever ran against it - this module trains nothing of its own
    (see the module docstring).

    Args:
        clips_dict: Mapping of media ID to media data dict with ``"embedding"``.
        label_history: Ordered labelling events.
        time_index: Index into *label_history*.
        inclusion_value: Deprecated and ignored (#4361).

    Returns:
        ``(model, threshold, good_ids, bad_ids)`` - same contract as before.
    """
    _ignored_inclusion("recreate_model_at_time", inclusion_value)
    if time_index < 0 or time_index >= len(label_history):
        return None, None, [], []

    cache = _advance_cache(clips_dict, label_history)
    with _progress_lock:
        step = cache.steps[time_index]
        return step["model"], step["threshold"], step["good_ids"], step["bad_ids"]


def calculate_fbeta_over_time(
    clips_dict: dict[int, dict[str, Any]],
    label_history: list[tuple[int, str, float]],
    current_good_votes: dict[int, None],
    current_bad_votes: dict[int, None],
    beta: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Each detector's best F-*beta* on the current votes, at every labelling step that had one.

    The points the Smart indicator regresses (issue #5134; it was each model's
    FPR + FNR before).  Uses cached models - nothing is trained here.  Steps the
    app never trained a model for are absent from the series, so it is shorter
    than the label history and its ``num_labels`` values are not contiguous.
    *beta* is the session's balance (F1 with none).
    """
    cache = _advance_cache(clips_dict, label_history)
    eval_set = _build_eval_rows(clips_dict, current_good_votes, current_bad_votes)
    with _progress_lock:
        return _eval_cached_models(cache, eval_set, beta=beta)


def calculate_prediction_stability_over_time(
    clips_dict: dict[int, dict[str, Any]],
    label_history: list[tuple[int, str, float]],
    inclusion_value: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Return cached prediction-stability metrics for every step that had a detector.

    *inclusion_value* is deprecated and ignored (#4361).
    """
    _ignored_inclusion("calculate_prediction_stability_over_time", inclusion_value)
    cache = _advance_cache(clips_dict, label_history)
    with _progress_lock:
        return [step["stability"] for step in cache.steps if step["stability"] is not None]


def _smart_memo_key(
    cache: _ProgressCache,
    model_steps: list[int],
    good: int,
    bad: int,
    beta: Optional[float] = None,
    min_good: int = MIN_PER_CLASS,
) -> Any:
    """Everything :func:`_compute_smart_status` reads, as a comparable key.

    Steps are append-only between resets (a polarity flip truncates *and* drops
    the memo), so a matching step count and model count mean the same models;
    a matching vote count means the same eval set, because the only ways to
    change the labelset without changing its size - a polarity flip - reset the
    memo too.  The balance is in it (#5134): every point is an F-beta at the
    session's beta, so moving the balance re-reads the window.
    """
    return (len(cache.steps), tuple(model_steps[-_SMART_WINDOW_MODELS:]), good, bad, smart_beta(beta), min_good)


def _smart_status_memoized(
    cache: _ProgressCache,
    good: int,
    bad: int,
    beta: Optional[float] = None,
    min_good: int = MIN_PER_CLASS,
) -> Optional[dict[str, Any]]:
    """The memoised Smart status when it still describes *cache*, else ``None``.

    Split out from :func:`_compute_smart_status` so a caller can ask "will this
    need the eval rows?" *before* paying to build them - the rows are a
    whole-labelset row stack, and the poll that asks for them arrives every 2 s
    whether or not anything moved.

    Must be called with ``_progress_lock`` held.
    """
    if cache.smart_memo is None:
        return None
    key = _smart_memo_key(cache, _model_step_indices(cache), good, bad, beta, min_good)
    if cache.smart_memo[0] != key:
        return None
    return dict(cache.smart_memo[1])


def _compute_smart_status(
    cache: _ProgressCache,
    eval_set: Optional[tuple["ScoringRows", list[float]]],
    good: int,
    bad: int,
    beta: Optional[float] = None,
    min_good: int = MIN_PER_CLASS,
) -> dict[str, Any]:
    """Compute Smart (has F-beta stopped rising?) red/yellow/green status, at the session's *beta*.

    Regresses over the last :data:`_SMART_WINDOW_MODELS` **models**, not the
    last N label-history steps: most steps carry no model, so a step-counted
    window shrinks with the sort backlog and would report "not enough history"
    exactly when the run is busiest.

    Memoised on *cache* because every branch is re-read by each 2 s poll while
    the answer cannot have changed.
    """
    model_steps = _model_step_indices(cache)
    memo_key = _smart_memo_key(cache, model_steps, good, bad, beta, min_good)
    if cache.smart_memo is not None and cache.smart_memo[0] == memo_key:
        return dict(cache.smart_memo[1])

    status = _smart_status_uncached(cache, model_steps, eval_set, good, bad, beta, min_good)
    cache.smart_memo = (memo_key, dict(status))
    return status


def _smart_status_uncached(
    cache: _ProgressCache,
    model_steps: list[int],
    eval_set: Optional[tuple["ScoringRows", list[float]]],
    good: int,
    bad: int,
    beta: Optional[float] = None,
    min_good: int = MIN_PER_CLASS,
) -> dict[str, Any]:
    """The body of :func:`_compute_smart_status`, before memoisation.

    Only the plumbing lives here: which models are in the window, and their
    F-beta on the current labelset.  The rule itself is
    :func:`vtscore.detectors.cost_trend.rising_status_from_scores`, which the
    eval harness calls too, so the pair cannot drift (issues #3832, #5134).
    """
    if good < min_good or bad < MIN_PER_CLASS:
        return rising_status_from_scores([], good, bad, min_good=min_good)

    if len(model_steps) < SMART_MIN_POINTS:
        return {
            "status": "yellow",
            "reason": "Not enough trained detectors yet to assess trend. Sort to train one.",
        }

    recent_entries = _eval_cached_models(cache, eval_set, model_steps[-_SMART_WINDOW_MODELS:], beta)
    return rising_status_from_scores([e["fbeta"] for e in recent_entries], good, bad, min_good=min_good)


#: The votes past the opening that count toward #5477's dry run: Autopilot's
#: Boundary and Diversity picks (the phases the eval harness calls
#: ``HARD_DRY_PHASES``) and a spot check's.  A vote cast by hand, in the opening,
#: or past Done (recorded as list review) is no evidence the learned sort has
#: run out of Goods.
_HARD_DRY_AUTOPILOT_PHASES = frozenset({"hard", "new"})


def _past_opening(provenance: Optional[Mapping[str, Any]]) -> bool:
    """Whether a vote with this surfacing *provenance* counts toward the dry run (#5477)."""
    if not provenance:
        return False
    flow = provenance.get("flow")
    return flow == "check" or (flow == "autopilot" and provenance.get("phase") in _HARD_DRY_AUTOPILOT_PHASES)


def hard_ran_dry(
    label_history: Sequence[tuple[int, str, float]],
    vote_provenance: Optional[Mapping[int, Mapping[str, Any]]],
) -> bool:
    """Whether #5477's dry run has run its course in this *label_history*.

    Walks the history in order through :class:`~vtscore.detectors.stability.HardDryRun`,
    the rule the eval harness's phase machine feeds too: any Good resets the
    run, and a Bad counts when its vote (by *vote_provenance*, each media's
    latest) was past the opening.  :data:`~vtscore.detectors.stability.HARD_DRY_RUN`
    in a row latches it.  Without provenance nothing counts.
    """
    if not vote_provenance:
        return False
    run = HardDryRun()
    for event in label_history:
        media_id, label = event[0], event[1]
        run.note(label, _past_opening(vote_provenance.get(media_id)))
        if run.dry:
            return True
    return False


def _compute_stable_status(
    cache: _ProgressCache,
    good: int,
    bad: int,
    total: int,
    min_good: int = MIN_PER_CLASS,
) -> dict[str, Any]:
    """Compute Stable (prediction-flip) red/yellow/green status.

    Reads the per-step stability entries off *cache* and hands them to
    :func:`vtscore.detectors.stability.stable_status_from_entries`, which owns
    the rule (confident flips over the whole pool, plus the flip-rate plateau
    test) so the eval harness cannot drift from it.
    """
    stability = [step["stability"] for step in cache.steps if step["stability"] is not None]
    return stable_status_from_entries(stability, good, bad, min_good=min_good)


def _compute_span_status(span_info: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Compute the Span (diversity-coverage) red/yellow/green status.

    Depends only on the coverage-atlas ``span_info`` passed in from the route
    (``level`` = consecutive BFS-order seen nodes, ``depth`` = total nodes),
    not on the per-step model cache, so it stays cheap and is reused verbatim by
    the pending-status placeholder.

    ``target`` is the green bar itself, ``min(autopilot_goal_diversity,
    depth)``: the autopilot panel paces its Diversity light against it (#4319),
    so it reads the same number that turns this indicator green rather than
    re-deriving it from settings.
    """
    # The old metric required 4 full tree levels for green, which in a k=3
    # tree is 1+3+9+27 = 40 nodes.  We preserve that scale: green at 40
    # nodes (capped at total), yellow at 10, red below 10.
    from vtscore.config import get_setting  # noqa: PLC0415

    SPAN_GREEN = get_setting("autopilot_goal_diversity")
    SPAN_YELLOW = 10
    if SPAN_GREEN <= 0:
        # The Diversity step is off (the default since #5473): Span never holds Done.
        return {
            "status": "green",
            "reason": "Diversity step off.",
            **(span_info or {"level": 0, "depth": 0}),
            "target": 0,
        }
    if span_info is None:
        return {
            "status": "red",
            "reason": "Diversity tree not available.",
            "level": 0,
            "depth": 0,
            "target": 0,
        }

    level = span_info["level"]
    tree_total = span_info["depth"]  # total nodes
    green_at = min(SPAN_GREEN, tree_total)
    yellow_at = min(SPAN_YELLOW, green_at)
    if tree_total <= 0:
        return {"status": "green", "reason": "Degenerate tree.", **span_info, "target": 0}
    if level >= green_at:
        return {
            "status": "green",
            "reason": "All tree nodes covered." if level >= tree_total else f"{level}/{tree_total} nodes covered.",
            **span_info,
            "target": green_at,
        }
    if level >= yellow_at:
        return {
            "status": "yellow",
            "reason": f"{level}/{tree_total} nodes covered.",
            **span_info,
            "target": green_at,
        }
    return {
        "status": "red",
        "reason": "No tree coverage yet." if level == 0 else f"{level}/{tree_total} nodes covered.",
        **span_info,
        "target": green_at,
    }


def compute_labeling_status(
    clips_dict: dict[int, dict[str, Any]],
    label_history: list[tuple[int, str, float]],
    current_good_votes: dict[int, None],
    current_bad_votes: dict[int, None],
    inclusion_value: Optional[int] = None,
    span_info: Optional[dict[str, Any]] = None,
    beta: Optional[float] = None,
    vote_provenance: Optional[Mapping[int, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Compute per-metric red/yellow/green labeling statuses.

    Returns a dict with ``good_count``, ``bad_count``, ``total_count``, and
    three sub-dicts: ``smart``, ``stable``, and ``span``, each with a
    ``status`` field of ``"red"``, ``"yellow"``, or ``"green"``.

    Advancing the per-step cache scores the whole pool once per step that has a
    detector, and Smart re-scores its recent-model window against the current
    labelset, so this is the *heavy* path.  The result is stashed in the pair's
    ``status_snapshot`` so the ``/api/labeling-status`` route can serve it
    immediately (marked ``stale``) on subsequent polls while a background worker
    calls this to advance the cache off the request thread (issue #2397).
    *beta* is the session's balance, the F-beta Smart reads (#5134; F1 with
    none).  *inclusion_value* is deprecated and ignored (#4361).

    *vote_provenance* (each voted media's surfacing record) lets Smart and
    Stable read #5477's dry run: once :data:`~vtscore.detectors.stability.HARD_DRY_RUN`
    votes in a row past the opening held no Good (:func:`hard_ran_dry`), they
    need only the Goods in hand rather than
    :data:`~vtscore.detectors.stability.MIN_PER_CLASS`.  Without it they always
    need :data:`MIN_PER_CLASS`.
    """
    _ignored_inclusion("compute_labeling_status", inclusion_value)
    good = len(current_good_votes)
    bad = len(current_bad_votes)
    total = good + bad
    min_good = goods_minimum(good, hard_ran_dry(label_history, vote_provenance))

    cache = _advance_cache(clips_dict, label_history)

    # The eval rows are built off-lock (they reach the embedding-matrix layer,
    # which takes ``_state_lock``), which means deciding *before* the build
    # whether Smart will read them at all.  It will not when the memo still
    # holds - the common case, since the 2 s poll outruns the vote rate by an
    # order of magnitude - nor below the 5g/5b quorum, where the status is red
    # without looking at a model.
    with _progress_lock:
        memo = _smart_status_memoized(cache, good, bad, beta, min_good)
    needs_eval = memo is None and good >= min_good and bad >= MIN_PER_CLASS
    eval_set = _build_eval_rows(clips_dict, current_good_votes, current_bad_votes) if needs_eval else None

    with _progress_lock:
        smart = memo if memo is not None else _compute_smart_status(cache, eval_set, good, bad, beta, min_good)
        stable = _compute_stable_status(cache, good, bad, total, min_good)

    # Span status from coverage atlas info (passed in from the route).
    span = _compute_span_status(span_info)

    result = {
        "good_count": good,
        "bad_count": bad,
        "total_count": total,
        "smart": smart,
        "stable": stable,
        "span": span,
    }
    # Refresh the snapshot the poll route hands back while the cache is behind.
    # Store a copy so a caller that mutates the returned dict (e.g. adding the
    # ``stale`` flag) doesn't retroactively corrupt the snapshot.  The lock was
    # released for the (settings-reading) Span computation above, so another
    # thread may have dropped this pair's cache meanwhile (a vote clear, a
    # detector unload, an LRU eviction); the identity check republishes only
    # onto the very object these indicators were computed from, never onto a
    # successor that has been rebuilt or belongs to someone else.
    with _progress_lock:
        if _caches.get(cache.key) is cache:
            cache.status_snapshot = dict(result)
    return result


def cached_indicator_history(
    metric: str,
    clips_dict: dict[int, dict[str, Any]],
    label_history: list[tuple[int, str, float]],
    current_good_votes: dict[int, None],
    current_bad_votes: dict[int, None],
    inclusion_value: Optional[int] = None,
    beta: Optional[float] = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Read *metric*'s per-step history **without advancing the cache**.

    Returns ``(history, complete)``.  ``complete`` is ``False`` - with an empty
    history - whenever the per-step cache does not already cover the whole of
    *label_history*; the caller is expected to fall back to the async
    ``/api/eval/train-and-score`` job, which does the same work on a background
    thread with progress and cancellation.

    ``complete`` says the *cache* is caught up, not that every label step has a
    point: a step the app never trained a detector for has no accuracy to
    report and is simply absent (see the module docstring).  A complete-but-
    empty ``smart`` series is the honest answer for a session that has voted
    but never sorted, and the modal renders it as "no history yet" rather than
    inventing one.

    This is the counterpart to the ``calculate_*_over_time`` functions, which
    call :func:`_advance_cache` and therefore score the pool once per uncached
    step on the calling thread.  Doing that inline is exactly what
    ``/api/labeling-status`` refuses to do (issue #2397), so the read path that
    backs the progress-plot modal must not do it either.

    When the cache *is* complete every branch is cheap: ``smart`` runs one
    forward pass per cached model over the (small) labelled set, and ``stable``
    / ``diverse`` are plain reads of values recorded during the cache build.
    *beta* is the session's balance, the F-beta the ``smart`` series reads
    (#5134).  *inclusion_value* is deprecated and ignored (#4361).
    """
    _ignored_inclusion("cached_indicator_history", inclusion_value)
    # Coverage first, and on its own: while the user is labelling the answer is
    # usually "behind", and the Smart branch below would otherwise have built a
    # row stack over every labelled media only to throw it away.
    #
    # Reading the cache needs ``_progress_lock``, but a background worker holds
    # that lock for the *entire* duration of a cache build - which is exactly
    # the multi-second work this function exists to avoid waiting on.  Blocking
    # here would reintroduce the hang whenever the click lands mid-refresh, so
    # give up quickly and report the cache as unavailable: the caller falls back
    # to the async job, which is the right answer in that state anyway.
    if not _progress_lock.acquire(timeout=_CACHE_READ_LOCK_TIMEOUT):
        return [], False
    try:
        if not _cache_covers_history(_active_cache(), label_history):
            return [], False
    finally:
        _progress_lock.release()

    # The Smart series measures the cached models against the *current* votes,
    # and building those rows reaches the embedding-matrix layer, which takes
    # ``_state_lock`` - so it has to happen with ``_progress_lock`` released,
    # never inside it (see the module docstring's lock-ordering note).
    eval_set = _build_eval_rows(clips_dict, current_good_votes, current_bad_votes) if metric == "smart" else None

    if not _progress_lock.acquire(timeout=_CACHE_READ_LOCK_TIMEOUT):
        return [], False
    try:
        cache = _active_cache()
        # Re-checked: the gap above is exactly when a background worker can
        # advance or reset the cache, and a series read off a cache that no
        # longer covers this history would be a truncated plot.
        if not _cache_covers_history(cache, label_history):
            return [], False

        if metric == "smart":
            data = _eval_cached_models(cache, eval_set, beta=beta)
        elif metric == "stable":
            data = [step["stability"] for step in cache.steps if step["stability"] is not None]
        else:
            data = [step["diversity"] for step in cache.steps if step.get("diversity") is not None]
        return data, True
    finally:
        _progress_lock.release()


def _cache_covers_history(cache: _ProgressCache, label_history: list[tuple[int, str, float]]) -> bool:
    """Whether *cache* already holds a step for every event in *label_history*.

    The length comparison is against the pair's own cache, so another
    detector's longer history can never be read as covering this one's.

    Must be called with ``_progress_lock`` held.
    """
    return len(cache.steps) >= len(label_history)


def is_status_cache_fresh(label_history: list[tuple[int, str, float]], inclusion_value: Optional[int] = None) -> bool:
    """Return ``True`` when the per-step cache already covers *label_history*.

    A fresh cache means ``compute_labeling_status`` will not advance a step, and
    therefore will not score the pool, so the route can compute the status
    inline instead of deferring to a background worker.

    It does **not** promise the Smart status is memoised, and deliberately so.
    The worker that advances the cache computes the status in the same call, so
    after every vote the memo is warm before the next poll arrives; requiring it
    here would only mean a brand-new detector - no votes, no steps, nothing to
    compute - reported its indicators as "computing" for one extra poll.
    *inclusion_value* is deprecated and ignored (#4361).
    """
    from vtscore.concurrency.stalls import timed_lock  # noqa: PLC0415

    _ignored_inclusion("is_status_cache_fresh", inclusion_value)
    with timed_lock(_progress_lock, "_progress_lock/status_fresh"):
        return _cache_covers_history(_active_cache(), label_history)


def _pending_labeling_status(
    current_good_votes: dict[int, None],
    current_bad_votes: dict[int, None],
    span_info: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build a status from only the cheap fields (counts + Span).

    The head-derived Smart / Stable indicators show a transient "computing"
    state; :func:`stale_labeling_status` overlays the real ones from the last
    snapshot when one exists.
    """
    good = len(current_good_votes)
    bad = len(current_bad_votes)
    computing = {"status": "yellow", "reason": "Computing indicators..."}
    return {
        "good_count": good,
        "bad_count": bad,
        "total_count": good + bad,
        "smart": dict(computing),
        "stable": dict(computing),
        "span": _compute_span_status(span_info),
    }


def stale_labeling_status(
    current_good_votes: dict[int, None],
    current_bad_votes: dict[int, None],
    span_info: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build the poll response served while a background cache refresh is pending.

    Counts and the coverage-atlas Span status are recomputed live (both cheap),
    so the panel's counters and diversity chip stay accurate the instant a vote
    lands.  Only the expensive Smart / Stable indicators lag: they come from the
    last ``compute_labeling_status`` snapshot, or - when none exists yet (first
    poll after a detector switch / session start) - a transient "computing"
    placeholder.  The caller stamps ``stale = True`` on the result.
    """
    from vtscore.concurrency.stalls import timed_lock  # noqa: PLC0415

    status = _pending_labeling_status(current_good_votes, current_bad_votes, span_info)
    with timed_lock(_progress_lock, "_progress_lock/stale_status"):
        # Reading the snapshot off the *active pair's* cache is what stops one
        # detector's indicators being handed to another; a detector with no
        # snapshot of its own shows the "computing" placeholder instead.
        snapshot = _active_cache().status_snapshot
        if snapshot is not None:
            status["smart"] = dict(snapshot["smart"])
            status["stable"] = dict(snapshot["stable"])
    return status


#: The document stop (#4488): this many votes in a row without a Good.  It is
#: Autopilot's walk dry run (``moreDryRun``, #4282), measured as the stop for
#: document detectors on FullMarks across size (5k-200k pages) and prevalence.
DRY_RUN_TARGET = 16

#: What a document detector's response says in place of Smart / Stable / Span.
#: On a tiled dataset those lights would score the page-VLAD head against the
#: structural line, a model and a scale the user's ranking does not use.
_LIGHT_OFF = {"status": "off", "reason": "Document detectors stop on the dry run, not this indicator."}


def dry_run_status(
    label_history: list[tuple[int, str, float]],
    current_good_votes: dict[int, None],
    current_bad_votes: dict[int, None],
    target: int = DRY_RUN_TARGET,
) -> dict[str, Any]:
    """The document stop's readout: standing non-Good votes cast since the last Good.

    Walks *label_history* in vote order and counts only votes that still stand:
    each media's last entry, and only while it matches the media's current vote,
    so a vote later flipped or removed neither extends nor breaks the run.
    Green at *target* once the labelset holds a Good, yellow from halfway.
    ``run`` is the count; ``target`` the green bar.
    """
    last = {media_id: i for i, (media_id, _label, _t) in enumerate(label_history)}
    run = 0
    goods = 0
    for i, (media_id, label, _t) in enumerate(label_history):
        if last[media_id] != i:
            continue
        if label == "good" and media_id in current_good_votes:
            run = 0
            goods += 1
        elif label == "bad" and media_id in current_bad_votes:
            run += 1
    if goods == 0:
        status, reason = "red", "No Good yet."
    elif run >= target:
        status, reason = "green", f"{run} votes in a row without a Good: the top of the ranking has run dry."
    elif 2 * run >= target:
        status, reason = "yellow", f"{run} of {target} votes in a row without a Good."
    else:
        status, reason = "red", f"{run} of {target} votes in a row without a Good."
    return {"status": status, "reason": reason, "run": run, "target": target}


def document_labeling_status(
    label_history: list[tuple[int, str, float]],
    current_good_votes: dict[int, None],
    current_bad_votes: dict[int, None],
) -> dict[str, Any]:
    """The labeling status of a document (tiled structural) detector (#4488).

    Its stop is the dry run (:func:`dry_run_status`), computed from the vote
    order alone, so nothing here trains or scores a model and the response is
    never stale.  Smart, Stable and Span are reported ``off``.
    """
    good = len(current_good_votes)
    bad = len(current_bad_votes)
    return {
        "good_count": good,
        "bad_count": bad,
        "total_count": good + bad,
        "stop_rule": "dry_run",
        "dry_run": dry_run_status(label_history, current_good_votes, current_bad_votes),
        "smart": dict(_LIGHT_OFF),
        "stable": dict(_LIGHT_OFF),
        "span": dict(_LIGHT_OFF),
    }


def calculate_diversity_level_over_time(
    clips_dict: dict[int, dict[str, Any]],
    label_history: list[tuple[int, str, float]],
    inclusion_value: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Return cached per-step diversity levels.

    Diversity levels are computed and stored by :func:`_ensure_cache` as it
    processes each label-history step, so this function ensures the cache is
    current before reading it.  Unlike Smart and Stable this series has a point
    for every step: coverage is a property of the votes, not of a detector, so
    it does not depend on whether a sort ever ran.  *inclusion_value* is
    deprecated and ignored (#4361).
    """
    _ignored_inclusion("calculate_diversity_level_over_time", inclusion_value)
    cache = _advance_cache(clips_dict, label_history)
    with _progress_lock:
        return [step["diversity"] for step in cache.steps if step.get("diversity") is not None]


def analyze_labeling_progress(
    clips_dict: dict[int, dict[str, Any]],
    label_history: list[tuple[int, str, float]],
    current_good_votes: dict[int, None],
    current_bad_votes: dict[int, None],
    inclusion_value: Optional[int] = None,
    beta: Optional[float] = None,
) -> dict[str, Any]:
    """Run a comprehensive analysis of labelling progress.

    Models and stability metrics are read from the per-step cache.  Smart's
    F-beta series is recomputed cheaply using cached models (forward passes
    only), at the session's *beta* (#5134).  The F-beta and stability series
    cover only the steps the app trained a detector for, so they are shorter
    than ``total_labels``; diversity covers every step.  *inclusion_value* is
    deprecated and ignored (#4361).
    """
    _ignored_inclusion("analyze_labeling_progress", inclusion_value)
    cache = _advance_cache(clips_dict, label_history)
    eval_set = _build_eval_rows(clips_dict, current_good_votes, current_bad_votes)

    with _progress_lock:
        fbeta = _eval_cached_models(cache, eval_set, beta=beta)

        stability = [step["stability"] for step in cache.steps if step["stability"] is not None]

        diversity = [step["diversity"] for step in cache.steps if step.get("diversity") is not None]

    return {
        "fbeta_over_time": fbeta,
        "stability_over_time": stability,
        "diversity_level_over_time": diversity,
        "total_labels": len(current_good_votes) + len(current_bad_votes),
        "total_medias": len(clips_dict),
    }
