"""Keep a loaded detector's cid-keyed vote state aligned with the active dataset.

A ``DetectorContext``'s ``good_votes`` / ``bad_votes`` (and related per-vote
state) are dicts keyed by integer media id; media ids are only meaningful
within a single dataset.  When the same detector is used across two datasets
(e.g. trained on dataset A, then reused with dataset B), the in-memory cids
from A leak into B's space, so unrelated B-medias whose ids happen to coincide
with A's voted ids appear as voted in the labeling UI.  Worse, the next vote
in B feeds those stale cids into ``sync_labels_to_loaded_detector``, which
silently writes corrupt entries back to the on-disk labelset.

The on-disk labelset is the canonical source of truth (dataset-agnostic; its
elements are keyed by origin / md5).  This module re-derives the cid dicts
from that labelset whenever the active dataset has changed.

The companion helper :func:`validated_vote_snapshot` extends that defense to
read/write paths: it atomically copies the active dataset's medias and the
active detector's vote dicts under a single ``_state_lock`` acquisition, so
a concurrent rehydrate on the same detector against a different dataset
can't slip in between the (request-boundary) rehydrate and the composition.
"""

from __future__ import annotations

import threading
import time
from typing import Any, NamedTuple


def _detector_file_mtime(path) -> float:
    """Return the mtime of ``path`` in seconds, or 0.0 if it doesn't exist."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


# Rate-limit the per-request detector-file stat in the outside-lock freshness
# pre-check.  ``before_request`` calls it on every non-exempt request (votes
# polls, thumbnails, media bytes), so a burst of requests would otherwise
# ``stat()`` the same JSON dozens of times a second.  A short TTL (mirrors
# ``_FRESHNESS_CHECK_INTERVAL`` in ``settings_store.py``) collapses that to at
# most one stat per file per interval.  Only the *pre-check* uses this; the
# authoritative re-check inside ``_state_lock`` still does a raw ``stat()``, so
# a stale cache costs at most one spurious lock acquisition (which then
# early-returns) and never corrupts vote state.
_MTIME_CHECK_INTERVAL = 1.0
_mtime_cache: dict[str, tuple[float, float]] = {}
_mtime_cache_lock = threading.Lock()


def _detector_file_mtime_cached(path) -> float:
    """TTL-cached :func:`_detector_file_mtime` for the outside-lock pre-check.

    Returns the last-seen mtime for *path* without re-``stat``-ing when the
    previous stat is younger than ``_MTIME_CHECK_INTERVAL`` seconds; otherwise
    stats afresh and refreshes the cache entry.
    """
    key = str(path)
    now = time.monotonic()
    with _mtime_cache_lock:
        cached = _mtime_cache.get(key)
        if cached is not None and (now - cached[0]) < _MTIME_CHECK_INTERVAL:
            return cached[1]
    mtime = _detector_file_mtime(path)
    with _mtime_cache_lock:
        _mtime_cache[key] = (now, mtime)
    return mtime


def prime_detector_file_mtime(path, mtime: float) -> None:
    """Record *mtime* as the freshly-observed mtime of *path* in the TTL cache.

    Called by the writers that also stamp ``cached_labelset_mtime`` (the
    per-vote labelset rewrite, a rehydrate, a labelset re-point).  Without it
    the pre-check keeps comparing the new stamp against a TTL-cached value
    from *before* the write for up to ``_MTIME_CHECK_INTERVAL``, so every
    request in that window - the SPA fires about ten per vote - re-parses the
    whole detector JSON only to find the file already fresh under the lock
    (issue #3853: measured at ~12 spurious parses per vote).
    """
    with _mtime_cache_lock:
        _mtime_cache[str(path)] = (time.monotonic(), mtime)


def reset_mtime_cache_for_tests() -> None:
    """Drop the TTL-cached detector-file mtimes (test isolation only)."""
    with _mtime_cache_lock:
        _mtime_cache.clear()


def _rehydrate_reason(det_ctx, ds_ctx) -> str:
    """Why :func:`ensure_votes_match_active_dataset` got past its freshness check."""
    if det_ctx.votes_dataset_id != ds_ctx.dataset_id:
        return "dataset switch"
    if det_ctx.cached_labelset is None:
        return "no cached labelset"
    return "detector file mtime changed"


def _note_dropped_find_session(det_ctx, dataset_id: str) -> None:
    """Record, and log, that re-deriving *det_ctx*'s votes on *dataset_id* drops a live Find session (#5730).

    Only a dataset switch drops one: a detector-file change leaves a live
    session alone (see :func:`ensure_votes_match_active_dataset`).  The note
    is what lets Tune say why its scores are gone; the warning names the
    request that took them, through the request id every log line carries.
    Caller holds ``_state_lock`` and is about to clear the session.
    """
    scored = det_ctx.votes_dataset_id
    if not scored or scored == dataset_id or not (det_ctx.find_mode or det_ctx.find_scores):
        return
    det_ctx.find_session_dropped = (scored, dataset_id)
    import logging  # noqa: PLC0415

    logging.getLogger(__name__).warning(
        "dropping the live Find session of detector %s on dataset %s: a request named dataset %s",
        det_ctx.detector_id,
        scored,
        dataset_id,
    )


def ensure_votes_match_active_dataset() -> None:
    """Rehydrate the active detector's cid-keyed vote state against the active dataset.

    No-op unless all of these hold:

    * a detector is loaded,
    * a dataset is loaded (and its id is non-empty),
    * the detector has a registry entry that points at a real on-disk file
      (so we have a labelset to rehydrate from), and
    * either the detector's recorded ``votes_dataset_id`` differs from the
      active dataset id, or the on-disk detector file's mtime has changed
      since the cached labelset was loaded.

    When triggered, clears the per-dataset detector state (good_votes,
    bad_votes, label_history, vote_click_times, click_counter,
    last_learned_scores, training_medias, and the Find session:
    find_initial_labels, verified_ids, find_scores, find_mode,
    find_eval_stale) and replays
    ``restore_labels_from_detector`` against the active dataset's medias,
    then stamps ``votes_dataset_id`` and caches the parsed labelset +
    file mtime on the detector context so subsequent requests within the
    same (dataset, file-mtime) tuple are no-ops.
    """
    from vtscore.state.core import (
        _state_lock,
        get_active_context,
        get_active_detector_context,
        is_request_missing_dataset_context,
    )

    det_ctx = get_active_detector_context()
    if not det_ctx.detector_id:
        return
    ds_ctx = get_active_context()
    if not ds_ctx.dataset_id or is_request_missing_dataset_context(ds_ctx):
        # No active dataset; preserve whatever the detector last saw so a
        # request that happens to omit the dataset header doesn't wipe state.
        # The request-missing sentinel carries the truthy id
        # "__request_missing__", so the emptiness check alone would fall
        # through and wipe the detector's in-memory session (find scores,
        # verified ids, label history) against an empty medias dict.
        return

    from vtscore.detectors.registry import get_detector
    from vtscore.detectors.store import _detector_path, _read_detector
    from vtscore.detectors.label_restoration import restore_labels_from_detector
    from vtscore.detectors.labeling_progress import drop_progress_cache

    entry = get_detector(det_ctx.detector_id)
    if not entry or not entry.get("name"):
        # No registry entry (typical in unit tests that build DetectorContext
        # directly); nothing to rehydrate from.
        return

    path = _detector_path(entry["name"])
    current_mtime = _detector_file_mtime_cached(path)

    if (
        det_ctx.votes_dataset_id == ds_ctx.dataset_id
        and det_ctx.cached_labelset is not None
        and det_ctx.cached_labelset_mtime == current_mtime
        and current_mtime != 0.0
    ):
        return

    # A live Find session is NOT re-derivable from the labelset.  Its votes are
    # the detector's per-item calls over the active dataset, and ``find_scores``
    # / ``find_initial_labels`` / ``verified_ids`` exist only in memory.  So
    # long as the dataset under the detector hasn't moved, the cids stay valid
    # and a detector-file write (a labelset-source pull, a second tab, an
    # external edit) is no reason to throw the session away: re-deriving here
    # would silently replace the scoring output with the detector's *training*
    # labels, un-verify everything the human confirmed, and clear ``find_mode``
    # so subsequent votes stop verifying at all - while the client's ranking and
    # cutoff, which nothing refreshes, keep showing the run that produced them
    # (issue #2786).  Re-point the cached labelset + mtime at the file instead,
    # exactly as ``add_corrections_to_detector`` does after its own write, so
    # this pre-check stops re-firing and the session survives.
    #
    # A dataset switch still rehydrates (the guard requires an unchanged
    # ``votes_dataset_id``): there the cids really are meaningless and the Find
    # session must go.
    if det_ctx.find_mode and det_ctx.votes_dataset_id == ds_ctx.dataset_id:
        _repoint_labelset_cache(det_ctx, path)
        return

    import logging  # noqa: PLC0415

    from vtscore.concurrency.stalls import PhaseClock, timed_lock  # noqa: PLC0415

    # A rehydrate mid-session is worth a line on its own (issue #3853): one
    # triggered by the detector file's mtime - rather than by a dataset switch
    # - means a request saw the file change under it, which the per-vote
    # rewrite makes possible.  The clock logs the cost only when it was slow.
    reason = _rehydrate_reason(det_ctx, ds_ctx)
    logging.getLogger(__name__).info(
        "rehydrating votes for detector %s on dataset %s: %s", det_ctx.detector_id, ds_ctx.dataset_id, reason
    )
    clock = PhaseClock("rehydrate", detector=det_ctx.detector_id, dataset=ds_ctx.dataset_id, reason=reason)

    data = _read_detector(path)
    clock.mark("read_detector")
    if data is None:
        clock.finish(outcome="file missing")
        # Detector file missing. Still mark the dataset transition so we
        # don't keep stale cids around.
        with _state_lock:
            _note_dropped_find_session(det_ctx, ds_ctx.dataset_id)
            det_ctx.good_votes.clear()
            det_ctx.bad_votes.clear()
            det_ctx.label_history.clear()
            det_ctx.label_history_base = (frozenset(), frozenset())
            det_ctx.vote_click_times.clear()
            det_ctx.click_counter = 0
            det_ctx.last_learned_scores.clear()
            det_ctx.find_initial_labels.clear()
            det_ctx.verified_ids.clear()
            det_ctx.find_scores.clear()
            det_ctx.find_eval_stale = False
            det_ctx.training_medias.clear()
            _drop_line_ranking(det_ctx)
            # The detector now has no votes for the active dataset, so they
            # can't be find/scoring output; let the next vote sync normally.
            det_ctx.find_mode = False
            det_ctx.votes_dataset_id = ds_ctx.dataset_id
            det_ctx.cached_labelset = None
            det_ctx.cached_labelset_mtime = 0.0
            det_ctx.cached_labelset_media_type = ""
            if ds_ctx.coverage_atlas is not None:
                ds_ctx.coverage_atlas.reset_labeled()
        drop_progress_cache(ds_ctx.dataset_id, det_ctx.detector_id)
        return

    from vtscore.datasets.labelset import LabelSet
    from vtscore.state.coverage import resync_coverage_atlas_to_detector

    with timed_lock(_state_lock, "_state_lock/rehydrate"):
        clock.mark("lock_wait")
        # Re-check inside the lock; another request may have rehydrated us.
        refreshed_mtime = _detector_file_mtime(path)
        if (
            det_ctx.votes_dataset_id == ds_ctx.dataset_id
            and det_ctx.cached_labelset is not None
            and det_ctx.cached_labelset_mtime == refreshed_mtime
            and refreshed_mtime != 0.0
        ):
            # The pre-check's TTL-cached mtime lagged a write this request
            # raced with (the per-vote labelset rewrite); nothing to redo.
            ms = clock.finish(outcome="already fresh")
            logging.getLogger(__name__).info(
                "rehydrate for detector %s: already fresh (%.0fms)", det_ctx.detector_id, ms
            )
            return
        _note_dropped_find_session(det_ctx, ds_ctx.dataset_id)
        det_ctx.good_votes.clear()
        det_ctx.bad_votes.clear()
        det_ctx.label_history.clear()
        det_ctx.vote_click_times.clear()
        det_ctx.click_counter = 0
        det_ctx.last_learned_scores.clear()
        det_ctx.find_initial_labels.clear()
        det_ctx.verified_ids.clear()
        det_ctx.find_scores.clear()
        det_ctx.training_medias.clear()
        _drop_line_ranking(det_ctx)
        # Votes are about to be re-derived from the on-disk labelset (the
        # canonical training labels), so any prior find/scoring state is stale.
        det_ctx.find_mode = False
        # The frozen Find evaluation this flag qualifies was just cleared with
        # the rest of the session (find_initial_labels / find_scores), so the
        # "out of date" marker must not outlive it.
        det_ctx.find_eval_stale = False
        restore_labels_from_detector(data)
        clock.mark("restore_labels")
        det_ctx.votes_dataset_id = ds_ctx.dataset_id
        det_ctx.cached_labelset = LabelSet.from_dict(data.get("labelset") or {})
        det_ctx.cached_labelset_mtime = refreshed_mtime
        prime_detector_file_mtime(path, refreshed_mtime)
        det_ctx.cached_labelset_media_type = data.get("media_type", "") or ""
        # The dataset's coverage atlas was either built for a previous
        # detector on this dataset (so its evidence state reflects that
        # detector's votes) or built before any votes existed.  Re-derive
        # it against the freshly-restored votes so ``next_sample`` /
        # ``coverage_level`` track the now-active detector.  Restored
        # labels above are applied with ``silent=True`` (see
        # ``label_restoration.py``) and therefore skip the per-vote atlas
        # update; this is where the equivalent bulk update lands.
        resync_coverage_atlas_to_detector(ds_ctx, det_ctx)
        clock.mark("resync_atlas")
    # The label history starts over, so the Smart / Stable steps replayed from
    # the old one describe nothing (#5358).  Dropped once ``_state_lock`` is
    # released: ``_progress_lock`` is only ever taken outside it (audit M1).
    drop_progress_cache(ds_ctx.dataset_id, det_ctx.detector_id)
    n_labels = len(det_ctx.cached_labelset.elements)
    ms = clock.finish(labels=n_labels)
    logging.getLogger(__name__).info(
        "rehydrate for detector %s: restored %d labels in %.0fms (%s)", det_ctx.detector_id, n_labels, ms, reason
    )


def end_find_session() -> bool:
    """Discard the active detector's live Find session and re-derive its votes.

    ``/api/find-label`` replaces the detector's in-memory votes with its own
    per-item calls over the *whole* dataset and stamps ``find_mode`` so nothing
    writes those presumptions back to the labelset.  That is right for the Find
    window and wrong everywhere else: the Train window reads the same vote
    dicts, so a user who ran Find and then went back to training saw every item
    in the collection already "voted" - Autopilot jumped straight to a terminal
    phase, and every genuine training vote cast there was silently kept out of
    the labelset by the find-mode write-back guard (issue #3212).

    Clears the session (votes, the frozen scores, the verified set) and lets
    :func:`ensure_votes_match_active_dataset` restore the detector's real
    training labels from the on-disk labelset.  Find-session state is in-memory
    only by design and is already dropped on a dataset switch, so ending it here
    loses nothing durable: the ranking and the verifications belong to the Find
    window the user just left, and re-entering Find re-scores from scratch.

    Returns ``True`` when a session was ended, ``False`` when there was none.
    """
    from vtscore.state.core import _state_lock, get_active_detector_context
    from vtscore.state.votes import clear_votes

    det_ctx = get_active_detector_context()
    if not det_ctx.find_mode:
        return False

    # Drops the presumptions along with every Find-session field (find_mode
    # included), the coverage atlas evidence, and the labeling-progress cache.
    clear_votes()
    with _state_lock:
        # Force the rehydrate's freshness pre-check to miss.  Nothing about the
        # (dataset, detector-file) pair changed while Find ran, so the check
        # would otherwise early-return and leave the votes we just cleared
        # empty instead of restoring the labelset's.
        det_ctx.cached_labelset_mtime = 0.0
    ensure_votes_match_active_dataset()
    return True


def _repoint_labelset_cache(det_ctx, path) -> None:
    """Re-point *det_ctx*'s cached labelset at the on-disk file, votes untouched.

    The freshness half of :func:`ensure_votes_match_active_dataset` without the
    rehydrate: refreshes ``cached_labelset`` / ``cached_labelset_mtime`` /
    ``cached_labelset_media_type`` and the labelset counters so a detector-file
    write is picked up for everything that reads the labelset, while leaving the
    cid-keyed vote state (and any live Find session) exactly as it was.  Mirrors
    :func:`vtscore.detectors.label_sync._refresh_detector_caches`, which does the
    same after its own write.

    A missing / unreadable file parks the cache empty; the next call re-reads.
    """
    from vtscore.datasets.labelset import LabelSet
    from vtscore.detectors.store import _read_detector
    from vtscore.state.core import _state_lock

    data = _read_detector(path)
    with _state_lock:
        if data is None:
            det_ctx.cached_labelset = None
            det_ctx.cached_labelset_mtime = 0.0
            return
        labelset = LabelSet.from_dict(data.get("labelset") or {})
        det_ctx.cached_labelset = labelset
        # Stamp the mtime of the content we just cached (a raw stat, not the
        # TTL-cached pre-check value), so the stamp always describes the bytes
        # in ``cached_labelset``.
        det_ctx.cached_labelset_mtime = _detector_file_mtime(path)
        prime_detector_file_mtime(path, det_ctx.cached_labelset_mtime)
        det_ctx.cached_labelset_media_type = data.get("media_type", "") or det_ctx.cached_labelset_media_type
        det_ctx.labelset_good_count = sum(1 for el in labelset.elements if el.label == "good")
        det_ctx.labelset_bad_count = sum(1 for el in labelset.elements if el.label == "bad")


def _drop_line_ranking(det_ctx) -> None:
    """Forget the line's ranking or gate set, and any spot check over it: media ids are per dataset (#4272, #4505)."""
    det_ctx.line_ranking = None
    det_ctx.gate_passed = None
    det_ctx.precision_check = None
    det_ctx.precision_check_run = None
    det_ctx.check_ended_votes = None
    det_ctx.line_test = None


def invalidate_detector_model_on_embedder_mismatch(det_ctx, new_embedder: str) -> bool:
    """Drop *det_ctx*'s cached head when *new_embedder* differs.

    ``DetectorContext.model`` is trained against a specific embedding space -
    ``det_ctx.embedder`` records which.  Scoring with a cross-space head
    either crashes (different dim → ``nn.Linear`` size-mismatch) or
    silently produces garbage labels (same dim, different space).  When
    the dataset about to be scored uses a different embedder than the one
    the cached head was trained on, clear the embedder-tagged scoring
    caches (``model``, ``threshold``, ``last_learned_scores``,
    ``training_medias``, and the two threshold estimators -
    ``calibration_cache``, ``anchored_cut_cache``)
    so the next scoring / learned-sort call rebuilds against *new_embedder*.

    Deliberately leaves ``label_embeddings`` and ``embedder`` alone:

    * The per-label embedding cache is invalidated lazily by
      :func:`~vtscore.detectors.labelset_embeddings._maybe_clear_cache_on_embedder_switch`
      inside :func:`~vtscore.detectors.labelset_embeddings.populate_label_embeddings`,
      which is the only consumer.  Clearing it here would just shift the
      reset and risk surprising any caller that reads the cache directly.
    * ``det_ctx.embedder`` is the "what was the last training pass aligned
      with" marker.  Leaving it stamped as the old value lets the load
      endpoint's :func:`~vtscore.detectors.embedder_sync.maybe_start_label_reembed`
      still detect the mismatch and schedule its progress-tracked
      re-embed task.  The marker is restamped to *new_embedder* by the
      next training pass (via
      :func:`~vtscore.detectors.registry.record_detector_embedder`
      in :func:`~vtscore.detectors.labelset_embeddings.populate_label_embeddings`
      and the workflow path).

    Returns ``True`` when invalidation happened, ``False`` otherwise.
    Idempotent: a second call without intervening training simply finds
    ``model`` already cleared and returns ``False``.
    """
    from vtscore.state.core import _state_lock

    if det_ctx is None or not det_ctx.embedder or not new_embedder:
        return False
    if new_embedder == det_ctx.embedder:
        return False
    if det_ctx.model is None:
        # Already invalidated by an earlier request in this dataset
        # transition; nothing to clear.
        return False
    with _state_lock:
        if det_ctx.model is None or new_embedder == det_ctx.embedder:
            return False
        det_ctx.model = None
        det_ctx.threshold = 0.5
        det_ctx.last_learned_scores.clear()
        det_ctx.training_medias.clear()
        # Every estimator fitted on the old space's scores goes with its model:
        # a re-cut (a floor change, the acquisition cut) must not read them.
        det_ctx.calibration_cache = None
        det_ctx.anchored_cut_cache = None
        # The ranking the line kept (or the gate's passed set), and any check
        # over its ids, went with the old space's scores.
        det_ctx.line_ranking = None
        det_ctx.gate_passed = None
        det_ctx.precision_check = None
        det_ctx.precision_check_run = None
        det_ctx.check_ended_votes = None
        det_ctx.line_test = None
    return True


def _embedder_of_active_dataset(det_ctx=None) -> str:
    """Return the active dataset's model-keying marker for *det_ctx*, or ``""``.

    Under the per-detector primary model the marker is the detector's own
    primary whenever the active dataset can supply it (so a valid cached model
    survives a dataset switch), else the dataset score precedence (so a genuine
    mismatch invalidates).  See :func:`keying_embedder_for_snap` and
    ``docs/ARCHITECTURE.md`` → "Per-detector embedder type".  For a single-embedder
    dataset the primary *is* that one embedder, so this returns it unchanged -
    byte-for-byte the pre-per-detector behaviour.
    """
    from vtscore.embedding.binding import keying_embedder_for_snap
    from vtscore.state.core import get_active_context

    ds_ctx = get_active_context()
    if not ds_ctx.dataset_id or not ds_ctx.medias:
        return ""
    return keying_embedder_for_snap(det_ctx, ds_ctx.medias)


def ensure_detector_model_matches_active_embedder() -> None:
    """Active-context wrapper for :func:`invalidate_detector_model_on_embedder_mismatch`.

    Called from ``before_request`` so a dataset switch can't leave the
    active detector pointing at a head trained against the old embedder
    (silent garbage scores at best, ``nn.Linear`` size-mismatch crash at
    worst).  Vote-rehydrate in :func:`ensure_votes_match_active_dataset`
    handles cid-keyed votes; this handles the embedder-specific caches
    that the on-disk labelset doesn't carry.

    The scoring fast-paths
    (:func:`vtscore.detectors.model_loading.resolve_or_train_detector`
    and the find dispatcher) defensively repeat the check per-detector,
    since AutoFind / multi-dataset Find iterate detectors that aren't the
    active one.
    """
    from vtscore.state.core import get_active_detector_context

    det_ctx = get_active_detector_context()
    if not det_ctx.detector_id:
        return
    new_embedder = _embedder_of_active_dataset(det_ctx)
    invalidate_detector_model_on_embedder_mismatch(det_ctx, new_embedder)


class VoteSnapshot(NamedTuple):
    """Atomic, internally-consistent (dataset, detector) state snapshot.

    Holds shallow copies of the active dataset's ``medias`` and the active
    detector's cid-keyed vote dicts, all captured under a single
    ``_state_lock`` acquisition.  Composing the four fields is safe because
    they were taken together; subsequent mutations to the live contexts
    cannot leak into a held snapshot.

    ``safe`` reports whether the vote dicts could be proved to be keyed in
    the snapshot's medias' cid space.  When ``safe`` is False, ``good_votes``
    / ``bad_votes`` / ``vote_region_boxes`` / ``vote_provenance`` are returned empty (so read paths
    that just compose with ``medias`` degrade to an empty result instead of
    leaking cross-dataset cids).  Write paths that would replace on-disk
    state must check ``safe`` and skip the write; otherwise an empty
    composition would erase legitimate labels for the active dataset.
    """

    medias: dict[int, dict[str, Any]]
    good_votes: dict[int, None]
    bad_votes: dict[int, None]
    vote_region_boxes: dict[int, tuple[float, float, float, float]]
    # Per-vote surfacing provenance, captured under the same lock so a
    # composed labelset can't pair one vote's label with another snapshot's
    # context.  See :mod:`vtscore.datasets.vote_provenance`.
    vote_provenance: dict[int, dict[str, Any]]
    safe: bool
    # Find-mode: ids the human has explicitly verified this session, captured
    # under the same lock so verified/unverified export filters stay atomic
    # with good_votes/bad_votes.  Empty outside Find mode.
    verified_ids: dict[int, None]
    # Id of the dataset ``medias`` belongs to: where a labelset composed from
    # this snapshot was trained (``record_detector_training``).
    dataset_id: str = ""


def validated_vote_snapshot() -> VoteSnapshot:
    """Return an atomic, internally-consistent (dataset, detector) snapshot.

    Takes shallow copies of medias + vote dicts under a single ``_state_lock``
    acquisition so the returned vote dicts are guaranteed to be derived
    against the same dataset whose medias are in the returned snap.  Callers
    should operate on the copies; the live contexts can be mutated by other
    requests in the meantime.

    The rehydrate that aligns ``votes_dataset_id`` with the active dataset
    is the responsibility of :func:`ensure_votes_match_active_dataset` in
    ``before_request``; calling it again here would double-clear vote dicts
    that test code or in-flight mutations have already populated.

    Refuses to compose when the snapshot cannot be made safe.  Returns
    ``safe=False`` (with empty vote dicts) when the detector's vote state is
    stamped for a different dataset than the one whose medias the snapshot
    is taken from:

    * A concurrent request on the same detector rehydrated against a
      different dataset between ``before_request`` and this lock acquisition
      (the H14 concurrency race).
    * The detector has no registry entry / on-disk file, so the rehydrate
      bailed early and left stale cids from a previous dataset in place.
    * The active dataset has empty id (no ``X-Dataset-Id`` header on the
      request, or an id that refers to an unloaded dataset) while the
      detector's vote state was previously stamped for a real dataset.

    The ``medias`` field is always populated from whatever the active
    dataset context resolves to (empty when the header is missing).  When no
    detector is loaded at all, or when ``votes_dataset_id`` is empty (no
    rehydrate has ever stamped it, typical for a brand-new detector with
    no votes), the snapshot is considered safe by construction.
    """
    from vtscore.state.core import (
        _state_lock,
        get_active_context,
        get_active_detector_context,
    )

    with _state_lock:
        ds_ctx = get_active_context()
        det_ctx = get_active_detector_context()
        snap = dict(ds_ctx.medias)
        # Compose votes only when we can prove they're keyed in the active
        # dataset's cid space.  Two cases are safe to compose:
        #   1. ``votes_dataset_id == ds_ctx.dataset_id``: the post-rehydrate
        #      invariant holds; the cid dicts are derived against the active
        #      dataset.
        #   2. ``votes_dataset_id == ""``: the detector has never been
        #      stamped against any dataset, which in production means no
        #      votes have ever been cast (vote-casting goes through paths
        #      that stamp the id).  Composing empty vote dicts is harmless,
        #      and short-circuiting here lets save / sync endpoints work
        #      against newly-created detectors that haven't been loaded.
        # The remaining case (non-empty ``votes_dataset_id`` that doesn't
        # match the active dataset) is the race / stale-state scenario and
        # is the only one we refuse to compose for.
        if det_ctx.detector_id and det_ctx.votes_dataset_id and det_ctx.votes_dataset_id != ds_ctx.dataset_id:
            return VoteSnapshot(snap, {}, {}, {}, {}, safe=False, verified_ids={}, dataset_id=ds_ctx.dataset_id)
        return VoteSnapshot(
            snap,
            dict(det_ctx.good_votes),
            dict(det_ctx.bad_votes),
            dict(det_ctx.vote_region_boxes),
            dict(det_ctx.vote_provenance),
            safe=True,
            verified_ids=dict(det_ctx.verified_ids),
            dataset_id=ds_ctx.dataset_id,
        )
