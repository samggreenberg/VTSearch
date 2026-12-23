"""AutoFind: score a dataset with the current user's AutoFind detectors.

A user's **AutoFind** detectors - the Dashboard's AutoFind tab, stored as the
per-user ``autofind_detectors`` setting - are the ones they have finalized to
run unattended.  This module is where the app runs them against a dataset, for
two kinds of caller:

- ``POST /api/auto-detect`` scores the request's active dataset synchronously,
  reporting on the shared Find tracker (the API / scripted path).
- :func:`start_autofind_task` scores any loaded dataset in the background, as a
  task on the ``loading-tasks`` channel keyed to that dataset, so it renders
  inline on the dataset's Dashboard row and its Cancel button works.  The
  dataset ⋯ menu's **Run AutoFind** starts one directly; a web import starts one
  once the dataset is saved, unless the user unticked **Run AutoFind** in the
  Add Dataset dialog (:func:`import_post_load`).  The Dashboard's big
  **Find** button starts one per ticked dataset, restricted to the ticked
  detectors (``detector_ids``), which may be drafts as well as AutoFind ones;
  such a run is a *Find* (trigger ``find``), whose results the browser opens
  when it lands, where an AutoFind only says it is done (#4615).

The CLI's ``--autodetect`` has its own streaming pipeline in :mod:`vtscore.cli`
and does not come through here.

Either way each detector's result gets the training-domain overlap check Tune
warns with (:func:`_check_training_domains`, #5501).  An AutoFind's results then
go to the user's AutoFind exporter when one is configured and not paused
(:func:`run_autofind_export`); a Find's never do on their own (#5848), only
when the user asks from the Find Results dialog (:func:`export_run_now`).  A
background run's results are also held in memory for the user who started it
(:func:`get_autofind_run`), so the browser can show them in the Find Results
dialog.  They are hit lists, never vectors, and only the most recent runs are
kept (:data:`MAX_KEPT_RUNS`, :data:`MAX_KEPT_HITS`).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from vtscore.concurrency.memory_budget import cap_workers_by_memory
from vtscore.concurrency.progress import CancelledError, find_progress, loading_tasks
from vtscore.detectors.model_loading import resolve_or_train_detector

if TYPE_CHECKING:  # pragma: no cover - import cycle / heavy-import avoidance
    from vtscore.detectors.training import ScoringRows
    from vtscore.state.core import DatasetContext

logger = logging.getLogger(__name__)

#: Task-id prefix of a background AutoFind on the ``loading-tasks`` channel.
TASK_PREFIX = "_autofind_"

#: How many finished background runs keep their results for the results
#: dialog.  A run's hit lists cover every media in the dataset, so this is a
#: bound on memory, not a history feature.
MAX_KEPT_RUNS = 16

#: And how many hit entries (Good and Bad, across detectors) they may hold
#: between them: a few runs over a large dataset are as heavy as many small
#: ones.  The oldest runs go first; the newest is always kept, whatever its size.
MAX_KEPT_HITS = 1_000_000

#: What started a background run: a finished web import, the dataset ⋯ menu's
#: Run AutoFind (``manual``), or the Dashboard's big Find button with its
#: picked detectors (``find``).  Carried on the task so the browser can name
#: the run in its notice (#4615).
TRIGGERS = ("import", "manual", "find")


def run_label(trigger: str) -> str:
    """What a run of *trigger* is called on its task row: ``Find`` for the
    Find button's, ``AutoFind`` for the rest."""
    return "Find" if trigger == "find" else "AutoFind"


class AutoFindUnavailable(Exception):
    """There is nothing to run.

    *message* is user-facing; *status* is the HTTP code the API answers with
    (400 for "nothing applies to this dataset", 404 for a named detector that
    is not on the user's AutoFind list).
    """

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass(frozen=True)
class AutoFindPlan:
    """The AutoFind detectors that apply to one dataset snapshot.

    ``detectors`` holds ``(name, detector JSON, registry entry)`` triples;
    ``missing`` names AutoFind entries whose detector file no longer exists.
    """

    media_type: str
    detectors: list[tuple[str, dict, dict | None]]
    missing: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Which detectors run
# ---------------------------------------------------------------------------


def detector_type(det_data: dict | None) -> str:
    """The locked embedder type of a detector JSON (legacy-migrated)."""
    from vtscore.detectors.embedder_type import detector_embedder_type_from_data  # noqa: PLC0415

    return detector_embedder_type_from_data(det_data or {})


def dataset_supplies_detector_type(det_data: dict | None, snap: dict) -> bool:
    """Whether *snap* binds an embedder of the detector's locked type.

    A detector scores its labels in the concrete embedder of its locked type the
    dataset supplies; when the dataset binds no embedder of that type the labels
    would re-embed in a foreign space (garbage scores), so the pair is
    incompatible.  A legacy/typeless detector is always compatible (resolved at
    first train via the score precedence).
    """
    from vtscore.embedding.binding import detector_dataset_compatible  # noqa: PLC0415
    from vtscore.embedding.media_vectors import media_embedder_names  # noqa: PLC0415

    bound = media_embedder_names(next(iter(snap.values()), {})) if snap else []
    return detector_dataset_compatible(detector_type(det_data), bound)


def _resolve_names(detector_name: str, media_type: str) -> list[str]:
    """The AutoFind detector names to consider: all of them, or the one named."""
    from vtsearch.settings import get_autofind_detectors  # noqa: PLC0415

    names = get_autofind_detectors()
    if detector_name:
        if detector_name not in names:
            raise AutoFindUnavailable(f"Detector '{detector_name}' is not on your AutoFind list", status=404)
        return [detector_name]
    if not names:
        raise AutoFindUnavailable("You have no AutoFind detectors. Move a detector to the AutoFind tab first.")
    return names


def _resolve_ids(detector_ids: list[str]) -> list[dict]:
    """The registry entries of *detector_ids*, the detectors the caller picked.

    Any detector the caller can see qualifies, draft or AutoFind.  An id that
    names no detector, or one the caller may not access, is a 404 alike, so a
    caller cannot probe for other users' detectors.
    """
    from vtscore.detectors.registry import can_user_access_detector, get_detector  # noqa: PLC0415
    from vtscore.state.current_user import get_current_user  # noqa: PLC0415

    if not detector_ids:
        raise AutoFindUnavailable("Select at least one detector to run.")
    user = get_current_user()
    entries: list[dict] = []
    for detector_id in dict.fromkeys(detector_ids):
        entry = get_detector(detector_id)
        if entry is None or not can_user_access_detector(detector_id, user):
            raise AutoFindUnavailable(f"Detector '{detector_id}' not found", status=404)
        entries.append(entry)
    return entries


def _collect_for_media_type(
    names: list[str],
    media_type: str,
    *,
    entries: dict[str, dict] | None = None,
) -> tuple[list[tuple[str, dict, dict | None]], list[str]]:
    """Load detector data + registry entry for each name whose media type is *media_type*.

    Returns ``(detectors, missing)``: *missing* holds names whose detector file
    no longer exists on disk (a stale AutoFind reference).  Names whose media
    type simply doesn't match are skipped without being reported - those are
    legitimately inapplicable, not broken.  *entries* maps a name to the
    registry entry the caller already resolved it from; other names are looked
    up by name.
    """
    from vtscore.detectors.registry import find_by_name, list_detectors  # noqa: PLC0415
    from vtscore.detectors.store import _detector_path, _read_detector  # noqa: PLC0415

    detectors: list[tuple[str, dict, dict | None]] = []
    missing: list[str] = []
    for name in names:
        det_data = _read_detector(_detector_path(name))
        if det_data is None:
            missing.append(name)
            continue
        if det_data.get("media_type", "") != media_type:
            continue
        reg_entry = (entries or {}).get(name) or find_by_name(name)
        if reg_entry is None:
            # Fallback: also accept registry entries whose name matches.
            for entry in list_detectors():
                if entry.get("name") == name:
                    reg_entry = entry
                    break
        detectors.append((name, det_data, reg_entry))
    return detectors, missing


def plan_autofind(snap: dict, *, detector_name: str = "", detector_ids: list[str] | None = None) -> AutoFindPlan:
    """Decide which detectors score *snap*.

    By default those are the current user's AutoFind detectors (or the one of
    them *detector_name* names).  *detector_ids* replaces that list with the
    registry ids the caller picked, drafts included, without touching the
    user's AutoFind list.  Either way, keeps the detectors of *snap*'s media
    type whose locked embedder type the dataset can supply, and raises
    :class:`AutoFindUnavailable` when that leaves nothing to run.
    """
    if detector_name and detector_ids is not None:
        raise ValueError("Pass detector_name or detector_ids, not both")
    if not snap:
        raise AutoFindUnavailable("No medias loaded")
    media_type = next(iter(snap.values())).get("media_type", "audio")
    if detector_ids is not None:
        picked = {entry["name"]: entry for entry in _resolve_ids(detector_ids)}
        detectors, missing = _collect_for_media_type(list(picked), media_type, entries=picked)
        whose = "the selected detectors"
    else:
        names = _resolve_names(detector_name, media_type)
        detectors, missing = _collect_for_media_type(names, media_type)
        whose = "your AutoFind detectors"
    if not detectors:
        message = f"None of {whose} are for {media_type} datasets."
        if missing:
            message += f" Missing detector file(s) for: {', '.join(missing)}"
        raise AutoFindUnavailable(message)
    compatible = [trip for trip in detectors if dataset_supplies_detector_type(trip[1], snap)]
    if not compatible:
        raise AutoFindUnavailable(
            f"None of {whose} can score this dataset: it has no embedder of the kind they were built with."
        )
    return AutoFindPlan(media_type=media_type, detectors=compatible, missing=missing)


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

#: Where a detector's slice of a background run's bar is split (#5101): its cold
#: train fills the first part as its labels resolve, the calibration passes (the
#: final head's, then each fold model's, each over every media) the next, and
#: its own scoring pass the rest.  Rough shares of the wall clock; the ETA is
#: measured off the bar's actual pace, so it does not lean on them.
_TRAIN_END = 0.3
_CALIBRATE_END = 0.8


class _DetectorProgress:
    """One detector's part of a :class:`RunProgress`.

    Its methods are the sinks the detector's phases report to, in order: the
    cold train (:meth:`train`), every scoring pass the train and the detector
    make (:meth:`scoring_pass`), the start of the detector's own pass
    (:meth:`begin_scoring`), and its end (:meth:`finish`).
    """

    def __init__(self, run: RunProgress) -> None:
        self._run = run
        self.phase = "train"
        self.message = ""
        self.current = 0
        self.total = 0
        self._passes = 0

    def fraction(self) -> float:
        """How far through its slice of the bar this detector is, in ``[0, 1]``."""
        within = self.current / self.total if self.total > 0 else 0.0
        if self.phase == "done":
            return 1.0
        if self.phase == "score":
            return _CALIBRATE_END + (1.0 - _CALIBRATE_END) * within
        if self.phase == "calibrate":
            # How many passes a train makes depends on its labels (none for a
            # cached head, fewer folds on few votes), so the expected count
            # caps the slice rather than promising it; scoring takes over at
            # the slice's end whatever was left.
            done = max(self._passes - 1 + within, 0.0) / self._run.expected_passes
            return _TRAIN_END + (_CALIBRATE_END - _TRAIN_END) * min(done, 1.0)
        return _TRAIN_END * within

    def train(self, _status: str, message: str = "", current: int = 0, total: int = 0, **_kwargs: Any) -> None:
        """The cold train's sink (:func:`resolve_or_train_detector`'s *on_progress*): its label count."""
        with self._run.lock:
            if self.phase != "train":
                return
            if total > 0 and current >= total:
                # The last label is in; the head and its folds are fitted next,
                # which has no count of its own.
                self.phase = "calibrate"
                current = total = 0
            self.message, self.current, self.total = message, current, total
            self._run.publish()

    def scoring_pass(self, done: int, total: int) -> None:
        """The :func:`~vtscore.detectors.training.scoring_progress` sink: one pass over every media."""
        with self._run.lock:
            if self.phase == "train":
                self.phase = "calibrate"
            if self.phase == "calibrate":
                if done == 0:
                    self._passes += 1
                self.message = "Calibrating the threshold…"
            elif self.phase == "score":
                self.message = "Scoring every item…"
            else:
                return
            self.current, self.total = done, total
            self._run.publish()

    def begin_scoring(self) -> None:
        """The head is in hand: the passes from here on are the detector's own."""
        with self._run.lock:
            self.phase = "score"
            self.message, self.current, self.total = "Scoring every item…", 0, 0
            self._run.publish()

    def finish(self) -> None:
        """The detector is scored, or failed, or was cancelled: its slice is full."""
        with self._run.lock:
            self.phase = "done"
            self._run.publish()


class RunProgress:
    """A background run's bar, merged from its detectors' progress (#5101).

    The bar is the mean of the detectors' :meth:`_DetectorProgress.fraction`,
    so it moves while a detector trains and calibrates, not only as each one
    finishes.  The count beside it is what the first unfinished detector is
    doing - its labels while they resolve, then the media of the scoring pass
    it is on - so the line names a real count rather than one blended across
    detectors running at once.
    """

    def __init__(self, tracker: Any, n_detectors: int, message: str) -> None:
        from vtscore.state import get_calibrate_count  # noqa: PLC0415

        self.lock = threading.Lock()
        self._tracker = tracker
        self._message = message
        # A cold train scores the dataset with its final head, then once per
        # calibration fold model.
        self.expected_passes = get_calibrate_count() + 1
        self._detectors = [_DetectorProgress(self) for _ in range(max(n_detectors, 1))]
        with self.lock:
            self.publish()

    def detector(self, index: int) -> _DetectorProgress:
        """The sinks for the *index*-th detector of the run's plan."""
        return self._detectors[index]

    def publish(self) -> None:
        """Push the merged bar to the task row.  Called with :attr:`lock` held."""
        overall = sum(d.fraction() for d in self._detectors) / len(self._detectors)
        shown = next((d for d in self._detectors if d.phase != "done"), self._detectors[-1])
        # One step, paced by ``within``: the tracker publishes the merged
        # fraction as ``overall`` (kept monotonic, with its ETA) while
        # ``current``/``total`` stay the shown detector's real count.
        self._tracker.update(
            "loading",
            shown.message or self._message,
            shown.current,
            shown.total,
            step=1,
            total_steps=1,
            within=overall,
        )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_detector(
    name: str,
    det_data: dict,
    reg_entry: dict | None,
    media_type: str,
    snap: dict,
    rows: ScoringRows,
    *,
    check_cancelled: Callable[[], None] = find_progress.check_cancelled,
    on_progress: Callable[..., None] | None = None,
    on_scoring: Callable[[], None] | None = None,
    use_loaded_context: bool = True,
) -> tuple[str, dict] | None:
    """Train (or reuse) one detector and score every media in *snap*.

    *rows* is the :class:`~vtscore.detectors.training.ScoringRows` stack for
    this detector's score space, built once per run and shared by every
    detector that resolves to the same embedder.  Scoring goes through
    :func:`~vtscore.detectors.training.score_rows_with_model` - the app's one
    definition of what a head scores a media at - so a patch head is pooled
    over its media's rows exactly as ``/api/find-label`` does (issue #3544).
    *on_scoring* fires once the head is in hand, just before that pass, so a
    caller can tell it from the passes the train made on the way.

    Returns ``None`` when the detector could not be trained or scoring failed
    (logged), so one broken detector does not sink the run.
    """
    from vtscore.detectors.training import score_rows_with_model  # noqa: PLC0415
    from vtsearch.routes._media_response import media_info_for_response  # noqa: PLC0415

    # Poll BEFORE the catch-all try: CancelledError subclasses Exception, and
    # a cancel must propagate to the caller (via future.result()), not be
    # swallowed as a failed detector.
    check_cancelled()

    try:
        detector_id = reg_entry["id"] if reg_entry else name
        trained: list = []
        mlp, threshold, _diag = resolve_or_train_detector(
            detector_id,
            det_data,
            media_type,
            snap,
            progress_step=1,
            progress_total_steps=1,
            on_progress=on_progress,
            use_loaded_context=use_loaded_context,
            ctx_sink=trained,
        )
        if mlp is None:
            return None
        det_ctx = trained[0] if trained else None
        balance = _line_state(name, det_ctx)
        beta, lines = _balance_lines(det_ctx, threshold)

        from vtscore.detectors.query_head import query_head_embedder  # noqa: PLC0415

        query_space = query_head_embedder(mlp)
        if query_space:
            # A typed query's head scores in the text space, not the run's shared
            # score-space rows (#4758).
            from vtscore.detectors.training import scoring_rows_for_snap  # noqa: PLC0415

            rows = scoring_rows_for_snap(snap, query_space)
        if on_scoring is not None:
            on_scoring()
        scores, _best_row = score_rows_with_model(mlp, rows)

        positive_hits = []
        negative_hits = []
        for cid, score in zip(rows.ids, scores, strict=True):
            clip_info = media_info_for_response(snap[cid])
            clip_info["score"] = round(score, 4)
            if score >= threshold:
                positive_hits.append(clip_info)
            else:
                negative_hits.append(clip_info)

        positive_hits.sort(key=lambda x: x["score"], reverse=True)
        negative_hits.sort(key=lambda x: x["score"], reverse=True)

        from vtscore.datasets.labelset import LabelSet  # noqa: PLC0415
        from vtscore.detectors.label_quota import served_quota  # noqa: PLC0415

        return name, {
            "detector_name": name,
            "threshold": round(threshold, 4),
            # The balance's state on that cut: unchecked, headless (#4247,
            # #4272, #4413).
            "balance": balance,
            # The balance the cut was drawn at, and the cut at each of the
            # Threshold's presets, so the Find Results dialog can show what
            # the other notches would have kept without a retrain (#5540).
            "beta": beta,
            "lines": lines,
            # Which detector the labels gave: under the quota, the Goods'
            # centroid rather than a trained head (#4643), or a typed-query
            # detector's own query (#4758).
            "label_quota": served_quota(mlp, LabelSet.from_dict(det_data.get("labelset") or {})),
            "total_hits": len(positive_hits),
            "hits": positive_hits,
            "negative_hits": negative_hits,
        }
    except Exception:
        logger.exception("Auto-detect failed for detector %s", name)
        return None


def _balance_lines(det_ctx: Any, threshold: float) -> tuple[float | None, list[dict[str, float]]]:
    """*det_ctx*'s balance, and its cut at each Threshold preset (#5540): ``(beta, [{beta, threshold}, ...])``.

    Each preset's cut is :func:`~vtscore.state.core.recut_detector_threshold`'s,
    re-derived from the estimators the train cached, so nothing is retrained or
    re-scored: the scores the run already holds are split at another line.  The
    detector's own balance keeps *threshold*, the cut its hits were split at, so
    its notch reproduces the run exactly.  A cut the estimators cannot re-derive
    (no context to ask, a head whose line no balance moves, or a cut that is
    not a number) is *threshold* too: that notch keeps what the run kept.  Presets run from false positives
    to false negatives (beta 4, 1, 1/4), as the control lays them out.
    """
    from vtscore.state import detector_beta  # noqa: PLC0415
    from vtscore.state.core import recut_detector_threshold  # noqa: PLC0415
    from vtscore.training.thresholds import BALANCE_PRESETS, PRECISION_FLOOR_FALLBACK_INCLUSION  # noqa: PLC0415

    own = detector_beta(det_ctx) if det_ctx is not None else None
    lines: list[dict[str, float]] = []
    for preset in sorted(BALANCE_PRESETS, reverse=True):
        cut = None
        if det_ctx is not None and preset != own:
            cut = recut_detector_threshold(det_ctx, PRECISION_FLOOR_FALLBACK_INCLUSION, beta=preset)
        if cut is None or not math.isfinite(cut):
            cut = threshold
        lines.append({"beta": preset, "threshold": round(float(cut), 4)})
    return own, lines


def _line_state(name: str, det_ctx: Any) -> dict | None:
    """What the balance says about *name*'s cut in an AutoFind: unchecked, because nobody can vote.

    Rides with the cut (``balance``), read at the balance it was cut at: the
    detector's own (#4413, #4665).  A headless run cannot spot-check its line (#4272), so
    the cut exported is the balance's unchecked set, and the log line is the
    record that it was never checked.  ``None`` for a detector with no trained
    context to ask, or with no balance (a library caller's choice; the app
    always sets one).
    """
    from vtscore.state import detector_beta  # noqa: PLC0415
    from vtscore.state.core import detector_balance_state  # noqa: PLC0415
    from vtscore.training.thresholds import BALANCE_UNCHECKED, aim_words  # noqa: PLC0415

    if det_ctx is None:
        return None
    balance = detector_balance_state(det_ctx, detector_beta(det_ctx))
    if balance is not None and balance["status"] == BALANCE_UNCHECKED:
        logger.info(
            "Auto-detect: detector %s exports its top %d unchecked (%s); nobody is here to check it",
            name,
            balance["count"],
            aim_words(balance),
        )
    return balance


def score_autofind(
    plan: AutoFindPlan,
    snap: dict,
    *,
    check_cancelled: Callable[[], None] = find_progress.check_cancelled,
    on_progress: Callable[..., None] | None = None,
    run_progress: RunProgress | None = None,
    use_loaded_context: bool = True,
) -> dict[str, Any]:
    """Score *snap* with every detector in *plan*; return the auto-detect results dict.

    *snap* must be the medias of the dataset the calling thread resolves as
    active (the request's dataset, or the one a background run pinned): the row
    stacks built here are cached on that context, and a cache keyed on a media
    id set is only safe to reuse for the dataset it was built from.

    Detectors run in a small thread pool.  *check_cancelled* is polled by every
    worker before it trains and again as each result is collected, and raises
    :class:`CancelledError` out of this function; *on_progress* is forwarded to each cold train (see
    :func:`~vtscore.detectors.model_loading.resolve_or_train_detector`).  A
    *run_progress* takes each detector's progress instead - its train, every
    scoring pass it makes, and its finish - and merges them into one bar.  The
    returned dict is the ``POST /api/auto-detect`` body without
    ``auto_export``.
    """
    from vtscore.detectors.training import scoring_progress, scoring_rows_for_snap  # noqa: PLC0415
    from vtscore.embedding.binding import keying_embedder_for_type  # noqa: PLC0415
    from vtscore.state.core import get_active_context  # noqa: PLC0415
    from vtscore.state.current_user import get_current_user, thread_user  # noqa: PLC0415

    # Each detector scores in the concrete embedder of its locked type, so build
    # one row stack per distinct embedder the detectors call for (collapsing to
    # a single shared stack on the common single-embedder dataset, where every
    # type resolves to the same name).  A legacy/typeless detector falls back to
    # the dataset score precedence, matching resolve_or_train_detector's
    # cold-train space.
    default_score = get_active_context().routed_embedder("score")
    det_embedders: dict[str, str | None] = {}
    for dname, ddata, _entry in plan.detectors:
        keyed = keying_embedder_for_type(detector_type(ddata), snap)
        det_embedders[dname] = keyed or default_score

    # These are ``scoring_rows_for_snap`` rows - the app's single definition of
    # what a detector scores a media at - not an image-level matrix: the heads
    # ``resolve_or_train_detector`` returns are the app's own labelset-trained
    # ones, which are MaxPatch heads on a patch dataset (issue #3544).  On such
    # a dataset the build is the region matrix cached on the active dataset
    # context, so one stack per space costs nothing the first vote of a session
    # would not have paid anyway.
    row_stacks: dict[str | None, ScoringRows] = {}
    for emb in set(det_embedders.values()):
        row_stacks[emb] = scoring_rows_for_snap(snap, emb)

    # Size the worker cap off the biggest stack actually built.  The cap counts
    # *rows*, not media: a patch stack is H*W+1 rows per media and that is what
    # each worker's forward pass allocates.  ``row_stacks`` is never empty:
    # ``plan_autofind`` refuses a plan with no detectors.
    cap_rows = max(int(r.matrix.shape[0]) for r in row_stacks.values())
    cap_dim = max(int(r.matrix.shape[1]) if r.matrix.ndim > 1 else 0 for r in row_stacks.values())
    worker_cap = cap_workers_by_memory(
        cap_rows,
        cap_dim,
        max_workers=min(len(plan.detectors), 8),
    )

    # Pool threads start with no user, so a cold train there would read the
    # default user's calibration settings; replay the caller's.
    user = get_current_user()

    def _score_as_caller(index: int, name: str, data: dict, entry: dict | None) -> tuple[str, dict] | None:
        progress = run_progress.detector(index) if run_progress is not None else None
        # The scoring hook is per thread, so each worker counts its own passes.
        with thread_user(user), scoring_progress(progress.scoring_pass if progress is not None else None):
            try:
                return score_detector(
                    name,
                    data,
                    entry,
                    plan.media_type,
                    snap,
                    row_stacks[det_embedders[name]],
                    check_cancelled=check_cancelled,
                    on_progress=progress.train if progress is not None else on_progress,
                    on_scoring=progress.begin_scoring if progress is not None else None,
                    use_loaded_context=use_loaded_context,
                )
            finally:
                if progress is not None:
                    progress.finish()

    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=worker_cap) as pool:
        futures = [
            pool.submit(_score_as_caller, index, name, data, entry)
            for index, (name, data, entry) in enumerate(plan.detectors)
        ]
        try:
            for future in futures:
                outcome = future.result()
                # Workers only poll on entry, so a cancel that lands while the
                # last detector trains would otherwise be ignored.
                check_cancelled()
                if outcome is not None:
                    name, result = outcome
                    results[name] = result
        except CancelledError:
            # Drop the queued workers (already-running ones finish their current
            # detector, the queued ones bail at their entry poll).
            for f in futures:
                f.cancel()
            raise

    if results:
        _check_training_domains(plan, results, check_cancelled)

        from vtsearch.achievements import record_find  # noqa: PLC0415

        # Each detector scored the medias in its own embedder's stack, so count
        # them per detector rather than multiplying one stack's media count out.
        record_find(sum(len(row_stacks[det_embedders[name]].ids) for name in results))

    return {
        "media_type": plan.media_type,
        "detectors_run": len(results),
        "results": results,
        "missing_detectors": plan.missing,
    }


def _check_training_domains(plan: AutoFindPlan, results: dict[str, dict], check_cancelled: Callable[[], None]) -> None:
    """Give each scored detector's result its training-domain overlap check (#5501).

    The same check Tune's warning runs (:func:`vtsearch.domain_overlap.training_domain_for`),
    against the dataset the detector was trained on: the loaded one holding most
    of its labels, or the one recorded on it, read from disk when it is not
    loaded.  It goes under ``training_domain``, so the Find Results dialog, the
    run's notice and the exported results can all warn when the dataset looks
    unlike that one.  The checks share one :class:`~vtsearch.domain_overlap.OverlapCache`,
    so detectors trained on the same dataset read its vectors once.  Must run
    where the scored dataset is the active one, as :func:`score_autofind` does.
    """
    from vtscore.state.core import get_active_context  # noqa: PLC0415
    from vtsearch.domain_overlap import OverlapCache, detector_training_domain  # noqa: PLC0415

    active_ctx = get_active_context()
    cache = OverlapCache()
    for name, data, _entry in plan.detectors:
        if name not in results:
            continue
        check_cancelled()
        results[name]["training_domain"] = detector_training_domain(data, active_ctx, cache=cache)


def domain_shifts(response: dict) -> list[dict[str, Any]]:
    """The detectors of an auto-detect *response* whose training-domain check says *likely domain shift*.

    One ``{detector_name, reference_dataset_name, frac_atypical, message}``
    each, in result order: what a background run's notice names (#5501).
    ``message`` is the warning's line, worded as Tune words it, so the
    browser's notice need not carry the wording itself.
    """
    from vtscore.coverage.domain_shift import domain_shift_line  # noqa: PLC0415

    shifts: list[dict[str, Any]] = []
    for name, result in (response.get("results") or {}).items():
        check = result.get("training_domain") or {}
        shift = check.get("domain_shift") or {}
        if not shift.get("shifted"):
            continue
        reference = check.get("reference_dataset_name") or check.get("reference_dataset_id", "")
        frac = float(shift.get("frac_atypical", 0.0))
        shifts.append(
            {
                "detector_name": result.get("detector_name") or name,
                "reference_dataset_name": reference,
                "frac_atypical": frac,
                "message": domain_shift_line(frac, reference, shifted=True),
            }
        )
    return shifts


def run_autofind_export(response: dict, *, on_demand: bool = False) -> dict | None:
    """Run the configured AutoFind results exporter on *response*.

    Returns ``None`` when no exporter is configured (the common case) or the
    user has paused it (``autofind_export_enabled`` off, #5170), or a status
    dict ``{exporter, exporter_display_name, success, message?, error?}``
    otherwise. ``exporter_display_name`` is what the browser shows the user
    (#5463); it falls back to the name when the exporter is not registered.
    Export failures are reported in the status block rather than raised: the
    scored results are valuable on their own, so a misconfigured exporter must
    not sink the whole run.

    *on_demand* is the Find Results dialog's AutoFind tab asking for the export
    by hand (#5584, :func:`export_run_now`): the pause holds back what finished
    runs send on their own, not a test the user presses the button for, so it
    is not consulted.
    """
    from vtsearch.settings import (  # noqa: PLC0415
        get_autofind_export_enabled,
        get_autofind_exporter,
        get_autofind_exporter_field_values,
    )

    exporter_name = get_autofind_exporter()
    if not exporter_name or (not on_demand and not get_autofind_export_enabled()):
        return None

    from vtscore.exporters import get_exporter  # noqa: PLC0415

    exporter = get_exporter(exporter_name)
    if exporter is None:
        return {
            "exporter": exporter_name,
            "exporter_display_name": exporter_name,
            "success": False,
            "error": f"Unknown exporter '{exporter_name}'",
        }
    names = {"exporter": exporter_name, "exporter_display_name": exporter.display_name}

    if "find_results" not in exporter.supported_payloads:
        # A saved AutoFind choice can outlive the exporter's capabilities (a
        # plugin narrowed, or a labelset-only exporter picked before the
        # pickers filtered). Report it rather than handing it a shape it can't
        # read and mailing an empty summary.
        supported = ", ".join(sorted(exporter.supported_payloads)) or "nothing"
        return {
            **names,
            "success": False,
            "error": f"{exporter.display_name} cannot export find results (it supports: {supported})",
        }

    field_values = dict(get_autofind_exporter_field_values().get(exporter_name, {}))
    try:
        from vtscore.plugins.normalize import normalize_field_values  # noqa: PLC0415

        normalize_field_values(exporter, field_values)
        outcome = exporter.export_find_results(response, field_values) or {}
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller, never raised
        logger.exception("AutoFind export via %s failed", exporter_name)
        return {**names, "success": False, "error": str(exc)}

    status = {**names, "success": True, "message": outcome.get("message", "Export complete.")}
    for key, value in outcome.items():
        if key != "message":
            status[key] = value

    # An `open_url` reaches the browser, so it gets the same scheme allowlist
    # `POST /api/exporters/export` applies - a plugin must not be able to push
    # a `javascript:` URL to the frontend from here either. Unlike that route
    # this one drops the bad URL instead of failing: the export already
    # happened, and the scored results must survive a cosmetic field.
    if status.get("open_url") is not None:
        from vtscore.security.url_validation import validate_browser_url  # noqa: PLC0415

        try:
            status["open_url"] = validate_browser_url(str(status["open_url"]))
        except ValueError as exc:
            logger.error("AutoFind exporter %r returned an unusable open_url: %s", exporter_name, exc)
            del status["open_url"]
            status["message"] = f"{status['message']} (the exporter returned an unusable URL, so nothing will open)"
    return status


# ---------------------------------------------------------------------------
# Background runs
# ---------------------------------------------------------------------------

_runs_lock = threading.Lock()
_runs: OrderedDict[str, dict[str, Any]] = OrderedDict()


def _hit_count(record: dict[str, Any]) -> int:
    return sum(len(r.get("hits", [])) + len(r.get("negative_hits", [])) for r in record.get("results", {}).values())


def _keep_run(run_id: str, record: dict[str, Any]) -> None:
    """Keep *record* for the results dialog, evicting the oldest runs past the caps."""
    with _runs_lock:
        _runs[run_id] = record
        _runs.move_to_end(run_id)
        total = sum(_hit_count(r) for r in _runs.values())
        while len(_runs) > 1 and (len(_runs) > MAX_KEPT_RUNS or total > MAX_KEPT_HITS):
            _, evicted = _runs.popitem(last=False)
            total -= _hit_count(evicted)


def get_autofind_run(run_id: str, user: str) -> dict[str, Any] | None:
    """The kept results of background run *run_id*, if *user* started it.

    ``None`` for an unknown run, one that has aged out of the
    :data:`MAX_KEPT_RUNS` window, and another user's run alike, so a caller
    cannot tell which it was.
    """
    with _runs_lock:
        record = _runs.get(run_id)
    if record is None or record.get("owner") != user:
        return None
    return record


def run_good_ids(record: dict[str, Any]) -> list[int]:
    """The media ids a Browse of *record*'s Good results lays out, once each.

    Every detector's ``hits``, merged: a media two detectors both called Good is
    one item on the map.  This must name the same set as the frontend's
    ``runBrowseIds`` with **Good** picked, or a prepared layout
    (:func:`prep_run_browse`) is not the one its Browse button asks for.
    """
    ids: set[int] = set()
    for result in (record.get("results") or {}).values():
        for hit in result.get("hits") or []:
            cid = hit.get("id")
            if isinstance(cid, int) and not isinstance(cid, bool):
                ids.add(cid)
    return sorted(ids)


def prep_run_browse(run_id: str, user: str) -> dict[str, Any] | None:
    """Start laying out run *run_id*'s Good results for Browse, if the server is idle (#4683).

    Called while the Find Results dialog is open, so that pressing its Browse
    button finds the map already built, or part-way there, instead of waiting
    on a whole fit.  The map is the one that button builds (the run's Good
    results, on the run's dataset), so nothing changes for a user who never
    presses it but a subset layout held in memory.

    ``None`` for a run *user* cannot see (as :func:`get_autofind_run`).
    Otherwise :func:`vtscore.projection.service.prep_subset_layout`'s answer:
    ``ready``, ``building``, or ``busy`` while other work is in flight (ask
    again later), or ``skipped`` with a ``reason`` when there is nothing to
    prepare - the dataset is no longer loaded, or the run found nothing Good.
    """
    from vtscore.projection import service  # noqa: PLC0415
    from vtscore.state.core import get_context  # noqa: PLC0415

    record = get_autofind_run(run_id, user)
    if record is None:
        return None
    ctx = get_context(record.get("dataset_id") or "")
    if ctx is None:
        return {"status": "skipped", "reason": "The run's dataset is not loaded."}
    ids = run_good_ids(record)
    if not ids:
        return {"status": "skipped", "reason": "The run found no Good results."}
    try:
        return service.prep_subset_layout(ctx, ids)
    except ValueError as exc:
        # NothingToProject and the matrix builder's own refusals: Browse would
        # meet the same, and its own build will say so when it is pressed.
        return {"status": "skipped", "reason": str(exc)}


#: The keys of a kept run that make up the ``POST /api/auto-detect`` body the
#: exporter saw when the run finished; the rest of the record (who ran it,
#: when, on what) is the dialog's, not the exporter's.
RUN_RESPONSE_KEYS = ("media_type", "detectors_run", "results", "missing_detectors")


def export_run_now(run_id: str, user: str) -> dict[str, Any] | None:
    """Send kept run *run_id*'s results through the AutoFind exporter, as a finished AutoFind's are (#5584).

    The Find Results dialog's AutoFind tab: a way to try the exporter set up
    on the Settings AutoFind tab without importing another dataset, and the
    way to send a Find's results there (a Find sends none itself, #5848).  The
    payload is the run's own ``POST /api/auto-detect`` body (every detector's
    Good at the run's own cut, whatever the dialog lists), so what goes out is
    what a finished AutoFind sends.  The pause (``autofind_export_enabled``) is not
    consulted: it holds back runs, not a button the user pressed.

    ``None`` for a run *user* cannot see (as :func:`get_autofind_run`).
    Raises :class:`AutoFindUnavailable` (409) when no exporter is set up, and
    otherwise returns the same status block a finished run records as its
    ``auto_export``, failures included.
    """
    record = get_autofind_run(run_id, user)
    if record is None:
        return None
    response = {key: record[key] for key in RUN_RESPONSE_KEYS if key in record}
    status = run_autofind_export(response, on_demand=True)
    if status is None:
        raise AutoFindUnavailable("No results exporter is set up for AutoFind (Settings › AutoFind).", status=409)
    return status


def clear_autofind_runs() -> None:
    """Forget every kept run.  For test isolation."""
    with _runs_lock:
        _runs.clear()


def _open_run_task(ctx: DatasetContext, trigger: str, media_type: str) -> tuple[str, dict[str, Any], Any]:
    """Register a background run's ``loading-tasks`` row; return ``(run_id, block, tracker)``.

    The row is keyed to the dataset (``dataset_id``) so it renders on the
    dataset's Dashboard row, and carries the ``autofind`` *block* naming the run,
    its owner and *trigger*.
    """
    from vtscore.state.current_user import get_current_user  # noqa: PLC0415

    run_id = f"{TASK_PREFIX}{uuid4().hex[:8]}"
    dataset_name = ctx.dataset_display_name or ctx.dataset_id
    block: dict[str, Any] = {
        "run_id": run_id,
        "owner": get_current_user(),
        "trigger": trigger,
        "dataset_id": ctx.dataset_id,
        "dataset_name": dataset_name,
    }
    tracker = loading_tasks.create_task(
        run_id,
        f"{run_label(trigger)}: {dataset_name}",
        dataset_id=ctx.dataset_id,
        media_type=media_type,
        extra_fields={"autofind": block},
    )
    return run_id, block, tracker


def _report_skipped_run(ctx: DatasetContext, trigger: str, reason: str) -> str:
    """Record that an AutoFind had nothing to run, as a row that finishes at once.

    Its ``autofind`` block carries ``skipped`` (the reason), which the owner's
    browser shows as a notice.  Riding the task row rather than a notification
    keeps it to the user whose import it was: notifications reach every client.
    """
    media_type = ctx.medias[next(iter(ctx.medias))].get("media_type", "") if ctx.medias else ""
    run_id, block, tracker = _open_run_task(ctx, trigger, media_type)
    tracker.update("idle", f"AutoFind skipped: {reason}", 0, 0, autofind={**block, "skipped": reason})
    loading_tasks.mark_finished(run_id)
    return run_id


def _dataset_snapshot(ctx: DatasetContext) -> dict:
    """A shallow copy of *ctx*'s medias, taken under the state lock.

    Read off the context object rather than through ``snapshot_medias()``:
    inside a request the active context is the request's own dataset, which is
    not necessarily *ctx*.
    """
    from vtscore.state.core import _state_lock  # noqa: PLC0415

    with _state_lock:
        return dict(ctx.medias)


def start_autofind_task(ctx: DatasetContext, *, trigger: str, detector_ids: list[str] | None = None) -> str:
    """Start a background AutoFind of the current user's detectors on *ctx*.

    The run is a task on the ``loading-tasks`` channel keyed to the dataset
    (``dataset_id``), carrying an ``autofind`` block that names the run, its
    owner and *trigger* (one of :data:`TRIGGERS`) and, once finished, the
    summary counts.  The worker pins *ctx* as its dataset context and never
    touches a loaded detector's live context (the run is not the dataset the
    user is working in); cancelling the task stops it at the next detector.

    The detectors are the user's AutoFind list, or the registry ids in
    *detector_ids* when given (see :func:`plan_autofind`).  Raises
    :class:`AutoFindUnavailable` when none of them applies to the dataset.
    Returns the task id, which is also the run id :func:`get_autofind_run`
    answers to.
    """
    from vtscore.state.core import thread_dataset_context  # noqa: PLC0415
    from vtsearch.runtime.context_threads import spawn  # noqa: PLC0415

    if trigger not in TRIGGERS:
        raise ValueError(f"Unknown AutoFind trigger {trigger!r}; expected one of {TRIGGERS}")

    snap = _dataset_snapshot(ctx)
    plan = plan_autofind(snap, detector_ids=detector_ids)

    run_id, block, tracker = _open_run_task(ctx, trigger, plan.media_type)
    dataset_id = block["dataset_id"]
    n_detectors = len(plan.detectors)
    # Picked detectors may be drafts, so they are not called AutoFind ones.
    noun = "AutoFind detector" if detector_ids is None else "detector"
    progress = RunProgress(tracker, n_detectors, f"Running {n_detectors} {noun}{'s' if n_detectors != 1 else ''}…")

    def run() -> None:
        try:
            with thread_dataset_context(ctx):
                response = score_autofind(
                    plan,
                    snap,
                    check_cancelled=tracker.check_cancelled,
                    run_progress=progress,
                    use_loaded_context=False,
                )
                # A Find is the user looking, not the unattended path: it sends
                # nothing until they ask for it in Find Results (#5848).
                auto_export = None if trigger == "find" else run_autofind_export(response)
            if auto_export is not None:
                response["auto_export"] = auto_export
            _keep_run(
                run_id,
                {
                    **block,
                    "created_at": time.time(),
                    **response,
                },
            )
            total_hits = sum(r.get("total_hits", 0) for r in response["results"].values())
            summary = {
                **block,
                "detectors_run": response["detectors_run"],
                "total_hits": total_hits,
                "missing_detectors": response["missing_detectors"],
                "auto_export": auto_export,
                # The notice names them: AutoFind opens nothing on its own (#5501).
                "domain_shifts": domain_shifts(response),
            }
            tracker.update(
                "idle",
                f"{run_label(trigger)} found {total_hits} hit{'s' if total_hits != 1 else ''}",
                n_detectors,
                n_detectors,
                autofind=summary,
            )
        except CancelledError:
            tracker.update("idle", "", 0, 0, error="Cancelled")
        except Exception as exc:  # noqa: BLE001 - reported on the task, never raised off a daemon thread
            logger.exception("AutoFind on dataset %s failed", dataset_id)
            tracker.update("idle", "", 0, 0, error=str(exc) or repr(exc) or "AutoFind failed")
        finally:
            loading_tasks.mark_finished(run_id)

    # Registered before the thread starts; see ``LoadingTasksTracker.set_worker``.
    worker = spawn(run, name=f"autofind-{run_id[len(TASK_PREFIX) :]}", start=False)
    loading_tasks.set_worker(run_id, worker)
    worker.start()
    return run_id


# ---------------------------------------------------------------------------
# Import integration
# ---------------------------------------------------------------------------


def _parse_flag(raw: Any) -> bool | None:
    """``True`` / ``False`` for a submitted flag, ``None`` when it was not sent."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if not text:
        return None
    return text in ("1", "true", "yes", "on")


def _autofind_after_import(ctx: DatasetContext) -> None:
    """The load pipeline's ``post_load`` hook: start AutoFind on the new dataset.

    A user with no AutoFind detectors at all has nothing to be told, so that
    starts nothing and says nothing.  One whose detectors merely don't apply to
    this dataset (another media type, or an embedder type it lacks) asked for a
    run and gets none, so the skip is reported to them with its reason
    (:func:`_report_skipped_run`).
    """
    from vtsearch.settings import get_autofind_detectors  # noqa: PLC0415

    try:
        start_autofind_task(ctx, trigger="import")
    except AutoFindUnavailable as exc:
        if get_autofind_detectors():
            _report_skipped_run(ctx, "import", exc.message)


def import_post_load(raw_flag: Any) -> Callable[[DatasetContext], None] | None:
    """Resolve an import request's AutoFind choice into a load ``post_load`` hook.

    *raw_flag* is the request's ``autofind`` value.  When it was sent, it is
    remembered as the user's ``autofind_on_import`` setting - that is what the
    Add Dataset dialog's checkbox starts from next time - and decides this
    import.  When it was not (an API client that doesn't know the flag), the
    remembered setting decides.  Returns ``None`` when AutoFind should not run.
    """
    from vtsearch import settings  # noqa: PLC0415

    choice = _parse_flag(raw_flag)
    if choice is None:
        choice = settings.get_autofind_on_import()
    elif choice != settings.get_autofind_on_import():
        settings.set_autofind_on_import(choice)
    return _autofind_after_import if choice else None
