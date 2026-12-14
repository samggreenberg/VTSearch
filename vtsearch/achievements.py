"""Achievement system: persistent per-user milestone tracking.

State lives in the current user's per-user settings file under the
``achievement_state`` key, so milestones are isolated per user and
round-trip through that user's settings sync source like every other
per-user setting.

Votes are the exception to writing straight through.  A user labelling by
hand votes several times a second, and a full settings write (file lock,
re-read, fsync, settings-source push) per click is far more than an
approximate milestone is worth (#5792).  So :func:`record_vote` only folds
its credits into a per-user buffer held in memory, :func:`get_full_state`
reads through that buffer, and :func:`flush_pending_votes` writes it in one
``mutate_user`` at most :data:`FLUSH_INTERVAL_SECONDS` after the first
buffered vote, and again at exit.  A crash loses at most that window.

Categories and their tier thresholds are declared statically in
:data:`ACHIEVEMENTS`.  Counters are incremented from hook points across the
codebase (vote toggle, dataset load completion, label import, find).  The UI
polls :func:`get_full_state` to render the Achievements tab and to discover
newly-unlocked tiers.

Two independent server-side watermarks track how far the user has been
notified, so a one-time toast and a persistent notification dot don't have
to share state:

- ``toasted`` drives ``pending_toasts``: the milestones whose toast hasn't
  fired yet.  The client pops a toast for each, then advances the watermark
  via :func:`mark_toasted`, so the toast fires exactly once per real unlock
  and never replays on the next app start.
- ``announced`` drives ``pending_announcements``: the milestones the user
  hasn't yet seen in the Achievements panel.  This is what lights the
  notification dot.  It clears only when the user opens the panel, which ACKs
  each announcement via :func:`acknowledge`.

The dot therefore stays lit until the user actually looks at the panel, while
the toast is a fire-once affair independent of whether they ever open it.
"""

from __future__ import annotations

import atexit
import copy
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from vtsearch.achievements_catalog import (
    ACHIEVEMENTS,
    DOCS,
    EXCLUDED_DATASET_IMPORTERS,
    HOURS_OF_DAY,
    MEDIA_TYPES,
    STREAK_GAP_SECONDS,
    TIER_NAMES,
    _ACH_BY_ID,
    _DOC_BY_ID,
    _DOC_HASHES,
    _hash_phrase,
)
from vtsearch.auth import get_current_user, thread_user
from vtsearch.settings import mutate_user, snapshot_user


#: The static catalog is re-exported so callers — routes, tests, the shim —
#: keep reaching these names through ``vtsearch.achievements``; the split into
#: :mod:`vtsearch.achievements_catalog` is internal.
__all__ = [
    "ACHIEVEMENTS",
    "DOCS",
    "EXCLUDED_DATASET_IMPORTERS",
    "FLUSH_INTERVAL_SECONDS",
    "HOURS_OF_DAY",
    "MEDIA_TYPES",
    "STREAK_GAP_SECONDS",
    "TIER_NAMES",
    "acknowledge",
    "flush_pending_votes",
    "get_full_state",
    "mark_toasted",
    "record_dataset_load",
    "record_detector_import",
    "record_doc_phrase",
    "record_find",
    "record_vote",
    "wipe_state",
]

logger = logging.getLogger(__name__)


def _ensure_state(settings: dict[str, Any]) -> dict[str, Any]:
    """Return the mutable ``achievement_state`` sub-dict inside *settings*.

    Initializes missing keys in place so callers don't have to. Call it
    from inside a ``mutate_user`` mutator, so the mutations are written back
    to disk under the cross-process settings lock, or on a private copy that
    is only read (as :func:`get_full_state` does).
    """
    state = settings.get("achievement_state")
    if not isinstance(state, dict):
        state = {}
        settings["achievement_state"] = state
    counters = state.setdefault("counters", {})
    announced = state.setdefault("announced", {})
    toasted = state.setdefault("toasted", {})
    state.setdefault("trained_detector_ids", [])
    state.setdefault("imported_detector_ids", [])
    state.setdefault("days_seen", [])
    state.setdefault("media_types_seen", [])
    state.setdefault("hours_seen", [])
    state.setdefault("docs_read_ids", [])
    if not isinstance(state.get("last_vote_ts"), (int, float)):
        state["last_vote_ts"] = 0.0
    if not isinstance(state.get("current_streak"), int):
        state["current_streak"] = 0
    for a in ACHIEVEMENTS:
        cid = a["id"]
        if cid not in counters or not isinstance(counters[cid], int):
            counters[cid] = 0
        if cid not in announced or not isinstance(announced[cid], int):
            announced[cid] = -1
        if cid not in toasted or not isinstance(toasted[cid], int):
            toasted[cid] = -1
    return state


def _current_tier_idx(category_id: str, counter: int) -> int:
    """Highest tier index (0..3) reached by *counter*, or -1 for none."""
    tiers = _ACH_BY_ID[category_id]["tiers"]
    idx = -1
    for i, threshold in enumerate(tiers):
        if counter >= threshold:
            idx = i
    return idx


# ---------------------------------------------------------------------------
# Event recording
# ---------------------------------------------------------------------------


def _is_disabled() -> bool:
    """Return True when the current user opted out of achievement tracking.

    Recording hooks become no-ops and :func:`get_full_state` returns a
    zeroed shell when this is set. The check resolves the per-user
    setting on every call, so toggling the flag takes effect immediately
    without restarting the process.
    """
    try:
        from vtsearch.settings import get_enable_achievements

        return not bool(get_enable_achievements())
    except Exception:
        return False


def wipe_state() -> None:
    """Clear the current user's stored ``achievement_state`` entirely.

    Called from the settings route when ``enable_achievements`` flips
    from True to False so the counters reset to zero (and stay there
    while the feature remains off). Idempotent: running it on an
    already-empty state is a no-op write.  The user's buffered vote credits
    go too, so none lands after the wipe.
    """
    _take_pending(get_current_user())

    def _apply(cache: dict[str, Any]) -> None:
        cache.pop("achievement_state", None)

    mutate_user(_apply)


def _user_tz_offset_minutes() -> int:
    """Minutes to subtract from UTC to reach the voter's local wall-clock time.

    Read from the ``X-Timezone-Offset`` request header, which the frontend
    sets to the browser's ``Date.prototype.getTimezoneOffset()`` value (the
    difference, in minutes, between UTC and local time: positive west of UTC,
    negative east of it).  Subtracting it from a UTC instant yields the user's
    local wall clock, so the "Around the Clock" hours and "Your Days are
    Numbered" days bucket by the time the user actually saw on their screen.

    Returns 0 (i.e. UTC) when there is no request context or header — CLI
    runs, background threads, and tests all fall back to UTC.
    """
    try:
        from flask import request

        raw = request.headers.get("X-Timezone-Offset")
    except RuntimeError:
        # No Flask request context (CLI mode, background thread, etc.)
        return 0
    if raw is None:
        return 0
    try:
        offset = int(raw)
    except (TypeError, ValueError):
        return 0
    # Clamp to the real-world range (UTC-14 .. UTC+14) so a malformed or
    # hostile header can't shove buckets into nonsense values.
    return max(-14 * 60, min(14 * 60, offset))


def record_vote(
    detector_id: str = "",
    media_type: str = "",
    *,
    now: float | None = None,
    tz_offset_minutes: int | None = None,
    count_streak: bool = True,
) -> None:
    """Record one user vote and credit every vote-driven achievement.

    Credits ``votes_cast`` always, ``detectors_trained`` on a detector's first
    vote, ``media_types_touched`` on a media type's first vote, ``days_active``
    on the first vote of each local calendar day, ``hours_voted`` on the first
    vote within each local hour-of-day bucket, and (when *count_streak* is set)
    updates the ``vote_streak`` watermark (longest run of consecutive votes
    with gaps ≤ 10 minutes).

    The credits land in the current user's in-memory buffer, not the settings
    file: :func:`get_full_state` sees them at once, and
    :func:`flush_pending_votes` writes them within
    :data:`FLUSH_INTERVAL_SECONDS`.  No file I/O happens on the caller's
    thread, which matters because the vote paths call this while holding the
    vote-state lock.

    Days and hours bucket by the voter's local wall-clock time, resolved from
    the request's timezone offset (see :func:`_user_tz_offset_minutes`), so the
    milestones reflect the clock the user actually saw rather than UTC.

    Args:
        detector_id: ID of the detector the vote belongs to.  Empty string
            (no active detector) skips the training credit.
        media_type: Canonical media type id (``"audio"``/``"image"``/etc.)
            for the item being voted on.  Empty string skips the
            ``media_types_touched`` credit.
        now: Override the current unix timestamp (seconds since epoch); only
            used by tests.  Default uses :func:`time.time`.
        tz_offset_minutes: Override the local-time offset (UTC minus local, in
            minutes) instead of reading it from the request header; only used
            by tests.  Default resolves :func:`_user_tz_offset_minutes`.
        count_streak: When True (the default), this vote participates in the
            Marathoner ``vote_streak`` watermark.  Bulk / non-individual vote
            paths (Verified Good/Bad on a hand-selected set, fill-from-sort,
            label import) pass False: they still credit every other vote
            achievement, but a batch of N items must not manufacture an
            N-long "consecutive individual votes" streak, and they leave the
            running streak (and its ``last_vote_ts`` clock) untouched so a real
            hand-clicked run on either side of them stays intact.
    """
    if _is_disabled():
        return
    ts = time.time() if now is None else float(now)
    offset = _user_tz_offset_minutes() if tz_offset_minutes is None else int(tz_offset_minutes)
    local_dt = datetime.fromtimestamp(ts, tz=timezone.utc) - timedelta(minutes=offset)

    vote = _PendingVotes(votes=1, days={local_dt.strftime("%Y-%m-%d"): None}, hours={local_dt.hour: None})
    if detector_id:
        vote.detector_ids[detector_id] = None
    if media_type:
        vote.media_types[media_type] = None
    if count_streak:
        vote.streak = _StreakRun.single(ts)
    _buffer_votes(get_current_user(), vote)


# ---------------------------------------------------------------------------
# The vote buffer (#5792)
# ---------------------------------------------------------------------------

#: The longest a buffered vote credit waits before :func:`flush_pending_votes`
#: writes it to the settings file.  It bounds what a crash can lose and how
#: stale another process's (or the settings source's) copy can be.  It is not
#: what the user sees: :func:`get_full_state` reads through the buffer.
FLUSH_INTERVAL_SECONDS = 5.0


def _continues(prev_ts: float, ts: float) -> bool:
    """Whether a hand-click at *ts* extends a streak whose last click was at *prev_ts*.

    ``prev_ts <= 0`` means no click yet, which starts a new streak.
    """
    return prev_ts > 0.0 and (ts - prev_ts) <= STREAK_GAP_SECONDS


@dataclass
class _StreakRun:
    """The Marathoner streak over a span of buffered hand-clicks, in a form that composes.

    Folding clicks into the stored ``current_streak`` / ``last_vote_ts`` one
    at a time needs the stored state at hand, which a buffer does not have.
    This summary keeps exactly what the fold needs from either end of the
    span, so two adjacent spans combine with :meth:`then` and the buffered
    span is applied to the stored state in one step, with the same result as
    folding the clicks in order.
    """

    first_ts: float
    last_ts: float
    #: Length of the run that starts at ``first_ts``.
    head: int
    #: Length of the run that ends at ``last_ts``.
    tail: int
    #: Longest run inside the span.
    best: int
    #: No gap inside the span breaks the run (so ``head == tail == best``).
    unbroken: bool

    @classmethod
    def single(cls, ts: float) -> _StreakRun:
        return cls(first_ts=ts, last_ts=ts, head=1, tail=1, best=1, unbroken=True)

    @classmethod
    def stored(cls, state: dict[str, Any]) -> _StreakRun:
        """The stored streak as the span that precedes the buffer.

        Only its trailing end matters to what follows it, so ``head`` is
        unused and the span is never ``unbroken``.
        """
        last_ts = float(state.get("last_vote_ts") or 0.0)
        current = int(state.get("current_streak") or 0)
        best = int(state["counters"].get("vote_streak") or 0)
        return cls(first_ts=last_ts, last_ts=last_ts, head=0, tail=current, best=best, unbroken=False)

    def then(self, later: _StreakRun) -> _StreakRun:
        """The span made of this one followed by *later*."""
        joins = _continues(self.last_ts, later.first_ts)
        return _StreakRun(
            first_ts=self.first_ts,
            last_ts=later.last_ts,
            head=self.head + later.head if self.unbroken and joins else self.head,
            tail=self.tail + later.tail if later.unbroken and joins else later.tail,
            best=max(self.best, later.best, self.tail + later.head if joins else 0),
            unbroken=self.unbroken and joins and later.unbroken,
        )


@dataclass
class _PendingVotes:
    """One user's vote credits not yet written to their settings file.

    The membership fields are dicts used as insertion-ordered sets, so a
    vote's check is O(1) and the stored lists keep first-seen order.  Its
    size is bounded by the distinct detectors, media types, days and hours
    voted in, not by the number of votes.
    """

    votes: int = 0
    detector_ids: dict[str, None] = field(default_factory=dict)
    media_types: dict[str, None] = field(default_factory=dict)
    days: dict[str, None] = field(default_factory=dict)
    hours: dict[int, None] = field(default_factory=dict)
    #: The hand-clicks' streak span; ``None`` when every vote was a bulk one.
    streak: _StreakRun | None = None

    def absorb(self, later: _PendingVotes) -> None:
        """Add *later*'s credits, which happened after this buffer's, in place."""
        self.votes += later.votes
        self.detector_ids.update(later.detector_ids)
        self.media_types.update(later.media_types)
        self.days.update(later.days)
        self.hours.update(later.hours)
        if later.streak is not None:
            self.streak = later.streak if self.streak is None else self.streak.then(later.streak)


def _add_unseen(seen: list[Any], items: dict[Any, None]) -> int:
    """Append the *items* not already in *seen*; return how many were new."""
    known = set(seen)
    fresh = [item for item in items if item not in known]
    seen.extend(fresh)
    return len(fresh)


def _apply_pending(state: dict[str, Any], pending: _PendingVotes) -> None:
    """Apply *pending*'s credits to an ``achievement_state`` dict in place.

    The one place a vote changes the stored state: the flush runs it inside
    ``mutate_user``, and :func:`get_full_state` runs it on a copy.
    """
    counters = state["counters"]
    counters["votes_cast"] += pending.votes
    counters["detectors_trained"] += _add_unseen(state["trained_detector_ids"], pending.detector_ids)
    counters["media_types_touched"] += _add_unseen(state["media_types_seen"], pending.media_types)
    counters["days_active"] += _add_unseen(state["days_seen"], pending.days)
    counters["hours_voted"] += _add_unseen(state["hours_seen"], pending.hours)
    # The Marathoner streak measures sustained *individual* hand-clicking, so
    # bulk votes carry no span: they neither advance nor reset the running
    # streak, and they leave ``last_vote_ts`` alone so the gap is always
    # measured between two real hand-clicks.
    if pending.streak is not None:
        run = _StreakRun.stored(state).then(pending.streak)
        state["current_streak"] = run.tail
        state["last_vote_ts"] = run.last_ts
        counters["vote_streak"] = max(int(counters["vote_streak"]), run.best)


_pending_lock = threading.Lock()
#: Buffered vote credits, by username.  Guarded by ``_pending_lock``, which
#: is never held while taking another lock, so the vote paths (which hold
#: the vote-state lock) can buffer without joining any lock order.
_pending: dict[str, _PendingVotes] = {}
#: The scheduled flush, or ``None`` when none is due.
_flush_timer: threading.Timer | None = None


def _buffer_votes(username: str, votes: _PendingVotes) -> None:
    """Add *votes* to *username*'s buffer and make sure a flush is scheduled."""
    with _pending_lock:
        buffered = _pending.get(username)
        if buffered is None:
            _pending[username] = votes
        else:
            buffered.absorb(votes)
        _schedule_flush_locked()


def _schedule_flush_locked() -> None:
    """Start the flush timer unless one is already due.  Caller holds ``_pending_lock``."""
    global _flush_timer
    if _flush_timer is None:
        _flush_timer = threading.Timer(FLUSH_INTERVAL_SECONDS, _flush_on_timer)
        _flush_timer.name = "achievement-flush"
        _flush_timer.daemon = True
        _flush_timer.start()


def _take_pending(username: str | None = None) -> dict[str, _PendingVotes]:
    """Remove and return the buffered credits: *username*'s, or every user's."""
    with _pending_lock:
        if username is None:
            taken = dict(_pending)
            _pending.clear()
            return taken
        votes = _pending.pop(username, None)
        return {} if votes is None else {username: votes}


def _peek_pending(username: str) -> _PendingVotes | None:
    """A copy of *username*'s buffered credits, left in place."""
    with _pending_lock:
        votes = _pending.get(username)
        return None if votes is None else copy.deepcopy(votes)


def _flush_on_timer() -> None:
    global _flush_timer
    # Clear the slot before taking the buffer: a vote buffered after this
    # point schedules a fresh timer, so none is ever left waiting for a flush
    # that has already taken what it was going to take.
    with _pending_lock:
        if _flush_timer is threading.current_thread():
            _flush_timer = None
    flush_pending_votes()


def flush_pending_votes() -> None:
    """Write every user's buffered vote credits to their settings files now.

    Runs from the flush timer and at exit; tests call it to read the file.
    Each user's credits go in one ``mutate_user``, applied to the file as it
    stands under the cross-process lock, so credits from another process or
    a settings-source pull in between are added to rather than overwritten.
    Credits whose write fails go back in the buffer for the next flush.

    Call it off the request path: each write runs as its buffer's user via
    :func:`~vtsearch.auth.thread_user`, which a Flask request's own user
    would override.
    """
    for username, votes in _take_pending().items():
        _write_pending(username, votes)


def _write_pending(username: str, votes: _PendingVotes) -> None:
    def _apply(cache: dict[str, Any]) -> None:
        # Opting out wipes the state (and this buffer) after setting the flag;
        # a flush that had already taken the buffer must not bring it back.
        if cache.get("enable_achievements") is False:
            return
        _apply_pending(_ensure_state(cache), votes)

    try:
        with thread_user(username):
            mutate_user(_apply)
    except Exception:
        logger.warning(
            "Could not write %d buffered achievement vote(s) for %r; retrying on the next flush",
            votes.votes,
            username,
            exc_info=True,
        )
        with _pending_lock:
            newer = _pending.get(username)
            if newer is not None:
                votes.absorb(newer)
            _pending[username] = votes
            _schedule_flush_locked()


def discard_pending_votes_for_tests() -> None:
    """Drop every buffered credit and stop the flush timer (tests only).

    The timer and the buffer are process-wide, so a vote one test buffers
    would otherwise land in the next test's settings directory, or, after the
    last test, in the real one at exit.
    """
    global _flush_timer
    with _pending_lock:
        _pending.clear()
        timer, _flush_timer = _flush_timer, None
    if timer is not None:
        timer.cancel()
        if timer is not threading.current_thread():
            timer.join()


atexit.register(flush_pending_votes)


def record_dataset_load(importer_name: str) -> None:
    """Record one dataset load (skipping demos/synthetic)."""
    if _is_disabled():
        return
    if importer_name in EXCLUDED_DATASET_IMPORTERS:
        return

    def _apply(cache: dict[str, Any]) -> None:
        state = _ensure_state(cache)
        state["counters"]["datasets_loaded"] += 1

    mutate_user(_apply)


def record_detector_import(detector_id: str) -> None:
    """Record one detector receiving imported labels.  Dedupes by detector_id."""
    if _is_disabled():
        return
    if not detector_id:
        return

    def _apply(cache: dict[str, Any]) -> None:
        state = _ensure_state(cache)
        imported = state["imported_detector_ids"]
        if detector_id in imported:
            return
        imported.append(detector_id)
        state["counters"]["detectors_imported"] += 1

    mutate_user(_apply)


def record_find(n_scored: int) -> None:
    """Record *n_scored* media items processed by a Find operation."""
    if _is_disabled():
        return
    if n_scored <= 0:
        return

    def _apply(cache: dict[str, Any]) -> None:
        state = _ensure_state(cache)
        state["counters"]["find_media"] += int(n_scored)

    mutate_user(_apply)


def record_doc_phrase(phrase: str) -> dict[str, Any]:
    """Check a user-submitted phrase against every doc and credit on match.

    The match is case-insensitive and whitespace-normalised. Anything that
    survives :func:`_normalize_phrase` and SHA-256-hashes to a registered doc
    counts.  A phrase that matches a doc already in ``docs_read_ids`` is
    reported as ``already_read`` (idempotent, no double-credit).

    Returns a result dict with:

    - ``matched`` (bool): whether the phrase corresponds to a known doc.
    - ``doc_id`` / ``doc_name`` (str | None): identifying the matched doc.
    - ``already_read`` (bool): True when the doc was previously credited.
    """
    if _is_disabled():
        return {"matched": False, "doc_id": None, "doc_name": None, "already_read": False}
    h = _hash_phrase(phrase)
    matched_id: str | None = None
    for doc_id, doc_hash in _DOC_HASHES.items():
        if h == doc_hash:
            matched_id = doc_id
            break

    if matched_id is None:
        return {"matched": False, "doc_id": None, "doc_name": None, "already_read": False}

    doc = _DOC_BY_ID[matched_id]
    already_read = False

    def _apply(cache: dict[str, Any]) -> None:
        nonlocal already_read
        state = _ensure_state(cache)
        read_ids = state["docs_read_ids"]
        if matched_id in read_ids:
            already_read = True
            return
        read_ids.append(matched_id)
        state["counters"]["docs_read"] = len(read_ids)

    mutate_user(_apply)

    return {
        "matched": True,
        "doc_id": matched_id,
        "doc_name": doc["name"],
        "already_read": already_read,
    }


# ---------------------------------------------------------------------------
# Read-only API
# ---------------------------------------------------------------------------


def get_full_state() -> dict[str, Any]:
    """Return the achievement state shaped for the frontend.

    The shape is::

        {
            "tier_names": ["Bronze", "Silver", "Gold", "Platinum"],
            "achievements": [
                {
                    "id": "...",
                    "name": "...",
                    "description": "...",
                    "icon": "...",
                    "tiers": [..., ..., ..., ...],
                    "counter": <int>,
                    "tier_idx": <int, -1 = locked>,
                    "next_threshold": <int | null>,
                },
                ...
            ],
            "pending_announcements": [
                {
                    "id": "...",
                    "name": "...",
                    "icon": "...",
                    "tier_idx": <int>,
                    "tier_name": "Bronze" | ...,
                    "threshold": <int>,
                },
                ...
            ],
            "pending_toasts": [ <same shape as pending_announcements>, ... ],
            "docs": [{"id", "name", "path", "read"}, ...],
            "media_types": [{"id", "name", "seen"}, ...],
            "hours": [{"hour": <0..23>, "seen": <bool>}, ...],
        }

    ``pending_announcements`` lights the notification dot (it clears only when
    the user opens the panel and ACKs via :func:`acknowledge`), while
    ``pending_toasts`` drives the one-time unlock toast (the client pops each,
    then advances the watermark via :func:`mark_toasted`).  The two are
    independent so the toast fires once without forcing the dot to clear.

    The ``media_types`` and ``hours`` arrays back the "Multi Media" and
    "Around the Clock" expandable panels: each entry's ``seen`` flag says
    whether the user has cast a vote in that media type / hour-of-day bucket.
    """
    # A user who opted out gets the same payload built from an empty state:
    # ``_ensure_state`` fills a fresh dict with zeroed counters and -1
    # watermarks, which :func:`_state_payload` renders as every category
    # locked, nothing pending, and nothing seen. Building the shell through
    # the same code path is what keeps the two branches from drifting.
    if _is_disabled():
        return _state_payload(_ensure_state({}))
    username = get_current_user()
    # The stored state is read before the buffer: a flush landing in between
    # then leaves its credits out of this one payload (the next refresh has
    # them), where the other order would count them twice and could pop a
    # toast for a tier not yet reached.  The deep copy keeps both
    # ``_ensure_state`` and the buffered credits out of the shared cache.
    state = _ensure_state({"achievement_state": copy.deepcopy(snapshot_user(username).get("achievement_state"))})
    pending = _peek_pending(username)
    if pending is not None:
        _apply_pending(state, pending)
    return _state_payload(state)


def _state_payload(state: dict[str, Any]) -> dict[str, Any]:
    """Render an ``achievement_state`` dict into the frontend payload.

    Pure: takes the state, walks the static catalog, and returns the shape
    documented on :func:`get_full_state`. Both the enabled and the opted-out
    branches go through here, so there is exactly one definition of the
    response shape.
    """
    achievements: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    toasts: list[dict[str, Any]] = []
    for a in ACHIEVEMENTS:
        cid = a["id"]
        counter = int(state["counters"].get(cid, 0))
        tier_idx = _current_tier_idx(cid, counter)
        announced_idx = int(state["announced"].get(cid, -1))
        toasted_idx = int(state["toasted"].get(cid, -1))
        next_threshold: int | None = a["tiers"][tier_idx + 1] if tier_idx + 1 < len(a["tiers"]) else None
        achievements.append(
            {
                "id": cid,
                "name": a["name"],
                "description": a["description"],
                "icon": a["icon"],
                "tiers": list(a["tiers"]),
                "counter": counter,
                "tier_idx": tier_idx,
                "next_threshold": next_threshold,
            }
        )

        def _milestone(i: int, _a: dict[str, Any] = a, _cid: str = cid) -> dict[str, Any]:
            return {
                "id": _cid,
                "name": _a["name"],
                "icon": _a["icon"],
                "tier_idx": i,
                "tier_name": TIER_NAMES[i],
                "threshold": _a["tiers"][i],
            }

        pending.extend(_milestone(i) for i in range(announced_idx + 1, tier_idx + 1))
        toasts.extend(_milestone(i) for i in range(toasted_idx + 1, tier_idx + 1))

    read_ids = set(state.get("docs_read_ids", []))
    seen_types = set(state.get("media_types_seen", []))
    seen_hours = set(state.get("hours_seen", []))
    return {
        "tier_names": list(TIER_NAMES),
        "achievements": achievements,
        "pending_announcements": pending,
        "pending_toasts": toasts,
        "docs": [{"id": d["id"], "name": d["name"], "path": d["path"], "read": d["id"] in read_ids} for d in DOCS],
        "media_types": [{"id": m["id"], "name": m["name"], "seen": m["id"] in seen_types} for m in MEDIA_TYPES],
        "hours": [{"hour": h, "seen": h in seen_hours} for h in HOURS_OF_DAY],
    }


def acknowledge(category_id: str, tier_idx: int) -> bool:
    """Mark a tier as announced (seen in the panel) so the dot clears.

    Opening the panel also implies the toast need never fire, so this advances
    the ``toasted`` watermark alongside ``announced`` (a tier the user has
    already read about in the panel shouldn't pop a toast later).

    Returns True if the announced index advanced, False otherwise.
    """
    if category_id not in _ACH_BY_ID:
        return False
    if tier_idx < 0 or tier_idx >= len(TIER_NAMES):
        return False

    advanced = False

    def _apply(cache: dict[str, Any]) -> None:
        nonlocal advanced
        state = _ensure_state(cache)
        if tier_idx > int(state["toasted"].get(category_id, -1)):
            state["toasted"][category_id] = tier_idx
        prev = int(state["announced"].get(category_id, -1))
        if tier_idx <= prev:
            return
        state["announced"][category_id] = tier_idx
        advanced = True

    mutate_user(_apply)
    return advanced


def mark_toasted(category_id: str, tier_idx: int) -> bool:
    """Mark a tier's unlock toast as shown so it isn't popped again.

    The client calls this right after rendering the toast.  Advancing the
    ``toasted`` watermark keeps the milestone out of future ``pending_toasts``
    lists, so the toast fires exactly once and never replays on app restart.
    Unlike :func:`acknowledge` it leaves ``announced`` untouched, so the
    notification dot stays lit until the user opens the panel.

    Returns True if the toasted index advanced, False otherwise.
    """
    if category_id not in _ACH_BY_ID:
        return False
    if tier_idx < 0 or tier_idx >= len(TIER_NAMES):
        return False

    advanced = False

    def _apply(cache: dict[str, Any]) -> None:
        nonlocal advanced
        state = _ensure_state(cache)
        prev = int(state["toasted"].get(category_id, -1))
        if tier_idx <= prev:
            return
        state["toasted"][category_id] = tier_idx
        advanced = True

    mutate_user(_apply)
    return advanced
