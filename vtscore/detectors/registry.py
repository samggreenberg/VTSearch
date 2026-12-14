"""Persistent detector registry.

Maintains a JSON manifest at ``data/detector_registry.json`` that tracks every
detector the user has created.  Each entry stores enough metadata to display
the detector in the dashboard grid.

Every entry is backed by a labelset file under ``data/detectors/``, named
after a slug of the detector name rather than the name itself (see
:func:`vtscore.detectors.store._slug`).
The head that scores the detector is trained on demand from the labelset and
lives only in RAM (see :class:`~vtsearch.state.DetectorContext`).

Multiple detectors can be *loaded* into memory simultaneously.  Which detector
the UI interacts with is determined per-request via the ``X-Detector-Id``
header.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

from vtscore.config import DATA_DIR
from vtscore.utils.io import atomic_write_json, file_lock
from vtscore.security.readers import ReadersUpdate

logger = logging.getLogger(__name__)

REGISTRY_PATH = DATA_DIR / "detector_registry.json"

#: ``sync_mode`` of an ordinary detector - and of an entry with no ``sync_mode``
#: key, which is every entry made before detector sharing.
SYNC_MODE_LOCAL = "local"
#: A received detector: a read-only mirror of a container someone else owns.
#: Its file changes only through a refresh (see
#: :func:`vtscore.detectors.store.allow_linked_write`).
SYNC_MODE_LINKED = "linked"
#: A detector forked from another (often a received one): ``local`` in every
#: rule, with ``forked_from`` provenance on the entry.
SYNC_MODE_FORKED = "forked"
#: Every legal ``sync_mode``.
SYNC_MODES = frozenset({SYNC_MODE_LOCAL, SYNC_MODE_LINKED, SYNC_MODE_FORKED})

#: The entry key holding a summary of the detector's label-vector cache, per
#: embedder: ``{embedder: {"expires_at": float | None, "entries": int}}``.
#: Absent while nothing is cached.  Written by
#: :mod:`vtscore.detectors.label_vector_cache`, never by hand.
VECTOR_CACHE_KEY = "vector_cache"

_T = TypeVar("_T")

# Guards the process-local state below: the ``_entries`` cache and the
# ``_loaded_ids`` / ``_loading_ids`` sets.  Cross-process durability of the
# on-disk manifest is handled by :func:`_read_modify_write` under a
# ``file_lock``; this lock only serialises threads within one process.
_lock = threading.RLock()

_entries: list[dict[str, Any]] | None = None
#: ``(mtime_ns, size)`` of the registry file the cache was filled from.
_entries_stamp: tuple[int, int] | None = None

# Set of detector IDs currently loaded in memory (each has a DetectorContext).
_loaded_ids: set[str] = set()

# Detector IDs whose background load is currently in flight.  Gates the
# ``.../load`` handler's check-then-act (the loaded flag is only set at the end
# of the loader, so two concurrent loads would otherwise both start).
_loading_ids: set[str] = set()


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _load() -> list[dict[str, Any]]:
    if REGISTRY_PATH.exists():
        try:
            text = REGISTRY_PATH.read_text(encoding="utf-8")
            data = json.loads(text)
            if isinstance(data, list):
                return data
        except Exception as exc:
            logger.warning("Failed to read detector registry: %s", exc)
    return []


def _save(entries: list[dict[str, Any]]) -> None:
    atomic_write_json(REGISTRY_PATH, entries)


def _manifest_stamp() -> tuple[int, int] | None:
    """Return ``(mtime_ns, size)`` for the registry file, or ``None`` if absent."""
    try:
        stat = REGISTRY_PATH.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _ensure_loaded() -> list[dict[str, Any]]:
    """Return the in-memory cache, re-reading it whenever disk has moved on.

    The dataset registry was fixed for this in #3167 and its twin here was not,
    so every *read* stayed blind to a write by anyone else. A detector could be
    unregistered on disk while ``GET /api/detectors/registry`` went on listing
    it until the process restarted -- which is what happened when six finished
    slates were cleared from a running app: the file said nine, that endpoint
    said fifteen, and ``GET /api/detectors`` (which reads the detector files
    rather than the registry) said nine, so two views of one dashboard
    disagreed.

    Mutations were never at risk -- :func:`_read_modify_write` re-reads under
    the lock before mutating -- so this is a read-path staleness, but a
    convincing one: the stale view is the one a person is looking at.

    A stat per read is cheap next to the JSON parse it usually skips, and the
    stamp makes the re-read happen exactly when the file has actually changed.
    """
    global _entries, _entries_stamp
    stamp = _manifest_stamp()
    if _entries is None or stamp != _entries_stamp:
        _entries = _load()
        _entries_stamp = stamp
    return _entries


def _read_modify_write(mutator: Callable[[list[dict[str, Any]]], _T]) -> _T:
    """Run *mutator* over a fresh-from-disk registry under a cross-process lock.

    Mirrors :func:`vtscore.datasets.registry._read_modify_write`.  Holding the
    ``file_lock`` while re-reading closes the multi-process read-modify-write
    race so a mutation merges into the current on-disk state instead of
    clobbering entries a sibling process committed since this process last read.
    ``_load`` starts from disk truth (not the possibly-stale cache); the result
    is always persisted and swapped into ``_entries``.
    """
    global _entries
    with file_lock(REGISTRY_PATH):
        entries = _load()
        result = mutator(entries)
        _save(entries)
        with _lock:
            _entries = entries
            # Stamp what we just wrote, so the next read does not re-parse it.
            global _entries_stamp
            _entries_stamp = _manifest_stamp()
    return result


def _read_modify_write_if_changed(mutator: Callable[[list[dict[str, Any]]], bool]) -> bool:
    """:func:`_read_modify_write` for a *mutator* that says whether it changed anything.

    The registry is saved only when it did, so a writer that usually finds its
    value already stored (an embedder stamped on every training cycle, a
    cache summary re-stated after each write) does not rewrite the file.
    Returns what *mutator* returned.
    """
    global _entries, _entries_stamp
    with file_lock(REGISTRY_PATH):
        entries = _load()
        changed = mutator(entries)
        if changed:
            _save(entries)
        with _lock:
            _entries = entries
            # Stamp what we just read or wrote, so the next read does not re-parse it.
            _entries_stamp = _manifest_stamp()
    return changed


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_detectors() -> list[dict[str, Any]]:
    """Return summary info for all registered detectors."""
    with _lock:
        return [dict(e) for e in _ensure_loaded()]


def get_detector(detector_id: str) -> dict[str, Any] | None:
    """Return a single registry entry by *detector_id*, or ``None``."""
    with _lock:
        for entry in _ensure_loaded():
            if entry["id"] == detector_id:
                return dict(entry)
    return None


def register_detector(
    *,
    name: str,
    media_type: str,
    num_training: int = 0,
    text_query: str = "",
    media_example: str = "",
    examples: list[dict[str, Any]] | None = None,
    created_by: str = "default",
    embedder: str = "",
    embedder_type: str = "",
    readers: list[str] | None = None,
    imported: dict[str, Any] | None = None,
    sync_mode: str | None = None,
    labelset_source: dict[str, Any] | None = None,
    forked_from: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add a new detector to the registry and persist.

    Args:
        name: Display name for the dashboard.  Also the key the on-disk
            labelset file is looked up by; the file itself is
            ``data/detectors/<slug-of-name>.json``.
        media_type: ``"audio"``, ``"image"``, ``"video"``, ``"text"``, etc.
        num_training: Number of training examples (label count).
        text_query: Text-sort query associated with the detector.
        media_example: Optional path to an example media file (the first
            media example; kept alongside ``examples`` for quick display).
        examples: Full seed-example list (``[{"type": "text"|"media",
            "value": ...}, ...]``), mirroring the detector JSON.  The label
            session reads it so Autopilot can sort by every media example.
        created_by: Username of the user who created this detector.
        embedder: Name of the embedder used for this detector's labels.
            Defaults to ``""`` for newly created detectors that haven't been
            trained yet; stamped automatically the first time training runs
            (see :func:`record_detector_embedder`).  Read by the smart
            preload predictor so the right model is warmed at startup
            instead of the media type's default.
        embedder_type: The detector's locked embedder *type* ("semantic" /
            "patch_semantic" / "structural"), resolved at create time.  Drives
            detector/dataset compatibility gating without loading the detector.
        imported: How the detector was imported, when a label importer created
            it: the record :func:`vtscore.detectors.import_record.build_import_record`
            builds (importer name, the fields it ran with, when).  ``None`` for
            a detector made any other way.
        sync_mode: :data:`SYNC_MODE_LINKED` for a received detector,
            :data:`SYNC_MODE_FORKED` for a fork; ``None`` or
            :data:`SYNC_MODE_LOCAL` stores no key (an absent ``sync_mode``
            reads as local).
        labelset_source: The detector's labelset-source binding, stored as
            given.  A sharing binding (one with a ``remote_ref``) names the
            container the detector mirrors or owns; see
            :func:`vtscore.labels.binding.sharing_binding`.
        forked_from: Where a fork came from (the detector it copied and, for
            a received one, its container); stored as given.

    Returns:
        The newly created entry dict.

    Raises:
        ValueError: *sync_mode* is not one of :data:`SYNC_MODES`.
    """
    import uuid

    if sync_mode is not None and sync_mode not in SYNC_MODES:
        raise ValueError(f"sync_mode must be one of {sorted(SYNC_MODES)}, not {sync_mode!r}")

    entry: dict[str, Any] = {
        "id": uuid.uuid4().hex,
        "name": name,
        "media_type": media_type,
        "num_training": num_training,
        "text_query": text_query,
        "media_example": media_example,
        "examples": list(examples) if examples else [],
        "created_by": created_by,
        "created_at": time.time(),
        "embedder": embedder,
        "embedder_type": embedder_type,
        # Access list (mirrors datasets): usernames allowed to see/load this
        # detector besides the creator. Empty = private to the creator;
        # ``["*"]`` = visible to everyone. See ``can_user_access_detector``.
        "readers": list(readers) if readers else [],
        "imported": dict(imported) if imported else None,
    }
    if sync_mode and sync_mode != SYNC_MODE_LOCAL:
        entry["sync_mode"] = sync_mode
    if labelset_source is not None:
        entry["labelset_source"] = dict(labelset_source)
    if forked_from is not None:
        entry["forked_from"] = dict(forked_from)
    _read_modify_write(lambda entries: entries.append(entry))
    return entry


def sync_mode_of(entry: dict[str, Any] | None) -> str:
    """The entry's ``sync_mode``: :data:`SYNC_MODE_LOCAL` when absent or not a known mode."""
    mode = (entry or {}).get("sync_mode")
    return mode if mode in SYNC_MODES else SYNC_MODE_LOCAL


def is_linked(entry: dict[str, Any] | None) -> bool:
    """Whether *entry* is a received, read-only detector (:data:`SYNC_MODE_LINKED`)."""
    return sync_mode_of(entry) == SYNC_MODE_LINKED


def detector_name_taken(name: str, *, own_path: Any = None, exclude_id: str = "") -> bool:
    """Whether *name* would collide with an existing detector.

    Two detectors collide as soon as their names resolve to the same labelset
    file: the file name is a slug (lowercased, punctuation stripped), so
    "My Cat" and "my cat" share one file, and whichever wrote last would
    destroy the other's labels.  Both halves are checked because either can
    outlive the other: the file on disk, and every registry entry's name.

    Args:
        name: The proposed detector name.
        own_path: The labelset path the caller already owns, if any; a name
            that resolves to it (a rename that only re-spells its own name)
            does not collide.
        exclude_id: A registry id to skip, so a rename does not collide with
            itself.
    """
    from vtscore.detectors.store import _detector_path  # noqa: PLC0415

    new_path = _detector_path(name)
    if own_path is not None and new_path == own_path:
        return False
    if new_path.exists():
        return True
    return any(
        entry.get("id") != exclude_id and _detector_path(entry.get("name", "")) == new_path
        for entry in list_detectors()
    )


def free_detector_name(base: str) -> str:
    """*base*, or ``"<base> (2)"``, ``"<base> (3)"``, ... - the first that :func:`detector_name_taken` allows.

    For a detector the server names itself (a received or forked copy): a
    collision is suffixed, never overwritten.
    """
    base = base.strip() or "Detector"
    if not detector_name_taken(base):
        return base
    n = 2
    while detector_name_taken(f"{base} ({n})"):
        n += 1
    return f"{base} ({n})"


def unregister_detector(detector_id: str) -> bool:
    """Remove a detector from the registry, and its label-vector cache. Returns ``True`` if found.

    The cache goes here rather than in the delete route so that every caller
    that removes a detector removes its vectors too (see
    :func:`vtscore.detectors.label_vector_cache.delete_cache`).  It goes after
    the entry, so a cache writer that takes the lock later finds the detector
    gone and writes nothing.
    """

    def mutate(entries: list[dict[str, Any]]) -> bool:
        for i, entry in enumerate(entries):
            if entry["id"] == detector_id:
                entries.pop(i)
                return True
        return False

    removed = _read_modify_write(mutate)
    with _lock:
        _loaded_ids.discard(detector_id)
    try:
        from vtscore.detectors.label_vector_cache import delete_cache  # noqa: PLC0415 - it imports this module

        delete_cache(detector_id)
    except Exception as exc:
        logger.warning("Failed to delete the label-vector cache of detector %s: %s", detector_id, exc)
    return removed


def rename_detector(detector_id: str, new_name: str) -> bool:
    """Rename a registered detector. Returns ``True`` on success."""

    def mutate(entries: list[dict[str, Any]]) -> bool:
        for entry in entries:
            if entry["id"] == detector_id:
                entry["name"] = new_name
                return True
        return False

    return _read_modify_write(mutate)


def update_detector(detector_id: str, **fields: Any) -> bool:
    """Update arbitrary fields on a registered detector."""

    def mutate(entries: list[dict[str, Any]]) -> bool:
        for entry in entries:
            if entry["id"] == detector_id:
                entry.update(fields)
                return True
        return False

    return _read_modify_write(mutate)


def update_sharing_binding(detector_id: str, remote_ref: str, **changes: Any) -> dict[str, Any] | None:
    """Merge *changes* into the entry's ``labelset_source`` binding while it still names *remote_ref*.

    For the sharing state the core records on a binding as work finishes - a
    push's ``sync_error`` and ``last_synced``, a refresh's ``integrity``.  The
    merge runs under the registry's read-modify-write, onto the binding as it
    is on disk *now*: a change made since the caller read the entry (a rename,
    another field of the binding) is kept, and a binding that was unshared or
    pointed at another container meanwhile is left alone rather than given
    back a stale ``remote_ref``.

    Returns:
        The binding as stored after the merge, or ``None`` when no entry has
        that id or its binding no longer names *remote_ref*.
    """

    def mutate(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
        for entry in entries:
            if entry["id"] != detector_id:
                continue
            binding = entry.get("labelset_source")
            if not isinstance(binding, dict) or binding.get("remote_ref") != remote_ref:
                return None
            merged = {**binding, **changes}
            entry["labelset_source"] = merged
            return dict(merged)
        return None

    return _read_modify_write(mutate)


def record_detector_training(
    detector_id: str,
    num_training: int,
    *,
    dataset_id: str = "",
    labeled_in_dataset: bool = True,
) -> bool:
    """Stamp a change to a detector's labels: how many, when, and from where.

    ``trained_on`` lists the ids of the datasets the detector holds labels
    from (#5142), so the Dashboard can tell the dataset a detector was trained
    on from one it has never seen without parsing the detector file.  A writer
    that composed its labels against one dataset passes its *dataset_id*: the
    id is added while the detector still holds labels there
    (*labeled_in_dataset*) and dropped once the last one is gone.  A writer
    that names no dataset (a label import) leaves the list as it is.

    Returns ``True`` if the detector was found.
    """
    now = time.time()

    def mutate(entries: list[dict[str, Any]]) -> bool:
        for entry in entries:
            if entry["id"] == detector_id:
                entry["num_training"] = num_training
                entry["last_trained_at"] = now
                if dataset_id:
                    trained_on = [d for d in entry.get("trained_on") or [] if d != dataset_id]
                    if labeled_in_dataset:
                        trained_on.append(dataset_id)
                    entry["trained_on"] = trained_on
                return True
        return False

    return _read_modify_write(mutate)


def record_detector_embedder(detector_id: str, embedder_name: str) -> None:
    """Persist the embedder a detector's labels are currently embedded with.

    Called from the training paths that stamp ``DetectorContext.embedder``
    so the smart preload predictor knows which model to warm on the next
    process start.  No-ops on empty inputs or unknown detector ids; swallows
    registry write failures because losing the optimization is preferable
    to crashing a training cycle.
    """
    if not detector_id or not embedder_name:
        return

    # An already-stamped embedder skips the disk write - this runs on every
    # training cycle.
    def mutate(entries: list[dict[str, Any]]) -> bool:
        for entry in entries:
            if entry["id"] == detector_id:
                if entry.get("embedder") != embedder_name:
                    entry["embedder"] = embedder_name
                    return True
                return False
        return False

    try:
        _read_modify_write_if_changed(mutate)
    except Exception as exc:
        logger.warning("Failed to persist embedder for detector %s: %s", detector_id, exc)


def record_vector_cache_summary(detector_id: str, summary: dict[str, dict[str, Any]]) -> bool:
    """Store *summary* as the entry's :data:`VECTOR_CACHE_KEY`; an empty one removes the key.

    Called by :mod:`vtscore.detectors.label_vector_cache` after each write,
    prune and delete, with the summary it read off disk, so a listing can show
    the cache without reading it.  The registry is rewritten only when the
    summary changed.  Returns whether it did; ``False`` for an unknown id.
    """

    def mutate(entries: list[dict[str, Any]]) -> bool:
        for entry in entries:
            if entry["id"] != detector_id:
                continue
            if (entry.get(VECTOR_CACHE_KEY) or {}) == summary:
                return False
            if summary:
                entry[VECTOR_CACHE_KEY] = {name: dict(info) for name, info in summary.items()}
            else:
                entry.pop(VECTOR_CACHE_KEY, None)
            return True
        return False

    return _read_modify_write_if_changed(mutate)


def find_by_name(name: str) -> dict[str, Any] | None:
    """Return the entry whose ``name`` matches, or ``None``."""
    with _lock:
        for entry in _ensure_loaded():
            if entry.get("name") == name:
                return dict(entry)
    return None


# ---------------------------------------------------------------------------
# Access control (mirrors vtscore.datasets.registry)
#
# Detectors are user-shared just like datasets: the creator always has access,
# plus anyone listed in ``readers`` (or everyone when ``readers`` contains the
# wildcard ``"*"``). Entries created before this feature have no ``readers``
# key; ``.get("readers", [])`` treats them as private to their creator.
# ---------------------------------------------------------------------------


def can_user_access_detector(detector_id: str, username: str) -> bool:
    """Return ``True`` if *username* may view/load the detector.

    Granted when the user is the creator, is listed in ``readers``, or
    ``readers`` contains the wildcard ``"*"``.
    """
    with _lock:
        for entry in _ensure_loaded():
            if entry["id"] == detector_id:
                if entry.get("created_by", "default") == username:
                    return True
                readers = entry.get("readers", [])
                return username in readers or "*" in readers
    return False


def is_detector_owner(detector_id: str, username: str) -> bool:
    """Return ``True`` if *username* is the creator of the detector."""
    with _lock:
        for entry in _ensure_loaded():
            if entry["id"] == detector_id:
                return entry.get("created_by", "default") == username
    return False


def list_detectors_for_user(username: str) -> list[dict[str, Any]]:
    """Return only detectors *username* is allowed to see.

    Visible when the user is the creator, is listed in ``readers``, or
    ``"*"`` is in ``readers``.
    """
    with _lock:
        result = []
        for entry in _ensure_loaded():
            creator = entry.get("created_by", "default")
            readers = entry.get("readers", [])
            if creator == username or username in readers or "*" in readers:
                result.append(dict(entry))
        return result


def update_detector_readers(detector_id: str, readers: list[str], requesting_user: str) -> ReadersUpdate:
    """Replace a detector's ``readers`` list. Only the creator may call this.

    Mirrors :func:`vtscore.datasets.registry.update_readers`: returns which
    case happened, so a caller never reads it out of a message.
    """

    def mutate(entries: list[dict[str, Any]]) -> ReadersUpdate:
        for entry in entries:
            if entry["id"] == detector_id:
                if entry.get("created_by", "default") != requesting_user:
                    return ReadersUpdate.NOT_CREATOR
                entry["readers"] = readers
                return ReadersUpdate.UPDATED
        return ReadersUpdate.NOT_FOUND

    return _read_modify_write(mutate)


def set_detector_readers(detector_id: str, readers: list[str], requesting_user: str) -> tuple[bool, str]:
    """Update a detector's ``readers`` list. Only the creator may call this.

    Returns ``(success, error_message)``: :func:`update_detector_readers`'s
    outcome, with :meth:`ReadersUpdate.message` as the message.  To act on
    why it failed, call :func:`update_detector_readers` instead of parsing
    the message.
    """
    outcome = update_detector_readers(detector_id, readers, requesting_user)
    return outcome is ReadersUpdate.UPDATED, outcome.message("detector")


def add_loaded_detector_id(detector_id: str) -> None:
    """Add *detector_id* to the set of loaded detectors (without changing active)."""
    with _lock:
        _loaded_ids.add(detector_id)


def remove_loaded_detector_id(detector_id: str) -> None:
    """Remove *detector_id* from the loaded set."""
    with _lock:
        _loaded_ids.discard(detector_id)


def is_detector_loaded(detector_id: str) -> bool:
    """Return ``True`` if *detector_id* is in the loaded set."""
    with _lock:
        return detector_id in _loaded_ids


def begin_detector_load(detector_id: str) -> str:
    """Atomically claim the right to load *detector_id*.

    Mirrors :func:`vtscore.datasets.registry.begin_load`.  Returns ``"loaded"``
    if the detector is already resident, ``"in_progress"`` if another loader is
    already running (attach to its task), or ``"reserved"`` if the caller won
    the race and must run the load then call :func:`end_detector_load`.
    """
    with _lock:
        if detector_id in _loaded_ids:
            return "loaded"
        if detector_id in _loading_ids:
            return "in_progress"
        _loading_ids.add(detector_id)
        return "reserved"


def end_detector_load(detector_id: str) -> None:
    """Release the load reservation taken by :func:`begin_detector_load`."""
    with _lock:
        _loading_ids.discard(detector_id)


def get_loaded_detector_ids() -> set[str]:
    """Return a copy of all loaded detector IDs."""
    with _lock:
        return set(_loaded_ids)


def is_find_mode() -> bool:
    """Return ``True`` if the active detector's votes are find/scoring output.

    Find mode is per-detector state (``DetectorContext.find_mode``), not a
    process global: a scoring pass on one detector must never block vote
    syncing on another, and switching to a different detector must not inherit
    the previous detector's find state.
    """
    from vtscore.state.core import _state_lock, get_active_detector_context

    with _state_lock:
        return get_active_detector_context().find_mode


def set_find_mode(enabled: bool = True) -> None:
    """Set or clear find mode on the active detector context.

    No-op when no real detector is active (the empty / request-missing
    sentinel contexts have no labelset to protect).
    """
    from vtscore.state.core import (
        _state_lock,
        get_active_detector_context,
        is_request_missing_detector_context,
    )

    with _state_lock:
        det_ctx = get_active_detector_context()
        # The request-missing sentinel carries a truthy placeholder id
        # ("__request_missing__"), so identify it explicitly rather than
        # leaning on ``detector_id`` truthiness (which only screens the
        # empty fallback context).
        if is_request_missing_detector_context(det_ctx):
            return
        if det_ctx.detector_id:
            det_ctx.find_mode = enabled


def reset_for_tests() -> None:
    """Reset the in-memory cache (for test isolation)."""
    global _entries, _entries_stamp
    with _lock:
        _entries = None
        _entries_stamp = None
        _loaded_ids.clear()
        _loading_ids.clear()
