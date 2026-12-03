"""Persistent dataset registry.

Maintains a JSON manifest at ``data/dataset_registry.json`` that tracks every
dataset the user has loaded.  Each entry stores enough metadata to display the
dataset in the dashboard grid and to re-load it from its saved ``.pkl`` file.

Multiple datasets may be *loaded* into memory simultaneously (each in its own
``DatasetContext``).  The registry tracks which datasets are loaded via
``_loaded_ids``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from vtscore.config import DATA_DIR
from vtscore.utils.io import atomic_write_json, file_lock
from vtscore.security.readers import ReadersUpdate

logger = logging.getLogger(__name__)

REGISTRY_PATH = DATA_DIR / "dataset_registry.json"


def get_saved_datasets_dir() -> Path:
    """Return the saved-datasets directory.

    Read with :func:`~vtscore.config.get_setting` rather than from
    ``vtsearch.settings`` directly so this module stays library-clean
    (see the Settings seam in ``../docs/architecture.md``).
    """
    from vtscore.config import get_setting  # noqa: PLC0415

    return get_setting("saved_datasets_dir")


#: The built-in *default* saved-datasets location: the same path
#: ``ServerSettings.saved_datasets_dir`` falls back to when nothing is
#: configured.  Being a module-level constant it is fixed at import and cannot
#: follow a directory the user has since pointed elsewhere in settings, so it
#: is the right value only for tests and tooling that bypass settings
#: entirely.  Everything that wants the directory actually in use must call
#: :func:`get_saved_datasets_dir`.  (Mirrors ``vtscore.detectors.store``'s
#: ``DETECTORS_DIR``, which stands in the same relation to
#: ``get_detectors_dir``.)
SAVED_DATASETS_DIR = DATA_DIR / "saved_datasets"

_T = TypeVar("_T")

# Guards the process-local state below: the ``_entries`` cache and the
# ``_loaded_ids`` / ``_loading_ids`` sets.  Cross-process durability of the
# on-disk manifest is handled separately by :func:`_read_modify_write` under a
# ``file_lock``; this lock only serialises threads within one process.
_lock = threading.RLock()

# In-memory cache - refreshed from disk on every mutation (see
# :func:`_read_modify_write`) and whenever the manifest on disk no longer
# matches the stamp the cache was built from (see :func:`_ensure_loaded`).
_entries: list[dict[str, Any]] | None = None

# ``(mtime_ns, size)`` of the manifest the cache was built from, or ``None``
# when the file did not exist.  Compared on every read so a write by another
# process is picked up immediately.
_entries_stamp: tuple[int, int] | None = None

# The set of dataset IDs that are currently loaded in memory.
_loaded_ids: set[str] = set()

# The set of dataset IDs whose background load is currently in flight.  Used
# to gate the ``.../load`` handler's check-then-act: without it two concurrent
# requests both pass the ``is_loaded`` check (the flag is only set at the *end*
# of the loader) and spawn twin loaders against the same id.
_loading_ids: set[str] = set()


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _load() -> list[dict[str, Any]]:
    """Read the registry from disk, returning an empty list on failure."""
    if REGISTRY_PATH.exists():
        try:
            text = REGISTRY_PATH.read_text(encoding="utf-8")
            data = json.loads(text)
            if isinstance(data, list):
                return data
        except Exception as exc:
            logger.warning("Failed to read dataset registry: %s", exc)
    return []


def _save(entries: list[dict[str, Any]]) -> None:
    """Write *entries* to disk atomically (per-writer unique temp name)."""
    atomic_write_json(REGISTRY_PATH, entries)


def _manifest_stamp() -> tuple[int, int] | None:
    """Return ``(mtime_ns, size)`` for the manifest, or ``None`` if absent."""
    try:
        stat = REGISTRY_PATH.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _ensure_loaded() -> list[dict[str, Any]]:
    """Return the in-memory cache, re-reading it whenever disk has moved on.

    The cache used to be filled once and thereafter refreshed only by this
    process's own mutations, which made every *read* blind to a write by
    anyone else — a CLI autodetect run against the same data dir (the very
    case :func:`_read_modify_write` takes a cross-process lock for), a second
    server, a hand-edited manifest.  A dataset could then sit on disk, fully
    registered, while ``GET /api/datasets/registry`` reported it did not exist
    until the process was restarted: the same "every signal says nothing
    happened" ambiguity as a progress channel that never terminates (#3167).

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

    Holding the ``file_lock`` while re-reading the manifest closes the
    multi-process read-modify-write race: a concurrent process (e.g. a CLI
    autodetect run against the same data dir) can't commit between our read and
    write, so a mutation always merges into the *current* on-disk state instead
    of clobbering entries a sibling registered.  ``_load`` is deliberately used
    (not the possibly-stale ``_entries`` cache) so we start from disk truth.

    *mutator* receives the fresh list, mutates it in place, and returns this
    call's result.  The list is always persisted and swapped into the in-memory
    cache, so the cache converges to disk truth on every mutation.
    """
    global _entries, _entries_stamp
    with file_lock(REGISTRY_PATH):
        entries = _load()
        result = mutator(entries)
        _save(entries)
        with _lock:
            _entries = entries
            _entries_stamp = _manifest_stamp()
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_datasets() -> list[dict[str, Any]]:
    """Return summary info for all registered datasets."""
    with _lock:
        return list(_ensure_loaded())


def get_dataset(dataset_id: str) -> dict[str, Any] | None:
    """Return a single registry entry by *dataset_id*, or ``None``."""
    with _lock:
        for entry in _ensure_loaded():
            if entry["id"] == dataset_id:
                return dict(entry)
    return None


def register_dataset(
    *,
    name: str,
    media_type: str,
    num_items: int,
    pkl_path: str,
    origin: str = "unknown",
    source: dict[str, Any] | None = None,
    num_dupes: int = 0,
    clipper: str = "",
    embedder: str = "",
    embedder_types: list[str] | None = None,
    bound_embedders: list[str] | None = None,
    created_by: str = "default",
    readers: list[str] | None = None,
    file_type_counts: dict[str, int] | None = None,
    ingest_started_at: float | None = None,
    expires_at: float | None = None,
    import_group: str | None = None,
    output_category: str = "",
    dropped_groups: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Add a new dataset to the registry and persist.

    Args:
        created_by: Username of the user who created this dataset.
        readers: List of usernames granted read access.  An empty list
            (the default) means only the creator can see the dataset.
            Include ``"*"`` to make it visible to all users.
        file_type_counts: Mapping of file extension to count.
        ingest_started_at: Unix timestamp when ingest began.
        expires_at: Unix timestamp when the dataset expires.  ``None``
            means the dataset never expires.
        import_group: Id shared by every dataset one multi-dataset import
            produced (minted once per run by
            :mod:`vtscore.datasets.load_multi`), so its siblings can be found
            from any one of them.  ``None`` for a single-dataset import.
            Informational: :func:`unregister_dataset` leaves siblings alone.
        output_category: The ``OutputSpec.category`` this dataset stands for
            within its import group (``"face"``, ``"document"``…), which can
            differ from *media_type* (a Document output holds rendered page
            *images*).  Empty for a single-dataset import.
        dropped_groups: The items the import left out because they ended up
            with no vector, grouped by reason: ``{"reason", "count",
            "items"}`` dicts, commonest first (see
            :func:`vtscore.datasets.stages.finalize._drop_none_embeddings_stage`).
            Stored with their total as ``num_dropped``, so the Stats window can
            list them after the import's toast is gone (#3798).

    Returns the newly created entry (with a generated ``id``).
    """
    import uuid

    # The concrete embedder *names* this dataset binds (a v3 trio dataset carries
    # several; a legacy dataset just its single primary).  Stored — names only,
    # never vectors — so the combine flow can detect per-type embedder conflicts
    # without loading each dataset.  Falls back to the single primary embedder.
    if bound_embedders is None:
        bound_embedders = [embedder] if embedder else []

    # The embedder *types* this dataset supplies (drives detector/dataset
    # compatibility gating without loading the dataset).  Callers that know the
    # full bound set pass it; otherwise classify the bound embedder names.
    if embedder_types is None:
        from vtscore.embedding.binding import dataset_supplied_types

        embedder_types = sorted(dataset_supplied_types(bound_embedders))

    now = time.time()
    entry: dict[str, Any] = {
        "id": uuid.uuid4().hex,
        "name": name,
        "media_type": media_type,
        "num_items": num_items,
        "num_dupes": num_dupes,
        "pkl_path": pkl_path,
        "origin": origin,
        "source": source,
        "clipper": clipper,
        "embedder": embedder,
        "embedder_types": embedder_types,
        "bound_embedders": bound_embedders,
        "created_by": created_by,
        "created_at": now,
        "readers": readers or [],
        "file_type_counts": file_type_counts or {},
        "ingest_started_at": ingest_started_at,
        "ingest_finished_at": now,
        "expires_at": expires_at,
        "import_group": import_group,
        "output_category": output_category,
        "num_dropped": sum(int(g["count"]) for g in dropped_groups or []),
        "dropped_groups": [dict(g) for g in dropped_groups or []],
    }
    _read_modify_write(lambda entries: entries.append(entry))

    # Warm the embedder this entry needs in the background so a subsequent load
    # is instant - this entry's alone, not every registered one's (#5747).
    # Idempotent: an already-loaded embedder is skipped inside the worker.
    try:
        from vtscore.embedding.loader import predict_embedder_for_entry, smart_preload_in_background

        smart_preload_in_background([predict_embedder_for_entry(entry)])
    except Exception:
        pass

    return entry


def unregister_dataset(dataset_id: str) -> bool:
    """Remove a dataset from the registry and delete its pkl file plus any sidecars.

    Every file in the pkl's directory sharing its stem (e.g. an mmap embedding
    sidecar, or the ``<stem>.blur.json`` blur overrides) is deleted alongside
    it: the stem is a random uuid
    (``ds_<uuid>``), so this can never collide with another dataset's files,
    and any current or future sidecar convention is swept without needing a
    separate registry field to track it.

    Returns ``True`` if the dataset was found and removed.
    """

    def mutate(entries: list[dict[str, Any]]) -> bool:
        from vtscore.datasets.blur_state import removing_blur_sidecar  # noqa: PLC0415

        for i, entry in enumerate(entries):
            if entry["id"] == dataset_id:
                pkl = Path(entry.get("pkl_path", ""))
                if pkl.is_file():
                    # The blur sidecar's writer queues off the request thread;
                    # holding it off here keeps a click made just before the
                    # delete from landing after it and leaving an orphan.
                    with removing_blur_sidecar(pkl):
                        for sibling in pkl.parent.glob(f"{pkl.stem}.*"):
                            sibling.unlink(missing_ok=True)
                entries.pop(i)
                return True
        return False

    removed = _read_modify_write(mutate)
    with _lock:
        _loaded_ids.discard(dataset_id)
    return removed


def rename_dataset(dataset_id: str, new_name: str) -> bool:
    """Rename a registered dataset. Returns ``True`` on success."""

    def mutate(entries: list[dict[str, Any]]) -> bool:
        for entry in entries:
            if entry["id"] == dataset_id:
                entry["name"] = new_name
                return True
        return False

    return _read_modify_write(mutate)


def update_dataset(dataset_id: str, **fields: Any) -> bool:
    """Update arbitrary fields on a registered dataset."""

    def mutate(entries: list[dict[str, Any]]) -> bool:
        for entry in entries:
            if entry["id"] == dataset_id:
                entry.update(fields)
                return True
        return False

    return _read_modify_write(mutate)


def get_loaded_ids() -> set[str]:
    """Return the set of all currently loaded (in-memory) dataset IDs."""
    with _lock:
        return set(_loaded_ids)


def add_loaded_id(dataset_id: str) -> None:
    """Mark *dataset_id* as loaded in memory (without making it active)."""
    with _lock:
        _loaded_ids.add(dataset_id)


def remove_loaded_id(dataset_id: str) -> None:
    """Remove *dataset_id* from the set of loaded datasets."""
    with _lock:
        _loaded_ids.discard(dataset_id)


def is_loaded(dataset_id: str) -> bool:
    """Return ``True`` if the dataset is currently loaded in memory."""
    with _lock:
        return dataset_id in _loaded_ids


def begin_load(dataset_id: str) -> str:
    """Atomically claim the right to load *dataset_id*.

    This closes the check-then-act race in the ``.../load`` handler: the
    decision to load and the reservation happen under a single lock, so two
    concurrent requests can't both start a loader.

    Returns:
        ``"loaded"`` – already resident in memory; the caller should no-op.
        ``"in_progress"`` – another loader is already running; the caller
            should attach to the existing task instead of spawning a twin.
        ``"reserved"`` – the caller won the race and must run the load, then
            call :func:`end_load` once it settles (success or failure).
    """
    with _lock:
        if dataset_id in _loaded_ids:
            return "loaded"
        if dataset_id in _loading_ids:
            return "in_progress"
        _loading_ids.add(dataset_id)
        return "reserved"


def end_load(dataset_id: str) -> None:
    """Release the load reservation taken by :func:`begin_load`."""
    with _lock:
        _loading_ids.discard(dataset_id)


def find_by_pkl_path(pkl_path: str) -> dict[str, Any] | None:
    """Return the entry whose ``pkl_path`` matches, or ``None``."""
    with _lock:
        for entry in _ensure_loaded():
            if entry.get("pkl_path") == pkl_path:
                return dict(entry)
    return None


def can_user_access(dataset_id: str, username: str) -> bool:
    """Return ``True`` if *username* may view/load the dataset.

    Access is granted when any of the following hold:

    * The user is the dataset creator (``created_by``).
    * The username appears in the ``readers`` list.
    * The ``readers`` list contains the wildcard ``"*"``.
    """
    with _lock:
        for entry in _ensure_loaded():
            if entry["id"] == dataset_id:
                if entry.get("created_by", "default") == username:
                    return True
                readers = entry.get("readers", [])
                return username in readers or "*" in readers
    return False


def is_owner(dataset_id: str, username: str) -> bool:
    """Return ``True`` if *username* is the creator of the dataset."""
    with _lock:
        for entry in _ensure_loaded():
            if entry["id"] == dataset_id:
                return entry.get("created_by", "default") == username
    return False


def list_datasets_for_user(username: str) -> list[dict[str, Any]]:
    """Return only datasets that *username* is allowed to see.

    A dataset is visible when the user is its creator, is listed in
    ``readers``, or ``"*"`` is in ``readers``.
    """
    with _lock:
        result = []
        for entry in _ensure_loaded():
            creator = entry.get("created_by", "default")
            readers = entry.get("readers", [])
            if creator == username or username in readers or "*" in readers:
                result.append(dict(entry))
        return result


def update_readers(dataset_id: str, readers: list[str], requesting_user: str) -> ReadersUpdate:
    """Replace the ``readers`` list.  Only the creator may call this.

    Returns which case happened, so a caller can tell an unknown id from a
    user who did not create the dataset without reading a message.
    """

    def mutate(entries: list[dict[str, Any]]) -> ReadersUpdate:
        for entry in entries:
            if entry["id"] == dataset_id:
                if entry.get("created_by", "default") != requesting_user:
                    return ReadersUpdate.NOT_CREATOR
                entry["readers"] = readers
                return ReadersUpdate.UPDATED
        return ReadersUpdate.NOT_FOUND

    return _read_modify_write(mutate)


def set_readers(dataset_id: str, readers: list[str], requesting_user: str) -> tuple[bool, str]:
    """Update the ``readers`` list.  Only the creator may call this.

    Returns ``(success, error_message)``: :func:`update_readers`'s outcome,
    with :meth:`ReadersUpdate.message` as the message.  To act on why it
    failed, call :func:`update_readers` instead of parsing the message.
    """
    outcome = update_readers(dataset_id, readers, requesting_user)
    return outcome is ReadersUpdate.UPDATED, outcome.message("dataset")


def reset_for_tests() -> None:
    """Reset the in-memory cache (for test isolation)."""
    global _entries, _entries_stamp
    with _lock:
        _entries = None
        _entries_stamp = None
        _loaded_ids.clear()
        _loading_ids.clear()
