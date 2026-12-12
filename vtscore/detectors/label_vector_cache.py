"""A detector's label vectors on disk, with age-off.

The one place vectors are written beside a detector.  The "No Persisted
Vectors or MLPs" rule in ``CLAUDE.md`` allows it as a narrow exception; the
conditions are listed there, and this module is what keeps them true:

- **A pure function of the labelset.**  An entry holds what resolving one
  labelset element in one named embedder produced: the training vector and the
  ``region_box`` it is final for, the score-row stack (patch detectors) and the
  local features (structural detectors).  No head, no threshold, no vector of
  a media that is not a label.
- **Validated on read.**  An entry is used only while its element id, embedder
  name and vector width match the live ones and its cache has not aged off.
  Anything else is deleted and reported as a miss.
- **Deleted with its detector.**  :func:`~vtscore.detectors.registry.unregister_detector`
  calls :func:`delete_cache`, and age-off deletes a cache on its date.
- **Losing it costs only time.**  Every entry can be re-derived from origins.
- **It never leaves the server.**  Nothing that exports or shares a detector
  reads this directory.

Layout, under the detectors directory::

    <detectors_dir>/vector_cache/<detector id>.lock
    <detectors_dir>/vector_cache/<detector id>/<embedder>/manifest.json
    <detectors_dir>/vector_cache/<detector id>/<embedder>/<element hash>.npz

The cache is keyed by the **registry detector id**, never the name slug the
labelset file uses, so renaming a detector moves nothing.  Each embedder has
its own directory and manifest (``created_at``, ``expires_at``, ``dim``), so
two embedders' caches age off independently.  An entry is one ``.npz`` file
per element, written atomically and read with ``allow_pickle=False``: there is
no pickle anywhere in the cache.  Every operation holds the detector's
cross-process :func:`~vtscore.utils.io.file_lock`.

``expires_at`` is stamped when an embedder's cache is first written: that time
plus the *max_age_days* the caller passes, or never when it is ``None``.  Later
writes and reads do not extend it, as a dataset's date is fixed when the
dataset is created.  The library takes the age as an argument because which
age-off applies is the host's setting, not the cache's.

Each write, prune and delete leaves a per-embedder summary (``expires_at`` and
the entry count) on the detector's registry entry, under
:data:`~vtscore.detectors.registry.VECTOR_CACHE_KEY`, so a listing can show
the cache without reading it.

The reasons for this shape are in ``vtscore/docs/packages/detectors.md``
(*Label-vector cache*).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import re
import shutil
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from vtscore.utils.io import atomic_write_bytes, atomic_write_json, file_lock

if TYPE_CHECKING:
    from vtscore.media.structural import StructuralFeatures

logger = logging.getLogger(__name__)

__all__ = [
    "CACHE_DIRNAME",
    "CachedLabelEntry",
    "cache_root",
    "cache_summary",
    "delete_cache",
    "delete_expired",
    "detector_cache_dir",
    "prune",
    "read_entries",
    "read_entry",
    "write_local_features",
    "write_score_rows",
    "write_vectors",
]

#: The directory under the detectors directory that holds every detector's cache.
CACHE_DIRNAME = "vector_cache"

#: The per-embedder manifest's file name.
MANIFEST_NAME = "manifest.json"

#: Bumped when the on-disk format changes; a manifest of another version is
#: deleted with its cache rather than read.
FORMAT_VERSION = 1

_ENTRY_SUFFIX = ".npz"

#: Registry ids are uuid hex.  Anything that could climb out of the cache
#: directory (a ``/``, a ``..``) is refused before it reaches a path.
_DETECTOR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

_UNSAFE_DIR_CHARS_RE = re.compile(r"[^A-Za-z0-9_.-]+")

# The keys of an entry's ``.npz``.
_K_ELEMENT_ID = "element_id"
_K_EMBEDDER = "embedder"
_K_VECTOR = "vector"
_K_REGION_BOX = "region_box"
_K_SCORE_ROWS = "score_rows"
_K_KEYPOINTS = "keypoints"
_K_DESCRIPTORS = "descriptors"
_VECTOR_PART = (_K_VECTOR, _K_REGION_BOX)
_LOCAL_FEATURES_PART = (_K_KEYPOINTS, _K_DESCRIPTORS)

_SECONDS_PER_DAY = 86400


@dataclass(frozen=True)
class CachedLabelEntry:
    """One labelset element's cached vectors in one embedder.

    Every array is returned exactly as it was written, dtype included, so a
    hit is bit-identical to the resolution that filled it.  A part that was
    never written is ``None``: an element can have a training vector cached
    before its score rows are.
    """

    element_id: str
    embedder_name: str
    #: The training vector, or ``None`` when it has not been cached.
    vector: np.ndarray | None
    #: The box :attr:`vector` is final for; ``None`` when it has none.
    region_box: tuple[float, float, float, float] | None
    #: The ``(rows, dim)`` score-row stack of a patch detector's label.
    score_rows: np.ndarray | None
    #: A structural detector's label keypoints, ``(M, 4)``.
    keypoints: np.ndarray | None
    #: A structural detector's label descriptors, ``(M, d)``.
    descriptors: np.ndarray | None

    @property
    def local_features(self) -> StructuralFeatures | None:
        """:attr:`keypoints` and :attr:`descriptors` as a ``StructuralFeatures``, or ``None``."""
        if self.keypoints is None or self.descriptors is None:
            return None
        from vtscore.media.structural import StructuralFeatures  # noqa: PLC0415 - keep this module light

        return StructuralFeatures(keypoints=self.keypoints, descriptors=self.descriptors)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def cache_root() -> Path:
    """The directory every detector's cache lives under: ``<detectors_dir>/vector_cache``."""
    from vtscore.detectors.store import get_detectors_dir  # noqa: PLC0415

    return get_detectors_dir() / CACHE_DIRNAME


def _check_detector_id(detector_id: str) -> str:
    if not isinstance(detector_id, str) or not _DETECTOR_ID_RE.match(detector_id):
        raise ValueError(f"Not a detector id: {detector_id!r}")
    return detector_id


def detector_cache_dir(detector_id: str) -> Path:
    """The directory holding *detector_id*'s cache, one subdirectory per embedder.

    Raises:
        ValueError: *detector_id* is not a registry id.
    """
    return cache_root() / _check_detector_id(detector_id)


def _lock_target(detector_id: str) -> Path:
    """What :func:`file_lock` is taken on; its lock file sits beside the detector's directory."""
    return detector_cache_dir(detector_id)


def _lock_file(detector_id: str) -> Path:
    target = _lock_target(detector_id)
    return target.with_name(target.name + ".lock")


def _embedder_dirname(embedder_name: str) -> str:
    """A directory name for *embedder_name*: the name itself when it is safe, else a slug and a hash.

    The manifest records the real name, so the directory name only has to be
    distinct; the hash keeps two names that slug alike apart.
    """
    if not embedder_name:
        raise ValueError("An embedder name is required")
    slug = _UNSAFE_DIR_CHARS_RE.sub("_", embedder_name)[:100]
    if slug == embedder_name and not slug.startswith("."):
        return slug
    digest = hashlib.blake2b(embedder_name.encode("utf-8"), digest_size=4).hexdigest()
    return f"{slug.lstrip('.') or 'embedder'}-{digest}"


def _embedder_dir(detector_id: str, embedder_name: str) -> Path:
    return detector_cache_dir(detector_id) / _embedder_dirname(embedder_name)


def _entry_stem(element_id: str) -> str:
    """The file stem of *element_id*'s entry: a hash, so any id makes a safe name."""
    if not isinstance(element_id, str) or not element_id:
        raise ValueError(f"Not an element id: {element_id!r}")
    return hashlib.blake2b(element_id.encode("utf-8"), digest_size=16).hexdigest()


def _entry_path(edir: Path, element_id: str) -> Path:
    return edir / (_entry_stem(element_id) + _ENTRY_SUFFIX)


def _entry_files(edir: Path) -> list[Path]:
    try:
        return [p for p in edir.iterdir() if p.suffix == _ENTRY_SUFFIX and p.is_file()]
    except OSError:
        return []


def _embedder_dirs(detector_id: str) -> list[Path]:
    det_dir = detector_cache_dir(detector_id)
    try:
        return sorted(p for p in det_dir.iterdir() if p.is_dir())
    except OSError:
        return []


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------


def _read_manifest(edir: Path) -> dict[str, Any] | None:
    """The manifest in *edir*, or ``None`` when it is missing or not one this module wrote."""
    try:
        data = json.loads((edir / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != FORMAT_VERSION:
        return None
    if not isinstance(data.get("embedder"), str):
        return None
    dim = data.get("dim")
    if dim is not None and (isinstance(dim, bool) or not isinstance(dim, int)):
        return None
    expires_at = data.get("expires_at")
    if expires_at is not None and (isinstance(expires_at, bool) or not isinstance(expires_at, (int, float))):
        return None
    return data


def _expired(manifest: Mapping[str, Any], now: float) -> bool:
    expires_at = manifest.get("expires_at")
    return expires_at is not None and now > expires_at


def _manifest_usable(manifest: Mapping[str, Any], embedder_name: str, dim: int | None, now: float) -> bool:
    """Whether *manifest* still describes a cache that may be read or added to."""
    if manifest.get("embedder") != embedder_name or _expired(manifest, now):
        return False
    stored = manifest.get("dim")
    return dim is None or stored is None or stored == dim


def _remove_tree(path: Path) -> bool:
    if not path.exists():
        return False
    shutil.rmtree(path, ignore_errors=True)
    return True


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------


def _load_arrays(path: Path) -> dict[str, np.ndarray] | None:
    """Every array in the ``.npz`` at *path*, or ``None`` when it cannot be read without a pickle."""
    try:
        with np.load(path, allow_pickle=False) as npz:
            return {key: np.array(npz[key], copy=True) for key in npz.files}
    except Exception as exc:  # OSError, ValueError (a pickled array), zipfile.BadZipFile (a torn file), ...
        logger.debug("label_vector_cache: unreadable entry %s: %s", path, exc)
        return None


def _scalar_str(arrays: Mapping[str, np.ndarray], key: str) -> str | None:
    arr = arrays.get(key)
    if arr is None or arr.shape != () or arr.dtype.kind != "U":
        return None
    return str(arr[()])


def _valid_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    element_id: str,
    embedder_name: str,
    dim: int | None,
) -> bool:
    """Whether an entry's arrays belong to *element_id* in *embedder_name* at width *dim*."""
    if _scalar_str(arrays, _K_ELEMENT_ID) != element_id or _scalar_str(arrays, _K_EMBEDDER) != embedder_name:
        return False
    vector = arrays.get(_K_VECTOR)
    if vector is not None and (vector.ndim == 0 or (dim is not None and vector.shape[-1] != dim)):
        return False
    box = arrays.get(_K_REGION_BOX)
    if box is not None and (vector is None or box.shape != (4,)):
        return False
    if (arrays.get(_K_KEYPOINTS) is None) != (arrays.get(_K_DESCRIPTORS) is None):
        return False
    return True


def _to_entry(arrays: Mapping[str, np.ndarray], element_id: str, embedder_name: str) -> CachedLabelEntry:
    box = arrays.get(_K_REGION_BOX)
    return CachedLabelEntry(
        element_id=element_id,
        embedder_name=embedder_name,
        vector=arrays.get(_K_VECTOR),
        region_box=None if box is None else (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
        score_rows=arrays.get(_K_SCORE_ROWS),
        keypoints=arrays.get(_K_KEYPOINTS),
        descriptors=arrays.get(_K_DESCRIPTORS),
    )


def _write_arrays(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    buf = io.BytesIO()
    # ``allow_pickle=False`` refuses an object array here rather than leaving
    # one for a read to reject.  (``Any`` because savez types its ``**kwds``
    # against its own keyword parameters.)
    named: dict[str, Any] = dict(arrays)
    np.savez(buf, allow_pickle=False, **named)
    atomic_write_bytes(path, buf.getvalue())


# ---------------------------------------------------------------------------
# The registry summary
# ---------------------------------------------------------------------------


def cache_summary(detector_id: str) -> dict[str, dict[str, Any]]:
    """*detector_id*'s cache per embedder, read from disk: ``{embedder: {"expires_at", "entries"}}``.

    An embedder directory without a readable manifest is left out.  This is
    what the writers store on the registry entry; a reader that only needs the
    summary reads it there instead.
    """
    summary: dict[str, dict[str, Any]] = {}
    for edir in _embedder_dirs(detector_id):
        manifest = _read_manifest(edir)
        if manifest is None:
            continue
        summary[manifest["embedder"]] = {
            "expires_at": manifest.get("expires_at"),
            "entries": len(_entry_files(edir)),
        }
    return summary


def _refresh_summary(detector_id: str) -> None:
    """Store :func:`cache_summary` on the registry entry; a no-op when nothing changed."""
    from vtscore.detectors.registry import record_vector_cache_summary  # noqa: PLC0415

    try:
        record_vector_cache_summary(detector_id, cache_summary(detector_id))
    except Exception as exc:
        # The summary is a display aid; the cache itself is already right.
        logger.warning("label_vector_cache: could not record the summary for %s: %s", detector_id, exc)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _checked_width(parts: Mapping[str, Mapping[str, np.ndarray]], dim: int | None, embedder_name: str) -> int | None:
    """The width this write is in: *dim*, else its first vector's.  Every vector must have it."""
    width = dim
    for element_id, arrays in parts.items():
        vector = arrays.get(_K_VECTOR)
        if vector is None:
            continue
        if width is None:
            width = int(vector.shape[-1])
        elif int(vector.shape[-1]) != width:
            raise ValueError(
                f"The vector for {element_id!r} is {vector.shape[-1]} wide, not the {width} of {embedder_name!r}"
            )
    return width


def _writable_manifest(
    edir: Path, embedder_name: str, width: int | None, max_age_days: float | None, now: float
) -> dict[str, Any]:
    """The manifest a write into *edir* adds to, starting a new cache when the old one may not be kept."""
    manifest = _read_manifest(edir)
    if manifest is None or not _manifest_usable(manifest, embedder_name, width, now):
        # Expired, another width, or not a manifest at all: nothing in the
        # directory may be kept, so start a new cache with a new date.
        _remove_tree(edir)
        manifest = {
            "version": FORMAT_VERSION,
            "embedder": embedder_name,
            "dim": width,
            "created_at": now,
            "expires_at": None if max_age_days is None else now + max_age_days * _SECONDS_PER_DAY,
        }
        edir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(edir / MANIFEST_NAME, manifest)
    elif manifest.get("dim") is None and width is not None:
        # A cache that so far held only score rows or local features learns its width.
        manifest = {**manifest, "dim": width}
        atomic_write_json(edir / MANIFEST_NAME, manifest)
    return manifest


def _write_parts(
    detector_id: str,
    embedder_name: str,
    parts: Mapping[str, Mapping[str, np.ndarray]],
    *,
    replaces: tuple[str, ...],
    dim: int | None,
    max_age_days: float | None,
    now: float | None,
) -> int:
    """Merge *parts* (``{element_id: {key: array}}``) into their entries; return how many were written.

    *replaces* names the keys this write owns: they are dropped from an
    existing entry before *parts* is merged in, so a vector written without a
    box removes the box an earlier write left.  Every other key of an existing,
    valid entry is kept.
    """
    edir = _embedder_dir(detector_id, embedder_name)
    for element_id in parts:
        _entry_stem(element_id)
    if not parts:
        return 0
    width = _checked_width(parts, dim, embedder_name)
    now = time.time() if now is None else now

    from vtscore.detectors.registry import get_detector  # noqa: PLC0415

    # Only a registered detector gets a cache.  Checked first so an unknown id
    # leaves not even a lock file, and again under the lock, so a write cannot
    # recreate the directory of a detector deleted meanwhile.
    if get_detector(detector_id) is None:
        return 0
    with file_lock(_lock_target(detector_id)):
        if get_detector(detector_id) is None:
            return 0
        stored_dim = _writable_manifest(edir, embedder_name, width, max_age_days, now).get("dim")
        for element_id, arrays in parts.items():
            path = _entry_path(edir, element_id)
            existing = _load_arrays(path) if path.exists() else None
            merged: dict[str, np.ndarray] = {}
            if existing is not None and _valid_arrays(
                existing, element_id=element_id, embedder_name=embedder_name, dim=stored_dim
            ):
                merged.update({k: v for k, v in existing.items() if k not in replaces})
            merged.update(arrays)
            merged[_K_ELEMENT_ID] = np.array(element_id)
            merged[_K_EMBEDDER] = np.array(embedder_name)
            _write_arrays(path, merged)
        _refresh_summary(detector_id)
    return len(parts)


def _as_array(value: Any, what: str, element_id: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf" or arr.ndim == 0:
        raise ValueError(f"The {what} for {element_id!r} is not a numeric array")
    return arr


def write_vectors(
    detector_id: str,
    embedder_name: str,
    vectors: Mapping[str, tuple[np.ndarray, Sequence[float] | None]],
    *,
    dim: int | None,
    max_age_days: float | None,
    now: float | None = None,
) -> int:
    """Cache each element's training vector and the ``region_box`` it is final for.

    Args:
        detector_id: The registry detector id.  An unregistered id writes nothing.
        embedder_name: The concrete embedder the vectors are in.
        vectors: ``{stable_element_id: (vector, region_box or None)}``.
        dim: The embedder's vector width, or ``None`` to take it from the
            vectors.  A cache of another width is deleted and started anew.
        max_age_days: The age-off of a cache this write starts; ``None`` is never.
            An existing cache keeps its date.
        now: The current time, for tests; defaults to :func:`time.time`.

    Returns:
        How many entries were written: ``0`` for an unregistered detector.

    Raises:
        ValueError: A vector is not as wide as *dim*, or not numeric; a box is
            not four numbers; an id is malformed.
    """
    parts: dict[str, dict[str, np.ndarray]] = {}
    for element_id, (vector, box) in vectors.items():
        arrays = {_K_VECTOR: _as_array(vector, "vector", element_id)}
        if box is not None:
            box_arr = np.asarray(box, dtype=np.float64)
            if box_arr.shape != (4,):
                raise ValueError(f"The region_box for {element_id!r} is not four numbers")
            arrays[_K_REGION_BOX] = box_arr
        parts[element_id] = arrays
    return _write_parts(
        detector_id, embedder_name, parts, replaces=_VECTOR_PART, dim=dim, max_age_days=max_age_days, now=now
    )


def write_score_rows(
    detector_id: str,
    embedder_name: str,
    score_rows: Mapping[str, np.ndarray | Sequence[np.ndarray]],
    *,
    dim: int | None,
    max_age_days: float | None,
    now: float | None = None,
) -> int:
    """Cache each element's score-row stack: a ``(rows, dim)`` array, or its rows as a list.

    A list of rows is stacked into one array; its rows must share a dtype, so
    the stack reads back exactly as the rows were.  The other arguments and
    the return value are :func:`write_vectors`'s.
    """
    parts: dict[str, dict[str, np.ndarray]] = {}
    for element_id, rows in score_rows.items():
        if isinstance(rows, np.ndarray):
            stack = rows
        else:
            rows = [np.asarray(r) for r in rows]
            if not rows:
                raise ValueError(f"The score rows for {element_id!r} are empty")
            if len({r.dtype for r in rows}) != 1:
                raise ValueError(f"The score rows for {element_id!r} mix dtypes")
            stack = np.stack(rows)
        stack = _as_array(stack, "score rows", element_id)
        if stack.ndim != 2:
            raise ValueError(f"The score rows for {element_id!r} are not a (rows, dim) stack")
        parts[element_id] = {_K_SCORE_ROWS: stack}
    return _write_parts(
        detector_id, embedder_name, parts, replaces=(_K_SCORE_ROWS,), dim=dim, max_age_days=max_age_days, now=now
    )


def write_local_features(
    detector_id: str,
    embedder_name: str,
    features: Mapping[str, StructuralFeatures],
    *,
    dim: int | None,
    max_age_days: float | None,
    now: float | None = None,
) -> int:
    """Cache each element's structural local features (its ``keypoints`` and ``descriptors``).

    The other arguments and the return value are :func:`write_vectors`'s;
    *dim* is the embedder's global vector width, not the descriptor width.
    """
    parts: dict[str, dict[str, np.ndarray]] = {}
    for element_id, feats in features.items():
        parts[element_id] = {
            _K_KEYPOINTS: np.asarray(feats.keypoints),
            _K_DESCRIPTORS: np.asarray(feats.descriptors),
        }
    return _write_parts(
        detector_id,
        embedder_name,
        parts,
        replaces=_LOCAL_FEATURES_PART,
        dim=dim,
        max_age_days=max_age_days,
        now=now,
    )


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def read_entries(
    detector_id: str,
    embedder_name: str,
    element_ids: Iterable[str],
    *,
    dim: int | None,
    now: float | None = None,
) -> dict[str, CachedLabelEntry]:
    """The cached entries of *element_ids* in *embedder_name*; a miss is left out.

    An expired cache, or one of another width than *dim*, is deleted whole and
    every id misses.  An entry whose stored element id, embedder or vector
    width does not match, or that cannot be read, is deleted and misses.
    *dim* ``None`` (an embedder that declares no width) checks only that each
    entry agrees with its own manifest.
    """
    ids = list(dict.fromkeys(element_ids))
    for element_id in ids:
        _entry_stem(element_id)
    edir = _embedder_dir(detector_id, embedder_name)
    if not ids or not edir.is_dir():
        return {}
    now = time.time() if now is None else now

    hits: dict[str, CachedLabelEntry] = {}
    changed = False
    with file_lock(_lock_target(detector_id)):
        manifest = _read_manifest(edir)
        if manifest is None or not _manifest_usable(manifest, embedder_name, dim, now):
            changed = _remove_tree(edir)
        else:
            stored_dim = manifest.get("dim")
            for element_id in ids:
                path = _entry_path(edir, element_id)
                if not path.exists():
                    continue
                arrays = _load_arrays(path)
                if arrays is not None and _valid_arrays(
                    arrays, element_id=element_id, embedder_name=embedder_name, dim=stored_dim
                ):
                    hits[element_id] = _to_entry(arrays, element_id, embedder_name)
                else:
                    path.unlink(missing_ok=True)
                    changed = True
        if changed:
            _refresh_summary(detector_id)
    return hits


def read_entry(
    detector_id: str,
    embedder_name: str,
    element_id: str,
    *,
    dim: int | None,
    now: float | None = None,
) -> CachedLabelEntry | None:
    """One element's cached entry, or ``None`` on a miss.  See :func:`read_entries`."""
    return read_entries(detector_id, embedder_name, [element_id], dim=dim, now=now).get(element_id)


# ---------------------------------------------------------------------------
# Pruning and deletion
# ---------------------------------------------------------------------------


def prune(detector_id: str, live_element_ids: Iterable[str], *, embedder_name: str | None = None) -> int:
    """Delete every entry whose element is not in *live_element_ids*; return how many went.

    Every embedder's cache is pruned unless *embedder_name* names one: a label
    removed from the labelset is gone in every space.
    """
    keep = {_entry_stem(element_id) for element_id in live_element_ids}
    det_dir = detector_cache_dir(detector_id)
    if not det_dir.is_dir():
        return 0
    removed = 0
    with file_lock(_lock_target(detector_id)):
        if embedder_name is not None:
            edirs = [_embedder_dir(detector_id, embedder_name)]
        else:
            edirs = _embedder_dirs(detector_id)
        for edir in edirs:
            for path in _entry_files(edir):
                if path.stem not in keep:
                    path.unlink(missing_ok=True)
                    removed += 1
        if removed:
            _refresh_summary(detector_id)
    return removed


def delete_expired(detector_id: str, *, now: float | None = None) -> list[str]:
    """Delete each of *detector_id*'s caches that has aged off; return their embedder names.

    A directory with no readable manifest is deleted too (its name is
    reported as the directory's).  The detector and its labels are untouched.
    """
    det_dir = detector_cache_dir(detector_id)
    if not det_dir.is_dir():
        return []
    now = time.time() if now is None else now
    removed: list[str] = []
    with file_lock(_lock_target(detector_id)):
        for edir in _embedder_dirs(detector_id):
            manifest = _read_manifest(edir)
            if manifest is None or _expired(manifest, now):
                _remove_tree(edir)
                removed.append(manifest["embedder"] if manifest is not None else edir.name)
        if removed:
            _refresh_summary(detector_id)
    return removed


def delete_cache(detector_id: str) -> bool:
    """Delete *detector_id*'s whole cache, every embedder; return whether anything was there.

    :func:`~vtscore.detectors.registry.unregister_detector` calls this, so
    every way of deleting a detector deletes its cache.  Once the detector is
    unregistered its lock file goes too: a writer still waiting on it finds
    the detector gone and writes nothing.
    """
    try:
        det_dir = detector_cache_dir(detector_id)
    except RuntimeError:
        # No detectors directory is configured, so there is no cache either.
        return False
    lock_file = _lock_file(detector_id)
    if not det_dir.exists() and not lock_file.exists():
        return False

    from vtscore.detectors.registry import get_detector  # noqa: PLC0415

    with file_lock(_lock_target(detector_id)):
        removed = _remove_tree(det_dir)
        registered = get_detector(detector_id) is not None
        if registered and removed:
            _refresh_summary(detector_id)
        if not registered:
            with contextlib.suppress(OSError):
                lock_file.unlink()
    return removed
