"""One labelset pass's view of its detector's on-disk label-vector cache.

A labelset pass (:func:`~vtscore.detectors.labelset_embeddings.populate_label_embeddings`
and :func:`~vtscore.detectors.labelset_structural.populate_label_local_features`)
finds each label's vectors cheapest first: the context's in-memory caches, the
dataset being scored, another loaded dataset
(:mod:`~vtscore.detectors.labelset_borrow`), and only then the origin path,
which fetches the label's file through its importer and runs the embedder on
it.  :class:`LabelVectorDiskCache` puts the detector's
:mod:`~vtscore.detectors.label_vector_cache` between the loaded datasets and the
origin path, and writes back every vector the pass resolves, so a label is
embedded once rather than on every Load, Find and AutoFind.

**It changes when a vector is computed, never what it is.**  Each part is read
back exactly as it was written, and the dataset being scored and the other
loaded datasets still come first, so a label they hold trains on the vector
they hold, as it did before the cache existed.  A training vector is cached
only once it is final for the element's own ``region_box`` (see
:class:`~vtscore.detectors.labelset_embeddings._LabelVector`), and read back
only for that box: a redrawn box misses and is pooled again.

**The cache is addressed by the registry detector id on**
:attr:`~vtscore.state.core.DetectorContext.label_cache_id`, never by
``DetectorContext.detector_id``.  The throwaway contexts Find, AutoFind and
portable export train on leave ``detector_id`` empty on purpose (it is what
keeps :func:`~vtscore.detectors.registry.record_detector_embedder` from
writing a foreign dataset's embedder into the registry), and the CLI names its
contexts after the detector.  Each of those sets ``label_cache_id`` itself when
it knows the registry id.  A context without one, the eval harness's and a
test's bare context included, neither reads nor writes the cache.

**A cache failure never fails a pass.**  An unreadable or unwritable cache is
logged and the pass carries on without it, exactly as it ran before the cache
existed.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from vtscore.detectors import label_vector_cache as store

log = logging.getLogger(__name__)

__all__ = [
    "LabelVectorDiskCache",
    "cache_id_for_detector_name",
    "cache_id_for_registry_id",
    "cached_vector_element_ids",
]

#: Pending entries written together.  Every write takes the detector's lock and
#: rewrites its registry summary, so a pass writes in batches rather than per
#: label; a cancelled pass still writes what it resolved (see :meth:`flush`).
_FLUSH_EVERY = 8

#: How many of the scored dataset's medias :func:`_live_dim` looks at for a width.
_DIM_PROBE = 32

# The parts of an entry, as :class:`LabelVectorDiskCache` tracks which it served.
_VECTOR = "vector"
_SCORE_ROWS = "score_rows"
_LOCAL_FEATURES = "local_features"


def cache_id_for_registry_id(detector_id: str) -> str:
    """*detector_id* when it names a registered detector, else ``""`` (no cache).

    For callers handed an id that may not be a registry id: AutoFind falls back
    to the detector's name for a detector it found on disk but not in the
    registry.
    """
    if not detector_id:
        return ""
    from vtscore.detectors.registry import get_detector  # noqa: PLC0415

    try:
        return detector_id if get_detector(detector_id) is not None else ""
    except Exception as exc:
        log.warning("labelset_vector_cache: could not look up detector %r: %s", detector_id, exc)
        return ""


def cache_id_for_detector_name(name: str) -> str:
    """The registry id of the detector whose labelset file *name* names, or ``""``.

    For the CLI, which reads a detector by name from the detectors directory.
    A registry entry maps when its own name resolves to that same labelset file
    (the file name is a slug, so ``"My Cat"`` and ``"my cat"`` are one
    detector).  No entry, or more than one, maps to no cache.
    """
    if not name:
        return ""
    from vtscore.detectors.registry import list_detectors  # noqa: PLC0415
    from vtscore.detectors.store import _detector_path  # noqa: PLC0415

    try:
        path = _detector_path(name)
        ids = [e["id"] for e in list_detectors() if e.get("name") and _detector_path(e["name"]) == path]
    except Exception as exc:
        log.warning("labelset_vector_cache: could not map detector %r to a registry id: %s", name, exc)
        return ""
    return ids[0] if len(ids) == 1 else ""


def _max_age_days() -> float | None:
    """The age-off a newly started cache is stamped with: the host's ``dataset_max_age_days``."""
    from vtscore.config import get_setting  # noqa: PLC0415

    try:
        return get_setting("dataset_max_age_days")
    except RuntimeError:
        return None


def _live_dim(embedder_name: str, snap: dict[int, dict[str, Any]] | None) -> int | None:
    """The width a vector in *embedder_name* has now, to check cached vectors against.

    Read off a media of *snap* that holds a vector in this embedder, which is
    what the pass trains beside (only the first few are looked at: a dataset
    bound to the embedder holds it on every media); else the embedder's
    declared :attr:`~vtscore.media.embedder.MediaEmbedder.embedding_dim`; else
    ``None``, which checks each entry only against its own cache's manifest.
    """
    from itertools import islice  # noqa: PLC0415

    from vtscore.embedding.media_vectors import media_embedding  # noqa: PLC0415

    for media in islice((snap or {}).values(), _DIM_PROBE):
        vec = media_embedding(media, embedder_name)
        if vec is not None:
            shape = np.shape(vec)
            return int(shape[-1]) if shape else None
    from vtscore.media import get_embedder  # noqa: PLC0415

    try:
        declared = get_embedder(embedder_name).embedding_dim
    except (KeyError, ValueError):
        return None
    return int(declared) if isinstance(declared, int) and not isinstance(declared, bool) else None


def _same_array(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    """Whether *a* and *b* are the same array, dtype included."""
    if a is None or b is None:
        return False
    return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))


class LabelVectorDiskCache:
    """The detector's on-disk label vectors in one embedder, for one labelset pass.

    Build it with :meth:`for_pass`, which gives ``None`` when the context has
    no registry id or the pass no embedder.  Reads are lazy and memoised per
    element, so a label the dataset being scored resolves costs no read until
    its vector is written back.  Writes are queued and written in batches;
    the pass calls :meth:`flush` when it ends, however it ends, and
    :meth:`prune` when it completes.
    """

    def __init__(
        self,
        detector_id: str,
        embedder_name: str,
        *,
        dim: int | None,
        max_age_days: float | None,
    ) -> None:
        self.detector_id = detector_id
        self.embedder_name = embedder_name
        self._dim = dim
        self._max_age_days = max_age_days
        self._entries: dict[str, store.CachedLabelEntry | None] = {}
        # ``(element id, part)`` pairs this pass took from the cache, which
        # are not written back.
        self._served: set[tuple[str, str]] = set()
        self._pending_vectors: dict[str, tuple[np.ndarray, tuple[float, float, float, float] | None]] = {}
        self._pending_rows: dict[str, np.ndarray] = {}
        self._pending_features: dict[str, Any] = {}
        self._disabled = False

    @classmethod
    def for_pass(
        cls, det_ctx: Any, embedder_name: str, snap: dict[int, dict[str, Any]] | None
    ) -> LabelVectorDiskCache | None:
        """The cache a pass over *det_ctx* in *embedder_name* reads and writes, or ``None``."""
        detector_id = getattr(det_ctx, "label_cache_id", "") or ""
        if not detector_id or not embedder_name:
            return None
        return cls(detector_id, embedder_name, dim=_live_dim(embedder_name, snap), max_age_days=_max_age_days())

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def _disable(self, what: str, exc: BaseException) -> None:
        log.warning(
            "labelset_vector_cache: %s failed for detector %s (%s); carrying on without the cache: %s",
            what,
            self.detector_id,
            self.embedder_name,
            exc,
        )
        self._disabled = True

    def _entry(self, element_id: str) -> store.CachedLabelEntry | None:
        if element_id in self._entries:
            return self._entries[element_id]
        entry = None
        if not self._disabled:
            try:
                entry = store.read_entry(self.detector_id, self.embedder_name, element_id, dim=self._dim)
            except Exception as exc:
                self._disable("a read", exc)
        self._entries[element_id] = entry
        return entry

    def vector(self, element_id: str, region_box: tuple[float, float, float, float] | None) -> np.ndarray | None:
        """The cached training vector final for *region_box*, or ``None``."""
        entry = self._entry(element_id)
        if entry is None or entry.vector is None or entry.region_box != region_box:
            return None
        self._served.add((element_id, _VECTOR))
        return entry.vector

    def score_rows(self, element_id: str) -> list[np.ndarray] | None:
        """The cached MaxPatch score-row stack, as the list of rows a pass caches, or ``None``."""
        entry = self._entry(element_id)
        if entry is None or entry.score_rows is None:
            return None
        self._served.add((element_id, _SCORE_ROWS))
        return list(entry.score_rows)

    def local_features(self, element_id: str) -> Any | None:
        """The cached :class:`~vtscore.media.structural.StructuralFeatures`, or ``None``."""
        entry = self._entry(element_id)
        feats = entry.local_features if entry is not None else None
        if feats is None:
            return None
        self._served.add((element_id, _LOCAL_FEATURES))
        return feats

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def _pending(self) -> int:
        return len(self._pending_vectors) + len(self._pending_rows) + len(self._pending_features)

    def _queued(self) -> None:
        if self._pending() >= _FLUSH_EVERY:
            self.flush()

    def put_vector(
        self,
        element_id: str,
        vector: np.ndarray,
        region_box: tuple[float, float, float, float] | None,
    ) -> None:
        """Queue *vector*, final for *region_box*, unless the cache already holds it."""
        if self._disabled or (element_id, _VECTOR) in self._served:
            return
        vec = np.asarray(vector)
        entry = self._entry(element_id)
        if entry is not None and entry.region_box == region_box and _same_array(entry.vector, vec):
            return
        self._pending_vectors[element_id] = (vec, region_box)
        self._queued()

    def put_score_rows(self, element_id: str, rows: Sequence[np.ndarray]) -> None:
        """Queue *element_id*'s score-row stack, unless the cache already holds it."""
        if self._disabled or (element_id, _SCORE_ROWS) in self._served:
            return
        try:
            stack = np.stack([np.asarray(r) for r in rows])
        except ValueError:
            return  # rows of mixed widths: not a stack, so not cached
        entry = self._entry(element_id)
        if entry is not None and _same_array(entry.score_rows, stack):
            return
        self._pending_rows[element_id] = stack
        self._queued()

    def put_local_features(self, element_id: str, features: Any) -> None:
        """Queue *element_id*'s structural local features, unless the cache already holds them."""
        if self._disabled or (element_id, _LOCAL_FEATURES) in self._served:
            return
        entry = self._entry(element_id)
        if (
            entry is not None
            and _same_array(entry.keypoints, np.asarray(features.keypoints))
            and _same_array(entry.descriptors, np.asarray(features.descriptors))
        ):
            return
        self._pending_features[element_id] = features
        self._queued()

    def flush(self) -> None:
        """Write every queued part.  Never raises: a failed write disables the cache for this pass."""
        vectors, rows, features = self._pending_vectors, self._pending_rows, self._pending_features
        self._pending_vectors, self._pending_rows, self._pending_features = {}, {}, {}
        if self._disabled or not (vectors or rows or features):
            return
        kwargs: dict[str, Any] = {"dim": None, "max_age_days": self._max_age_days}
        try:
            if vectors:
                store.write_vectors(self.detector_id, self.embedder_name, vectors, **kwargs)
            if rows:
                store.write_score_rows(self.detector_id, self.embedder_name, rows, **kwargs)
            if features:
                store.write_local_features(self.detector_id, self.embedder_name, features, **kwargs)
        except Exception as exc:
            self._disable("a write", exc)

    def prune(self, live_element_ids: Iterable[str]) -> None:
        """Delete the entries of elements no longer in the labelset, in every embedder.  Never raises."""
        if self._disabled:
            return
        try:
            store.prune(self.detector_id, live_element_ids)
        except Exception as exc:
            self._disable("a prune", exc)


def cached_vector_element_ids(detector_id: str, element_ids: Iterable[str]) -> set[str]:
    """The ids among *element_ids* that have a training vector cached in any of the detector's embedders.

    A label with a cached vector resolved once, so ``POST /api/find/check-labels``
    counts it as resolved without fetching and embedding it again.  ``detector_id``
    must be a registry id; an unknown one has no cache, and any failure reads as
    no hits.
    """
    ids = list(dict.fromkeys(element_ids))
    if not detector_id or not ids:
        return set()
    hits: set[str] = set()
    try:
        for embedder_name in store.cache_summary(detector_id):
            entries = store.read_entries(detector_id, embedder_name, [i for i in ids if i not in hits], dim=None)
            hits.update(eid for eid, entry in entries.items() if entry.vector is not None)
    except Exception as exc:
        log.warning("labelset_vector_cache: could not read the cache of detector %s: %s", detector_id, exc)
    return hits
