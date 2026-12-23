"""ZIP-based dataset container format.

Each dataset is a single ZIP file containing:

- ``medias.pkl``     — the pickled ``{"medias": {...}, ...}`` dict
- ``meta.json``      — embedder, clipper, media_type, timestamps, age-off
- ``projection.npz`` — (optional, appended later) frozen 2-D layout + pyramid
- ``similarity_order.json`` — (optional, appended later) the ids in 1-D
  similarity order, for the example picker
- ``people.json`` — (optional, appended later, Face datasets) the face ids
  merged into people
- ``cluster_tree.json`` — (optional, appended later) the ids as nested groups,
  for Cluster Browse
- ``signpost_texts.json`` — (optional, appended later) per-media signpost
  texts computed after ``medias.pkl`` was written; :func:`read_container`
  folds them back into the medias they name

See ``docs/plans/vtsbrowse.md`` for the persistence carve-out.
"""

from __future__ import annotations

import io
import json
import logging
import os
import pickle
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from vtscore.security.pickle import RestrictedUnpickler, safe_pickle_load

logger = logging.getLogger(__name__)

#: Report at most this many byte-progress ticks while streaming ``medias.pkl``.
#: Matches the ~50-update budget the per-item load loop uses: every tick is a
#: full re-serialisation of the task list pushed to every open SSE stream, so
#: the cost is per-*event*, not per-byte.
_READ_PROGRESS_TICKS = 50

#: Serialises this process's edits to a container.  An entry is replaced by
#: probing, rewriting the archive without it, then appending, and two writers
#: interleaving those steps on the same file lose one update.  The layout
#: build, the subset build and the signpost relabel run on different job
#: slots, and each may write entries.  Re-entrant because
#: :func:`_replace_entry` calls :func:`_rewrite_without`.
_WRITE_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------


def write_container(
    dest: str | Path | io.BytesIO,
    medias_pickle_bytes: bytes,
    meta: dict[str, Any],
    *,
    extra_pickle_keys: dict[str, Any] | None = None,
) -> None:
    """Write a dataset container (ZIP).

    *dest* may be a file path (written atomically) or a ``BytesIO``
    buffer (for in-memory use by ``export_dataset_to_file``).

    *medias_pickle_bytes* is the raw pickle blob (the ``{"medias": ...}``
    dict).  *meta* is written as ``meta.json`` inside the ZIP.

    *extra_pickle_keys* are additional top-level keys that need to live in
    the pickle payload (e.g. ``audio_dir``, ``name``).  They are merged
    into the existing pickle dict before writing.
    """
    if extra_pickle_keys:
        data = safe_pickle_load(io.BytesIO(medias_pickle_bytes))
        data.update(extra_pickle_keys)
        buf = io.BytesIO()
        # Match the protocol used by export_dataset_to_file (PEP 574, v5):
        # this re-pickle round-trips the same numpy-array embeddings.
        pickle.dump(data, buf, protocol=5)
        medias_pickle_bytes = buf.getvalue()

    # Store the payload uncompressed (ZIP_STORED).  The pickle is dominated
    # by float32 embeddings and already-compressed media_bytes (JPEG/PNG/
    # audio), both of which DEFLATE cannot shrink — on an image dataset it
    # burned ~9s scanning every byte to save zero space, the bulk of the
    # post-diversity "Saving to registry…" stall.  Reads are unaffected:
    # zipfile decompresses any method, so legacy DEFLATE containers still
    # load.
    if isinstance(dest, io.BytesIO):
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("medias.pkl", medias_pickle_bytes)
            zf.writestr("meta.json", json.dumps(meta, indent=2))
        return

    p = Path(dest)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as raw:
            with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("medias.pkl", medias_pickle_bytes)
                zf.writestr("meta.json", json.dumps(meta, indent=2))
            # Flush to stable storage before the rename publishes the file:
            # without the fsync a crash/power loss shortly after os.replace
            # can leave a zero-length/truncated dataset at the final path.
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(tmp, str(p))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


class _CountingReader(io.BufferedIOBase):
    """Byte-counting passthrough that feeds the unpickler and reports progress.

    Wrapping the raw ``medias.pkl`` stream — rather than the old
    ``zf.read()``-then-unpickle pair — is what makes the read reportable at
    all.  The unpickler pulls bytes through here as it materialises objects,
    so the counter advances across the *whole* phase (stream + deserialise)
    instead of only the transfer half.  That distinction is the point: on the
    text demos the raw read is ~14% of the phase and the deserialise is the
    rest, so counting only the transfer would leave most of the window as dark
    as it was before.

    Streaming also drops peak allocation by ~45% (no full serialised blob
    held alongside the objects being built from it), which is the difference
    between loading and :class:`MemoryError` on the multi-GB demos.

    ``peek`` is deliberately *not* exposed: the C unpickler would use it for
    framing lookahead, and peeked bytes are not consumed, so counting them
    would double-count and run the fraction past 1.0.
    """

    def __init__(self, raw: Any, total: int, on_progress: Any) -> None:
        self._raw = raw
        self._total = total
        self._on_progress = on_progress
        self._read = 0
        self._step = max(1, total // _READ_PROGRESS_TICKS) if total > 0 else 0
        self._next_tick = self._step

    def _advance(self, n: int) -> None:
        self._read += n
        if self._step and self._read >= self._next_tick:
            # Snap to the tick grid so a single huge read (a multi-MB inline
            # blob) skips the ticks it flew past instead of emitting one event
            # per grid line it crossed.
            self._next_tick = ((self._read // self._step) + 1) * self._step
            self._on_progress(min(self._read, self._total), self._total)

    def read(self, size: int | None = -1) -> bytes:
        chunk = self._raw.read(size)
        self._advance(len(chunk))
        return chunk

    def readline(self, size: int | None = -1) -> bytes:  # type: ignore[override]
        line = self._raw.readline(size)
        self._advance(len(line))
        return line

    def readinto(self, buf: Any) -> int:
        n = self._raw.readinto(buf) or 0
        self._advance(n)
        return n

    def readable(self) -> bool:
        return True


def read_container(
    path: str | Path,
    on_progress: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a container, returning ``(data_dict, meta)``.

    *on_progress*, when given, is called as ``on_progress(bytes_read,
    total_bytes)`` while the ``medias.pkl`` entry streams into the unpickler,
    at most :data:`_READ_PROGRESS_TICKS` times.  Callers that drive a progress
    bar use it to keep the read reportable; everything else omits it and pays
    nothing.

    Signpost texts appended after ``medias.pkl`` was written (see
    :func:`append_signpost_texts`) are folded into the medias they name, so
    the returned medias carry the dataset's latest texts.
    """
    p = Path(path)

    with zipfile.ZipFile(str(p), "r") as zf:
        info = zf.getinfo("medias.pkl")
        with zf.open("medias.pkl") as raw:
            if on_progress is None:
                data = safe_pickle_load(raw)
            else:
                # Publish the denominator before the first byte moves, so the
                # caller can scale its whole phase against it even on a
                # container small enough to finish inside one tick.
                on_progress(0, info.file_size)
                data = RestrictedUnpickler(_CountingReader(raw, info.file_size, on_progress)).load()
        if not isinstance(data, dict) or "medias" not in data:
            raise ValueError(f"Invalid container {p.name}: pickle missing 'medias' key.")
        _overlay_signpost_texts(zf, data["medias"], p)

        meta: dict[str, Any] = {}
        if "meta.json" in zf.namelist():
            meta = json.loads(zf.read("meta.json").decode("utf-8"))

    dir_keys = {k: data[k] for k in list(data) if k.endswith("_dir") and isinstance(data[k], str)}
    meta.setdefault("dir_keys", dir_keys)

    return data, meta


def read_meta(path: str | Path) -> dict[str, Any]:
    """Read just the metadata from a container without loading medias."""
    with zipfile.ZipFile(str(path), "r") as zf:
        if "meta.json" in zf.namelist():
            return json.loads(zf.read("meta.json").decode("utf-8"))
    return {}


# ---------------------------------------------------------------------------
# Projection append / read (inside the container)
# ---------------------------------------------------------------------------


def _projection_entry_name(bin_shape: str) -> str:
    """ZIP entry name holding the projection binned as *bin_shape*.

    Each bin shape (hex / square) is stored in its own entry so a container can
    hold both at once and the Browse hex/square toggle can load whichever the
    user picks without re-binning.  Hex keeps the legacy ``projection.npz`` name
    so containers written before the toggle still load unchanged.
    """
    return "projection.npz" if bin_shape == "hex" else f"projection_{bin_shape}.npz"


def append_projection(
    path: str | Path,
    projection: Any,
    pyramid: Any,
) -> None:
    """Append (or replace) the projection for *pyramid*'s bin shape in a container.

    Only the entry for this pyramid's ``bin_shape`` is touched; a pyramid
    already stored for the other shape is left intact, so hex and square
    pyramids coexist in one container.
    """
    p = Path(path)
    entry_name = _projection_entry_name(pyramid.bin_shape)
    npz_bytes = _serialize_projection(projection, pyramid)

    _replace_entry(p, entry_name, npz_bytes)

    logger.info("Appended %s projection to container: %s", pyramid.bin_shape, p)


def remove_projections(path: str | Path) -> None:
    """Remove every stored projection entry (all bin shapes) from a container.

    Used when a forced re-projection discards the frozen full-dataset layout:
    the persisted hex/square entries must go too, or a later load — or the
    not-yet-rebuilt other bin shape — would resurrect the stale coordinates
    (which are shared across bin shapes).  A no-op if no entries are present.
    """
    p = Path(path)
    # The signpost labels are anchored in the discarded layout's coordinates,
    # so they go with it.
    entry_names = {_projection_entry_name(s) for s in ("hex", "square")} | {_REGION_LABELS_ENTRY}
    try:
        with zipfile.ZipFile(str(p), "r") as zf:
            present = entry_names & set(zf.namelist())
    except Exception:
        logger.warning("Failed to read container %s while clearing projections", p, exc_info=True)
        return
    for entry in present:
        _rewrite_without(p, entry)
    if present:
        logger.info(
            "Removed %d projection entr%s from container: %s", len(present), "y" if len(present) == 1 else "ies", p
        )


def read_projection(path: str | Path, bin_shape: str = "hex") -> tuple[Any, Any] | None:
    """Read the projection + pyramid for *bin_shape* from a container, or ``None``."""
    entry_name = _projection_entry_name(bin_shape)
    try:
        with zipfile.ZipFile(str(path), "r") as zf:
            if entry_name not in zf.namelist():
                return None
            npz_bytes = zf.read(entry_name)
    except Exception:
        logger.warning("Failed to read %s projection from container %s", bin_shape, path, exc_info=True)
        return None

    return _deserialize_projection(npz_bytes)


#: ZIP entry holding the region signpost labels for the persisted full-dataset
#: projection (see ``vtscore.projection.labels``).  Pure derived text + 2-D
#: anchors — JSON, no vectors — pinned to the layout's ``projection_id`` and
#: stamped with the labeler signature that produced it.
_REGION_LABELS_ENTRY = "region_labels.json"


def append_region_labels(path: str | Path, label_set: Any, labeler_signature: str) -> None:
    """Append (or replace) the region signpost labels in a container.

    *label_set* is a :class:`~vtscore.projection.labels.RegionLabelSet`; its
    ``projection_id`` pins the signs to the frozen layout they were computed
    from, and *labeler_signature* records the provider/namer configuration so
    a later load can tell whether the signs match the active pipeline.
    """
    p = Path(path)
    payload = {
        "projection_id": label_set.projection_id,
        "labeler_signature": labeler_signature,
        "labels": label_set.payload(),
    }
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    _replace_entry(p, _REGION_LABELS_ENTRY, body)

    logger.info("Appended region labels (%d signs) to container: %s", len(label_set.labels), p)


def read_region_labels(path: str | Path) -> tuple[Any, str] | None:
    """Read ``(RegionLabelSet, labeler_signature)`` from a container, or ``None``."""
    try:
        with zipfile.ZipFile(str(path), "r") as zf:
            if _REGION_LABELS_ENTRY not in zf.namelist():
                return None
            body = zf.read(_REGION_LABELS_ENTRY)
        payload = json.loads(body.decode("utf-8"))
        from vtscore.projection.labels import RegionLabel, make_label_set  # noqa: PLC0415

        labels = [RegionLabel(**entry) for entry in payload.get("labels", [])]
        label_set = make_label_set(str(payload["projection_id"]), labels)
        return label_set, str(payload.get("labeler_signature", ""))
    except Exception:
        logger.warning("Failed to read region labels from container %s", path, exc_info=True)
        return None


def remove_region_labels(path: str | Path) -> None:
    """Remove the region signpost labels entry from a container (no-op if absent)."""
    p = Path(path)
    try:
        with zipfile.ZipFile(str(p), "r") as zf:
            present = _REGION_LABELS_ENTRY in zf.namelist()
    except Exception:
        logger.warning("Failed to read container %s while clearing region labels", p, exc_info=True)
        return
    if present:
        _rewrite_without(p, _REGION_LABELS_ENTRY)
        logger.info("Removed region labels from container: %s", p)


#: ZIP entry holding the dataset's 1-D similarity order (see
#: ``vtscore.projection.similarity_order``): its media ids sorted by a 1-D UMAP
#: of their embeddings, so a list of every item can put look-alikes together.
#: Ids only — JSON, no vectors — and checked against the live id set on read.
_SIMILARITY_ORDER_ENTRY = "similarity_order.json"


def append_similarity_order(path: str | Path, ids: list[int], method: str) -> None:
    """Append (or replace) the 1-D similarity order in a container."""
    p = Path(path)
    body = json.dumps({"method": method, "ids": [int(i) for i in ids]}, separators=(",", ":")).encode("utf-8")

    _replace_entry(p, _SIMILARITY_ORDER_ENTRY, body)

    logger.info("Appended similarity order (%d items) to container: %s", len(ids), p)


def read_similarity_order(path: str | Path) -> tuple[list[int], str] | None:
    """Read ``(ids, method)`` of the 1-D similarity order from a container, or ``None``."""
    try:
        with zipfile.ZipFile(str(path), "r") as zf:
            if _SIMILARITY_ORDER_ENTRY not in zf.namelist():
                return None
            body = zf.read(_SIMILARITY_ORDER_ENTRY)
        payload = json.loads(body.decode("utf-8"))
        return [int(i) for i in payload["ids"]], str(payload.get("method", ""))
    except Exception:
        logger.warning("Failed to read similarity order from container %s", path, exc_info=True)
        return None


#: ZIP entry holding a Face dataset's people (see ``vtscore.datasets.people``):
#: its face ids merged into people, the unplaced ones, and the stamps the
#: partition was cut under (method, linkage, cutoff, compat tag).  Ids only —
#: JSON, no vectors — and checked against the live id set and the current cut
#: on read.
_PEOPLE_ENTRY = "people.json"


def append_people(path: str | Path, payload: dict[str, Any]) -> None:
    """Append (or replace) the people partition in a container.

    *payload* is :meth:`~vtscore.datasets.people.PeoplePartition.to_payload`:
    ``people`` (lists of ids), ``unplaced`` (ids), and the ``method``,
    ``linkage``, ``cutoff`` and ``compat`` stamps.
    """
    p = Path(path)
    body = json.dumps(
        {
            "method": str(payload["method"]),
            "linkage": str(payload["linkage"]),
            "cutoff": float(payload["cutoff"]),
            "compat": str(payload["compat"]),
            "people": [[int(i) for i in person] for person in payload["people"]],
            "unplaced": [int(i) for i in payload["unplaced"]],
        },
        separators=(",", ":"),
    ).encode("utf-8")

    _replace_entry(p, _PEOPLE_ENTRY, body)

    logger.info("Appended people (%d) to container: %s", len(payload["people"]), p)


def read_people(path: str | Path) -> dict[str, Any] | None:
    """Read the people partition's payload (as :func:`append_people` wrote it) from a container, or ``None``."""
    try:
        with zipfile.ZipFile(str(path), "r") as zf:
            if _PEOPLE_ENTRY not in zf.namelist():
                return None
            body = zf.read(_PEOPLE_ENTRY)
        payload = json.loads(body.decode("utf-8"))
        return {
            "method": str(payload["method"]),
            "linkage": str(payload["linkage"]),
            "cutoff": float(payload["cutoff"]),
            "compat": str(payload["compat"]),
            "people": [[int(i) for i in person] for person in payload["people"]],
            "unplaced": [int(i) for i in payload["unplaced"]],
        }
    except Exception:
        logger.warning("Failed to read people from container %s", path, exc_info=True)
        return None


#: ZIP entry holding the dataset's groups (see ``vtscore.projection.cluster_tree``):
#: one permutation of its media ids and the nodes that slice it, with the stamps
#: the tree was fit under.  Ids and positions only — JSON, no vectors — and
#: checked against the live id set, the method and the embedder on read.
_CLUSTER_TREE_ENTRY = "cluster_tree.json"


def append_cluster_tree(path: str | Path, payload: dict[str, Any]) -> None:
    """Append (or replace) the cluster tree in a container.

    *payload* is :meth:`~vtscore.projection.cluster_tree.ClusterTree.to_payload`.
    """
    p = Path(path)
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    _replace_entry(p, _CLUSTER_TREE_ENTRY, body, compress=True)

    logger.info("Appended cluster tree (%d nodes) to container: %s", len(payload["nodes"]), p)


def read_cluster_tree(path: str | Path) -> dict[str, Any] | None:
    """Read the cluster tree's payload (as :func:`append_cluster_tree` wrote it) from a container, or ``None``."""
    try:
        with zipfile.ZipFile(str(path), "r") as zf:
            if _CLUSTER_TREE_ENTRY not in zf.namelist():
                return None
            body = zf.read(_CLUSTER_TREE_ENTRY)
        payload = json.loads(body.decode("utf-8"))
        return payload if isinstance(payload, dict) else None
    except Exception:
        logger.warning("Failed to read cluster tree from container %s", path, exc_info=True)
        return None


#: ZIP entry holding per-media signpost texts computed *after* ``medias.pkl``
#: was written (see ``vtscore.projection.signpost_texts``).  Texts computed at
#: ingest ride inside ``medias.pkl``; one computed later, by a lazy Browse
#: build, a Find→Browse subset build or a relabel, would otherwise last only
#: as long as the process.  Derived text keyed by media id, no vectors, and
#: checked against the pickle's own items on read: an id the pickle lacks, or
#: whose ``md5`` differs, is skipped.  Rewriting ``medias.pkl`` writes a fresh
#: container without this entry, so the entry is always newer than the
#: pickle's own fields and wins over them.
_SIGNPOST_TEXTS_ENTRY = "signpost_texts.json"


def append_signpost_texts(path: str | Path, medias: dict[int, dict[str, Any]]) -> int:
    """Write (or replace) the signpost texts of *medias* into a container.

    Records every media that carries a signpost text, with the fields
    :data:`~vtscore.projection.signpost_texts.PERSISTED_FIELDS` names and its
    ``md5``.  The entry replaces any earlier one, so pass the whole dataset's
    medias, not only the ones just computed.  Writes nothing when no media
    carries a text.  Returns the number of texts written.
    """
    from vtscore.projection.signpost_texts import PERSISTED_FIELDS, TEXT_FIELD  # noqa: PLC0415

    records: dict[str, dict[str, str]] = {}
    for mid, media in list(medias.items()):
        if not media.get(TEXT_FIELD):
            continue
        record = {field: media[field] for field in PERSISTED_FIELDS if media.get(field)}
        if media.get("md5"):
            record["md5"] = media["md5"]
        records[str(int(mid))] = record
    if not records:
        return 0

    body = json.dumps({"texts": records}, separators=(",", ":")).encode("utf-8")
    # Unlike the payload, text compresses well: deflate keeps the entry small.
    _replace_entry(Path(path), _SIGNPOST_TEXTS_ENTRY, body, compress=True)

    logger.info("Appended signpost texts (%d items) to container: %s", len(records), path)
    return len(records)


def read_signpost_texts(path: str | Path) -> dict[int, dict[str, str]] | None:
    """Read the appended signpost texts, ``{media_id: record}``, or ``None``.

    Each record holds the media's text fields and, when it had one, its
    ``md5``.  :func:`read_container` already folds these into its medias;
    this reads the entry on its own.
    """
    try:
        with zipfile.ZipFile(str(path), "r") as zf:
            return _read_signpost_texts_entry(zf, path)
    except Exception:
        logger.warning("Failed to read signpost texts from container %s", path, exc_info=True)
        return None


def _read_signpost_texts_entry(zf: zipfile.ZipFile, path: str | Path) -> dict[int, dict[str, str]] | None:
    """The signpost-texts entry of an open container, or ``None`` if absent or unreadable."""
    if _SIGNPOST_TEXTS_ENTRY not in zf.namelist():
        return None
    try:
        payload = json.loads(zf.read(_SIGNPOST_TEXTS_ENTRY).decode("utf-8"))
        return {
            int(mid): {str(k): str(v) for k, v in record.items() if isinstance(v, str) and v}
            for mid, record in payload["texts"].items()
            if isinstance(record, dict)
        }
    except Exception:
        logger.warning("Ignoring unreadable signpost texts in container %s", path, exc_info=True)
        return None


def _overlay_signpost_texts(zf: zipfile.ZipFile, medias_data: dict[Any, Any], path: str | Path) -> None:
    """Fold the container's appended signpost texts into its raw media entries.

    A record replaces all of the media's text fields together, so a text never
    keeps the kind or source of the one it replaced.  Records for an id the
    pickle lacks, or for a media whose ``md5`` differs, are skipped.
    """
    records = _read_signpost_texts_entry(zf, path)
    if not records:
        return
    from vtscore.projection.signpost_texts import PERSISTED_FIELDS, SOURCE_FIELD, TEXT_FIELD  # noqa: PLC0415

    for mid, record in records.items():
        info = medias_data.get(mid)
        if not isinstance(info, dict) or not record.get(TEXT_FIELD) or not record.get(SOURCE_FIELD):
            continue
        stored_md5 = record.get("md5")
        if stored_md5 and info.get("md5") and stored_md5 != info["md5"]:
            continue
        for field in PERSISTED_FIELDS:
            if record.get(field):
                info[field] = record[field]
            else:
                info.pop(field, None)


def _serialize_projection(projection: Any, pyramid: Any) -> bytes:
    """Serialize a Projection + Pyramid to ``.npz`` bytes."""
    from vtscore.projection.persistence import _pyramid_to_meta

    meta = _pyramid_to_meta(projection, pyramid)
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        coords=projection.coords,
        ids=np.asarray(projection.ids, dtype=np.int64),
        meta=np.frombuffer(meta_bytes, dtype=np.uint8),
    )
    return buf.getvalue()


def _deserialize_projection(npz_bytes: bytes) -> tuple[Any, Any] | None:
    """Deserialize a Projection + Pyramid from ``.npz`` bytes."""
    from vtscore.projection.persistence import _rebuild_from_npz_arrays

    try:
        with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as npz:
            coords = np.ascontiguousarray(npz["coords"], dtype=np.float32)
            ids = npz["ids"].tolist()
            meta_bytes = npz["meta"].tobytes()
        return _rebuild_from_npz_arrays(coords, ids, meta_bytes)
    except Exception:
        logger.warning("Failed to deserialize projection from container", exc_info=True)
        return None


def _replace_entry(path: Path, entry_name: str, body: bytes, *, compress: bool = False) -> None:
    """Store *body* at *entry_name*, replacing any copy already in the container.

    *compress* deflates the entry; the default stores it as is, like the
    payload.

    ZIP has no in-place entry replacement, so an existing entry has to be dropped
    by rewriting the whole archive — and :func:`_rewrite_without` publishes that
    rewrite with :func:`os.replace`.  That rename must not run while an
    append-mode handle is open on the same path: Windows refuses to replace a
    file that has an open handle (``PermissionError``, losing the update), and on
    POSIX the now-orphaned handle's ``close()`` writes a fresh central directory
    into the unlinked inode.  So the presence probe gets its own short-lived
    read-only open, and the append handle is taken only after the rewrite lands.
    """
    with _WRITE_LOCK:
        exists = False
        try:
            with zipfile.ZipFile(str(path), "r") as zf:
                exists = entry_name in zf.namelist()
        except (OSError, zipfile.BadZipFile):
            # No container at this path yet (or an unreadable one) — the append
            # below creates/repairs it, matching what mode "a" did before.
            exists = False

        if exists:
            _rewrite_without(path, entry_name)

        with zipfile.ZipFile(str(path), "a") as zf:
            zf.writestr(entry_name, body, compress_type=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED)


def _rewrite_without(path: Path, entry_name: str) -> None:
    """Rewrite a ZIP, removing a single entry.  Each kept entry keeps its compression."""
    with _WRITE_LOCK:
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as raw:
                with zipfile.ZipFile(str(path), "r") as src, zipfile.ZipFile(raw, "w") as dst:
                    for item in src.infolist():
                        if item.filename != entry_name:
                            dst.writestr(item, src.read(item.filename))
                raw.flush()
                os.fsync(raw.fileno())
            os.replace(tmp, str(path))
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
