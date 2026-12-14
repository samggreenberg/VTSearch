"""Folder-based dataset loaders.

Loads datasets from a directory tree of media files, with optional
pre-computed embeddings/MD5s and custom metadata.  Loaders build the
media dicts but do **not** call the embedder - items without a
pre-computed embedding leave with an empty ``embeddings`` dict for the
framework embed stage
(:func:`vtscore.datasets.stages.embedding.embed_missing`) to fill in.

Split out from :mod:`vtscore.datasets.loader` for navigability.
"""

from __future__ import annotations

import gc
import logging
import os
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Generator, Iterator, Optional

from vtscore.concurrency.progress import ProgressCallback, resolve_progress_callback
from vtscore.datasets.chunks import DeferredChunk
from vtscore.datasets.loader_common import (
    _get_embedding_value,
    _get_md5_value,
    _pop_md5_key,
)
from vtscore.embedding.binding import expected_dim_for_embedder
from vtscore.embedding.media_vectors import init_embeddings
from vtscore.embedding.precomputed import normalize_vector
from vtscore.security.path_validation import (
    glob_top_level,
    iter_glob_top_level,
    iter_rglob_follow_symlinks,
    rglob_follow_symlinks,
)
from vtscore.utils.hashing import content_md5, file_md5

logger = logging.getLogger(__name__)


def _scan_files(folder: Path, pattern: str, recursive: bool) -> list[Path]:
    """Find files in *folder* matching *pattern*, optionally recursing."""
    if recursive:
        return rglob_follow_symlinks(folder, pattern)
    return glob_top_level(folder, pattern)


def _iter_scan_files(folder: Path, pattern: str, recursive: bool) -> Iterator[Path]:
    """Stream files in *folder* matching *pattern* (generator twin of :func:`_scan_files`)."""
    if recursive:
        yield from iter_rglob_follow_symlinks(folder, pattern)
    else:
        yield from iter_glob_top_level(folder, pattern)


def _scan_patterns(mt: Any) -> list[str]:
    """*mt*'s import globs, minus any that repeat an earlier one ignoring case.

    The folder scans match regardless of case (#5782), so a media type that
    lists both ``*.jpg`` and ``*.JPG`` would otherwise import each such file
    twice.  Deduping the patterns rather than the scanned paths keeps the
    streaming loader from holding every path it has seen.
    """
    return list(dict.fromkeys(pattern.lower() for pattern in mt.file_extensions))


def _iter_media_files(folder_path: Path, mt: Any, recursive: bool) -> Iterator[Path]:
    """Stream every media file of type *mt* under *folder_path*, lazily.

    Chains the per-extension scans in the same order the materialised loader
    used (all of extension 1, then extension 2, …) but never holds the full
    file list — the caller can begin building/embedding chunks before the
    directory walk finishes.  Used by the chunked loader for the no-override
    (massive-folder) case so peak memory stays bounded by the chunk size
    rather than the total file count.
    """
    for ext in _scan_patterns(mt):
        yield from _iter_scan_files(folder_path, ext, recursive)


def _resolve_folder_load_inputs(
    folder_path: Path,
    media_type: str,
    recursive: bool,
    content_vectors: dict[str, Any] | None,
    content_md5s: dict[str, str] | None,
    custom_metadata_map: dict[str, dict[str, Any]] | None,
) -> tuple[Any, list[Path], int]:
    """Shared front-matter for the folder loaders.

    Resolves the media type, scans the folder, and validates the
    override maps against the scanned file list.  Returns
    ``(mt, media_files, total_files)``.  Raises ``ValueError`` for
    unknown media types, empty folders, or ambiguous basename keys in
    any override map.
    """
    from vtscore.media import get_by_folder_name  # noqa: PLC0415

    try:
        mt = get_by_folder_name(media_type)
    except KeyError:
        raise ValueError(f"Invalid media type: {media_type}")

    media_files: list[Path] = []
    for ext in _scan_patterns(mt):
        media_files.extend(_scan_files(folder_path, ext, recursive))

    if not media_files:
        raise ValueError(f"No {media_type} files found in folder")

    _validate_override_keys(
        media_files,
        folder_path,
        content_vectors,
        content_md5s,
        custom_metadata_map,
    )

    return mt, media_files, len(media_files)


def _embeddings_equal(a: Any, b: Any) -> bool:
    """Return True if two override-map values represent the same embedding.

    Numpy arrays compare via ``np.array_equal`` (shape + element equality,
    no NaN-vs-NaN special case).  Anything else uses ``==``; a falsy
    result or a ``ValueError`` from the comparison means "different".
    """
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    try:
        import numpy as np  # noqa: PLC0415

        return bool(np.array_equal(a, b))
    except Exception:
        try:
            return bool(a == b)
        except Exception:
            return False


def _validate_override_keys(
    media_files: list[Path],
    folder_path: Path,
    content_vectors: dict[str, Any] | None,
    content_md5s: dict[str, str] | None,
    custom_metadata_map: dict[str, dict[str, Any]] | None,
) -> None:
    """Audit the override maps for ambiguity before the loader uses them.

    Two failure modes are covered:

    1. **Per-file rel_path vs basename conflict.**  If a file's relative
       path *and* its basename are both present as keys in the same
       override map with **different** values, the resolution chain
       silently picks the rel_path entry.  Log a warning so the caller
       knows their data is inconsistent.

    2. **Ambiguous basename key spanning multiple files.**  When several
       files share a basename (typical for recursive imports with files
       like ``class_a/foo.wav`` and ``class_b/foo.wav``) *and* that
       basename appears in an override map *without* a rel_path entry
       for every affected file, the basename fallback would silently
       assign the same vector/md5/metadata to all of them.  That is
       genuinely wrong data, so raise ``ValueError``.

    The validation only warns when there is at least one true conflict;
    it does not flag redundant keys that resolve to the same value, and
    it does not flag unused keys (e.g. an NPZ that ships more entries
    than the folder contains).
    """
    rel_paths_by_basename: dict[str, list[str]] = defaultdict(list)
    for file_path in media_files:
        rel_path = file_path.relative_to(folder_path).as_posix()
        rel_paths_by_basename[file_path.name].append(rel_path)

    _check_per_file_conflicts(
        rel_paths_by_basename,
        content_vectors,
        content_md5s,
        custom_metadata_map,
    )
    _check_ambiguous_basename_keys(
        rel_paths_by_basename,
        content_vectors,
        content_md5s,
        custom_metadata_map,
    )


def _check_per_file_conflicts(
    rel_paths_by_basename: dict[str, list[str]],
    content_vectors: dict[str, Any] | None,
    content_md5s: dict[str, str] | None,
    custom_metadata_map: dict[str, dict[str, Any]] | None,
) -> None:
    """Log a warning when a file's rel_path and basename keys disagree."""
    for basename, rel_paths in rel_paths_by_basename.items():
        for rel_path in rel_paths:
            if rel_path == basename:
                continue
            _warn_if_content_vectors_conflict(rel_path, basename, content_vectors)
            _warn_if_content_md5s_conflict(rel_path, basename, content_md5s)
            _warn_if_custom_metadata_conflict(rel_path, basename, custom_metadata_map)


def _warn_if_content_vectors_conflict(
    rel_path: str,
    basename: str,
    content_vectors: dict[str, Any] | None,
) -> None:
    if not content_vectors or rel_path not in content_vectors or basename not in content_vectors:
        return
    if _embeddings_equal(content_vectors[rel_path], content_vectors[basename]):
        return
    logger.warning(
        "content_vectors has conflicting entries for %r and %r; using the relative-path entry.",
        rel_path,
        basename,
    )


def _warn_if_content_md5s_conflict(
    rel_path: str,
    basename: str,
    content_md5s: dict[str, str] | None,
) -> None:
    if not content_md5s or rel_path not in content_md5s or basename not in content_md5s:
        return
    if content_md5s[rel_path] == content_md5s[basename]:
        return
    logger.warning(
        "content_md5s has conflicting entries for %r and %r (%r vs %r); using the relative-path entry.",
        rel_path,
        basename,
        content_md5s[rel_path],
        content_md5s[basename],
    )


def _warn_if_custom_metadata_conflict(
    rel_path: str,
    basename: str,
    custom_metadata_map: dict[str, dict[str, Any]] | None,
) -> None:
    if not custom_metadata_map or rel_path not in custom_metadata_map or basename not in custom_metadata_map:
        return
    rp_cm = custom_metadata_map[rel_path] or {}
    bn_cm = custom_metadata_map[basename] or {}
    rp_emb = _get_embedding_value(rp_cm)
    bn_emb = _get_embedding_value(bn_cm)
    if not _embeddings_equal(rp_emb, bn_emb):
        logger.warning(
            "custom_metadata_map has conflicting embeddings for %r and %r; using the relative-path entry.",
            rel_path,
            basename,
        )
    rp_md5 = _get_md5_value(rp_cm)
    bn_md5 = _get_md5_value(bn_cm)
    if rp_md5 and bn_md5 and rp_md5 != bn_md5:
        logger.warning(
            "custom_metadata_map has conflicting md5s for %r and %r (%r vs %r); using the relative-path entry.",
            rel_path,
            basename,
            rp_md5,
            bn_md5,
        )


def _check_ambiguous_basename_keys(
    rel_paths_by_basename: dict[str, list[str]],
    content_vectors: dict[str, Any] | None,
    content_md5s: dict[str, str] | None,
    custom_metadata_map: dict[str, dict[str, Any]] | None,
) -> None:
    """Raise when a basename override would silently fan out to multiple files."""
    for basename, rel_paths in rel_paths_by_basename.items():
        if len(rel_paths) < 2:
            continue
        for label, override_map in (
            ("content_vectors", content_vectors),
            ("content_md5s", content_md5s),
            ("custom_metadata_map", custom_metadata_map),
        ):
            if not override_map or basename not in override_map:
                continue
            unresolved = [rp for rp in rel_paths if rp != basename and rp not in override_map]
            if not unresolved:
                continue
            raise ValueError(
                f"{label} has a bare-basename key {basename!r} that would be applied to "
                f"multiple files via the basename fallback ({', '.join(sorted(unresolved))}). "
                "Use the full relative path for each file (e.g. 'subdir/file.ext') "
                "to disambiguate."
            )


def _lookup_file_custom_metadata(
    rel_path: str,
    file_name: str,
    custom_metadata_map: dict[str, dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Return the custom-metadata dict for a file (relative path first, then basename)."""
    if not custom_metadata_map:
        return None
    return custom_metadata_map.get(rel_path) or custom_metadata_map.get(file_name)


def _resolve_file_embedding(
    rel_path: str,
    file_name: str,
    file_cm: dict[str, Any] | None,
    content_vectors: dict[str, Any] | None,
    content_embedder_name: str = "",
) -> tuple[Any, str]:
    """Pick a pre-computed embedding for *file_path* if available.

    Resolution order: custom_metadata embedding → content_vectors[rel_path]
    → content_vectors[basename] → ``(None, "")``.  Custom-metadata vectors
    come back with ``embedder_id == ""``.  Content-vectors hits use
    *content_embedder_name* so the embedder that produced the NPZ archive
    is recorded on the media; ``""`` is returned when the caller doesn't
    know the embedder (the framework embed stage stamps the load's embedder
    onto such a nameless vector, checking its width as it does).

    Whatever a hit yields is validated by
    :func:`~vtscore.embedding.precomputed.normalize_vector` before it is
    returned, including a width check for every vector that comes with an
    embedder name (see :func:`_validated_precomputed`).  ``content_vectors``
    and ``custom_metadata_map`` are the documented channels for a
    *third-party* importer plugin to ship vectors it computed elsewhere (see
    :meth:`~vtscore.datasets.importers.base.core.ImporterBase.yield_precomputed`),
    so unlike an internally-produced embedding nothing guarantees their shape,
    dtype or finiteness.  Validating here - once per file, at the only point
    those dicts become a media's stored vector - keeps a plugin's bad row from
    becoming a numpy broadcast error inside the matrix builder on some later
    request.
    """
    cm_embedding = _get_embedding_value(file_cm) if file_cm else None
    if cm_embedding is not None:
        return _validated_precomputed(cm_embedding, f"custom_metadata embedding for {rel_path!r}"), ""
    for key in (rel_path, file_name):
        if content_vectors and key in content_vectors:
            vec = _validated_precomputed(
                content_vectors[key], f"pre-computed vector for {key!r}", content_embedder_name
            )
            return vec, content_embedder_name
    return None, ""


def _validated_precomputed(value: Any, label: str, embedder_name: str = "") -> Any:
    """Validate a pre-computed entry, which may be a vector *or* a per-embedder dict.

    A per-embedder ``vectors_<name>`` NPZ import supplies one vector per bound
    embedder as a ready-made ``{embedder_name: vector}`` dict (see
    :func:`~vtscore.embedding.media_vectors.init_embeddings`), so both shapes
    reach this point.  Each column is validated on its own: a trio archive's
    columns are *meant* to differ in width (siglip_l is 1152-dim, dinov3_patch
    is 768-dim), so the only sound check is per-embedder, never across the dict.

    Every *named* vector is also checked against the width its embedder
    declares (:func:`~vtscore.embedding.binding.expected_dim_for_embedder`,
    descriptor metadata, so no model is loaded), as the ``.npz`` readers do: a
    dict column against the embedder its key names, a single vector against
    *embedder_name*.  A vector filed under one embedder's name in another's
    width would otherwise be stored as that embedder's and fail only later, far
    from here.  A nameless vector (no *embedder_name*), or one whose embedder is
    unregistered or declares no width, has nothing to check against here; the
    embed stage checks a nameless one when it stamps the load's embedder on it.
    """
    if isinstance(value, dict):
        return {name: _validated_named_vector(vec, f"{label} [embedder {name!r}]", name) for name, vec in value.items()}
    return _validated_named_vector(value, label, embedder_name)


def _validated_named_vector(vec: Any, label: str, embedder_name: str) -> Any:
    """:func:`normalize_vector` *vec*, width-checked against *embedder_name* when it declares one."""
    expected_dim = expected_dim_for_embedder(embedder_name)
    return normalize_vector(
        vec,
        label=label,
        expected_dim=expected_dim,
        expected_source=f"the width declared by embedder {embedder_name!r}" if expected_dim is not None else "",
    )


def _resolve_file_md5(
    file_path: Path,
    rel_path: str,
    cm_md5: str,
    content_md5s: dict[str, str] | None,
    file_bytes: bytes | None,
) -> str:
    """Resolve a file's MD5 with the standard precedence.

    custom_metadata MD5 → content_md5s[rel_path] → content_md5s[basename]
    → :func:`~vtscore.utils.hashing.file_md5` (thin mode, ``file_bytes`` is
    None) → :func:`~vtscore.utils.hashing.content_md5` over ``file_bytes``
    (full mode).
    """
    if cm_md5:
        return cm_md5
    if content_md5s and rel_path in content_md5s:
        return content_md5s[rel_path]
    if content_md5s and file_path.name in content_md5s:
        return content_md5s[file_path.name]
    if file_bytes is None:
        return file_md5(file_path)
    return content_md5(file_bytes)


def _build_folder_media_data(
    media_id: int,
    type_id: str,
    embedder_id: str,
    embedding: Any,
    md5: str,
    rel_path: str,
    file_path: Path,
    file_size: int,
    origin: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the per-file media dict shared by the thin and full branches.

    Type-specific fields (and ``media_bytes`` for full mode) are merged
    by the caller after this base is constructed.

    The *origin* dict is copied per-media so siblings never share the
    same nested ``params`` dict - a later mutation on one media would
    otherwise propagate to every other media built from the same call,
    and that aliasing also survives pickle round-trips via backrefs.
    """
    media_origin: dict[str, Any] | None
    if origin is None:
        media_origin = None
    else:
        media_origin = {
            "importer": origin.get("importer", ""),
            "params": dict(origin.get("params", {})),
        }
    return {
        "id": media_id,
        "media_type": type_id,
        "embedder": embedder_id,
        "file_size": file_size,
        "md5": md5,
        # A pre-computed content/custom-metadata vector may arrive with no
        # known embedder name (the common case for externally-supplied
        # ``content_vectors``); ``init_embeddings`` stores it under the
        # unknown-embedder sentinel rather than dropping it.
        "embeddings": init_embeddings(embedder_id, embedding),
        "filename": rel_path,
        "category": "custom",
        "origin": media_origin,
        "origin_name": rel_path,
        "media_bytes": None,
        "media_string": None,
        "media_path": str(file_path.resolve()),
        "duration": 0,
    }


def _emit_per_file_progress(
    on_progress: ProgressCallback,
    media_type: str,
    rel_path: str,
    current: int,
    total: int,
    chunk_label: str,
) -> None:
    """Emit a per-file progress update (folder loaders)."""
    msg = f"Loading {media_type} {rel_path}{chunk_label}..."
    on_progress("loading", msg, current, total)


def _build_per_file_media(
    *,
    media_id: int,
    file_path: Path,
    rel_path: str,
    mt: Any,
    content_vectors: dict[str, Any] | None,
    content_md5s: dict[str, str] | None,
    custom_metadata_map: dict[str, dict[str, Any]] | None,
    thin: bool,
    origin: dict[str, Any] | None,
    content_embedder_name: str = "",
) -> dict[str, Any]:
    """Resolve any pre-computed embedding + md5 and build the per-file media dict.

    Files without a pre-computed embedding are returned with an empty
    ``embeddings`` dict; the framework embed stage fills those in.
    """
    file_cm = _lookup_file_custom_metadata(rel_path, file_path.name, custom_metadata_map)

    embedding, embedder_id = _resolve_file_embedding(
        rel_path, file_path.name, file_cm, content_vectors, content_embedder_name
    )

    cm_md5 = _get_md5_value(file_cm) if file_cm else ""

    if thin:
        md5 = _resolve_file_md5(file_path, rel_path, cm_md5, content_md5s, file_bytes=None)
        media_data = _build_folder_media_data(
            media_id,
            mt.type_id,
            embedder_id,
            embedding,
            md5,
            rel_path,
            file_path,
            file_path.stat().st_size,
            origin,
        )
        # Thin keeps the *payload* out of memory, not the preview: without an
        # ingest-time thumbnail every grid / VTSBrowse tile re-decodes the
        # full-resolution original on each cold request.  Merge in the display
        # fields only (see ``MediaType.load_thin_media_data``); ``media_bytes``
        # stays None, so the media is still a path reference.
        if mt.has_thumbnail:
            media_data.update(mt.load_thin_media_data(file_path))
    else:
        with open(file_path, "rb") as f:
            file_bytes = f.read()
        md5 = _resolve_file_md5(file_path, rel_path, cm_md5, content_md5s, file_bytes)
        media_data = _build_folder_media_data(
            media_id,
            mt.type_id,
            embedder_id,
            embedding,
            md5,
            rel_path,
            file_path,
            len(file_bytes),
            origin,
        )
        # Merge in media-specific fields without re-reading the file.
        media_data.update(mt.load_media_data(file_path, media_bytes=file_bytes))

    if file_cm:
        media_data["custom_metadata"] = file_cm

    return media_data


# Mirror near_dupes._THREAD_MIN_IMAGES: a decode thread pool only pays off past
# a handful of files, so tiny imports keep the serial path and skip pool startup.
_PARALLEL_MIN_FILES = 64


def _folder_ingest_workers() -> int:
    """Worker count for the parallel per-file build (mirrors near_dupes)."""
    return min(8, os.cpu_count() or 4)


def _make_file_builder(
    mt: Any,
    content_vectors: dict[str, Any] | None,
    content_md5s: dict[str, str] | None,
    custom_metadata_map: dict[str, dict[str, Any]] | None,
    thin: bool,
    origin: dict[str, Any] | None,
    content_embedder_name: str,
) -> Callable[[int, Path, str], dict[str, Any]]:
    """Bind the per-load parameters into a ``build_one(media_id, file_path, rel_path)`` closure."""

    def build_one(media_id: int, file_path: Path, rel_path: str) -> dict[str, Any]:
        return _build_per_file_media(
            media_id=media_id,
            file_path=file_path,
            rel_path=rel_path,
            mt=mt,
            content_vectors=content_vectors,
            content_md5s=content_md5s,
            custom_metadata_map=custom_metadata_map,
            thin=thin,
            origin=origin,
            content_embedder_name=content_embedder_name,
        )

    return build_one


def _build_media_in_order(
    build_specs: list[tuple[int, Path, str]],
    build_one: Callable[[int, Path, str], dict[str, Any]],
    *,
    parallel: bool,
) -> Generator[tuple[int, Path, str, dict[str, Any]], None, None]:
    """Yield ``(media_id, file_path, rel_path, media_data)`` for each spec, in submission order.

    The per-file work in *build_one* (disk read + PIL/audio decode + thumbnail
    encode) is CPU-bound and releases the GIL, so past :data:`_PARALLEL_MIN_FILES`
    it runs on a small thread pool.  Results are still yielded strictly in
    submission order, so media IDs and origin ordering are byte-for-byte
    identical to the serial path regardless of completion order.  Progress
    reporting and cancellation are the caller's job and run on the consuming
    (main) thread, keeping the ProgressTracker single-writer.

    On any exception raised by a worker (surfaced by ``future.result()`` in
    submission order, so the first failing file wins exactly as it would
    serially) or by the consumer (e.g. ``CancelledError`` from a progress
    callback), the generator's ``finally`` shuts the pool down with
    ``cancel_futures=True`` so queued files stop immediately.  Wrap the
    iteration in :func:`contextlib.closing` to guarantee that runs.
    """
    if not parallel or len(build_specs) < _PARALLEL_MIN_FILES:
        for media_id, file_path, rel_path in build_specs:
            yield media_id, file_path, rel_path, build_one(media_id, file_path, rel_path)
        return

    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    executor = ThreadPoolExecutor(max_workers=_folder_ingest_workers())
    try:
        futures = [executor.submit(build_one, mid, fp, rp) for mid, fp, rp in build_specs]
        for (media_id, file_path, rel_path), future in zip(build_specs, futures):
            yield media_id, file_path, rel_path, future.result()
    finally:
        executor.shutdown(cancel_futures=True)


def _build_folder_chunk(
    specs_with_idx: list[tuple[int, int, Path, str]],
    chunk_idx: int,
    build_one: Callable[[int, Path, str], dict[str, Any]],
    on_progress: ProgressCallback,
    media_type: str,
    total_files: int,
    progress_interval: int,
    thin: bool,
) -> dict[int, dict[str, Any]]:
    """Build one chunk's files (parallel within the chunk), preserving submission order.

    *specs_with_idx* carries ``(global_idx, media_id, file_path, rel_path)`` per
    file.  Progress reporting and cancellation run here on the generator (main)
    thread; peak memory stays bounded by the chunk size exactly as the serial
    contract did.  thin mode does no decode, so parallelism buys nothing there —
    it stays on the serial path.
    """
    chunk_medias: dict[int, dict[str, Any]] = {}
    specs = [(mid, fp, rp) for (_gi, mid, fp, rp) in specs_with_idx]
    global_idxs = [gi for (gi, _mid, _fp, _rp) in specs_with_idx]
    with closing(_build_media_in_order(specs, build_one, parallel=not thin)) as built:
        for global_idx, (mid, _fp, rel_path, media_data) in zip(global_idxs, built):
            if global_idx % progress_interval == 0 or (total_files and global_idx + 1 == total_files):
                _emit_per_file_progress(
                    on_progress,
                    media_type,
                    rel_path,
                    global_idx + 1,
                    total_files,
                    chunk_label=f" (chunk {chunk_idx + 1})",
                )
            chunk_medias[mid] = media_data
    return chunk_medias


# ---------------------------------------------------------------------------
# Public folder loaders
# ---------------------------------------------------------------------------


def load_dataset_from_folder(
    folder_path: Path,
    media_type: str,
    medias: dict[int, dict[str, Any]],
    content_vectors: dict[str, Any] | None = None,
    content_md5s: dict[str, str] | None = None,
    on_progress: Optional[ProgressCallback] = None,
    origin: dict[str, Any] | None = None,
    thin: bool = False,
    custom_metadata_map: dict[str, dict[str, Any]] | None = None,
    recursive: bool = True,
    content_embedder_name: str = "",
) -> None:
    """Generate a dataset in-place from a flat folder of media files.

    Scans ``folder_path`` for all files matching the extensions for
    ``media_type`` and populates ``medias`` with one media dict per
    file.  Loaders do **not** call the embedder - items leave with an
    empty ``embeddings`` dict unless a pre-computed vector is supplied
    through ``content_vectors`` or ``custom_metadata_map``.  The framework
    embed stage (:func:`vtscore.datasets.stages.embedding.embed_missing`)
    fills the rest in after the importer returns.

    The ``medias`` dict is cleared before loading begins.

    ``media_type`` is looked up in the media type registry by
    :attr:`~vtscore.media.base.MediaType.folder_import_name`.

    Args:
        folder_path: Path to the root directory containing media files.
        media_type: Media type identifier (e.g. ``"audio"``).
        medias: Dict to populate in-place. Existing entries are removed
            before loading. Keys are sequential integer media IDs
            starting from 1.
        content_vectors: Optional mapping of filename to a pre-computed
            embedding ``numpy.ndarray``.  Keys may be relative paths
            (``"subdir/file.wav"``) or basenames (``"file.wav"``);
            relative paths are checked first.  When a bare basename
            would match more than one file in the folder without a
            disambiguating relative-path entry, the load fails.
        content_md5s: Optional mapping of filename to a pre-computed
            MD5 hex digest string.  Same lookup logic as
            ``content_vectors``.
        origin: Optional serialised
            :class:`~vtscore.datasets.origin.Origin` dict.
        thin: When ``True``, store ``media_path`` instead of reading
            all bytes into ``media_bytes``.  MD5 is computed via
            streaming.
        custom_metadata_map: Optional mapping of filename to a metadata
            dict.  Same lookup logic as ``content_vectors``.  An
            ``"md5"`` key overrides the computed hash; an
            ``"embedding"`` key supplies a pre-computed vector
            (highest priority).  The dict is attached as
            ``media["custom_metadata"]``.
        recursive: When ``True`` (default), scan subdirectories.
        content_embedder_name: Name of the embedder that produced the
            vectors in *content_vectors*.  Stored as ``media["embedder"]``
            for every file whose vector comes from *content_vectors*.

    Raises:
        ValueError: If ``media_type`` is not recognised, if no matching
            files are found in ``folder_path``, or if an override map
            has a bare-basename key that would silently fan out to
            multiple files in the folder.
    """
    if on_progress is None:
        on_progress = resolve_progress_callback()

    on_progress("loading", "Scanning media files...", 0, 0)

    mt, media_files, total_files = _resolve_folder_load_inputs(
        folder_path,
        media_type,
        recursive,
        content_vectors,
        content_md5s,
        custom_metadata_map,
    )

    medias.clear()
    # ~50 updates for the whole loop, whatever the file count.  ``min(50, ...)``
    # would cap the *interval* at 50 instead of the update count, inverting above
    # 2500 files: a 300k-file folder would emit 6,000 progress events, each a full
    # re-serialisation of the task list pushed to every open SSE stream (enough to
    # back up the per-client 1024-deep queue and start dropping frames).
    _progress_interval = max(1, total_files // 50) if total_files > 0 else 1

    build_specs = [
        (media_id, file_path, file_path.relative_to(folder_path).as_posix())
        for media_id, file_path in enumerate(media_files, start=1)
    ]
    build_one = _make_file_builder(
        mt, content_vectors, content_md5s, custom_metadata_map, thin, origin, content_embedder_name
    )

    loaded = 0
    try:
        # thin mode does no decode, so parallelism buys nothing there — keep it serial.
        with closing(_build_media_in_order(build_specs, build_one, parallel=not thin)) as built:
            for i, (media_id, file_path, rel_path, media_data) in enumerate(built):
                if i % _progress_interval == 0 or i + 1 == total_files:
                    _emit_per_file_progress(
                        on_progress,
                        media_type,
                        rel_path,
                        i + 1,
                        total_files,
                        chunk_label="",
                    )
                medias[media_id] = media_data
                loaded += 1
    except MemoryError:
        medias.clear()
        gc.collect()
        raise MemoryError(
            f"Out of memory after loading {loaded} of {total_files} files. Try a smaller dataset or free up system RAM."
        )

    on_progress("idle", f"Loaded {len(medias)} {media_type} medias from folder", 0, 0)


def apply_custom_metadata_md5(media_dict: dict[int, dict[str, Any]]) -> int:
    """Use MD5 hashes from custom_metadata when available.

    If a media item's ``custom_metadata`` contains a non-empty ``"md5"`` (or
    ``"MD5"``) key, that value is used as the item's ``"md5"`` instead of
    whatever was calculated during loading.  This lets importers supply
    authoritative hashes from their data source without recalculation.

    Args:
        media_dict: The mutable medias dict.  Modified in place.

    Returns:
        The number of media items whose MD5 was replaced.
    """
    count = 0
    for media in media_dict.values():
        cm = media.get("custom_metadata")
        if not cm:
            continue
        cm_md5 = _pop_md5_key(cm)
        if cm_md5:
            media["md5"] = cm_md5
            count += 1
    return count


def load_dataset_from_folder_chunked(
    folder_path: Path,
    media_type: str,
    chunk_size: int,
    content_vectors: dict[str, Any] | None = None,
    content_md5s: dict[str, str] | None = None,
    on_progress: Optional[ProgressCallback] = None,
    origin: dict[str, Any] | None = None,
    thin: bool = False,
    custom_metadata_map: dict[str, dict[str, Any]] | None = None,
    recursive: bool = True,
    content_embedder_name: str = "",
) -> Iterator[dict[int, dict[str, Any]]]:
    """Yield chunks of medias from a folder of media files.

    Works identically to :func:`load_dataset_from_folder` but yields the
    medias in groups of at most *chunk_size*.  Each yielded dict is
    self-contained with IDs starting at 1.  Embedding is left to the
    framework embed stage; items without a pre-computed vector come out
    with an empty ``embeddings`` dict.

    Raises:
        ValueError: If ``media_type`` is not recognised, if no matching
            files are found in ``folder_path``, or if an override map
            has a bare-basename key that would silently fan out.
    """
    for deferred in iter_folder_chunks_deferred(
        folder_path,
        media_type,
        chunk_size,
        content_vectors=content_vectors,
        content_md5s=content_md5s,
        on_progress=on_progress,
        origin=origin,
        thin=thin,
        custom_metadata_map=custom_metadata_map,
        recursive=recursive,
        content_embedder_name=content_embedder_name,
    ):
        yield deferred.build()


def _folder_chunk_key(
    specs_with_idx: list[tuple[int, int, Path, str]], stamp_mtime: bool
) -> Callable[[], list[list[Any]]]:
    """The ``key`` of a folder chunk: a ``[relative path, size, mtime_ns]`` row per file (no mtime without *stamp_mtime*)."""

    def key() -> list[list[Any]]:
        rows: list[list[Any]] = []
        for _gi, _mid, file_path, rel_path in specs_with_idx:
            st = file_path.stat()
            rows.append([rel_path, st.st_size, st.st_mtime_ns] if stamp_mtime else [rel_path, st.st_size])
        return rows

    return key


def iter_folder_chunks_deferred(
    folder_path: Path,
    media_type: str,
    chunk_size: int,
    content_vectors: dict[str, Any] | None = None,
    content_md5s: dict[str, str] | None = None,
    on_progress: Optional[ProgressCallback] = None,
    origin: dict[str, Any] | None = None,
    thin: bool = False,
    custom_metadata_map: dict[str, dict[str, Any]] | None = None,
    recursive: bool = True,
    content_embedder_name: str = "",
    stamp_mtime: bool = True,
) -> Iterator[DeferredChunk]:
    """Walk a folder of media files into chunks without building them (#5314).

    The chunks :func:`load_dataset_from_folder_chunked` yields, in the same
    order and at the same boundaries, each as a
    :class:`~vtscore.datasets.chunks.DeferredChunk`: the walk is done, but no
    file is read until the chunk's ``build`` is called, so a caller can pass a
    chunk by for the cost of listing its files.  Each chunk's ``key`` is one
    ``[relative path, size, mtime_ns]`` row per file, read with ``stat``;
    *stamp_mtime* ``False`` leaves the mtime out, for a folder whose mtimes
    say nothing about its contents (an extracted archive's, which depend on
    the extractor).  The arguments are :func:`load_dataset_from_folder_chunked`'s.

    Raises:
        ValueError: As :func:`load_dataset_from_folder_chunked`; an empty
            folder only once the walk has found nothing.
    """
    if on_progress is None:
        on_progress = resolve_progress_callback()

    on_progress("loading", "Scanning media files...", 0, 0)

    has_overrides = bool(content_vectors or content_md5s or custom_metadata_map)
    if has_overrides:
        # Precomputed maps (vectors / md5s / metadata) require a full-list
        # cross-check for ambiguous basenames, and are themselves bounded in
        # memory, so materialise the file list and validate as the monolithic
        # loader does.
        mt, media_files, total_files = _resolve_folder_load_inputs(
            folder_path,
            media_type,
            recursive,
            content_vectors,
            content_md5s,
            custom_metadata_map,
        )
        file_iter: Iterator[Path] = iter(media_files)
    else:
        # Massive-folder case: stream files lazily so peak memory stays bounded
        # by the chunk size rather than the total file count.  The media type is
        # still validated eagerly; emptiness is reported after the (lazy) walk.
        from vtscore.media import get_by_folder_name  # noqa: PLC0415

        try:
            mt = get_by_folder_name(media_type)
        except KeyError:
            raise ValueError(f"Invalid media type: {media_type}")
        total_files = 0  # unknown up front when streaming
        file_iter = _iter_media_files(folder_path, mt, recursive)

    # When the total is known, report progress at ~50 evenly spaced ticks — cap the
    # update count, not the interval (see the monolithic loader above for why the
    # inverted ``min(50, ...)`` form floods SSE streams on large folders); when
    # streaming (total unknown) fall back to a fixed file interval.
    _progress_interval = max(1, total_files // 50) if total_files > 0 else 200

    media_id = 1
    chunk_index = 0
    media_seen = 0
    build_one = _make_file_builder(
        mt, content_vectors, content_md5s, custom_metadata_map, thin, origin, content_embedder_name
    )

    def deferred(specs: list[tuple[int, int, Path, str]], index: int) -> DeferredChunk:
        return DeferredChunk(
            count=len(specs),
            build=lambda: _build_folder_chunk(
                specs, index, build_one, on_progress, media_type, total_files, _progress_interval, thin
            ),
            key=_folder_chunk_key(specs, stamp_mtime),
        )

    # Accumulate a chunk's worth of file specs (cheap path ops) before building,
    # so the build parallelises within the chunk without reading ahead — pulling
    # one chunk still touches only that chunk's files (streaming laziness).
    pending: list[tuple[int, int, Path, str]] = []
    for global_idx, file_path in enumerate(file_iter):
        rel_path = file_path.relative_to(folder_path).as_posix()
        pending.append((global_idx, media_id, file_path, rel_path))
        media_id += 1
        media_seen += 1

        if len(pending) >= chunk_size:
            yield deferred(pending, chunk_index)
            pending = []
            media_id = 1
            chunk_index += 1

    if pending:
        yield deferred(pending, chunk_index)

    if media_seen == 0:
        # Matches the monolithic loader's empty-folder contract.  Raised after
        # the (no-op) walk so streaming callers still see the familiar error.
        raise ValueError(f"No {media_type} files found in folder")

    on_progress("idle", f"Finished chunked loading of {media_seen} {media_type} files", 0, 0)
