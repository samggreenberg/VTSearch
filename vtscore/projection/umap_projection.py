"""Stage 1 of the VTSBrowse browse canvas: project the embedding matrix to 2-D.

Runs UMAP on the cached ``(N, d)`` embedding matrix
(:func:`vtscore.embedding.matrix.get_embedding_matrix`) to produce an
``(N, 2)`` layout.  Because embeddings are L2-normalized at ingest (see
*§Prerequisite* in ``docs/plans/vtsbrowse.md``), Euclidean
distance on the unit sphere is monotonic in cosine distance, so UMAP uses the
plain ``"euclidean"`` metric with no per-fit normalization.

Determinism follows the locked design decision: the fit is **unseeded by
default** (``random_state=None``), which keeps UMAP's numba parallelism on.
That is safe only because the projection is computed exactly once per dataset
and then frozen/persisted — it never re-runs, so its non-reproducibility never
surfaces.  Callers (e.g. tests) may pass a ``random_state`` for a reproducible
fit at the cost of parallelism; the app does so only when
``VTSEARCH_PROJECTION_SEED`` is set (:data:`~vtscore.config.PROJECTION_SEED`),
which the user-docs screenshot harness uses to get the same map every run.

Tiny datasets can't support a neighbor graph (UMAP needs ``n_neighbors < N``),
so below ``min_n_for_umap`` this falls back to a deterministic PCA-2 layout —
or a trivial layout for the degenerate ``N ≤ 1`` cases — rather than failing.

This module is Flask-free and imports ``umap`` lazily so importing the package
never pulls in numba's JIT until an actual fit runs.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from vtscore.concurrency.progress import ProgressCallback
from vtscore.config import (
    PROJECTION_COMPACT_DEFAULT,
    PROJECTION_COMPRESS_DEFAULT,
    PROJECTION_MIN_DIST,
    PROJECTION_N_NEIGHBORS,
)
from vtscore.projection.gridsnap import compress_room, snap_to_grid

# How often the UMAP fit emits a "still working" heartbeat.  UMAP's
# ``fit_transform`` is one opaque blocking call (the epoch loop runs inside
# numba with no per-epoch Python callback), so there's no real fraction to
# report; instead we tick elapsed seconds on this cadence so the UI shows a
# live counter and an animated bar instead of dead airtime.  The browse view
# polls ``/api/projection/meta`` once a second, so a 1 s heartbeat lines up.
_HEARTBEAT_SECONDS = 1.0


@dataclass(frozen=True)
class Projection:
    """A frozen 2-D layout of a dataset's embedding matrix.

    ``coords[i]`` is the projected point for media id ``ids[i]``.  ``method``
    records how it was produced (``"umap"``, ``"pca"``, or ``"trivial"``) and
    ``projection_id`` is minted at the one-time fit so tiles derived from it can
    be namespaced/cached against it (see *§Tile-cache invalidation*).
    """

    projection_id: str
    ids: list[int]
    coords: np.ndarray  # (N, 2) float32
    method: str
    #: UMAP knobs this layout was fit under, stamped so a persisted
    #: projection can be invalidated when the settings change.  ``None`` on
    #: the PCA / trivial fallbacks (which ignore these knobs) and on legacy
    #: containers written before the params were recorded.
    n_neighbors: int | None = None
    min_dist: float | None = None
    #: Whether :func:`~vtscore.projection.compaction.compact_layout` was applied
    #: after the fit.  Stamped for the same reason as the UMAP knobs: without it
    #: a layout compacted under the old default is indistinguishable from one
    #: fit under the current (off) default, so the mismatch can never force a
    #: recompute.  ``None`` on the PCA / trivial fallbacks (never compacted) and
    #: on legacy containers, which predate the stamp and were compacted.
    compact: bool | None = None
    #: The seed the UMAP fit ran under, or ``None`` for an unseeded fit (the
    #: shipped default), a PCA / trivial fallback, or a legacy container.
    #: Stamped so a process that asks for a seeded layout
    #: (:data:`~vtscore.config.PROJECTION_SEED`) refits one persisted under any
    #: other seed rather than serving it.
    random_state: int | None = None
    #: The bin lattice :func:`~vtscore.projection.gridsnap.snap_to_grid`
    #: compressed this layout onto (``"square"`` or ``"hex"``), or ``None`` for
    #: a layout left where UMAP placed it.  Read by
    #: :func:`~vtscore.projection.pyramid.build_pyramid` to line its bins up
    #: with the grid.
    grid: str | None = None
    #: That grid's room in cells per item (``1.0`` for a solid grid, more for
    #: one with empty cells; see :data:`~vtscore.projection.gridsnap.COMPRESS_ROOM`),
    #: or ``None`` for an uncompressed layout.  Stamped, with ``grid``, so a
    #: layout persisted before the ``projection_compress`` setting changed is
    #: refit.
    grid_room: float | None = None

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(xmin, ymin, xmax, ymax)`` of the layout; zeros when empty."""
        if self.coords.shape[0] == 0:
            return (0.0, 0.0, 0.0, 0.0)
        xmin, ymin = self.coords.min(axis=0)
        xmax, ymax = self.coords.max(axis=0)
        return (float(xmin), float(ymin), float(xmax), float(ymax))


def remove_ids(projection: Projection, remove: Iterable[int]) -> Projection:
    """Return *projection* with *remove* ids (and their points) dropped.

    The remaining points keep their **exact** 2-D coordinates — this never
    re-fits the layout.  The ``projection_id`` is deliberately preserved so the
    layout keeps its identity (the browse canvas reads it to decide whether to
    re-frame the viewport: a content edit must not move points on screen).  Tile
    freshness is handled separately by a content-version cache token, since the
    counts/membership do change.

    Used to cull hand-selected false-positives from a Find-positives subset
    browse without re-running UMAP.
    """
    remove_set = {int(i) for i in remove}
    keep = [i for i, mid in enumerate(projection.ids) if int(mid) not in remove_set]
    new_ids = [int(projection.ids[i]) for i in keep]
    if projection.coords.shape[0]:
        new_coords = np.ascontiguousarray(projection.coords[keep], dtype=np.float32)
    else:
        new_coords = projection.coords
    return Projection(
        projection.projection_id,
        new_ids,
        new_coords,
        projection.method,
        projection.n_neighbors,
        projection.min_dist,
        projection.compact,
        projection.random_state,
        projection.grid,
        projection.grid_room,
    )


def _trivial_layout(n: int) -> np.ndarray:
    """A deterministic layout for ``n`` points when there's nothing to project.

    One point sits at the origin; a handful spread along a line so they don't
    all collapse to a single hex.
    """
    if n <= 1:
        return np.zeros((n, 2), dtype=np.float32)
    xs = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return np.stack([xs, np.zeros(n, dtype=np.float32)], axis=1)


def _pca_layout(matrix: np.ndarray) -> np.ndarray:
    """PCA-2 fallback for small-N datasets, padded to 2 columns when ``d < 2``."""
    from sklearn.decomposition import PCA

    n, d = matrix.shape
    n_components = min(2, n, d)
    if n_components < 1:
        return _trivial_layout(n)
    coords = PCA(n_components=n_components).fit_transform(matrix)
    if coords.shape[1] < 2:
        pad = np.zeros((n, 2 - coords.shape[1]), dtype=coords.dtype)
        coords = np.concatenate([coords, pad], axis=1)
    return np.ascontiguousarray(coords, dtype=np.float32)


def _umap_layout(
    mat: np.ndarray,
    *,
    n_neighbors: int,
    min_dist: float,
    random_state: int | None,
    on_heartbeat: Callable[[int], None],
    n_components: int = 2,
    metric: str = "euclidean",
) -> np.ndarray:
    """Run UMAP on *mat*, ticking ``on_heartbeat(elapsed_seconds)`` while it runs.

    Returns ``(N, n_components)`` coordinates: 2 for the Browse layout, 1 for
    :mod:`vtscore.projection.similarity_order`, 5 (under the cosine *metric*)
    for :mod:`vtscore.projection.cluster_tree`.

    UMAP's ``fit_transform`` is a single blocking call with no per-epoch hook,
    so it runs on a worker thread and the caller's thread emits an
    elapsed-seconds heartbeat on each ``_HEARTBEAT_SECONDS`` tick.  Anything the
    worker raises is re-raised here.

    On a usable CUDA host with cuML installed the reducer is
    ``cuml.manifold.UMAP`` (~20-100x faster on large sets); otherwise it is the
    CPU ``umap-learn`` reducer.  A cuML failure (including an nvrtc compile error
    that only surfaces inside the fit) transparently degrades to the CPU reducer.
    See :mod:`vtscore.config.gpu_backends`.
    """
    from vtscore.config.gpu_backends import umap_fit_transform

    fit_result: list[np.ndarray] = []
    fit_error: list[Exception] = []

    def _fit() -> None:
        try:
            fit_result.append(
                umap_fit_transform(
                    mat,
                    n_components=n_components,
                    n_neighbors=min(n_neighbors, mat.shape[0] - 1),
                    min_dist=min_dist,
                    metric=metric,
                    random_state=random_state,
                )
            )
        except Exception as exc:  # surfaced via fit_error below
            fit_error.append(exc)

    worker = threading.Thread(target=_fit, name="umap-fit", daemon=True)
    started = time.monotonic()
    worker.start()
    while True:
        worker.join(timeout=_HEARTBEAT_SECONDS)
        if not worker.is_alive():
            break
        on_heartbeat(int(time.monotonic() - started))

    if fit_error:
        raise fit_error[0]
    return np.ascontiguousarray(fit_result[0], dtype=np.float32)


def _post_process(
    coords: np.ndarray,
    *,
    compact: bool,
    room: float | None,
    grid_shape: str,
    progress: Callable[[str, str, int, int], None],
) -> tuple[np.ndarray, str | None, float | None]:
    """Apply the optional post-fit steps to a UMAP layout, in order.

    Compaction (:func:`~vtscore.projection.compaction.compact_layout`) first,
    then compression onto a grid with *room* cells per item
    (:func:`~vtscore.projection.gridsnap.snap_to_grid`; ``None`` skips it).
    Returns the layout, the lattice it was compressed onto and that grid's
    room (both ``None`` when it was not), which the caller stamps on the
    :class:`Projection` as ``grid`` and ``grid_room``.
    """
    if compact:
        from vtscore.projection.compaction import compact_layout

        progress("projecting", "compacting layout", 0, 0)
        coords = compact_layout(coords)
    if room is None:
        return coords, None, None
    progress("projecting", "compressing layout onto a grid", 0, 0)
    return snap_to_grid(coords, grid_shape, room=room), grid_shape, room


def fit_projection(
    matrix: np.ndarray,
    ids: list[int],
    *,
    n_neighbors: int = PROJECTION_N_NEIGHBORS,
    min_dist: float = PROJECTION_MIN_DIST,
    min_n_for_umap: int = 10,
    random_state: int | None = None,
    compact: bool = PROJECTION_COMPACT_DEFAULT,
    compress: str = PROJECTION_COMPRESS_DEFAULT,
    grid_shape: str = "square",
    on_progress: ProgressCallback | None = None,
) -> Projection:
    """Project the ``(N, d)`` embedding *matrix* to a frozen 2-D :class:`Projection`.

    ``ids[i]`` labels row ``i`` of *matrix* (as returned by
    :func:`~vtscore.embedding.matrix.get_embedding_matrix`).  ``n_neighbors`` is
    clamped to ``N - 1`` so it stays valid on small datasets.  Below
    ``min_n_for_umap`` points the layout falls back to PCA-2 (deterministic).

    ``random_state`` defaults to ``None`` (unseeded, parallel — the production
    path); pass an int for a reproducible fit.  It is stamped on a UMAP layout
    alongside the other knobs.  ``on_progress`` receives coarse
    ``(status, message, current, total)`` milestones if provided.

    ``compact`` post-processes the UMAP layout with
    :func:`~vtscore.projection.compaction.compact_layout`, sliding clusters
    together as rigid bodies to close the empty "oceans" UMAP leaves between
    islands so the canvas isn't mostly dead water after zoom-to-fit.  It only
    engages on the UMAP path (the PCA/trivial fallbacks are too small to pack)
    and preserves each cluster's internal shape exactly.  It defaults to
    :data:`~vtscore.config.PROJECTION_COMPACT_DEFAULT` (off — the Part 1 sweep
    measured it as a consistent loss), so a caller that passes nothing gets the
    shipped behaviour rather than a second, disagreeing default.

    ``compress`` goes further and snaps the UMAP layout onto a grid of
    *grid_shape* bins, one item per cell, with
    :func:`~vtscore.projection.gridsnap.snap_to_grid` (ShuffleSnap), at the
    price of every item moving a little off its UMAP position.  It names a
    Compress level (:data:`~vtscore.projection.gridsnap.COMPRESS_LEVELS`):
    ``"fully"`` fills a solid grid with no oceans at all, ``"mostly"`` leaves
    the grid 40% spare cells so thin seams stay between clusters, and
    ``"off"`` skips the step; any other name raises :class:`ValueError`
    before the fit starts.  Pass the bin shape the layout will be tiled with
    as *grid_shape*, so the grid lines up with the bins.  Like ``compact`` it
    only engages on the UMAP path, runs after ``compact`` when both are on,
    and defaults to :data:`~vtscore.config.PROJECTION_COMPRESS_DEFAULT`
    (``"off"``).

    Every knob the layout was fit under is stamped onto the returned
    :class:`Projection`, so a persisted layout can later be compared against
    what the active configuration would produce.  Production callers should
    resolve those knobs with
    :func:`~vtscore.projection.params.resolve_projection_params` rather than
    relying on these signature defaults, which know nothing about the dataset's
    embedder or the operator's settings.
    """
    # Force an owned, writable copy (not just contiguity/dtype): *matrix* may
    # be a read-only mmap view (S1's embedding-matrix sidecar,
    # docs/plans/scalability.md), and neither UMAP nor PCA guarantee they
    # never write to their input in place.
    mat = np.array(matrix, dtype=np.float32, copy=True, order="C")
    room = compress_room(compress)
    if mat.ndim != 2:
        raise ValueError(f"matrix must be 2-D (N, d), got shape {mat.shape}")
    n = mat.shape[0]
    if len(ids) != n:
        raise ValueError(f"ids length {len(ids)} != matrix rows {n}")

    projection_id = uuid.uuid4().hex

    def _progress(status: str, message: str, current: int, total: int) -> None:
        if on_progress is not None:
            on_progress(status, message, current, total)

    if n == 0:
        return Projection(projection_id, [], np.empty((0, 2), dtype=np.float32), "trivial")

    if n <= 2 or mat.shape[1] < 2:
        # Too few points (or scalar embeddings) for either UMAP or PCA-2.
        _progress("projecting", "trivial layout", n, n)
        return Projection(projection_id, list(ids), _trivial_layout(n), "trivial")

    if n < min_n_for_umap:
        _progress("projecting", f"PCA fallback ({n} points)", 0, n)
        coords = _pca_layout(mat)
        _progress("projecting", "PCA fallback done", n, n)
        return Projection(projection_id, list(ids), coords, "pca")

    # total=0 keeps the frontend bar in its animated *indeterminate* state for
    # the whole fit (a non-zero total would freeze it at 0/N — the dead airtime
    # this code exists to kill); the message carries the live elapsed-seconds.
    _progress("projecting", f"UMAP fit ({n} points)", 0, 0)

    def _heartbeat(elapsed: int) -> None:
        _progress("projecting", f"UMAP fit ({n} points) — {elapsed}s elapsed", 0, 0)

    coords = _umap_layout(
        mat,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        on_heartbeat=_heartbeat,
    )
    _progress("projecting", "UMAP fit done", n, n)

    coords, grid, grid_room = _post_process(
        coords, compact=compact, room=room, grid_shape=grid_shape, progress=_progress
    )
    return Projection(
        projection_id, list(ids), coords, "umap", n_neighbors, min_dist, compact, random_state, grid, grid_room
    )
