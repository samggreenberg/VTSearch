"""One tree of groups per dataset: cached, saved beside it, and fit when it has none (#5850).

The lifecycle half of Cluster Browse; the tree and its fit are
:mod:`vtscore.projection.cluster_tree`.  It keeps trees as
:mod:`vtscore.projection.similarity_order` keeps the 1-D order.

**Persistence.**  Ids and positions only, no vectors, in the dataset's
container (``cluster_tree.json``) and cached on the
:class:`~vtscore.state.DatasetContext`.  It is a derived cache under the same
carve-out as the similarity order: a pure function of the pickle's medias,
checked against the live ids, the embedder and
:data:`~vtscore.projection.cluster_tree.TREE_METHOD` on read, swept with the
container, and costing only a fit if lost.  A subset's tree (a Browse of some of
the items) is kept in memory only, as its layout is.  Items removed since the
fit are dropped from the tree on the next read; a tree that misses an item is
fit again, under a new ``tree_id``.

**When it is fit.**  With every Browse layout, after the layout is cached and
saved (:func:`vtscore.projection.service.fit_and_install_layout`), so the map
opens without waiting for it.  A layout built before trees existed gets its tree
on the first :func:`request_cluster_tree`.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from vtscore.projection.cluster_tree import (
    TREE_METHOD,
    ClusteringUnavailable,
    ClusterTree,
    fit_cluster_tree,
    require_clusterer,
)

if TYPE_CHECKING:
    from vtscore.projection.similarity_order import SimilarityOrder
    from vtscore.state import DatasetContext

logger = logging.getLogger(__name__)

#: ``(current, total, message)`` progress sink, as the load stages take it.
ProgressFn = Callable[[int, int, str], None]


@dataclass(frozen=True)
class HeldTree:
    """A tree cached on a context, and the state of the items it was last cut down to.

    ``items`` is the context's ``media_revision`` (a whole dataset) or
    ``_subset_content_version`` (a subset); while it holds, the tree is served
    as it is.  ``None`` for a tree nothing has checked yet.
    """

    tree: ClusterTree
    items: int | None


#: One fit at a time per dataset: a layout build and a request racing for the
#: same tree wait on each other instead of fitting twice.
_fit_locks: dict[str, threading.Lock] = {}
_fit_locks_guard = threading.Lock()

#: Makes "is a fit running, else start one" one step.
_request_lock = threading.Lock()


def _fit_lock(dataset_id: str) -> threading.Lock:
    with _fit_locks_guard:
        return _fit_locks.setdefault(dataset_id, threading.Lock())


def _embedder_of(ctx: DatasetContext) -> str:
    """The embedder whose vectors *ctx*'s layouts and tree are fit on."""
    return ctx.routed_embedder("score") or ""


def _items_of(ctx: DatasetContext, subset: bool) -> tuple[int, list[int]]:
    """The live ids a tree of *ctx* must place, and the state they were read at."""
    # The state first: items that change in between leave it behind, so the
    # tree is checked again rather than trusted.
    if subset:
        return ctx._subset_content_version, list(ctx._subset_ids or ())
    revision = ctx.media_revision
    return revision, list(ctx.medias)


def cluster_tree_for(ctx: DatasetContext, *, subset: bool = False) -> ClusterTree | None:
    """*ctx*'s tree over its live items: cached, else read from its container.  Never fits.

    With *subset*, the tree of the items its subset layout holds, which is only
    ever cached.  Items removed since the fit are gone from the answer.
    ``None`` when there is no tree, or none that places every item in the
    embedder's current space.
    """
    items, ids = _items_of(ctx, subset)
    if not ids:
        return None
    held = ctx._subset_cluster_tree if subset else ctx._cluster_tree
    if held is not None and held.items == items:
        return held.tree
    embedder = _embedder_of(ctx)

    def _serves(tree: ClusterTree) -> bool:
        return tree.method == TREE_METHOD and tree.embedder == embedder and tree.covers(ids)

    tree = held.tree if held is not None and _serves(held.tree) else None
    if tree is None and not subset:
        stored = _read(ctx.dataset_id)
        if stored is not None and _serves(stored):
            tree = stored
        elif stored is not None:
            logger.info("The stored cluster tree of %s is out of date; will re-fit.", ctx.dataset_id)
    if tree is None:
        return None
    tree = tree.restricted_to(ids)
    _hold(ctx, HeldTree(tree, items), subset)
    return tree


def _hold(ctx: DatasetContext, held: HeldTree, subset: bool) -> None:
    if subset:
        ctx._subset_cluster_tree = held
    else:
        ctx._cluster_tree = held


def _read(dataset_id: str) -> ClusterTree | None:
    """The tree in the dataset's container, or ``None``."""
    from vtscore.projection.store import pkl_path_for  # noqa: PLC0415

    pkl_path = pkl_path_for(dataset_id)
    if pkl_path is None:
        return None
    from vtscore.datasets.container import read_cluster_tree  # noqa: PLC0415

    payload = read_cluster_tree(pkl_path)
    if payload is None:
        return None
    try:
        return ClusterTree.from_payload(payload)
    except (KeyError, TypeError, ValueError):
        logger.warning("The stored cluster tree of %s is unreadable; will re-fit.", dataset_id, exc_info=True)
        return None


def _persist(dataset_id: str, tree: ClusterTree) -> None:
    """Best-effort save of *tree* into the dataset's container."""
    from vtscore.projection.store import pkl_path_for  # noqa: PLC0415

    pkl_path = pkl_path_for(dataset_id)
    if pkl_path is None:
        return
    try:
        from vtscore.datasets.container import append_cluster_tree  # noqa: PLC0415

        append_cluster_tree(pkl_path, tree.to_payload())
    except Exception:
        logger.warning("Failed to persist the cluster tree of %s", dataset_id, exc_info=True)


def ensure_cluster_tree(
    ctx: DatasetContext,
    sorted_ids: list[int],
    matrix: np.ndarray,
    *,
    subset: bool = False,
    on_progress: ProgressFn | None = None,
) -> ClusterTree | None:
    """*ctx*'s tree: the stored one, else a fit of *matrix* now, cached (and persisted for a whole dataset).

    *matrix* is the one the layout was fit on, row ``i`` being
    ``sorted_ids[i]``.  One fit at a time per dataset: a second caller waits,
    then finds the first one's tree.  ``None`` when *subset* and the user has
    moved on to a subset these ids do not cover, which has no use for the tree.
    """
    from vtscore.projection.params import resolve_projection_params  # noqa: PLC0415

    with _fit_lock(ctx.dataset_id):
        stored = cluster_tree_for(ctx, subset=subset)
        if stored is not None:
            return stored
        if subset and not _still_browsed(ctx, sorted_ids):
            return None
        require_clusterer(len(sorted_ids))
        message = f"Grouping {len(sorted_ids):,} items…"

        def _heartbeat(elapsed: int) -> None:
            if on_progress is not None:
                on_progress(0, 0, f"{message} {elapsed}s")

        if on_progress is not None:
            on_progress(0, 0, message)
        tree = fit_cluster_tree(
            matrix,
            sorted_ids,
            order=_order_for(ctx, sorted_ids, matrix, subset),
            embedder=_embedder_of(ctx),
            random_state=resolve_projection_params(ctx).random_state,
            on_heartbeat=_heartbeat,
        )
        if subset and not _still_browsed(ctx, sorted_ids):
            return None
        _hold(ctx, HeldTree(tree, None), subset)
        if not subset:
            _persist(ctx.dataset_id, tree)
        # Items may have gone while it was fitting.
        return cluster_tree_for(ctx, subset=subset)


def _still_browsed(ctx: DatasetContext, sorted_ids: list[int]) -> bool:
    """Whether *ctx*'s subset is still *sorted_ids*, or what removals left of it."""
    return bool(ctx._subset_ids) and set(ctx._subset_ids) <= set(sorted_ids)


def _order_for(ctx: DatasetContext, sorted_ids: list[int], matrix: np.ndarray, subset: bool) -> SimilarityOrder | None:
    """The 1-D order to list members in: the dataset's own where it has one, else (a subset) one fit here."""
    from vtscore.projection.params import resolve_projection_params  # noqa: PLC0415
    from vtscore.projection.similarity_order import fit_similarity_order, stored_similarity_order  # noqa: PLC0415

    order = stored_similarity_order(ctx, sorted_ids)
    if order is None and subset:
        params = resolve_projection_params(ctx)
        order = fit_similarity_order(
            matrix,
            sorted_ids,
            n_neighbors=params.n_neighbors,
            min_dist=params.min_dist,
            random_state=params.random_state,
        )
    return order


def request_cluster_tree(ctx: DatasetContext, *, subset: bool = False) -> dict[str, Any]:
    """What a view of *ctx*'s groups is told.

    - ``{"status": "ready", "tree": ClusterTree}`` once there is a tree over the
      live items.
    - ``{"status": "building", ...}`` (as
      :func:`~vtscore.projection.service.build_progress` words it) while one is
      on its way.  The tree comes with the layout, so an ask during a layout
      build reports that build, and an ask before any layout starts one.  A
      layout without a tree gets a fit of the tree alone.
    - ``{"status": "error", "error": ...}`` once for a fit that failed; then it
      is forgotten, so the next ask starts over rather than every poll
      re-running a failing fit.
    - ``{"status": "unavailable", "message": ...}`` when the clusterer is not
      installed.

    Raises :class:`~vtscore.projection.service.NothingToProject` (or the
    matrix builders' ``ValueError``) for a dataset with nothing to group, and
    with *subset* when no subset is being browsed.
    """
    from vtscore.concurrency.async_jobs import projection_jobs  # noqa: PLC0415
    from vtscore.projection import service  # noqa: PLC0415

    with _request_lock:
        tree = cluster_tree_for(ctx, subset=subset)
        if tree is not None:
            return {"status": "ready", "tree": tree}
        _items, ids = _items_of(ctx, subset)
        if not ids:
            what = "No subset is being browsed" if subset else "Dataset is empty"
            raise service.NothingToProject(f"{what} — nothing to group.")
        try:
            require_clusterer(len(ids))
        except ClusteringUnavailable as exc:
            return {"status": "unavailable", "message": str(exc)}

        # The job the last ask was told about: a layout build, or a fit of the tree alone.
        waiting_id = ctx._subset_cluster_job_id if subset else ctx._cluster_job_id
        job = projection_jobs.get(waiting_id) if waiting_id else None
        if job is not None:
            if job.status in ("running", "pending"):
                return service.build_progress(job)
            _remember_job(ctx, None, subset)
            if job.status == "error":
                return {"status": "error", "error": job.error or "Grouping the items failed."}
            # Done with no tree over these items (its best-effort fit failed, or
            # they changed under it), or cancelled: start over below.

        layout_id = ctx._subset_job_id if subset else ctx._full_job_id
        job = projection_jobs.get(layout_id) if layout_id else None
        if job is None or job.status not in ("running", "pending"):
            # Names a job only when there is no layout yet, and the build brings the tree.
            started = None if subset else service.build_layout(ctx).get("job_id")
            job = (projection_jobs.get(started) if started else None) or _start_fit(ctx, subset)
        _remember_job(ctx, job.job_id, subset)
        return service.build_progress(job)


def _remember_job(ctx: DatasetContext, job_id: str | None, subset: bool) -> None:
    if subset:
        ctx._subset_cluster_job_id = job_id
    else:
        ctx._cluster_job_id = job_id


def _start_fit(ctx: DatasetContext, subset: bool):
    """Start a fit of the tree alone, on the layout builds' runner."""
    from vtscore.concurrency.async_jobs import projection_jobs  # noqa: PLC0415
    from vtscore.embedding.matrix import get_embedding_matrix, get_embedding_submatrix  # noqa: PLC0415

    embedder = ctx.routed_embedder("score")
    if subset:
        sorted_ids, matrix = get_embedding_submatrix(ctx, list(ctx._subset_ids or ()), embedder)
    else:
        sorted_ids, matrix = get_embedding_matrix(ctx, embedder)
        matrix = matrix.copy()  # so the job is independent of any later change to the dataset
    ids = list(sorted_ids)

    def _run(job):
        from vtscore.state.core import thread_dataset_context  # noqa: PLC0415

        with thread_dataset_context(ctx):
            job.set_phase(1, 1, "grouping items")
            job.result = ensure_cluster_tree(ctx, ids, matrix, subset=subset, on_progress=job.update_progress)

    signature = (ctx.dataset_id, "cluster_tree", subset, tuple(ids))
    return projection_jobs.start(signature, _run, dataset_id=ctx.dataset_id)


__all__ = [
    "HeldTree",
    "cluster_tree_for",
    "ensure_cluster_tree",
    "request_cluster_tree",
]
