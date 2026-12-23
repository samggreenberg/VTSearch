"""Blueprint for dataset-registry routes (the on-disk dataset catalog).

Built on ``flask_smorest`` so these routes appear in
``/api/openapi.json``.

Schema-level validation failures (missing required ``name`` on rename,
missing or wrong-typed ``readers`` on the readers endpoint) surface as
422 with the standard ``errors`` envelope; handler-level rejects (not
loaded, not the creator) keep their HTTP codes (400 / 403 / 404 / 500)
with the standard ``message`` envelope. 404s pass through the app-level
``NotFound`` errorhandler (which renders JSON for ``/api/`` paths rather
than werkzeug's HTML page) and keep their ``abort(404, message=...)``
text.

Endpoints
---------
GET    /api/datasets/registry                       List datasets visible to the user.
POST   /api/datasets/registry/<id>/load             Load a registered dataset from its pkl.
POST   /api/datasets/registry/<id>/coverage-atlas   Build the coverage atlas on demand (large datasets).
GET    /api/datasets/registry/<id>/domain-shift     Typicality of the active dataset under <id>'s atlas.
POST   /api/datasets/registry/<id>/unload           Unload a dataset from memory.
DELETE /api/datasets/registry/<id>                  Remove a dataset from the registry.
PUT    /api/datasets/registry/<id>/rename           Rename a registered dataset.
PUT    /api/datasets/registry/<id>/readers          Update the readers ACL.
GET    /api/datasets/registry/<id>/stats            Return ingest statistics.
GET    /api/datasets/registry/<id>/duplicates       Return the collapsed duplicate sets.
"""

from __future__ import annotations

import gc
from pathlib import Path

from flask_smorest import Blueprint, abort

from vtscore.datasets.load_workers import _warmup_embedder_async
from vtscore.datasets.loader import load_dataset_from_pickle
from vtscore.datasets.stages.finalize import DroppedGroup, drop_incomplete_medias, merge_dropped_groups
from vtscore.datasets.stages.registry import resave_registered_dataset
from vtscore.datasets.registry import (
    add_loaded_id as _reg_add_loaded,
    begin_load as _reg_begin_load,
    can_user_access as _reg_can_access,
    end_load as _reg_end_load,
    get_dataset as _reg_get,
    is_loaded as _reg_is_loaded,
    is_owner as _reg_is_owner,
    list_datasets_for_user as _reg_list_for_user,
    get_loaded_ids as _reg_loaded_ids,
    remove_loaded_id as _reg_remove_loaded,
    rename_dataset as _reg_rename,
    unregister_dataset as _reg_unregister,
    update_dataset as _reg_update,
    update_readers as _reg_update_readers,
)
from vtscore.security.readers import ReadersUpdate
from vtsearch.schemas.datasets.registry import (
    DatasetAutofindRequestSchema,
    DatasetDomainShiftResponseSchema,
    DatasetRegistryDuplicatesResponseSchema,
    DatasetRegistryLoadResponseSchema,
    DatasetRegistryOkResponseSchema,
    DatasetRegistryPreloadEmbedderResponseSchema,
    DatasetRegistryReadersRequestSchema,
    DatasetRegistryReadersResponseSchema,
    DatasetRegistryRenameRequestSchema,
    DatasetRegistryRenameResponseSchema,
    DatasetRegistryStatsResponseSchema,
    DatasetsRegistryListResponseSchema,
)
from vtsearch.state import (
    DatasetContext,
    collapse_duplicates,
    register_context,
    unregister_context,
)
from vtscore.concurrency.progress import CancelledError
from vtscore.concurrency.progress import loading_tasks as _loading_tasks
from vtscore.embedding.matrix import invalidate_embedding_matrix

datasets_registry_bp = Blueprint(
    "datasets_registry",
    __name__,
    description="CRUD over the registered (on-disk) dataset catalog.",
)


@datasets_registry_bp.route("/api/datasets/registry")
@datasets_registry_bp.response(200, DatasetsRegistryListResponseSchema)
def list_registered_datasets():
    """Return registered datasets visible to the current user.

    Each entry includes:
    - ``loaded``: whether the dataset is currently in memory
    """
    from vtsearch.auth import get_current_user

    import time

    entries = _reg_list_for_user(get_current_user())

    now = time.time()
    expired_ids = [e["id"] for e in entries if e.get("expires_at") is not None and now > e["expires_at"]]
    for eid in expired_ids:
        _reg_unregister(eid)
    entries = [e for e in entries if e["id"] not in expired_ids]

    loaded_ids = _reg_loaded_ids()
    from vtscore.media import get_clipper

    for entry in entries:
        ds_id = entry["id"]
        entry["loaded"] = ds_id in loaded_ids
        entry.setdefault("num_dupes", 0)
        entry.setdefault("num_dropped", 0)
        entry.setdefault("embedder", "")
        entry.setdefault("readers", [])
        entry.setdefault("import_group", None)
        entry.setdefault("output_category", "")
        # The concrete embedders this dataset binds.  Legacy entries (registered
        # before the field existed) fall back to their single primary embedder.
        bound = entry.get("bound_embedders")
        if not bound:
            bound = [entry["embedder"]] if entry.get("embedder") else []
            entry["bound_embedders"] = bound
        # The embedder types this dataset supplies, for the detector/dataset
        # compatibility gate.  Fall back to classifying the bound embedders.
        if not entry.get("embedder_types"):
            from vtscore.embedding.binding import dataset_supplied_types

            entry["embedder_types"] = sorted(dataset_supplied_types(bound))
        # One concrete embedder per type (semantic / patch_semantic / structural),
        # so the Combine-Datasets modal can detect per-type conflicts client-side
        # without shipping the capability taxonomy to the frontend.
        from vtscore.embedding.binding import EMBEDDER_TYPES, embedder_of_type

        entry["embedders_by_type"] = {t: name for t in EMBEDDER_TYPES if (name := embedder_of_type(bound, t))}
        # Resolve clipper name to display name; default clippers show as "-"
        raw_clipper = entry.get("clipper", "")
        if raw_clipper:
            if raw_clipper.endswith("_default"):
                entry["clipper"] = "-"
            else:
                try:
                    entry["clipper"] = get_clipper(raw_clipper).display_name
                except KeyError:
                    pass  # keep raw name if clipper not found
    return {"datasets": entries}


def _save_load_repair(dataset_id: str, entry: dict, ctx: DatasetContext, repaired: list[DroppedGroup]) -> None:
    """Keep a repair :func:`drop_incomplete_medias` made while loading, and say so.

    The dataset's file is rewritten without the removed items, so the repair
    happens once; only when that write lands are the items added to the
    entry's dropped list, since a failed write means the next load removes
    them again and would list them twice.  A warning toast names them either
    way.
    """
    from vtscore.concurrency.notifications import notify

    n_removed = sum(g["count"] for g in repaired)
    try:
        resave_registered_dataset(entry, ctx.medias, ctx.coverage_atlas)
    except Exception:
        import logging

        logging.getLogger(__name__).exception("Could not save dataset %s after removing incomplete media", dataset_id)
        outcome = "Saving the repaired dataset failed, so they will be removed again on its next load."
    else:
        recorded = (_reg_get(dataset_id) or entry).get("dropped_groups") or []
        groups = merge_dropped_groups(recorded, repaired)
        _reg_update(dataset_id, dropped_groups=groups, num_dropped=sum(g["count"] for g in groups))
        outcome = "The dataset was saved without them; its Stats window lists them."
    items = [f"{item} — {g['reason']}" if len(repaired) > 1 else item for g in repaired for item in g["items"]]
    reasons = " ".join(f"{g['reason']} ({g['count']:,} item(s))." for g in repaired)
    notify(
        f"Removed {n_removed} item(s) missing a vector",
        level="warning",
        detail=(
            f"{entry.get('name', dataset_id)}: {n_removed:,} item(s) had no vector in one of the dataset's "
            f"spaces, which kept it from being browsed, sorted or trained. {reasons} {outcome}"
        ),
        items=items,
        source="Dataset load",
    )


@datasets_registry_bp.route("/api/datasets/registry/<dataset_id>/load", methods=["POST"])
@datasets_registry_bp.response(200, DatasetRegistryLoadResponseSchema)
@datasets_registry_bp.alt_response(403, description="Access denied for the current user.")
@datasets_registry_bp.alt_response(404, description="Dataset not found, or saved pkl file is missing.")
@datasets_registry_bp.alt_response(410, description="The dataset has expired and been removed.")
def load_registered_dataset(dataset_id: str):  # noqa: C901
    """Load a registered dataset from its saved pkl file.

    If the dataset is already loaded in memory, it is simply activated
    (made the current UI-facing dataset) without re-reading the pkl.
    """
    from vtsearch.auth import get_current_user
    from vtscore.concurrency.progress import clear_thread_progress, set_thread_progress
    from vtsearch.state import (
        build_coverage_atlas_for_context,
        restore_coverage_atlas_from_cache,
        should_auto_build_coverage_atlas,
    )

    entry = _reg_get(dataset_id)
    if entry is None:
        abort(404, message="Dataset not found in registry")

    expires_at = entry.get("expires_at")
    if expires_at is not None:
        import time

        if time.time() > expires_at:
            _reg_unregister(dataset_id)
            abort(410, message="Dataset has expired and has been removed.")

    if not _reg_can_access(dataset_id, get_current_user()):
        abort(403, message="Access denied")

    # Atomically decide our role.  This closes the check-then-act race where
    # two concurrent loads both saw ``is_loaded()`` False (the flag is only set
    # at the *end* of the loader) and spawned twin loaders sharing one task id.
    # The task id is a pure function of the dataset id so a second caller that
    # finds a load already in progress can attach to the same tracker.
    task_id = f"_regload_{dataset_id}"
    load_role = _reg_begin_load(dataset_id)
    if load_role == "loaded":
        return {"ok": True, "message": "Dataset already loaded", "task_id": ""}
    if load_role == "in_progress":
        return {"ok": True, "message": "Dataset load already in progress", "task_id": task_id}

    # load_role == "reserved": we own the load.  Release the reservation on any
    # early failure below (and in the worker's ``finally``) so a retry isn't
    # permanently blocked.
    pkl_path = entry.get("pkl_path", "")
    if not pkl_path or not Path(pkl_path).is_file():
        _reg_end_load(dataset_id)
        abort(404, message=f"Saved dataset file not found: {pkl_path}")

    _LOAD_STEPS = 2  # step 1: load items (read + dedup); step 2: coverage atlas

    # Create a per-task tracker for this load operation.
    tracker = _loading_tasks.create_task(
        task_id,
        entry.get("name", dataset_id),
        dataset_id=dataset_id,
        media_type=entry.get("media_type", ""),
        embedder=entry.get("embedder", ""),
    )
    # Pace the unified bar against the real phase split. Step 1 (pickle read +
    # convert + the near-instant exact-dedup) is seconds at most; step 2 is the
    # coverage atlas, ~10 ms when the cached atlas restores and a hierarchical
    # k-means rebuild when it doesn't. That rebuild is linear in n, measured
    # to 36 500 items at 0.0027 s/item for image and 0.0025 for audio (V100 +
    # cuML): ~1 s at 400 items, 26 s at 10 000, 100 s at 36 500, and ~140 s
    # at COVERAGE_ATLAS_AUTO_THRESHOLD (#3595). Weighting step 2 as the
    # dominant slice keeps a rebuild advancing the bar across its whole span
    # instead of the old equal split, where the instant dedup drove step 2
    # to ~100% and the bar then sat frozen there through the entire rebuild.
    # The split is per media type: an audio pickle's read runs 3.5-16 s, so
    # audio's weights give step 1 0.40 of the bar where image's give it 0.15
    # (#4105). It is the rebuild's split; a restore crosses the coverage slice
    # at once.
    from vtscore import timing

    tracker.set_step_weights(timing.step_weights("dataset_open", media_type=entry.get("media_type", "")))
    tracker.update("loading", "Loading dataset from file...", step=1, total_steps=_LOAD_STEPS)

    def _pickle_progress(status, message, current, total):
        tracker.check_cancelled()
        tracker.update(status, message, current, total, step=1, total_steps=_LOAD_STEPS)

    # Snapshot the user that triggered this load so background settings
    # writes (e.g. autopilot toggles) and settings_source syncs resolve
    # to the right per-user file.
    _request_user = get_current_user()

    def load_task():
        from vtsearch.auth import thread_user

        with thread_user(_request_user):
            try:
                tracker.update("loading", "Preparing…", 0, 0, step=1, total_steps=_LOAD_STEPS)
                # Create a fresh context for this dataset (don't activate yet).
                # It is NOT registered until fully populated below: publishing an
                # empty-then-growing ctx into the global store lets concurrent
                # requests observe a torn, half-loaded dataset (or hit
                # "dictionary changed size during iteration" while the loader
                # mutates ctx.medias unlocked).
                ctx = DatasetContext(dataset_id)
                gc.collect()

                # Set thread-local progress for the pickle loader.
                set_thread_progress(
                    lambda status, msg="", cur=0, tot=0: tracker.update(
                        status, msg, cur, tot, step=1, total_steps=_LOAD_STEPS
                    )
                )
                try:
                    cached_coverage_atlas = load_dataset_from_pickle(
                        Path(pkl_path), ctx.medias, on_progress=_pickle_progress
                    )
                finally:
                    clear_thread_progress()

                tracker.check_cancelled()

                # A dataset saved with an item missing one of its spaces'
                # vectors cannot be browsed, sorted or trained (#3798): remove
                # those items now, and rewrite the file below once the atlas is
                # settled, so this happens on one load only.
                repaired = drop_incomplete_medias(ctx.medias)

                # Exact-MD5 dedup is part of loading (step 1): the pickle was
                # already deduped at import, so on reload this is a near-instant
                # no-op — keeping it out of step 2 stops it from pre-filling the
                # coverage slice and freezing the bar (see set_step_weights).
                def _dedup_progress(current: int, total: int) -> None:
                    tracker.check_cancelled()
                    tracker.update(
                        "loading",
                        "Removing duplicates…",
                        current=current,
                        total=total,
                        step=1,
                        total_steps=_LOAD_STEPS,
                    )

                _dedup_progress(0, 0)
                collapse_duplicates(ctx.medias, on_progress=_dedup_progress)
                invalidate_embedding_matrix(ctx)

                def _coverage_progress(current: int, total: int) -> None:
                    tracker.check_cancelled()
                    tracker.update(
                        "loading",
                        "Building coverage atlas…",
                        current=current,
                        total=total,
                        step=2,
                        total_steps=_LOAD_STEPS,
                    )

                # Reuse the coverage atlas cached in the pickle when its vector
                # set still matches the (post-dedup) medias; only rebuild the
                # hierarchical k-means from scratch when there is no usable
                # cache (older pickles, or a media set that shifted on load).
                # Past the auto-build threshold a missing cache is left absent -
                # the build would cost minutes/GBs and the user can trigger it
                # on demand via the coverage-atlas endpoint.
                restored = restore_coverage_atlas_from_cache(ctx, cached_coverage_atlas)
                if not restored and should_auto_build_coverage_atlas(len(ctx.medias)):
                    _coverage_progress(0, 0)
                    build_coverage_atlas_for_context(ctx, on_progress=_coverage_progress)
                # Fill the coverage slice to completion in every branch (cache
                # restore, rebuild, or deferred-above-threshold) so the unified
                # bar reaches 100% cleanly instead of stalling at the step-1
                # boundary when the tree restored without emitting any progress.
                tracker.update("loading", "Finalizing…", current=1, total=1, step=2, total_steps=_LOAD_STEPS)
                if repaired:
                    # Before the context is published, so nothing else can be
                    # writing to the file (a Browse layout) while it is replaced.
                    tracker.update(
                        "loading", "Saving the repaired dataset…", current=1, total=1, step=2, total_steps=_LOAD_STEPS
                    )
                    _save_load_repair(dataset_id, entry, ctx, repaired)
                # Publish the fully-populated context, THEN flip the loaded flag,
                # so there is never a moment where _loaded_ids says "loaded" but
                # the context store lacks it (or holds a half-filled one).
                register_context(ctx)
                _reg_add_loaded(dataset_id)
                # Update item count and dupe count in case they changed
                num_dupes = sum(
                    1
                    for m in ctx.medias.values()
                    if isinstance(m.get("origin"), dict) and m["origin"].get("importer") == "dupe_set"
                )
                _reg_update(dataset_id, num_items=len(ctx.medias), num_dupes=num_dupes)
                ctx.dataset_display_name = entry.get("name", "")

                # Embedder warm-up runs fire-and-forget so the dashboard row
                # goes green immediately; text sort waits behind its own
                # progress bar on first use if the model isn't ready yet.
                _warmup_embedder_async(ctx.medias)
                # Flip the tracker to "idle" so SSE listeners (the frontend's
                # waitForDatasetLoad) see completion immediately instead of
                # only inferring it once list_tasks() prunes this finished
                # entry several seconds later - the gap that let the Browse
                # button fire its projection-build request against a dataset
                # the frontend hadn't yet promoted to active, 409ing with
                # "Dataset is not loaded".
                tracker.update("idle", "", 0, 0, step=None, total_steps=None)
            except CancelledError:
                unregister_context(dataset_id)
                _reg_remove_loaded(dataset_id)
                gc.collect()
                tracker.update("idle", "", 0, 0, error="Cancelled", step=None, total_steps=None)
            except MemoryError:
                unregister_context(dataset_id)
                _reg_remove_loaded(dataset_id)
                gc.collect()
                tracker.update("idle", "", 0, 0, error="Out of memory: dataset too large.", step=None, total_steps=None)
            except Exception as e:
                import traceback as _tb

                _tb.print_exc()
                unregister_context(dataset_id)
                _reg_remove_loaded(dataset_id)
                error_msg = str(e) or repr(e) or "Unknown error during dataset loading"
                tracker.update("idle", "", 0, 0, error=error_msg, step=None, total_steps=None)
            finally:
                clear_thread_progress()
                _reg_end_load(dataset_id)
                _loading_tasks.mark_finished(task_id)

    from vtsearch.runtime.context_threads import spawn

    # Registered before the thread starts so a cancel arriving in the same
    # instant can tell "not started yet" from "nothing here"; see
    # ``LoadingTasksTracker.set_worker``.
    worker = spawn(load_task, name=f"ds-load-{dataset_id[:8]}", start=False)
    _loading_tasks.set_worker(task_id, worker)
    worker.start()
    return {"ok": True, "message": "Loading started", "task_id": str(task_id) if task_id else ""}


def _atlas_task_id(dataset_id: str) -> str:
    """The ``loading-tasks`` id of *dataset_id*'s on-demand coverage-atlas build."""
    return f"_atlas_{dataset_id[:8]}"


@datasets_registry_bp.route("/api/datasets/registry/<dataset_id>/coverage-atlas", methods=["POST"])
@datasets_registry_bp.response(200, DatasetRegistryLoadResponseSchema)
@datasets_registry_bp.alt_response(400, description="Dataset is not currently loaded.")
@datasets_registry_bp.alt_response(403, description="Access denied for the current user.")
@datasets_registry_bp.alt_response(404, description="Dataset not found.")
def build_dataset_coverage_atlas(dataset_id: str):
    """Build the coverage atlas for a loaded dataset in a background thread.

    Datasets past ``should_auto_build_coverage_atlas`` skip the automatic build
    at load time so they load fast; this endpoint lets the user trigger that
    build on demand.  The dataset must already be loaded in memory.  Progress
    is reported on the ``loading-tasks`` channel of ``GET /api/events`` under
    the returned ``task_id``; the build is cancellable.  Calling it on a
    dataset that already has a tree rebuilds it from scratch; calling it
    while a build is running returns that build's ``task_id`` and starts
    nothing.
    """
    from vtsearch.auth import get_current_user
    from vtsearch.state import (
        build_coverage_atlas_for_context,
        get_active_detector_context,
        get_context,
        resync_coverage_atlas_to_detector,
    )
    from vtscore.state.core import _state_lock

    entry = _reg_get(dataset_id)
    if entry is None:
        abort(404, message="Dataset not found in registry")
    if not _reg_can_access(dataset_id, get_current_user()):
        abort(403, message="Access denied")
    ctx = get_context(dataset_id) if _reg_is_loaded(dataset_id) else None
    if ctx is None:
        abort(400, message="Load the dataset before building its coverage atlas")

    task_id = _atlas_task_id(dataset_id)
    # One build per dataset at a time: a repeat request (a Stats window
    # reopened mid-build) attaches to the running build instead of starting a
    # twin that would replace its task row and race it to install the atlas.
    if _loading_tasks.worker_alive(task_id):
        return {"ok": True, "message": "Coverage atlas build already in progress", "task_id": task_id}

    tracker = _loading_tasks.create_task(
        task_id,
        entry.get("name", dataset_id),
        dataset_id=dataset_id,
        media_type=entry.get("media_type", ""),
        embedder=entry.get("embedder", ""),
    )
    tracker.update("loading", "Building coverage atlas…", 0, 0, step=1, total_steps=1)

    _request_user = get_current_user()

    def build_task():
        from vtsearch.auth import thread_user

        with thread_user(_request_user):
            try:

                def _progress(current: int, total: int) -> None:
                    tracker.check_cancelled()
                    tracker.update("loading", "Building coverage atlas…", current, total, step=1, total_steps=1)

                _progress(0, 0)
                build_coverage_atlas_for_context(ctx, on_progress=_progress)

                # Replay the active detector's votes into the fresh tree when
                # they belong to this dataset, so seen-state is correct right
                # away (mirrors the resync the detector-sync path performs).
                det_ctx = get_active_detector_context()
                if det_ctx is not None and getattr(det_ctx, "votes_dataset_id", None) == dataset_id:
                    with _state_lock:
                        resync_coverage_atlas_to_detector(ctx, det_ctx)
                # Say "done" now, as the load route does: left at "loading",
                # the row reads as still building until list_tasks() prunes
                # it, and the Stats window waits that long to show the atlas.
                tracker.update("idle", "", 0, 0, step=None, total_steps=None)
            except CancelledError:
                ctx.coverage_atlas = None
                tracker.update("idle", "", 0, 0, error="Cancelled", step=None, total_steps=None)
            except Exception as e:
                import traceback as _tb

                _tb.print_exc()
                error_msg = str(e) or repr(e) or "Unknown error building coverage atlas"
                tracker.update("idle", "", 0, 0, error=error_msg, step=None, total_steps=None)
            finally:
                _loading_tasks.mark_finished(task_id)

    from vtsearch.runtime.context_threads import spawn

    # Registered before the thread starts; see ``LoadingTasksTracker.set_worker``.
    worker = spawn(build_task, name=f"atlas-{dataset_id[:8]}", start=False)
    _loading_tasks.set_worker(task_id, worker)
    worker.start()
    return {"ok": True, "message": "Coverage atlas build started", "task_id": str(task_id)}


@datasets_registry_bp.route("/api/datasets/registry/<dataset_id>/domain-shift", methods=["GET"])
@datasets_registry_bp.response(200, DatasetDomainShiftResponseSchema)
@datasets_registry_bp.alt_response(
    400,
    description=(
        "Reference dataset is not loaded or is the active one, embedders differ, the reference has too "
        "few embeddings to calibrate, or either dataset has no embeddings."
    ),
)
@datasets_registry_bp.alt_response(403, description="Access denied for the current user.")
@datasets_registry_bp.alt_response(404, description="Dataset not found.")
def dataset_domain_shift(dataset_id: str):
    """Report domain shift of the active dataset against *dataset_id*.

    *dataset_id* names the **reference** dataset — the one a detector was
    trained on.  Every embedding of the **active** dataset (the
    ``X-Dataset-Id`` header; at most 4 000, sampled) is ranked against the
    reference dataset's own embeddings by a split-conformal kNN, yielding
    typicality p-values that are uniform for an item drawn from the
    reference.  The response summarises them: ``frac_atypical`` is roughly
    the proportion of the active dataset that lies outside the reference
    domain, and ``shifted`` is the headline verdict.  Use it before trusting
    a detector trained on *dataset_id* against the active dataset without
    hands-on verification.

    Works on every embedder, patch embedders included, and needs no coverage
    atlas (#3348; ``docs/experiments/2026-10-23-atlas-node-model-3348/REPORT.md``).
    """
    from vtsearch.auth import get_current_user
    from vtsearch.state import get_active_context
    from vtsearch.domain_overlap import DomainShiftUnavailable, domain_shift_against

    entry = _reg_get(dataset_id)
    if entry is None:
        abort(404, message="Dataset not found in registry")
    if not _reg_can_access(dataset_id, get_current_user()):
        abort(403, message="Access denied")
    try:
        return domain_shift_against(dataset_id, get_active_context())
    except DomainShiftUnavailable as e:
        abort(400, message=str(e))


@datasets_registry_bp.route("/api/datasets/registry/<dataset_id>/autofind", methods=["POST"])
@datasets_registry_bp.arguments(DatasetAutofindRequestSchema, required=False)
@datasets_registry_bp.response(200, DatasetRegistryLoadResponseSchema)
@datasets_registry_bp.alt_response(
    400,
    description=(
        "None of the detectors to run applies to this dataset (its media or embedder types), "
        "or ``detector_ids`` is empty."
    ),
)
@datasets_registry_bp.alt_response(403, description="Access denied for the current user.")
@datasets_registry_bp.alt_response(
    404, description="Dataset not found, or a ``detector_ids`` entry names no detector the caller can access."
)
@datasets_registry_bp.alt_response(409, description="Dataset is not currently loaded.")
def run_dataset_autofind(body: dict, dataset_id: str):
    """Run AutoFind on a loaded dataset, in the background.

    The Dashboard's dataset ⋯ **Run AutoFind** sends no body, and the run scores
    the dataset with every detector on the caller's AutoFind list that applies
    to it.  The Dashboard's big **Find** button sends ``detector_ids``, the
    ticked detectors, and the run scores with those instead: drafts run as they
    are, without being moved to the AutoFind list.

    Without ``detector_ids`` the run sends its results to the caller's AutoFind
    exporter when one is set; with them it sends nothing on its own
    (``POST /api/autofind/runs/<task_id>/export`` does it by hand).  Either way
    the results are kept for the Find Results dialog
    (``GET /api/autofind/runs/<task_id>``).  Progress is reported on the
    ``loading-tasks`` channel of ``GET /api/events`` under the returned
    ``task_id``, on a task keyed to this dataset; its ``autofind`` block carries
    the summary once it finishes.  Cancellable like any loading task.
    """
    from vtsearch.auth import get_current_user
    from vtsearch.runtime.autofind import AutoFindUnavailable, start_autofind_task
    from vtsearch.state import get_context

    if _reg_get(dataset_id) is None:
        abort(404, message="Dataset not found in registry")
    if not _reg_can_access(dataset_id, get_current_user()):
        abort(403, message="Access denied")
    ctx = get_context(dataset_id) if _reg_is_loaded(dataset_id) else None
    if ctx is None:
        abort(409, message="Load the dataset before running AutoFind on it")

    detector_ids = (body or {}).get("detector_ids")
    try:
        task_id = start_autofind_task(
            ctx, trigger="manual" if detector_ids is None else "find", detector_ids=detector_ids
        )
    except AutoFindUnavailable as exc:
        abort(exc.status, message=exc.message)
    return {"ok": True, "message": "AutoFind started", "task_id": task_id}


@datasets_registry_bp.route("/api/datasets/registry/<dataset_id>/unload", methods=["POST"])
@datasets_registry_bp.response(200, DatasetRegistryOkResponseSchema)
@datasets_registry_bp.alt_response(400, description="Dataset is not currently loaded.")
@datasets_registry_bp.alt_response(403, description="Only the dataset creator can unload it.")
@datasets_registry_bp.alt_response(404, description="Dataset not found.")
def unload_registered_dataset(dataset_id: str):
    """Unload a specific dataset from memory.

    The dataset's context is removed, freeing its RAM.  If it was the
    active dataset, the active pointer is cleared.
    """
    from vtsearch.auth import get_current_user

    if _reg_get(dataset_id) is None:
        abort(404, message="Dataset not found")
    if not _reg_is_owner(dataset_id, get_current_user()):
        abort(403, message="Only the dataset creator can unload it")
    if not _reg_is_loaded(dataset_id):
        abort(400, message="This dataset is not currently loaded")
    unregister_context(dataset_id)
    _reg_remove_loaded(dataset_id)
    return {"ok": True}


@datasets_registry_bp.route("/api/datasets/registry/<dataset_id>/preload-embedder", methods=["POST"])
@datasets_registry_bp.response(200, DatasetRegistryPreloadEmbedderResponseSchema)
@datasets_registry_bp.alt_response(403, description="Access denied for the current user.")
@datasets_registry_bp.alt_response(404, description="Dataset not found.")
def preload_dataset_embedder(dataset_id: str):
    """Warm this dataset's embedder in a background daemon thread.

    Called by the dashboard when the user selects a dataset row so that
    the embedder is ready by the time they click Train. Idempotent: the
    background worker exits immediately if the embedder is already in
    memory. Returns ``embedder`` set to the resolved embedder name (or
    ``""`` if no embedder could be resolved for this dataset's media
    type).
    """
    from vtsearch.auth import get_current_user
    from vtscore.embedding.loader import preload_embedder_for_dataset

    if _reg_get(dataset_id) is None:
        abort(404, message="Dataset not found")
    if not _reg_can_access(dataset_id, get_current_user()):
        abort(403, message="Access denied")

    emb_name = preload_embedder_for_dataset(dataset_id)
    return {"ok": True, "embedder": emb_name}


@datasets_registry_bp.route("/api/datasets/registry/<dataset_id>", methods=["DELETE"])
@datasets_registry_bp.response(200, DatasetRegistryOkResponseSchema)
@datasets_registry_bp.alt_response(403, description="Only the dataset creator can delete it.")
@datasets_registry_bp.alt_response(404, description="Dataset not found.")
def delete_registered_dataset(dataset_id: str):
    """Remove a dataset from the registry and delete its pkl file."""
    from vtsearch.auth import get_current_user

    if _reg_get(dataset_id) is None:
        abort(404, message="Dataset not found")
    if not _reg_is_owner(dataset_id, get_current_user()):
        abort(403, message="Only the dataset creator can delete it")

    # If loaded in memory, unload its context.
    if _reg_is_loaded(dataset_id):
        unregister_context(dataset_id)
        _reg_remove_loaded(dataset_id)
    ok = _reg_unregister(dataset_id)
    if not ok:
        abort(404, message="Dataset not found")
    return {"ok": True}


@datasets_registry_bp.route("/api/datasets/registry/<dataset_id>/rename", methods=["PUT"])
@datasets_registry_bp.arguments(DatasetRegistryRenameRequestSchema)
@datasets_registry_bp.response(200, DatasetRegistryRenameResponseSchema)
@datasets_registry_bp.alt_response(400, description="Empty name after stripping.")
@datasets_registry_bp.alt_response(403, description="Only the dataset creator can rename it.")
@datasets_registry_bp.alt_response(404, description="Dataset not found.")
def rename_registered_dataset(body: dict, dataset_id: str):
    """Rename a registered dataset."""
    from vtsearch.auth import get_current_user

    new_name = body["name"].strip()
    if not new_name:
        abort(400, message="name is required")

    if _reg_get(dataset_id) is None:
        abort(404, message="Dataset not found")
    if not _reg_is_owner(dataset_id, get_current_user()):
        abort(403, message="Only the dataset creator can rename it")

    ok = _reg_rename(dataset_id, new_name)
    if not ok:
        abort(404, message="Dataset not found")
    # Also update display name if this dataset is loaded
    if _reg_is_loaded(dataset_id):
        from vtsearch.state import get_context

        ctx = get_context(dataset_id)
        if ctx is not None:
            ctx.dataset_display_name = new_name
    return {"ok": True, "name": new_name}


@datasets_registry_bp.route("/api/datasets/registry/<dataset_id>/readers", methods=["PUT"])
@datasets_registry_bp.arguments(DatasetRegistryReadersRequestSchema)
@datasets_registry_bp.response(200, DatasetRegistryReadersResponseSchema)
@datasets_registry_bp.alt_response(403, description="Only the dataset creator can update readers.")
@datasets_registry_bp.alt_response(404, description="Dataset not found.")
def update_dataset_readers(body: dict, dataset_id: str):
    """Update the readers list for a dataset.  Only the creator may call this.

    Body: ``{"readers": ["alice", "bob"]}``
    Use ``["*"]`` to make the dataset public to all users.
    """
    from vtsearch.auth import get_current_user

    readers = body["readers"]
    outcome = _reg_update_readers(dataset_id, readers, get_current_user())
    if outcome is ReadersUpdate.NOT_CREATOR:
        abort(403, message=outcome.message("dataset"))
    if outcome is ReadersUpdate.NOT_FOUND:
        abort(404, message=outcome.message("dataset"))
    return {"ok": True, "readers": readers}


def _repaired_file_type_counts(dataset_id: str, stored: dict) -> dict:
    """Return usable file-type counts for *dataset_id*, recounting if needed.

    An entry stamped by an older build — or by an importer whose items had no
    filename extension to go on — carries a histogram with everything in one
    unknown bucket, which tells the user nothing.  When the dataset happens to
    be loaded we can do better: recount from the in-memory medias, where
    :func:`~vtscore.datasets.file_types.media_file_type` can sniff the actual
    bytes.  A recount that improves on the stored counts is written back, so
    the repair sticks for later opens (and for when the dataset is unloaded).
    """
    from vtscore.datasets.file_types import count_file_types, counts_are_uninformative
    from vtsearch.state import get_context

    if not counts_are_uninformative(stored):
        return stored
    ctx = get_context(dataset_id)
    if ctx is None:
        return stored
    recounted = count_file_types(ctx.medias.values())
    if counts_are_uninformative(recounted):
        return stored
    _reg_update(dataset_id, file_type_counts=recounted)
    return recounted


def _coverage_atlas_status(dataset_id: str) -> dict | None:
    """Return *dataset_id*'s coverage-atlas state, or ``None`` when it isn't loaded.

    The atlas lives only on the in-memory context, so an unloaded dataset has
    no state to report.  A loaded one past the auto-build threshold loads
    without an atlas (as does one whose on-demand build was cancelled); the
    Stats window offers the build from this.
    """
    from vtsearch.state import COVERAGE_ATLAS_AUTO_THRESHOLD, get_context

    ctx = get_context(dataset_id)
    if ctx is None:
        return None
    # The tracker, not the worker: a build reports "idle" before its thread
    # unwinds, and the window must not read a cancelled build as still running.
    tracker = _loading_tasks.get_tracker(_atlas_task_id(dataset_id))
    return {
        "built": ctx.coverage_atlas is not None,
        "building": tracker is not None and tracker.get()["status"] != "idle",
        "auto_build_threshold": COVERAGE_ATLAS_AUTO_THRESHOLD,
    }


@datasets_registry_bp.route("/api/datasets/registry/<dataset_id>/stats")
@datasets_registry_bp.response(200, DatasetRegistryStatsResponseSchema)
@datasets_registry_bp.alt_response(404, description="Dataset not found.")
def get_dataset_stats(dataset_id: str):
    """Return ingest statistics for a registered dataset."""
    from vtscore.datasets.importers.origin_rows import importer_display_name, origin_rows
    from vtscore.detectors.embedder_sync import embedder_display_name
    from vtscore.media import get_clipper

    entry = _reg_get(dataset_id)
    if entry is None:
        abort(404, message="Dataset not found")

    raw_clipper = entry.get("clipper", "") or ""
    if not raw_clipper or raw_clipper.endswith("_default"):
        clipper_display = ""
    else:
        try:
            clipper_display = get_clipper(raw_clipper).display_name
        except KeyError:
            clipper_display = raw_clipper

    source = entry.get("source") or {}
    embedder = entry.get("embedder", "") or ""
    return {
        # The Dashboard grid's own columns, so the Stats window can show
        # everything the grid does (it covers the grid up while open).
        "name": entry.get("name", ""),
        "media_type": entry.get("media_type", ""),
        "num_items": entry.get("num_items", 0),
        "created_at": entry.get("created_at"),
        "expires_at": entry.get("expires_at"),
        "created_by": entry.get("created_by", ""),
        "readers": entry.get("readers") or [],
        "num_dupes": entry.get("num_dupes", 0),
        # What the import left out for want of a vector (#3798): kept on the
        # entry because the toast that announced it does not survive a reload.
        "num_dropped": entry.get("num_dropped", 0),
        "dropped_groups": entry.get("dropped_groups") or [],
        "file_type_counts": _repaired_file_type_counts(dataset_id, entry.get("file_type_counts") or {}),
        "ingest_started_at": entry.get("ingest_started_at"),
        "ingest_finished_at": entry.get("ingest_finished_at"),
        "origin": entry.get("origin", ""),
        "source": source,
        # The Creation section's rows, worded for a person: the importer's
        # display name, and its params under its own field labels (#5617).
        "importer_display_name": importer_display_name(str(source.get("importer") or "")),
        "source_rows": [row.to_dict() for row in origin_rows(source, media_type=entry.get("media_type", "") or "")],
        "clipper": clipper_display,
        "embedder": embedder,
        "embedder_display_name": embedder_display_name(embedder),
        "coverage_atlas": _coverage_atlas_status(dataset_id),
    }


@datasets_registry_bp.route("/api/datasets/registry/<dataset_id>/duplicates")
@datasets_registry_bp.response(200, DatasetRegistryDuplicatesResponseSchema)
@datasets_registry_bp.alt_response(400, description="Dataset is not currently loaded.")
@datasets_registry_bp.alt_response(403, description="Access denied for the current user.")
@datasets_registry_bp.alt_response(404, description="Dataset not found.")
def get_dataset_duplicates(dataset_id: str):
    """Return the collapsed duplicate sets of a loaded dataset.

    Each set is one ``dupe_set`` representative in the dataset's in-memory
    context, expanded to its full membership so the user can see which items
    were collapsed together and where each one came from.  Duplicate origins
    live only in memory (they are part of each representative's origin dict),
    so the dataset must be loaded.
    """
    from vtsearch.auth import get_current_user
    from vtsearch.state import get_context

    entry = _reg_get(dataset_id)
    if entry is None:
        abort(404, message="Dataset not found in registry")
    if not _reg_can_access(dataset_id, get_current_user()):
        abort(403, message="Access denied")
    ctx = get_context(dataset_id)
    if ctx is None:
        abort(400, message="Load the dataset to browse its duplicates")

    duplicate_sets = []
    for cid in sorted(ctx.medias):
        media = ctx.medias[cid]
        origin = media.get("origin")
        if not (isinstance(origin, dict) and origin.get("importer") == "dupe_set"):
            continue
        members = [
            {
                "md5": member.get("md5", "") or media.get("md5", ""),
                "filename": member.get("filename", ""),
                "category": member.get("category", ""),
                "origin_name": member.get("origin_name", ""),
                "importer": (member.get("origin") or {}).get("importer", ""),
            }
            for member in origin.get("members", [])
        ]
        name = (origin.get("params") or {}).get("name") or media.get("origin_name", "")
        duplicate_sets.append({"name": name, "members": members})
    return {"duplicate_sets": duplicate_sets}
