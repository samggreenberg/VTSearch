"""Multi-dataset, multi-detector Find routes.

Run selected detectors against selected datasets and return merged hit/miss
results.  Each detector's head is sourced from its in-memory
:class:`~vtsearch.state.DetectorContext` (when loaded) or trained on demand
from its on-disk labelset - through
:func:`~vtscore.detectors.labelset_training.labelset_train_and_score`, the same
entry point the load and learned-sort paths use, so one labelset means one
detector no matter which of the two paths produced the verdicts (issue #3525).

Built on ``flask_smorest`` so the routes are described in
``/api/openapi.json``.
"""

from __future__ import annotations

from pathlib import Path
from typing import NoReturn

import numpy as np
from flask_smorest import Blueprint, abort

from vtscore.concurrency.progress import CancelledError, find_progress, update_find_progress
from vtscore.detectors.training import (
    ScoringRows,
    score_rows_with_model,
    scoring_rows_for_snap,
)
from vtsearch.routes._context import (
    MISSING_CONTEXT_HEADERS,
    MISSING_DETECTOR_HEADER,
    require_dataset_header,
    require_detector_header,
)
from vtsearch.routes._progress import find_idle, find_idle_on_crash
from vtsearch.schemas.detectors import (
    FindBoundaryNextQuerySchema,
    FindBoundaryNextResponseSchema,
    FindCancelResponseSchema,
    FindCheckLabelsRequestSchema,
    FindCheckLabelsResponseSchema,
    FindEndSessionResponseSchema,
    FindQueueIdsQuerySchema,
    FindQueueIdsResponseSchema,
    FindRequestSchema,
    FindResponseSchema,
)

detector_find_bp = Blueprint(
    "detector_find",
    __name__,
    description="Run detectors against datasets and return merged hits / "
    "negative hits, plus a pre-flight label-resolution check.",
)


# Number of high-level Find steps: prepare detectors, load data, score.
_FIND_STEPS = 3
#: Timing task name; its step names and shipped weights live in
#: :data:`vtscore.timing.tasks.TASKS`.
_FIND_TASK = "find"


def _load_pkl_for_check(pkl_path: str) -> dict | None:
    """Best-effort load of a pkl file for label resolution.

    Returns the medias-ids-stringified-to-int snapshot, or ``None`` on
    any read / parse error (the check-labels endpoint silently skips
    unreadable datasets).
    """
    from vtscore.datasets.container import read_container  # noqa: PLC0415

    try:
        pkl_data, _meta = read_container(pkl_path)
    except Exception:
        return None
    raw_medias = pkl_data.get("medias", pkl_data)
    temp_medias: dict[int, dict] = {}
    for cid, mdata in raw_medias.items():
        mid = int(cid) if not isinstance(cid, int) else cid
        temp_medias[mid] = {**mdata, "id": mid}
    return temp_medias


def _any_label_resolves_in_pkl(pkl_path: str, labels: list[dict]) -> bool:
    """Return True if at least one label resolves to a media in *pkl_path*."""
    from vtsearch.state import build_media_lookup, resolve_media_ids  # noqa: PLC0415

    temp_medias = _load_pkl_for_check(pkl_path)
    if temp_medias is None:
        return False
    origin_lookup, md5_lookup, _ = build_media_lookup(temp_medias)
    return any(resolve_media_ids(lbl, origin_lookup, md5_lookup) for lbl in labels)


def _detector_has_direct_match(labels: list[dict], dataset_ids: list[str]) -> bool:
    """True if any selected dataset can resolve at least one label."""
    from vtscore.datasets.registry import get_dataset as reg_get_ds  # noqa: PLC0415

    for ds_id in dataset_ids:
        ds = reg_get_ds(ds_id)
        if ds is None:
            continue
        pkl_path = ds.get("pkl_path", "")
        if not pkl_path or not Path(pkl_path).is_file():
            continue
        if _any_label_resolves_in_pkl(pkl_path, labels):
            return True
    return False


def _check_detector_warning(d: dict, dataset_ids: list[str]) -> dict | None:
    """Compute the resolver-fallback warning for one detector, or ``None``.

    Returns ``None`` when the detector is unknown, has no name, has no
    on-disk labelset, has no labels, or already resolves directly via one
    of the selected datasets.

    A label with a vector in the detector's label-vector cache resolved once
    already, so it counts as resolved without being fetched and embedded again
    (:func:`~vtscore.detectors.labelset_vector_cache.cached_vector_element_ids`).
    """
    from vtscore.detectors.resolver import resolve_label_embeddings  # noqa: PLC0415
    from vtscore.detectors.store import _detector_path, _read_detector  # noqa: PLC0415

    name = d.get("name", "")
    if not name:
        return None
    det_data = _read_detector(_detector_path(name))
    if not det_data:
        return None
    labels = det_data.get("labelset", {}).get("labels", [])
    if not labels:
        return None
    if _detector_has_direct_match(labels, dataset_ids):
        return None

    cached, uncached = _split_cached_labels(d.get("id", ""), labels)
    resolved = resolve_label_embeddings(uncached, det_data.get("media_type", "audio"))
    total = cached + resolved.total_count
    resolved_count = cached + resolved.resolved_count
    failed = total - resolved_count
    if failed <= 0:
        return None
    return {
        "detector_name": name,
        "total_labels": total,
        "resolved_labels": resolved_count,
        "failed_labels": failed,
    }


def _split_cached_labels(detector_id: str, labels: list[dict]) -> tuple[int, list[dict]]:
    """How many of *labels* have a cached vector, and the labels that do not.

    Only Good and Bad labels count, as :func:`resolve_label_embeddings` counts
    only those; any other label is passed through for it to skip.
    """
    from vtscore.datasets.labelset import LabeledElement  # noqa: PLC0415
    from vtscore.detectors.labelset_elements import stable_element_id  # noqa: PLC0415
    from vtscore.detectors.labelset_vector_cache import cached_vector_element_ids  # noqa: PLC0415

    ids = [
        stable_element_id(LabeledElement.from_dict(lbl)) if lbl.get("label") in ("good", "bad") else ""
        for lbl in labels
    ]
    hits = cached_vector_element_ids(detector_id, [eid for eid in ids if eid])
    uncached = [lbl for lbl, eid in zip(labels, ids, strict=True) if not eid or eid not in hits]
    return len(labels) - len(uncached), uncached


@detector_find_bp.route("/api/find/check-labels", methods=["POST"])
@detector_find_bp.arguments(FindCheckLabelsRequestSchema)
@detector_find_bp.response(200, FindCheckLabelsResponseSchema)
def find_check_labels(body: dict):
    """Pre-flight check: report how many detector labels can be resolved.

    Takes the same ``detector_ids`` / ``dataset_ids`` payload as ``/api/find``
    and returns per-detector resolution statistics so the frontend can warn
    the user before starting the (potentially expensive) Find operation.
    """
    from vtscore.detectors.registry import get_detector as reg_get_detector  # noqa: PLC0415

    dataset_ids = body["dataset_ids"]
    detector_ids = body["detector_ids"]

    if not dataset_ids or not detector_ids:
        return {"warnings": []}

    warnings: list[dict] = []
    for d_id in detector_ids:
        d = reg_get_detector(d_id)
        if d is None:
            continue
        warning = _check_detector_warning(d, dataset_ids)
        if warning is not None:
            warnings.append(warning)
    return {"warnings": warnings}


def _abort_find(code: int, message: str) -> NoReturn:
    """Reset find_progress to idle and abort with *code* / *message*."""
    find_idle()
    abort(code, message=message)
    raise RuntimeError("unreachable (abort() raises)")  # for type narrowing


def _resolve_find_datasets(dataset_ids: list[str]) -> list[dict]:
    """Resolve dataset IDs to registry entries, asserting each pkl file exists."""
    from vtscore.datasets.registry import get_dataset as reg_get_ds  # noqa: PLC0415

    datasets: list[dict] = []
    for ds_id in dataset_ids:
        ds = reg_get_ds(ds_id)
        if ds is None:
            _abort_find(404, f"Dataset '{ds_id}' not found")
        pkl_path = ds.get("pkl_path", "")
        if not pkl_path or not Path(pkl_path).is_file():
            _abort_find(404, f"Dataset file missing for '{ds.get('name', ds_id)}'")
        datasets.append(ds)
    return datasets


def _resolve_find_detectors(detector_ids: list[str]) -> list[dict]:
    """Resolve detector IDs to registry entries."""
    from vtscore.detectors.registry import get_detector as reg_get_detector  # noqa: PLC0415

    detectors: list[dict] = []
    for d_id in detector_ids:
        d = reg_get_detector(d_id)
        if d is None:
            _abort_find(404, f"Detector '{d_id}' not found")
        detectors.append(d)
    return detectors


def _build_detector_config(d: dict) -> dict:
    """Build a per-detector config carrying both score paths.

    Multi-dataset Find loads each dataset's medias on demand, so the
    embedder check that decides live vs cold has to happen per (detector,
    dataset) pair, not once at config-build time.  We therefore carry
    *both* the live head (when one is cached on the detector context) and
    the on-disk labelset (when present) so the per-dataset dispatcher can
    pick safely (see :func:`_select_scorer`).

    The live head is carried only while it was trained from the labelset on
    disk (:func:`~vtscore.detectors.model_loading.cached_head_is_current`); a
    head left over from before the labels changed is dropped here, and the
    detector scores cold from its current labels (issue #4204).

    Aborts with 400 when the detector has no usable labels in either form.
    """
    from vtscore.datasets.labelset import LabelSet  # noqa: PLC0415
    from vtscore.detectors.embedder_type import detector_embedder_type_from_data  # noqa: PLC0415
    from vtscore.detectors.model_loading import cached_head_is_current  # noqa: PLC0415
    from vtscore.detectors.store import _detector_path, _read_detector  # noqa: PLC0415
    from vtscore.state.core import get_detector_context  # noqa: PLC0415

    from vtscore.detectors.query_head import detector_text_query, is_query_head  # noqa: PLC0415

    config: dict = {"name": d["name"], "detector_id": d["id"]}

    det_ctx = get_detector_context(d["id"])
    det_data = _read_detector(_detector_path(d["name"]))
    labelset = LabelSet.from_dict((det_data or {}).get("labelset") or {})
    # Under the quota a typed-query detector is its query's own set (#4758),
    # drawn on each dataset the Find scores: built there by the cold path, never
    # carried live from the dataset its cached head was cut on.
    text_query = detector_text_query(det_data)
    if (
        det_ctx is not None
        and cached_head_is_current(det_ctx, labelset, text_query)
        and not is_query_head(det_ctx.model)
    ):
        config["live_mlp"] = det_ctx.model
        config["threshold"] = det_ctx.threshold
        config["live_embedder"] = det_ctx.embedder or ""

    if det_data and (det_data.get("labelset", {}).get("labels") or text_query):
        config["detector_data"] = det_data
        config["cold_labelset"] = labelset

    # The detector's locked embedder *type* drives per-(detector, dataset) score
    # routing: for each dataset loaded by Find, the matrix (and any cold retrain)
    # is built in the concrete embedder of this type the dataset supplies, not
    # the dataset's primary vector.  Prefer the loaded context's type, else the
    # on-disk record's (legacy records migration-read their primary name to a
    # type).  Empty for a legacy/typeless detector, which routes via the dataset
    # score precedence - byte-for-byte the pre-routing behaviour on any
    # single-embedder dataset.
    config["embedder_type"] = (det_ctx.embedder_type if det_ctx is not None else "") or (
        detector_embedder_type_from_data(det_data or {})
    )

    if "live_mlp" not in config and "detector_data" not in config:
        _abort_find(400, f"Detector '{d['name']}' has no labels for detection")
    return config


def _find_score_embedder(dc: dict, temp_medias: dict[int, dict]) -> str:
    """The concrete embedder *temp_medias* should be scored in for detector *dc*.

    Routes through the detector's locked embedder type: the concrete embedder of
    that type *temp_medias* binds, else the dataset score precedence (structural
    ▸ patch ▸ text ▸ primary) for a legacy/typeless detector.  This is the
    cross-dataset counterpart of the active-context ``keying_embedder_for_snap``
    call in the find-label / auto-detect routes, so a trio dataset is scored
    against the same role-bound vector the active-context paths use rather than
    each media's primary vector.  Empty only when *temp_medias* is empty.
    """
    from vtscore.embedding.binding import keying_embedder_for_type  # noqa: PLC0415

    return keying_embedder_for_type(dc.get("embedder_type", ""), temp_medias)


def _select_scorer(dc: dict, temp_medias: dict[int, dict]) -> str:
    """Pick ``"live"`` / ``"cold"`` / ``"na"`` for *dc* against *temp_medias*.

    The cached head can only be reused when its embedder matches the space the
    dataset about to be scored resolves to; otherwise the cross-space output is
    silent garbage at best and a ``nn.Linear`` size-mismatch crash at worst
    (H5).  The comparison is against the dataset's *score* embedder for this
    detector's type (:func:`_find_score_embedder`), not its primary vector, so a
    trio dataset whose primary differs from the detector's keying embedder is
    routed to the live head when (and only when) that keying embedder matches.
    When they don't match, fall back to the cold path (which retrains from the
    labelset in that same score embedder), or ``"na"`` if no cold data exists.

    The two paths differ in *provenance*, not in geometry: the cold path
    delegates to the same labelset training the live head came from, so a
    detector routed cold is the detector the user trained, re-derived in this
    dataset's space (issue #3525).
    """
    temp_embedder = _find_score_embedder(dc, temp_medias) if temp_medias else ""
    live_embedder = dc.get("live_embedder", "") or ""
    has_live = "live_mlp" in dc
    has_cold = "detector_data" in dc
    if has_live and (not live_embedder or not temp_embedder or live_embedder == temp_embedder):
        return "live"
    if has_cold:
        return "cold"
    return "na"


def _build_detector_configs(detectors: list[dict]) -> list[dict]:
    """Walk *detectors* and emit one config per detector, with progress updates."""
    configs: list[dict] = []
    for di, d in enumerate(detectors):
        update_find_progress(
            "running",
            f'Preparing detector "{d["name"]}"…',
            current=di + 1,
            total=len(detectors),
            step=1,
            total_steps=_FIND_STEPS,
        )
        configs.append(_build_detector_config(d))
    return configs


def _load_find_dataset_medias(ds: dict) -> dict[int, dict]:
    """Load *ds*'s pkl into a per-find ``temp_medias`` snapshot.

    Aborts with 500 on any load error.  The snapshot is owned by the
    caller and freed after scoring completes.
    """
    from vtscore.datasets.container import read_container  # noqa: PLC0415
    from vtscore.embedding.media_vectors import ensure_embeddings_dict  # noqa: PLC0415

    try:
        pkl_data, _meta = read_container(ds["pkl_path"])
        raw_medias = pkl_data.get("medias", pkl_data)

        temp_medias: dict[int, dict] = {}
        for cid, mdata in raw_medias.items():
            mid = int(cid) if not isinstance(cid, int) else cid
            media = {**mdata, "id": mid}
            # Re-key a legacy single-vector pickle into media["embeddings"] and
            # drop the singular key, then coerce every vector to float32 (the
            # snap is paired against origin-resolved vectors during scoring).
            ensure_embeddings_dict(media)
            embs = media.get("embeddings")
            if isinstance(embs, dict) and embs:
                media["embeddings"] = {n: np.array(v, dtype=np.float32) for n, v in embs.items()}
            temp_medias[mid] = media
        return temp_medias
    except Exception as e:
        _abort_find(500, f"Failed to load dataset '{ds['name']}': {e}")


def _seed_media_results(all_ids: list[int], temp_medias: dict[int, dict], dataset_name: str) -> dict[int, dict]:
    """Build the per-media result skeleton that scorers fill in."""
    media_results: dict[int, dict] = {}
    for cid in all_ids:
        clip = temp_medias[cid]
        media_results[cid] = {
            "id": cid,
            "filename": clip.get("filename", ""),
            "md5": clip.get("md5", ""),
            "origin_name": clip.get("origin_name", clip.get("filename", "")),
            "origin": clip.get("origin"),
            "dataset_name": dataset_name,
            "detector_verdicts": {},
        }
    return media_results


def _record_verdicts(
    media_results: dict[int, dict],
    dc_name: str,
    all_ids: list[int],
    scores: list[float] | None,
    threshold: float,
    fallback_verdict: str | None,
) -> None:
    """Write each detector's verdict for every media id into *media_results*.

    When *scores* is provided, verdicts come from ``score >= threshold``.
    Otherwise *fallback_verdict* (``"Error"`` / ``"N/A"``) is written with
    ``score=0`` for every id.
    """
    if scores is not None:
        for cid, score in zip(all_ids, scores, strict=True):
            verdict = "Good" if score >= threshold else "Bad"
            media_results[cid]["detector_verdicts"][dc_name] = {
                "verdict": verdict,
                "score": round(score, 4),
            }
        return
    for cid in all_ids:
        media_results[cid]["detector_verdicts"][dc_name] = {
            "verdict": fallback_verdict,
            "score": 0,
        }


def _score_with_live_mlp(dc: dict, rows: ScoringRows, all_ids: list[int], media_results: dict[int, dict]) -> None:
    """Score with an already-trained head from a :class:`DetectorContext`.

    The detector keeps its **own** calibrated cut (``det_ctx.threshold``) rather
    than being re-cut against this dataset: the head is fixed, so its threshold
    is a property of that head and the population it was calibrated on, and
    re-fitting per Find corpus would make one media's verdict depend on which
    *other* datasets the run happened to select.  The cold path re-fits because
    it retrains the head per dataset (see :func:`_score_with_cold_detector`);
    this one does not retrain, so it does not re-cut.

    That cut is only meaningful in the geometry it was fitted in, which is why
    the scores here come from :func:`score_rows_with_model` - the region
    max-pool every other scoring path in the app uses - and not from a matmul
    against the image-level matrix.  Since #3525 the cold path builds a head at
    that same geometry, so the two scorers now differ only in where the head
    came from.
    """
    try:
        scores, _best = score_rows_with_model(dc["live_mlp"], rows)
        _record_verdicts(media_results, dc["name"], rows.ids, scores, dc.get("threshold", 0.5), None)
    except Exception:
        _record_verdicts(media_results, dc["name"], all_ids, None, 0.0, "Error")


def _cold_labelset(dc: dict):
    """The parsed :class:`LabelSet` for *dc*'s on-disk detector, memoised on *dc*.

    One Find run scores each detector against every selected dataset, so the
    parse is hoisted out of the per-dataset loop.
    """
    from vtscore.datasets.labelset import LabelSet  # noqa: PLC0415

    labelset = dc.get("cold_labelset")
    if labelset is None:
        labelset = LabelSet.from_dict(dc["detector_data"].get("labelset") or {})
        dc["cold_labelset"] = labelset
    return labelset


def _cold_detector_context(dc: dict):
    """A throwaway :class:`DetectorContext` for *dc*'s cold path, memoised on *dc*.

    :func:`~vtscore.detectors.labelset_embeddings.populate_label_embeddings`
    writes its resolved vectors into ``label_embeddings`` /
    ``label_negative_regions`` / ``label_score_regions`` and stamps ``embedder``
    on the context it is handed.  Find must not hand it the **live** context:
    those caches belong to whatever dataset that detector is loaded against, and
    a cold Find is by definition scoring a different one, so populating them
    here would leave a loaded detector holding another dataset's vectors.  A
    context is a bag of empty dicts (:class:`~vtscore.state.core.DetectorContext`
    has no I/O in ``__init__``), so a private one costs nothing.

    Two fields are load-bearing:

    * ``embedder_type`` is the detector's locked type, which is what
      :func:`~vtscore.detectors.training.detector_score_embedder` routes on.
      Carrying it over makes the delegated path resolve the *same* concrete
      embedder :func:`_find_score_embedder` picks for the rows.
    * ``detector_id`` is deliberately left **empty**.  ``populate_label_embeddings``
      ends by calling ``record_detector_embedder`` to persist the space it
      embedded in, so the smart preload predictor warms the right model next
      session.  That is right for the load path and wrong here: it would write
      the *foreign* dataset's embedder into the registry as the detector's own.
      ``record_detector_embedder`` no-ops on an empty id.
    * ``label_cache_id`` carries the registry id instead, so the labelset pass
      reads and writes the detector's on-disk label-vector cache
      (:mod:`~vtscore.detectors.labelset_vector_cache`): a label resolved from
      its origin in one Find is read from disk in the next.

    The context is kept for the whole run rather than per dataset, so a label
    that has to be resolved from its origin (an importer fetch, plus a
    ``patch_forward`` on a patch detector) is resolved **once** and every
    later dataset reads it from the cache.  Its own embedder-switch guard
    (``_maybe_clear_cache_on_embedder_switch``) drops the cache if a later
    dataset resolves to a different space, which is exactly the case where the
    vectors are not reusable.
    """
    from vtscore.detectors.labelset_vector_cache import cache_id_for_registry_id  # noqa: PLC0415
    from vtscore.state.core import DetectorContext  # noqa: PLC0415

    ctx = dc.get("cold_ctx")
    if ctx is None:
        ctx = DetectorContext(
            "",  # see the docstring: keeps record_detector_embedder a no-op
            name=dc["name"],
            media_type=dc["detector_data"].get("media_type", "") or "",
            embedder_type=dc.get("embedder_type", "") or "",
            label_cache_id=cache_id_for_registry_id(dc.get("detector_id", "") or ""),
        )
        dc["cold_ctx"] = ctx
    return ctx


def _score_with_cold_detector(
    dc: dict,
    temp_medias: dict[int, dict],
    rows: ScoringRows,
    all_ids: list[int],
    media_results: dict[int, dict],
) -> None:
    """Train from the cold detector's labelset and score, at the app's geometry.

    **This is the app's labelset training, not a second one.**  Find used to
    hand-roll it: read each label's image-level vector out of *temp_medias*,
    train, cut.  That silently produced a *different detector* from the same
    labels - a Good vote's ``region_box`` was discarded rather than pooled to
    the raw patch under it, a Bad vote contributed one image vector rather than
    its flooded patch stack, and calibration collapsed per row rather than per
    bag - so a detector the user trained by drawing boxes became a whole-image
    detector the moment Find pointed it at a dataset it was not loaded against
    (issue #3525).  Delegating to
    :func:`~vtscore.detectors.labelset_training.labelset_train_and_score` -
    the same entry point the load and learned-sort paths use - is what makes one
    labelset mean one detector.

    Because the head is now the flooded, region-aware one, *rows* is the
    ordinary max-pooled stack the live path already scores against; the
    image-level pin this path used to need (``region_pooling=False``) went with
    the whole-image head that required it.  The rows are passed through rather
    than rebuilt inside because
    :func:`~vtscore.embedding.matrix.get_region_matrix_for_snap` caches only
    against the *active* dataset context, so every cold detector on this
    snapshot would otherwise restack the corpus.

    The cut is still fitted on the corpus it decides (issue #3516):
    ``labelset_train_and_score`` scores *temp_medias* and fuses the
    fold-anchored population estimator over those same rows, dropping the
    labelled media from the haystack (issue #3308).  Below the usable-fold
    floor the schedule blend answers, exactly as everywhere else.
    """
    from vtscore.detectors.labelset_training import labelset_train_and_score  # noqa: PLC0415
    from vtscore.detectors.query_head import detector_text_query  # noqa: PLC0415
    from vtscore.state import get_calibrate_count, get_calibration_fraction, seed_detector_beta  # noqa: PLC0415

    det_ctx = _cold_detector_context(dc)
    # The same training settings the load and learned-sort paths read.  A cold
    # detector's context has no registry id to look its balance up by, so it
    # is seeded from the detector's JSON: the balance it keeps (#4665), else
    # the user's - what its ``DetectorContext.beta`` would be seeded with on
    # first load (#4413) - cut on the corpus this Find decides.  Leaving these
    # at the call's defaults cut every cold Find with no balance and two
    # calibration splits, whatever the user had set.
    beta = seed_detector_beta(det_ctx, dc["detector_data"])
    labelset = _cold_labelset(dc)
    media_type = dc["detector_data"].get("media_type", "audio")

    # Resolving a label that is not in *temp_medias* costs an importer fetch and
    # (on a patch detector) a patch_forward, so it is the one phase of a cold
    # Find that can run long.  Report it the way /api/find-label reports its own
    # origin resolution, and give the run a cancellation checkpoint while it
    # does - the port this replaced had none, so a Find stuck resolving origins
    # ignored Cancel until it finished.
    def _on_label(_name: str, current: int, total: int) -> None:
        find_progress.check_cancelled()
        update_find_progress(
            "running",
            f'Resolving "{dc["name"]}" labels ({current}/{total})…',
            current=current,
            total=total,
            step=3,
            total_steps=_FIND_STEPS,
        )

    try:
        results, threshold, model = labelset_train_and_score(
            det_ctx,
            labelset,
            media_type=media_type,
            clips_dict=temp_medias,
            calibrate_count=get_calibrate_count(),
            calibration_fraction=get_calibration_fraction(),
            rows=rows,
            on_progress=_on_label,
            beta=beta,
            # A Find hands the detector out: under the label quota it is the
            # Goods' centroid, as Tune and AutoFind give (#4643), or a
            # typed-query detector's own query (#4758).
            label_quota=True,
            text_query=detector_text_query(dc["detector_data"]),
        )
        if model is None:
            _record_verdicts(media_results, dc["name"], all_ids, None, 0.0, "N/A")
            return
        _record_verdicts(
            media_results,
            dc["name"],
            [entry["id"] for entry in results],
            [entry["score"] for entry in results],
            threshold,
            None,
        )
    except CancelledError:
        raise
    except Exception:
        _record_verdicts(media_results, dc["name"], all_ids, None, 0.0, "Error")


def _record_unscored(media_results: dict[int, dict], dc_name: str, all_ids: list[int]) -> None:
    """Write ``"N/A"`` for every media *dc_name* produced no verdict for.

    :func:`~vtscore.detectors.training.scoring_rows_for_snap` skips a media with
    no usable vector in the scored space instead of failing the detector
    (issue #3179), so the scorers report on ``rows.ids``, which can be shorter
    than *all_ids*.  Filling the difference keeps every media in exactly one of
    the hit / miss tables; :func:`_partition_find_results` reads only the
    verdicts that exist, so a silently missing one would drop the media from
    both.
    """
    for cid in all_ids:
        media_results[cid]["detector_verdicts"].setdefault(dc_name, {"verdict": "N/A", "score": 0})


def _partition_find_results(media_results: dict[int, dict]) -> tuple[list[dict], list[dict]]:
    """Split media results into positives (any Good verdict) and negatives."""
    positives: list[dict] = []
    negatives: list[dict] = []
    for mr in media_results.values():
        verdicts = mr["detector_verdicts"]
        if any(v["verdict"] == "Good" for v in verdicts.values()):
            positives.append(mr)
        elif any(v["verdict"] in ("Bad", "Error", "N/A") for v in verdicts.values()):
            negatives.append(mr)
    return positives, negatives


def _score_dataset(
    ds: dict,
    detector_configs: list[dict],
    scored_units: int,
    total_scoring_units: int,
) -> tuple[list[dict], list[dict], int, int, str]:
    """Score one dataset against every detector config.

    Returns ``(positives, negatives, new_scored_units, added_scoring_units,
    media_type)``.  ``media_type`` is the type id of the first media in the
    dataset (used to populate the response's top-level ``media_type``).
    """
    import gc  # noqa: PLC0415

    temp_medias = _load_find_dataset_medias(ds)
    if not temp_medias:
        return [], [], scored_units, 0, ""

    detected_media_type = next(iter(temp_medias.values()), {}).get("media_type", "")

    # The media order is the sorted media ids and is embedder-independent; the
    # score rows themselves are built per detector in *its* score-embedder space
    # (see below), so a trio dataset scores each detector against the role-bound
    # vector instead of every media's primary vector.
    all_ids = sorted(temp_medias.keys())

    # One row stack per distinct score embedder the detectors call for, built
    # lazily and shared across detectors that resolve to the same space (the
    # common single-embedder dataset collapses every detector to one build).
    #
    # These are `scoring_rows_for_snap` rows - the app's single definition of
    # what a detector scores a media at - not an image-level matrix stacked
    # here.  Both scorers read them at that one geometry, because both now score
    # a head the app's own training produced: the live path reuses the cached
    # head, and the cold path re-derives it through `labelset_train_and_score`,
    # which floods a Bad label's patch rows as negatives and calibrates on the
    # max-pooled distribution (issue #3525).  Scoring either one's image-level
    # row alone would read a systematically *lower* quantity than the cut it is
    # compared against, and the detector would under-return.
    #
    # Nothing here is cached by the matrix layer: `get_region_matrix_for_snap`
    # keys its cache to the *active* dataset context and a Find snapshot is
    # never that, so this dict is what stops N detectors over one dataset
    # restacking the corpus N times.  The cold path is handed these same rows
    # rather than building its own.
    rows_cache: dict[str | None, ScoringRows] = {}

    def _rows_for(embedder_name: str | None) -> ScoringRows:
        key = embedder_name or None
        rows = rows_cache.get(key)
        if rows is None:
            rows = scoring_rows_for_snap(temp_medias, key)
            rows_cache[key] = rows
        return rows

    added_units = len(all_ids) * len(detector_configs)
    new_total = total_scoring_units + added_units
    media_results = _seed_media_results(all_ids, temp_medias, ds["name"])

    for dc in detector_configs:
        find_progress.check_cancelled()
        score_label = f'Scoring with "{dc["name"]}" on "{ds["name"]}"…'
        update_find_progress(
            "running",
            score_label,
            current=scored_units,
            total=new_total,
            step=3,
            total_steps=_FIND_STEPS,
        )

        choice = _select_scorer(dc, temp_medias)
        # Building the score-space rows can raise when this dataset lacks the
        # detector's embedder vector (a media missing that role's vector); record
        # an Error verdict for the detector rather than sinking the whole run,
        # matching the scorers' own failure handling.
        try:
            if choice == "live":
                _score_with_live_mlp(dc, _rows_for(dc.get("live_embedder") or None), all_ids, media_results)
            elif choice == "cold":
                score_emb = _find_score_embedder(dc, temp_medias)
                _score_with_cold_detector(
                    dc,
                    temp_medias,
                    _rows_for(score_emb or None),
                    all_ids,
                    media_results,
                )
            else:
                _record_verdicts(media_results, dc["name"], all_ids, None, 0.0, "N/A")
        except CancelledError:
            # A user cancel is not a detector failure: let it unwind the run
            # rather than being flattened into an Error verdict.  The cold path
            # checks the flag while resolving label origins, which is the one
            # phase long enough for a cancel to land inside a single detector.
            raise
        except Exception:
            _record_verdicts(media_results, dc["name"], all_ids, None, 0.0, "Error")
        # The row builder drops media with no usable vector in this space rather
        # than failing the whole detector, so a scorer can return fewer verdicts
        # than there are media.  Name the remainder explicitly - an unmentioned
        # media falls out of both the hit and the miss table.
        _record_unscored(media_results, dc["name"], all_ids)

        scored_units += len(all_ids)
        update_find_progress(
            "running",
            f'Scored "{dc["name"]}" on "{ds["name"]}"',
            current=scored_units,
            total=new_total,
            step=3,
            total_steps=_FIND_STEPS,
        )

    positives, negatives = _partition_find_results(media_results)
    # Drop the score-space row stacks eagerly (temp_medias is freed when this
    # frame returns).  They are captured by the _rows_for closure, so they are
    # cleared in place rather than ``del``'d (deleting a closed-over name is a
    # SyntaxError).
    rows_cache.clear()
    gc.collect()
    return positives, negatives, scored_units, added_units, detected_media_type


@detector_find_bp.route("/api/find", methods=["POST"])
@detector_find_bp.arguments(FindRequestSchema)
@detector_find_bp.response(200, FindResponseSchema)
@detector_find_bp.alt_response(
    400,
    description="Empty datasets/detectors list, or a selected detector has no labels.",
)
@detector_find_bp.alt_response(404, description="A selected dataset or detector ID is unknown / missing.")
@detector_find_bp.alt_response(409, description="Find was cancelled via /api/find/cancel.")
@detector_find_bp.alt_response(500, description="A dataset pkl file could not be loaded.")
def multi_find(body: dict):
    """Run selected detectors on selected datasets and return merged results.

    For each dataset: loads it from its saved pkl, then for each detector runs
    detection.  Returns a merged results table.
    """
    dataset_ids = body["dataset_ids"]
    detector_ids = body["detector_ids"]

    if not dataset_ids:
        _abort_find(400, "No datasets selected")
    if not detector_ids:
        _abort_find(400, "No detectors selected")

    # Clear a leftover cancel flag from a previously-cancelled run so
    # the new operation doesn't trip on it immediately.
    find_progress.reset_cancel()

    update_find_progress(
        "running",
        "Preparing detectors…",
        current=0,
        total=len(detector_ids),
        step=1,
        total_steps=_FIND_STEPS,
    )

    datasets = _resolve_find_datasets(dataset_ids)

    from vtscore import timing  # noqa: PLC0415

    find_media_type = next((ds.get("media_type", "") for ds in datasets if ds.get("media_type")), "")
    find_progress.set_step_weights(timing.step_weights(_FIND_TASK, media_type=find_media_type))

    # Every exit below — success, cancel, abort, and unexpected crash alike —
    # parks the tracker at "idle".  The crash case is the guard's job (see
    # :func:`find_idle_on_crash`).
    with find_idle_on_crash():
        detectors = _resolve_find_detectors(detector_ids)
        detector_configs = _build_detector_configs(detectors)
        detector_names = [dc["name"] for dc in detector_configs]

        all_results: list[dict] = []
        all_negative_results: list[dict] = []
        detected_media_type = ""
        total_scoring_units = 0
        scored_units = 0

        try:
            for di, ds in enumerate(datasets):
                find_progress.check_cancelled()
                ds_label = f'Loading dataset "{ds["name"]}"…'
                update_find_progress(
                    "running",
                    ds_label,
                    current=di,
                    total=len(datasets),
                    step=2,
                    total_steps=_FIND_STEPS,
                )

                positives, negatives, scored_units, added_units, ds_media_type = _score_dataset(
                    ds,
                    detector_configs,
                    scored_units,
                    total_scoring_units,
                )
                all_results.extend(positives)
                all_negative_results.extend(negatives)
                total_scoring_units += added_units
                if not detected_media_type and ds_media_type:
                    detected_media_type = ds_media_type
        except CancelledError:
            _abort_find(409, "Find cancelled")

        find_idle()

        return {
            "results": all_results,
            "negative_results": all_negative_results,
            "datasets": [ds["name"] for ds in datasets],
            "detectors": detector_names,
            "media_type": detected_media_type,
            "multiple_datasets": len(datasets) > 1,
            "multiple_detectors": len(detector_configs) > 1,
            "total_hits": len(all_results),
        }


@detector_find_bp.route("/api/find/cancel", methods=["POST"])
@detector_find_bp.response(200, FindCancelResponseSchema)
def cancel_find():
    """Cancel any in-flight find-style scoring.

    Sets the cancel flag on the shared ``find_progress`` tracker, which
    every scoring path (``/api/find``, ``/api/find-label``, and
    ``/api/auto-detect``) reports progress through. Long-running loops
    poll the flag between iterations and bail out by raising
    :class:`CancelledError`. Always returns 200; calling cancel when
    nothing is running is a no-op.
    """
    find_progress.cancel()
    return {"ok": True}


@detector_find_bp.route("/api/find/end-session", methods=["POST"])
@detector_find_bp.response(200, FindEndSessionResponseSchema)
@detector_find_bp.alt_response(400, description=MISSING_CONTEXT_HEADERS)
@require_dataset_header
@require_detector_header
def end_find_session_route():
    """Discard the active detector's live Find session, if it has one.

    ``/api/find-label`` leaves the detector's in-memory votes holding its own
    call for *every* item in the dataset, flagged ``find_mode`` so they are kept
    out of the labelset.  Those presumptions are not training labels, and the
    Train window reads the same vote dicts - so it must say "I am training now"
    before it reads them, or it shows the whole collection as voted and
    Autopilot lands in a terminal phase on arrival (issue #3212).

    Idempotent: with no session to end this is a no-op that reports
    ``ended = false``.
    """
    from vtscore.detectors.dataset_sync import end_find_session  # noqa: PLC0415

    return {"ok": True, "ended": end_find_session()}


@detector_find_bp.route("/api/find/queue-ids", methods=["GET"])
@detector_find_bp.arguments(FindQueueIdsQuerySchema, location="query")
@detector_find_bp.response(200, FindQueueIdsResponseSchema)
@detector_find_bp.alt_response(400, description=MISSING_DETECTOR_HEADER)
@require_detector_header
def find_queue_ids_route(query: dict):
    """Return the Find work-queue media ids the bulk actions operate over.

    The left work queue (Browse / To Dataset / Export) and the right-panel
    actions scope over the *entire* positive set, which the frontend used to
    derive by scanning the whole client-side ranking.  This endpoint computes it
    server-side from the frozen Find scores + current cutoff + verified set, so a
    windowed client that no longer holds the full order can still act on every
    matching item (``docs/plans/scalability.md`` S3/S17/S19).

    **No frontend caller yet, deliberately.** It is built and tested ahead of
    the ``find-view`` windowing slice that switches ``unverifiedGoodIds`` /
    ``goodIds`` onto it; the two must land atomically, so this half shipped
    first. Not dead code — see the plan above before proposing its removal.

    Empty outside Find mode or before a scoring pass has run.
    """
    from vtsearch.state import find_queue_ids  # noqa: PLC0415

    ids = find_queue_ids(query["filter"])
    return {"ids": ids, "count": len(ids)}


@detector_find_bp.route("/api/find/boundary-next", methods=["GET"])
@detector_find_bp.arguments(FindBoundaryNextQuerySchema, location="query")
@detector_find_bp.response(200, FindBoundaryNextResponseSchema)
@detector_find_bp.alt_response(400, description=MISSING_DETECTOR_HEADER)
@require_detector_header
def find_boundary_next_route(query: dict):
    """Return the next unverified item on the Find boundary walk.

    Walks outward from the cutoff, alternating faces, so "just sit and vote"
    samples the marginal positives and marginal negatives rather than only
    marching up the positive pile.  Computed server-side from the frozen scores +
    cutoff + verified set so it stays correct once the client holds only a
    window of the ranking.  Returns ``{"id": null, "side": null}`` when both
    sides are exhausted (the done state).

    **No frontend caller yet, deliberately** — the same story as
    ``/api/find/queue-ids`` above: it awaits the ``find-view`` windowing slice
    that moves ``advanceToBoundary`` onto it (``docs/plans/scalability.md``
    S3/S17/S19). Not dead code.
    """
    from vtsearch.state import find_boundary_next  # noqa: PLC0415

    return find_boundary_next(query["side"], exclude=query.get("exclude_id"))
