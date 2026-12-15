"""Flask routes for the Label Importer API.

Built on ``flask_smorest`` so these routes appear in
``/api/openapi.json``.

Endpoints
---------
GET  /api/label-importers
    List all registered label importers with their metadata and field
    definitions.

POST /api/label-importers/field-options/<importer_name>
    Return dropdown options for a dynamic-options field.  Delegates to
    ``get_field_options(field_key, current_values)`` on the importer.

POST /api/label-importers/field-listing/<importer_name>
    List one folder of a ``plugin_path`` field's tree.  Delegates to
    ``get_field_listing(field_key, path, current_values)`` on the importer.

POST /api/label-importers/suggested-name/<importer_name>
    Return the name the importer would give a detector created from the
    current form values.  Delegates to ``default_detector_name(values)``.

POST /api/label-importers/import/<importer_name>
    Run the named label importer. Accepts ``multipart/form-data`` (when
    the importer has a ``"file"`` field) or JSON (for text-only
    importers). The request body shape is plugin-dependent and not
    described in the OpenAPI spec; instead, the body is validated at
    request time via :func:`validate_plugin_args`, which builds a
    marshmallow schema from the named importer's :attr:`fields`
    declaration. Schema-level rejects (missing required field, invalid
    select value) surface as ``422`` with the standard ``errors``
    envelope; handler-level rejects (path traversal, plugin error) keep
    their original HTTP codes (400 / 500) with the standard ``message``
    envelope. See "Routes with no typed schema" in ``docs/API.md``.

POST /api/label-importers/ingest-missing
    Accept a list of missing label entries, re-ingest them from their
    origins, and apply the labels. JSON-only and fully spec'd.

Partial-failure semantics
-------------------------
:func:`_apply_labels` isolates each entry with a per-entry try/except.
If ``apply_label`` raises mid-loop, that entry is recorded in the
``failed`` return list and the loop continues with the remaining
entries.  This addresses logical-bug-audit H31: a single bad entry no
longer aborts the whole import and silently strands the already-applied
labels behind a 500 response.  The handler still runs the downstream
sync block (``sync_labels_to_loaded_detector``, whose write also schedules
the labelset-source push, and ``record_detector_import``) whenever
``applied > 0`` so the in-memory detector, the labelset source, and the
achievement counters all reflect what actually landed.

Background auto-resolve
-----------------------
Entries whose media aren't in the active dataset are pulled in from their
origins, which means one fetch + embed per entry - far too slow to run
inside the request (issue #2703).  :func:`_start_auto_resolve` moves that
onto the ``detector_loading_tasks`` tracker and the import response carries
``ingest_task_id`` / ``ingest_pending_count`` instead of the final numbers.
The task re-applies those labels, re-syncs, and publishes
``{"ingested", "applied", "unresolved", "failed"}`` as its terminal
``ingest_result``, which the client reads off the ``detector-loading-tasks``
SSE channel to report the outcome.
"""

from __future__ import annotations

import logging

from flask import jsonify
from flask_smorest import Blueprint, abort

logger = logging.getLogger(__name__)

from vtscore.datasets.labelset import imported_region_box
from vtscore.datasets.vote_provenance import read_provenance
from vtscore.labels.importers import get_label_importer, list_label_importers
from vtsearch.routes._context import MISSING_CONTEXT_HEADERS, require_dataset_header, require_detector_header
from vtsearch.routes._plugins import (
    get_plugin_or_404,
    plugin_field_listing,
    plugin_field_options,
    run_label_importer_or_error,
    validate_plugin_args,
)
from vtsearch.schemas.datasets.importer_fields import (
    ImporterFieldOptionsRequestSchema,
    ImporterFieldOptionsResponseSchema,
    ImporterSuggestedNameRequestSchema,
    PluginFieldListingRequestSchema,
    PluginFieldListingResponseSchema,
)
from vtsearch.schemas.labels import (
    IngestMissingRequestSchema,
    IngestMissingResponseSchema,
    LabelImporterEntrySchema,
    LabelImporterSuggestedNameResponseSchema,
)
from vtsearch.state import (
    apply_label,
    cached_media_lookups,
    medias,
    find_missing_entries,
    resolve_media_ids,
)
from vtsearch.routes._read_only import READ_ONLY_DESCRIPTION, refuse_linked

label_importers_bp = Blueprint(
    "label_importers",
    __name__,
    description="List and run label importers; resolve missing-media entries.",
)


def _apply_labels(
    label_entries: list[dict],
    origin_lookup: dict[str, list[int]],
    md5_lookup: dict[str, list[int]],
    name_lookup: dict[str, list[int]] | None = None,
) -> tuple[int, int, list[dict]]:
    """Apply label entries to the global vote state.

    Returns ``(applied, skipped, failed)``.  ``failed`` is a list of
    ``{"entry": <original entry>, "error": <message>}`` dicts, one per
    entry whose ``apply_label`` call raised.  A single bad entry never
    aborts the loop (logical-bug-audit H31); the caller is expected to
    surface the ``failed`` list to the user so they can retry just those
    entries.
    """
    applied = 0
    skipped = 0
    failed: list[dict] = []

    for entry in label_entries:
        label = entry.get("label", "")
        if label not in ("good", "bad"):
            skipped += 1
            continue
        cids = resolve_media_ids(entry, origin_lookup, md5_lookup, name_lookup)
        if not cids:
            skipped += 1
            continue

        # A Good's drawn box decides which patch it pools to, so it rides along.
        region_box = imported_region_box(label, entry.get("region_box"))
        try:
            for cid in cids:
                apply_label(
                    cid,
                    label,
                    region_box=region_box,
                    provenance=read_provenance(entry.get("metadata")) or {"flow": "import"},
                )
        except Exception as exc:
            logger.exception("Failed to apply label for entry %r", entry)
            failed.append({"entry": entry, "error": str(exc) or exc.__class__.__name__})
            continue
        applied += 1

    return applied, skipped, failed


def _sync_after_import() -> None:
    """Publish freshly-applied labels: detector, labelset source, achievements.

    Shared by the in-request pass and the background auto-resolve task so the
    dashboard's ``num_training``, the labelset file, and the import
    achievement all reflect whatever actually landed, whichever pass landed
    it.  ``record_detector_import`` dedupes by detector id, so running this
    from both passes counts the import once.
    """
    from vtscore.detectors.label_sync import sync_labels_to_loaded_detector
    from vtsearch.achievements import record_detector_import
    from vtscore.state.core import get_active_detector_context

    sync_labels_to_loaded_detector()
    record_detector_import(get_active_detector_context().detector_id)


def _record_import_on_detector(detector_meta: dict | None, label_entries: list[dict], missing: list[dict]) -> None:
    """Record what an import into the active detector says about where its labels were cast (#5571, #5572).

    The training-domain summary an imported labelset carries is kept on the
    active detector's file, so labels imported into it bring the overlap
    check's reference with them, as they do through the Dashboard's import
    (:func:`~vtscore.detectors.domain_summary.adopt_domain_summary`, which
    decides whether the detector may take it), weighed at the labels
    imported with it.  And *missing*, the entries whose media the import is
    copying into the active dataset, is recorded against that dataset
    (:func:`~vtscore.detectors.training_domain.record_ingested_labels`): the
    dataset holding them says nothing about where the detector was trained.
    """
    from vtscore.detectors.domain_summary import adopt_domain_summary_on_file, count_imported_labels
    from vtscore.detectors.registry import get_detector
    from vtscore.detectors.store import _detector_path
    from vtscore.detectors.training_domain import record_ingested_labels_on_file
    from vtscore.state.core import get_active_context, get_active_detector_context

    det_ctx = get_active_detector_context()
    name = (get_detector(det_ctx.detector_id) or {}).get("name") if det_ctx.detector_id else None
    if not name:
        return
    path = _detector_path(name)
    if detector_meta:
        adopt_domain_summary_on_file(
            path, detector_meta, det_ctx=det_ctx, labels_held=count_imported_labels(label_entries)
        )
    if missing:
        record_ingested_labels_on_file(path, get_active_context().dataset_id, missing, det_ctx=det_ctx)


def _apply_ingested_labels(missing: list[dict], ingested: int) -> dict:
    """Apply *missing*'s labels once their media have been ingested.

    Runs on the ingest task's worker thread (see
    :func:`~vtscore.datasets.ingest_task.start_ingest_task`), which replays
    the request's dataset / detector context, so the lookups and vote writes
    land where the request's first pass did.  The returned dict is published
    as the task's terminal ``ingest_result`` so the client can report the
    same numbers the synchronous response used to carry.
    """
    applied = 0
    failed: list[dict] = []
    if ingested > 0:
        origin_lookup, md5_lookup, name_lookup = cached_media_lookups()
        applied, _, failed = _apply_labels(missing, origin_lookup, md5_lookup, name_lookup)

    unresolved: list[dict] = []
    if ingested < len(missing):
        origin_lookup, md5_lookup, name_lookup = cached_media_lookups()
        unresolved = find_missing_entries(missing, origin_lookup, md5_lookup, name_lookup)

    if applied > 0:
        _sync_after_import()

    return {"applied": applied, "unresolved": len(unresolved), "failed": len(failed)}


def _start_auto_resolve(missing: list[dict]) -> str:
    """Start the background fetch+embed of *missing*, then re-apply their labels.

    Fetching and embedding one file per missing label is far too slow to run
    inside the request (issue #2703), so it goes onto the detector task
    tracker: the caller gets a task id back immediately and watches the
    existing SSE feed for progress and for the terminal ``ingest_result``.
    """
    from vtscore.datasets.ingest_task import start_ingest_task
    from vtscore.state.core import get_active_detector_context
    from vtsearch.runtime.context_threads import spawn

    det_ctx = get_active_detector_context()
    detector_id = det_ctx.detector_id or ""
    return start_ingest_task(
        missing,
        medias,
        task_id=f"_labelingest_{detector_id}",
        name=det_ctx.name or "Label import",
        spawn=spawn,
        detector_id=detector_id,
        after_ingest=lambda ingested: _apply_ingested_labels(missing, ingested),
    )


# ---------------------------------------------------------------------------
# GET /api/label-importers
# ---------------------------------------------------------------------------


@label_importers_bp.route("/api/label-importers", methods=["GET"])
@label_importers_bp.response(200, LabelImporterEntrySchema(many=True))
def get_label_importers():
    """Return a list of all registered label importers."""
    from vtsearch.settings import filter_visible_plugins

    return [imp.to_dict() for imp in filter_visible_plugins("label_importers", list_label_importers())]


# ---------------------------------------------------------------------------
# POST /api/label-importers/field-options/<importer_name>
# ---------------------------------------------------------------------------


@label_importers_bp.route("/api/label-importers/field-options/<importer_name>", methods=["POST"])
@label_importers_bp.arguments(ImporterFieldOptionsRequestSchema)
@label_importers_bp.response(200, ImporterFieldOptionsResponseSchema)
@label_importers_bp.alt_response(400, description="Unknown or non-dynamic field key.")
@label_importers_bp.alt_response(404, description="Unknown importer name.")
@label_importers_bp.alt_response(500, description="get_field_options did not return a list.")
@label_importers_bp.alt_response(501, description="Importer does not implement get_field_options.")
@label_importers_bp.alt_response(502, description="Remote service backing dynamic options raised an error.")
def label_importer_field_options(body: dict, importer_name: str):
    """Return dropdown options for a dynamic-options field on a label importer."""
    importer, err = get_plugin_or_404(get_label_importer, list_label_importers, importer_name, "label importer")
    if err:
        return err
    assert importer is not None

    return plugin_field_options(importer, body)


# ---------------------------------------------------------------------------
# POST /api/label-importers/field-listing/<importer_name>
# ---------------------------------------------------------------------------


@label_importers_bp.route("/api/label-importers/field-listing/<importer_name>", methods=["POST"])
@label_importers_bp.arguments(PluginFieldListingRequestSchema)
@label_importers_bp.response(200, PluginFieldListingResponseSchema)
@label_importers_bp.alt_response(400, description="Unknown or non-plugin_path field key.")
@label_importers_bp.alt_response(404, description="Unknown label importer name.")
@label_importers_bp.alt_response(500, description="get_field_listing did not return a listing.")
@label_importers_bp.alt_response(501, description="Label importer does not implement get_field_listing.")
@label_importers_bp.alt_response(502, description="Remote service backing the listing raised an error.")
def label_importer_field_listing(body: dict, importer_name: str):
    """List one folder of a ``plugin_path`` field's tree on a label importer.

    Same contract as ``POST /api/dataset/import/<name>/listing``: the
    plugin's ``get_field_listing(field_key, path, current_values)`` lists
    one folder of the field's tree, and plugin errors surface as a 502 with
    the original message so the browser can show it inline.
    """
    importer, err = get_plugin_or_404(get_label_importer, list_label_importers, importer_name, "label importer")
    if err:
        return err
    assert importer is not None  # narrowed by err check

    return plugin_field_listing(importer, body)


# ---------------------------------------------------------------------------
# POST /api/label-importers/suggested-name/<importer_name>
# ---------------------------------------------------------------------------


@label_importers_bp.route("/api/label-importers/suggested-name/<importer_name>", methods=["POST"])
@label_importers_bp.arguments(ImporterSuggestedNameRequestSchema)
@label_importers_bp.response(200, LabelImporterSuggestedNameResponseSchema)
@label_importers_bp.alt_response(404, description="Unknown importer name.")
@label_importers_bp.alt_response(502, description="default_detector_name raised an error.")
def label_importer_suggested_name(body: dict, importer_name: str):
    """Return the name the importer would give a detector created from these values.

    Calls the importer's ``default_detector_name(field_values)`` with a
    snapshot of the current form, so the New Detector › Trained form can
    prefill its Detector name box with something human-readable --
    including a label a plugin resolved from an opaque internal selection,
    which no client-side derivation could produce.  The caller decides for
    itself whether to overwrite what the user typed.

    Errors from the plugin are surfaced as a 502 with the original
    message; the frontend treats any failure as "no suggestion", since a
    name hint is never worth blocking an import.
    """
    importer, err = get_plugin_or_404(get_label_importer, list_label_importers, importer_name, "label importer")
    if err:
        return err
    assert importer is not None  # narrowed by err check

    try:
        suggested = importer.default_detector_name(body.get("values") or {})
    except Exception as exc:  # noqa: BLE001 (surface remote-service errors verbatim)
        abort(502, message=str(exc) or type(exc).__name__)

    return {"detector_name": str(suggested or "").strip()}


# ---------------------------------------------------------------------------
# POST /api/label-importers/import/<importer_name>
#
# Plugin-field route: the request body is the importer's declared ``fields``
# (file uploads, free-form params).  Static marshmallow schemas can't
# describe the shape because each importer has its own field list, so the
# OpenAPI spec doesn't list a request body for this route.  Runtime
# validation goes through :func:`validate_plugin_args`, which builds a
# per-plugin schema from the importer's :attr:`fields` declaration and
# raises 422 on schema-level failures (matching the rest of the API).
# ---------------------------------------------------------------------------


@label_importers_bp.route("/api/label-importers/import/<importer_name>", methods=["POST"])
@label_importers_bp.alt_response(
    400,
    description=(
        "No ``X-Dataset-Id`` or ``X-Detector-Id`` header, an invalid request body or field value, "
        "or the importer rejected the run."
    ),
)
@label_importers_bp.alt_response(404, description="Unknown label importer name.")
@label_importers_bp.alt_response(422, description="A required field is missing, or a field value is invalid.")
@label_importers_bp.alt_response(500, description="The importer failed, or did not return a list of label dicts.")
@label_importers_bp.alt_response(409, description=READ_ONLY_DESCRIPTION)
@require_dataset_header
@require_detector_header
@refuse_linked("active")
def run_label_import(importer_name: str):  # noqa: C901
    """Run the named label importer and apply the resulting labels.

    Plugin-dependent body shape: the accepted keys are the named
    plugin's declared ``fields``, so they cannot be enumerated in a
    static OpenAPI schema.  Fetch them at runtime from
    ``GET /api/label-importers``, whose ``fields`` array carries each key's
    ``field_type``, ``required`` flag, and any ``options`` / bounds.
    """
    importer, err = get_plugin_or_404(get_label_importer, list_label_importers, importer_name, "label importer")
    if err:
        return err
    assert importer is not None  # narrowed by err check

    field_values = validate_plugin_args(importer)

    imported, err = run_label_importer_or_error(importer, field_values)
    if imported is None:
        return err
    label_entries, detector_meta = imported

    # Apply labels to global vote state
    origin_lookup, md5_lookup, name_lookup = cached_media_lookups()
    applied, skipped, failed = _apply_labels(label_entries, origin_lookup, md5_lookup, name_lookup)

    # Detect entries that could not be matched at all
    missing = find_missing_entries(label_entries, origin_lookup, md5_lookup, name_lookup)
    # Adjust skipped count: missing entries were already counted as skipped
    # by _apply_labels, but we report them separately now.
    skipped -= len(missing)

    # Sync updated votes into the loaded model so the dashboard reflects
    # the new label count (num_training) immediately.
    if applied > 0:
        _sync_after_import()
    # Before the ingest starts, so no check can count the copied-in media as
    # the dataset's own (#5572).
    _record_import_on_detector(detector_meta, label_entries, missing)

    # Auto-resolve: pull the missing medias in from their origins.  The fetch
    # + embed runs on a background task (issue #2703) and re-applies those
    # labels when it lands, so the counts below describe only the in-request
    # pass; the task publishes its own numbers as ``ingest_result``.
    ingest_task_id = _start_auto_resolve(missing) if missing else ""

    msg = f"Applied {applied} label(s), skipped {skipped}."
    if ingest_task_id:
        msg += f" Resolving {len(missing)} missing element(s) from their sources in the background…"
    if failed:
        msg += f" {len(failed)} element(s) failed to apply (see 'failed' for details)."

    return jsonify(
        {
            "applied": applied,
            "skipped": skipped,
            # Resolution of the missing entries is still in flight, so nothing
            # is known to be unresolvable yet; the ingest task's terminal
            # ``ingest_result`` reports what it couldn't reach.
            "missing_count": 0,
            "missing": [],
            "ingest_task_id": ingest_task_id,
            "ingest_pending_count": len(missing),
            "failed_count": len(failed),
            "failed": failed,
            "message": msg,
        }
    )


# ---------------------------------------------------------------------------
# POST /api/label-importers/ingest-missing
# ---------------------------------------------------------------------------


@label_importers_bp.route("/api/label-importers/ingest-missing", methods=["POST"])
@label_importers_bp.arguments(IngestMissingRequestSchema)
@label_importers_bp.response(200, IngestMissingResponseSchema)
@label_importers_bp.alt_response(400, description=MISSING_CONTEXT_HEADERS)
@label_importers_bp.alt_response(409, description=READ_ONLY_DESCRIPTION)
@require_dataset_header
@require_detector_header
@refuse_linked("active")
def ingest_missing(body: dict):
    """Re-ingest missing medias from their origins, then apply their labels."""
    entries = body["entries"]

    from vtscore.datasets.ingest import ingest_missing_medias

    ingested = ingest_missing_medias(entries, medias)

    # Now apply labels to the newly ingested medias
    origin_lookup, md5_lookup, name_lookup = cached_media_lookups()
    applied, _, failed = _apply_labels(entries, origin_lookup, md5_lookup, name_lookup)

    # Sync updated votes into the loaded model so the dashboard reflects
    # the new label count immediately.
    if applied > 0:
        from vtscore.detectors.label_sync import sync_labels_to_loaded_detector

        sync_labels_to_loaded_detector()

    message = f"Ingested {ingested} media(s), applied {applied} label(s)."
    if failed:
        message += f" {len(failed)} element(s) failed to apply."

    return {
        "ingested": ingested,
        "applied": applied,
        "failed_count": len(failed),
        "failed": failed,
        "message": message,
    }
