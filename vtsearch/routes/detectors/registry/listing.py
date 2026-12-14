"""Detector-registry routes that list detectors and create them.

Endpoints
---------
GET    /api/detectors/registry                        List registered detectors.
GET    /api/detectors/registry/<id>                   One detector, with its labelset.
POST   /api/detectors/registry                        Register a new detector.
POST   /api/detectors/registry/from-labelset/<imp>    Seed a new detector from a label importer.

``POST /from-labelset/<importer>`` takes plugin-dependent fields and declares
no schema (see "Routes with no typed schema" in ``docs/API.md``).
"""

from __future__ import annotations

import logging
import time

from flask import jsonify
from flask_smorest import abort

from vtsearch.errors import error_response
from vtsearch.auth import get_current_user
from vtscore.detectors.embedder_type import detector_embedder_type_from_data
from vtscore.detectors.store import (
    _detector_path,
    _read_detector,
)
from vtsearch.routes.detectors.registry._common import (
    _abort_if_name_taken,
    _create_detector,
    _creation_beta,
    _entry_or_404,
    _require_access,
    detectors_registry_bp,
)
from vtsearch.schemas.detectors import (
    DetectorRegistryCreateRequestSchema,
    DetectorRegistryCreateResponseSchema,
    DetectorRegistryDetailSchema,
    DetectorRegistryListResponseSchema,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GET /api/detectors/registry
# ---------------------------------------------------------------------------


def _fill_type_and_examples(entry: dict) -> None:
    """Set *entry*'s ``embedder_type`` and ``examples``, reading the detector JSON at most once.

    The locked embedder type drives the frontend's type-based compatibility
    gate, and the seed-example list is what the label session reads so
    Autopilot can sort by every media example.  Both normally come from the
    registry entry.  An entry missing either (registered before the field
    existed, or created with no dataset loaded, which leaves the type ``""``)
    falls back to one parse of the detector JSON, and whatever that parse
    learns is written back to the registry so later listings never open the
    file for it again (#5001).  A type the JSON cannot supply either stays
    ``""`` unpersisted (it resolves at first train), and a missing file has
    nothing to persist.
    """
    needs_type = not entry.get("embedder_type")
    needs_examples = "examples" not in entry
    if not (needs_type or needs_examples):
        return
    data = _read_detector(_detector_path(entry.get("name", "")))
    learned: dict = {}
    if needs_type:
        entry["embedder_type"] = detector_embedder_type_from_data(data or {})
        if entry["embedder_type"]:
            learned["embedder_type"] = entry["embedder_type"]
    if needs_examples:
        entry["examples"] = (data or {}).get("examples", [])
        if data is not None:
            learned["examples"] = entry["examples"]
    if not learned:
        return
    from vtscore.detectors.registry import update_detector

    try:
        update_detector(entry["id"], **learned)
    except Exception as exc:
        # A listing must not fail over a cache write; the next one retries.
        logger.warning("Failed to persist %s for detector %s: %s", sorted(learned), entry["id"], exc)


def _aged_off(info: object, now: float) -> bool:
    """Whether one embedder's cache summary says its date has passed (the store's own test)."""
    if not isinstance(info, dict):
        return False
    expires_at = info.get("expires_at")
    return isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool) and now > expires_at


def _age_off_vector_cache(entry: dict, now: float) -> None:
    """Delete *entry*'s aged-off label-vector caches, then set its two Age-Off fields.

    The detector's sweep of ``GET /api/datasets/registry``, which unregisters
    an expired dataset: here only the cached vectors age off, never the
    detector, whose labels hold no vectors
    (:mod:`vtscore.detectors.label_vector_cache`).  The registry entry's cache
    summary says whether any embedder's date has passed, so a listing touches
    the disk only for a detector that has one to delete.

    ``vectors_cached`` is whether any label's vectors are kept, in any
    embedder.  ``vectors_expires_at`` is when the cache of the detector's
    ``embedder`` ages off, else the earliest date among its other caches;
    ``None`` when that cache never ages off, and when nothing is cached.
    """
    from vtscore.detectors import label_vector_cache
    from vtscore.detectors.registry import VECTOR_CACHE_KEY

    summary = entry.get(VECTOR_CACHE_KEY)
    if not isinstance(summary, dict):
        summary = {}
    if any(_aged_off(info, now) for info in summary.values()):
        try:
            label_vector_cache.delete_expired(entry["id"], now=now)
            summary = label_vector_cache.cache_summary(entry["id"])
        except Exception as exc:
            # A listing must not fail over a cache it could not delete.  A read
            # treats an aged-off cache as a miss and deletes it, so leaving it
            # out here shows what a Load would find.
            logger.warning("Failed to delete the aged-off vector cache of detector %s: %s", entry["id"], exc)
            summary = {name: info for name, info in summary.items() if not _aged_off(info, now)}
    cached = {name: info for name, info in summary.items() if isinstance(info, dict) and (info.get("entries") or 0) > 0}
    entry["vectors_cached"] = bool(cached)
    current = cached.get(entry.get("embedder") or "")
    if current is not None:
        entry["vectors_expires_at"] = current.get("expires_at")
    else:
        dates = [info["expires_at"] for info in cached.values() if info.get("expires_at") is not None]
        entry["vectors_expires_at"] = min(dates) if dates else None


#: The sharing binding's keys a listing may show: everything about the
#: container, none of the binding's field values.
_SHARING_STATE_KEYS = ("source_name", "remote_ref", "remote_owner", "last_synced", "integrity", "sync_error")


def _sharing_state(binding: dict | None) -> dict | None:
    """The listing's view of a sharing binding, or ``None`` for a detector that shares nothing."""
    if binding is None:
        return None
    return {key: binding.get(key) for key in _SHARING_STATE_KEYS}


@detectors_registry_bp.route("/api/detectors/registry")
@detectors_registry_bp.response(200, DetectorRegistryListResponseSchema)
def list_registered_detectors():
    """Return detectors visible to the current user, with loaded/AutoFind flags.

    Detectors are user-shared like datasets: each entry is the creator's plus
    anyone the creator added to ``readers`` (or everyone via ``"*"``). The
    response also carries ``created_by``, ``readers``, and ``is_owner`` so the
    dashboard can render the access column and gate the security button.
    An AutoFind detector also carries ``test_verdict``, the newest test
    verdict it keeps (#4526), for the AutoFind tab to show beside it; drafts
    leave it out, so the listing reads no detector file it does not need.
    Every entry carries its sharing state: ``sync_mode`` (``local``,
    ``linked`` for a received read-only copy, ``forked``), ``sharing`` (the
    container it mirrors or owns, without the binding's field values),
    ``sharing_note`` (why that container is not in use here, when it is not)
    and ``forked_from``.  A label-vector cache past its age-off is deleted
    on the way out (the detector stays), and every entry carries
    ``vectors_cached`` and ``vectors_expires_at``, the dashboard's Age-Off.
    """
    from vtscore.detectors.line_verdicts import verdict_summaries
    from vtscore.detectors.registry import get_loaded_detector_ids, list_detectors_for_user
    from vtsearch.settings import get_autofind_detectors

    from vtscore.state.core import get_detector_context

    from vtscore.detectors.registry import sync_mode_of
    from vtscore.labels.binding import (
        deployment_default_labelset_source,
        labelset_source_status,
        sharing_binding,
        sharing_note,
    )

    current_user = get_current_user()
    entries = list_detectors_for_user(current_user)
    loaded_ids = get_loaded_detector_ids()
    autofind_names = set(get_autofind_detectors())
    default_source = deployment_default_labelset_source()
    now = time.time()
    for entry in entries:
        # Where the detector's labels sync to (#4913) - status only, never the
        # binding's field values, which the entry's ``labelset_source`` holds.
        entry["labelset_source_status"] = labelset_source_status(entry, default=default_source)
        # Detector sharing: the mode, the container's state (never the
        # binding's field values) and, when the container's source is not the
        # active one, the note saying why the detector is local-only.
        entry["sync_mode"] = sync_mode_of(entry)
        entry["sharing"] = _sharing_state(sharing_binding(entry))
        entry["sharing_note"] = sharing_note(entry)
        entry["forked_from"] = entry.get("forked_from") or None
        did = entry["id"]
        entry["loaded"] = did in loaded_ids
        entry["autofind"] = entry.get("name", "") in autofind_names
        entry.setdefault("last_trained_at", None)
        entry.setdefault("trained_on", [])
        entry.setdefault("created_by", "default")
        entry.setdefault("readers", [])
        entry["is_owner"] = entry.get("created_by", "default") == current_user
        entry["detector_loaded"] = did in loaded_ids
        # Expose the loaded detector's recorded embedder so the frontend
        # can detect a cross-embedder switch and trigger a label re-embed
        # via /api/detectors/registry/load.  Loaded contexts always win
        # because they reflect the live cache state; for unloaded
        # detectors fall back to the registry's persisted embedder (which
        # is stamped the first time training runs against a dataset).
        if entry["detector_loaded"]:
            ctx = get_detector_context(did)
            ctx_emb = ctx.embedder if ctx is not None else ""
            entry["embedder"] = ctx_emb or entry.get("embedder", "") or ""
        else:
            entry["embedder"] = entry.get("embedder", "") or ""
        _age_off_vector_cache(entry, now)
        _fill_type_and_examples(entry)
        if entry["autofind"]:
            latest = verdict_summaries(_read_detector(_detector_path(entry.get("name", ""))), latest_only=True)
            entry["test_verdict"] = latest[0] if latest else None
    return {"detectors": entries}


# ---------------------------------------------------------------------------
# GET /api/detectors/registry/<detector_id>
# ---------------------------------------------------------------------------


@detectors_registry_bp.route("/api/detectors/registry/<detector_id>", methods=["GET"])
@detectors_registry_bp.response(200, DetectorRegistryDetailSchema)
@detectors_registry_bp.alt_response(403, description="Access denied for the current user.")
@detectors_registry_bp.alt_response(404, description="Detector not found, or its labelset file is missing.")
def get_registered_detector(detector_id: str):
    """Return one detector as its labelset file holds it: name, query, examples and the full labelset.

    The listing's entry is the registry's summary; this is the detector
    itself, for a client that exports or inspects its labels.  The caller
    must be able to access the detector.
    """
    entry = _entry_or_404(detector_id)
    _require_access(entry)
    data = _read_detector(_detector_path(entry.get("name", "")))
    if data is None:
        abort(404, message="Detector labelset file not found")
    data["id"] = detector_id
    # Reflect the effective (legacy-migrated) embedder type in the detail.
    data["embedder_type"] = detector_embedder_type_from_data(data)
    return data


# ---------------------------------------------------------------------------
# POST /api/detectors/registry
# ---------------------------------------------------------------------------


@detectors_registry_bp.route("/api/detectors/registry", methods=["POST"])
@detectors_registry_bp.arguments(DetectorRegistryCreateRequestSchema)
@detectors_registry_bp.response(201, DetectorRegistryCreateResponseSchema)
@detectors_registry_bp.alt_response(400, description="Empty name after stripping, or media_type is 'any'.")
@detectors_registry_bp.alt_response(409, description="A detector with this name already exists.")
def register_detector_route(body: dict):
    """Create a new detector: its labelset file and its registry entry."""
    name = body["name"].strip()
    media_type = body["media_type"].strip()
    text_query = body["text_query"]
    media_example = body["media_example"]

    if not name:
        abort(400, message="name is required")
    if not media_type or media_type == "any":
        abort(400, message="media_type is required (must be a specific type, not 'any')")

    from vtscore.detectors.embedder_type import resolve_detector_embedder_type
    from vtsearch.routes._policy import abort_if_semantic_only_type

    embedder_type, type_err = resolve_detector_embedder_type(body.get("embedder_type", ""))
    if type_err:
        abort(400, message=type_err)
    abort_if_semantic_only_type(embedder_type)

    beta = _creation_beta(body.get("beta"))

    examples = body.get("examples") or []
    if not examples and text_query:
        examples = [{"type": "text", "value": text_query}]
    if not examples and media_example:
        examples = [{"type": "media", "value": media_example}]
    if not media_example:
        # Keep the scalar in sync with the list so legacy readers (dashboard
        # display, Autopilot fallback) see the first media example.
        media_example = next((ex.get("value", "") for ex in examples if ex.get("type") == "media"), "")

    # Media exemplars are good votes the user already cast, so they land in
    # the labelset immediately - origin-keyed and dataset-agnostic, which is
    # what keeps an https:// exemplar alive against an all-local dataset
    # (issue #3045).  Text examples are queries, not labels.
    from vtscore.datasets.labelset import LabelSet
    from vtscore.detectors.media_seeding import labeled_elements_from_examples

    example_labels = labeled_elements_from_examples(examples)

    detector_data = {
        "name": name,
        "text_query": text_query,
        "media_example": media_example,
        "media_type": media_type,
        "examples": examples,
        "created_at": time.time(),
        "embedder_type": embedder_type,
        "labelset": LabelSet(example_labels).to_dict(),
    }
    # A taken name is a 409 (``_create_detector``), never a reuse of the
    # existing file: two detectors sharing one silently overwrite each other's labels.
    entry = _create_detector(detector_data, beta=beta)
    return {"ok": True, "detector": entry}


# ---------------------------------------------------------------------------
# POST /api/detectors/registry/from-labelset/<importer_name>
#
# Plugin-field route: body shape depends on the importer plugin and isn't
# described in the OpenAPI spec.  Runtime validation goes through
# :func:`validate_plugin_args` (per-plugin schema built from the importer's
# :attr:`fields`), so missing required fields / invalid select values
# raise 422.  See "Routes with no typed schema" in ``docs/API.md``.
# ---------------------------------------------------------------------------


def _labels_to_ingest(label_dicts: list[dict]) -> tuple[str, list[dict]]:
    """The active dataset's id and the entries of *label_dicts* whose media it lacks.

    What :func:`_start_imported_labelset_ingest` pulls in, worked out before
    the detector is written so the detector can record it (#5572).
    ``("", [])`` when there is no dataset to ingest into or nothing is missing.
    """
    from vtscore.state.core import get_active_context, is_request_missing_dataset_context

    try:
        ds_ctx = get_active_context()
        if not ds_ctx.dataset_id or is_request_missing_dataset_context(ds_ctx):
            # No dataset to ingest into; the labels stay origin-only until a
            # dataset is loaded and the detector is (re)loaded against it.
            return "", []

        from vtsearch.state import cached_media_lookups, find_missing_entries

        origin_lookup, md5_lookup, name_lookup = cached_media_lookups()
        missing = find_missing_entries(label_dicts, origin_lookup, md5_lookup, name_lookup)
        return (ds_ctx.dataset_id, missing) if missing else ("", [])
    except Exception:
        logger.exception("Resolving imported labelset media failed")
        return "", []


def _start_imported_labelset_ingest(missing: list[dict], entry: dict) -> str:
    """Start the background pull of an imported labelset's *missing* media into the active dataset.

    A labelset is origin-keyed and dataset-agnostic, but everything
    downstream of it - vote state, the labeling grid, and above all
    ``GET /api/labels/export``, which composes its payload from
    ``LabelSet.from_clips_and_votes(active_medias, goods, bads)`` - can only
    see labels whose media resolve to the *active* dataset's medias.  Without
    this step, importing a detector whose labels came from somewhere else
    leaves the right pane showing the imported labels (it reads the labelset)
    while export returns nothing (it reads votes), and the user has to Browse
    Positives / Find / Train first to materialise the media before the labels
    become exportable at all (issue #2690).

    Mirrors what :func:`~vtsearch.routes.labels.importers.run_label_import`
    already does for the in-session label importer, so the two import paths
    land the same media in the same place.  The subsequent detector load then
    restores those labels into votes normally - which is why the caller must
    let this task *finish* before loading the detector, or label restore runs
    against medias that aren't there yet.

    The fetch+embed itself is far too slow to run inline (issue #2703), so it
    goes onto the detector task tracker and reports through the SSE feed.
    *missing* is :func:`_labels_to_ingest`'s answer.  Returns the task id, or
    ``""`` when there is nothing to ingest (no active dataset, or every label
    already resolves).
    """
    if not missing:
        return ""
    try:
        from vtscore.datasets.ingest_task import start_ingest_task
        from vtsearch.state import medias
        from vtsearch.runtime.context_threads import spawn

        detector_id = entry.get("id", "")
        return start_ingest_task(
            missing,
            medias,
            task_id=f"_detingest_{detector_id}",
            name=entry.get("name", detector_id),
            spawn=spawn,
            detector_id=detector_id,
            media_type=entry.get("media_type", "") or "",
        )
    except Exception:
        logger.exception("Ingesting imported labelset media failed")
        return ""


@detectors_registry_bp.route(
    "/api/detectors/registry/from-labelset/<importer_name>",
    methods=["POST"],
)
@detectors_registry_bp.alt_response(
    400,
    description=(
        "Invalid request body, field value, ``beta`` or ``embedder_type``; an embedder type the Semantic-only "
        "lock forbids; the importer rejected the run; or the labels carry no media type, or more than one."
    ),
)
@detectors_registry_bp.alt_response(404, description="Unknown label importer name.")
@detectors_registry_bp.alt_response(409, description="A detector with this name already exists.")
@detectors_registry_bp.alt_response(
    422, description="``name`` or a required field is missing, or a field value is invalid."
)
@detectors_registry_bp.alt_response(500, description="The importer failed, or did not return a list of label dicts.")
def register_detector_from_labelset(importer_name: str):  # noqa: C901
    """Create a detector seeded with labels from a label importer.

    Plugin-dependent body shape: the accepted keys are the named
    plugin's declared ``fields``, so they cannot be enumerated in a
    static OpenAPI schema.  Fetch them at runtime from
    ``GET /api/label-importers``, whose ``fields`` array carries each key's
    ``field_type``, ``required`` flag, and any ``options`` / bounds.
    """
    from vtscore.datasets.ingest import _media_type_from_origin
    from vtscore.datasets.labelset import LabeledElement, LabelSet
    from vtscore.labels.importers import get_label_importer, list_label_importers
    from vtscore.detectors.domain_summary import adopt_domain_summary
    from vtscore.detectors.import_record import build_import_record
    from vtscore.detectors.training_domain import record_ingested_labels
    from vtscore.detectors.registry import update_detector
    from vtsearch.routes._plugins import get_plugin_or_404, run_label_importer_or_error, validate_plugin_args
    from vtsearch.routes._policy import abort_if_semantic_only_type

    importer, err = get_plugin_or_404(get_label_importer, list_label_importers, importer_name, "label importer")
    if err:
        return err
    assert importer is not None  # narrowed by err check

    field_values = validate_plugin_args(importer, extra_keys=("name", "embedder_type", "beta"))

    # ``name``, ``embedder_type`` and ``beta`` are pass-through keys (not
    # declared plugin fields) but are owned by this route.
    # ``validate_plugin_args`` only keeps the keys we list in ``extra_keys``,
    # so the route enforces presence.
    name = str(field_values.pop("name", "") or "").strip()
    if not name:
        abort(422, message="Validation error", errors={"json": {"name": ["Missing data for required field."]}})
    beta = _creation_beta(field_values.pop("beta", None))

    from vtscore.detectors.embedder_type import resolve_detector_embedder_type

    requested_type = str(field_values.pop("embedder_type", "") or "").strip()
    embedder_type_val, type_err = resolve_detector_embedder_type(requested_type)
    if type_err:
        abort(400, message=type_err)
    abort_if_semantic_only_type(embedder_type_val)

    # Checked again when the detector is written; checked now so that a taken
    # name refuses before the importer runs.
    _abort_if_name_taken(name)

    imported, err = run_label_importer_or_error(importer, field_values)
    if imported is None:
        return err
    label_entries, detector_meta = imported

    elements: list[LabeledElement] = []
    detected_types: set[str] = set()
    applied = 0
    skipped = 0
    for entry in label_entries:
        label = entry.get("label", "")
        if label not in ("good", "bad"):
            skipped += 1
            continue
        origin = entry.get("origin")
        if isinstance(origin, dict):
            mt = _media_type_from_origin(origin)
            if mt:
                detected_types.add(mt)
        elements.append(LabeledElement.from_dict(entry))
        applied += 1

    if not detected_types:
        return error_response(
            "Could not infer media type from the imported labels; none of "
            "the entries carry origin information with a detectable type. "
            "Re-export the labels with origin metadata, or use a different "
            "importer.",
            400,
        )
    if len(detected_types) > 1:
        return error_response(
            f"Imported labels span multiple media types: {sorted(detected_types)}. "
            "A detector must be for a single media type.",
            400,
        )

    media_type = next(iter(detected_types))
    labelset = LabelSet(elements)

    detector_data = {
        "name": name,
        "text_query": "",
        "media_example": "",
        "media_type": media_type,
        "examples": [],
        "created_at": time.time(),
        "embedder_type": embedder_type_val,
        "labelset": labelset.to_dict(),
    }
    # A labelset this app exported carries the sending detector's
    # training-domain summary, so the overlap check runs here without its
    # training dataset (#5571), weighed at the labels that came with it (#5572).
    adopt_domain_summary(detector_data, detector_meta, labels_held=len(labelset))
    # The media this import copies into the active dataset are not that
    # dataset's own, so holding them says nothing about where the detector
    # was trained (#5572).
    ingest_dataset_id, missing = _labels_to_ingest([el.to_dict() for el in elements])
    record_ingested_labels(detector_data, ingest_dataset_id, missing)

    entry = _create_detector(
        detector_data,
        beta=beta,
        # The importer, its fields and the time, for the Stats window (#5334).
        imported=build_import_record(importer, field_values, imported_at=detector_data["created_at"]),
    )
    update_detector(entry["id"], last_trained_at=time.time())
    entry["num_training"] = len(labelset)
    entry["last_trained_at"] = time.time()

    # Materialise any imported label whose media isn't in the active dataset,
    # so the labels are exportable / visible immediately instead of only after
    # a Browse Positives / Find / Train pass (issue #2690).  Runs in the
    # background (issue #2703): the caller polls ``ingest_task_id`` on the
    # detector-task SSE channel and must wait for it before loading the
    # detector, since label restore resolves against the ingested medias.
    ingest_task_id = _start_imported_labelset_ingest(missing, entry)

    return jsonify(
        {
            "ok": True,
            "detector": entry,
            "applied": applied,
            "skipped": skipped,
            "num_labels": len(labelset),
            "ingest_task_id": ingest_task_id,
        }
    ), 201
