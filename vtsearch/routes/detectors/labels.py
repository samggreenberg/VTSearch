"""Blueprint for detector label routes.

Each detector has an associated labelset persisted on disk alongside its
JSON file.  These routes manage that labelset: saving votes, importing
external labels, listing the labels for the right pane, and serving
per-label previews / thumbnails / toggle-vote actions.

Endpoints
---------
POST /api/detectors/<name>/labels
    Save the current votes as the detector's labelset.

POST /api/detectors/<name>/import-labels/<importer_name>
    Run a label importer and merge results into this detector's labelset.

GET  /api/detectors/<name>/labels-detail
    Return the detector's saved labelset elements with right-pane render data.

GET  /api/detectors/<name>/labels/<element_id>/preview
    Stream the underlying media file for a saved labelset element.

GET  /api/detectors/<name>/labels/<element_id>/thumbnail
    Stream a small thumbnail image for a saved labelset element.

POST /api/detectors/<name>/labels/<element_id>/vote
    Set a saved labelset element's label to an absolute target.

Every route takes the registry's access rule (#5820): the name must be a
registry entry's (a labelset file no entry names is a 404), and the caller must
be its creator or one of its readers (else 403), the rule
``/api/detectors/registry/<id>`` applies.  Training takes access, not
ownership, so a reader may save, import and vote here as on
``PUT /api/detectors/registry/<id>/examples``.  A received detector's 409
``detector_read_only`` (:func:`refuse_linked`) still answers first.

The JSON-shaped routes (save, labels-detail, vote) carry ``flask_smorest``
schemas. ``import-labels`` is on the same smorest blueprint, so it is in the
OpenAPI spec, but its body shape depends on the importer plugin and is not
described there; runtime validation goes through
:func:`validate_plugin_args` so the per-plugin field types are enforced
and schema-level failures surface as 422.  See "Routes with no typed
schema" in ``docs/API.md``.  The
``preview`` and ``thumbnail`` routes serve binary bodies (or a tiny
content-only JSON for text media); they declare their non-default JSON
error responses via ``alt_response`` but no success schema, so OpenAPI
describes the error shape without lying about the success body.
"""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path
from typing import Any

from flask import jsonify, send_file
from flask_smorest import Blueprint, abort

from vtscore.datasets.vote_provenance import normalize_provenance
from vtscore.detectors.store import (
    _detector_path,
    _read_detector,
    _write_detector,
)
from vtscore.detectors.workflow import apply_and_retrain as _apply_and_retrain
from vtsearch.routes._context import require_dataset_header, require_detector_header
from vtsearch.routes._media_response import image_thumbnail_response
from vtsearch.routes.detectors.registry._common import _require_access
from vtsearch.schemas.detectors import (
    DetectorLabelsDetailResponseSchema,
    DetectorLabelVoteRequestSchema,
    DetectorLabelVoteResponseSchema,
    DetectorSaveLabelsResponseSchema,
)
from vtsearch.routes._read_only import READ_ONLY_DESCRIPTION, refuse_linked

logger = logging.getLogger(__name__)

detectors_labels_bp = Blueprint(
    "detectors_labels",
    __name__,
    description="Persist, list, preview, and vote on a detector's labelset.",
)


_MIMETYPE_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
}

_DEFAULT_MIMETYPE_BY_TYPE = {
    "audio": "audio/wav",
    "image": "image/jpeg",
    "video": "video/mp4",
    "document": "application/pdf",
    "text": "text/plain",
}


def _accessible_detector(name: str) -> tuple[dict[str, Any], Path]:
    """The registry entry *name* names and its labelset path, when the caller may read and train it.

    404 when no registry entry has that name: the registry owns every
    detector (#5791), so a labelset file no entry names is not one.  403
    unless the calling user is the detector's creator or one of its readers
    (:func:`~vtsearch.routes.detectors.registry._common._require_access`),
    the rule every id-keyed registry route applies (#5820).
    """
    from vtscore.detectors.registry import find_by_name  # noqa: PLC0415

    entry = find_by_name(name)
    if entry is None:
        abort(404, message=f"Detector '{name}' not found")
    _require_access(entry)
    return entry, _detector_path(entry["name"])


# ---------------------------------------------------------------------------
# POST /api/detectors/<name>/labels
# ---------------------------------------------------------------------------


@detectors_labels_bp.route("/api/detectors/<name>/labels", methods=["POST"])
@detectors_labels_bp.response(200, DetectorSaveLabelsResponseSchema)
@detectors_labels_bp.alt_response(400, description="X-Dataset-Id / X-Detector-Id header missing.")
@detectors_labels_bp.alt_response(403, description="Access denied for the current user.")
@detectors_labels_bp.alt_response(404, description="Detector not found.")
@detectors_labels_bp.alt_response(
    409,
    description=(
        "Detector vote state is not aligned with the active dataset, or the detector is a received,"
        " read-only copy (``error_code: detector_read_only``)."
    ),
)
@require_dataset_header
@require_detector_header
@refuse_linked("name")
def save_detector_labels(name: str):
    """Save the current votes as the detector's labelset.

    Reads good_votes/bad_votes from global state and the current medias to
    build a LabelSet for the *active dataset*, then merges it into the
    detector's persisted labelset and writes it back.  The merge is
    non-destructive across datasets: entries owned by the active dataset are
    reconciled against the current votes, while entries accumulated under
    other datasets are preserved verbatim.  This mirrors
    :func:`~vtscore.detectors.label_sync.sync_labels_to_loaded_detector`, so
    an explicit save never discards the cross-dataset labels that the
    automatic post-vote sync deliberately keeps.

    Requires both context headers: with the request-missing sentinels in
    place, ``validated_vote_snapshot`` reports ``safe=True`` over frozen-empty
    votes/medias.  Because the save now merges rather than full-replaces, a
    header-less request that slips past the 409 guard would reconcile *no*
    active-dataset keys and thus leave the persisted labelset untouched, but
    the ``@require_*_header`` decorators reject it up front regardless.

    Training takes access, not ownership, so a reader may save.
    """
    from vtscore.datasets.labelset import LabelSet
    from vtscore.detectors.dataset_sync import validated_vote_snapshot
    from vtscore.detectors.input_spec import extract_input_spec_from_medias
    from vtscore.detectors.labelset_ops import label_sync_write_lock, merge_labelsets_across_datasets
    from vtscore.detectors.registry import record_detector_training

    entry, path = _accessible_detector(name)

    # The read→compose→write below races the loaded-detector label sync (and
    # the other detector-JSON writers), so it runs under the same lock.
    with label_sync_write_lock:
        data = _read_detector(path)
        if data is None:
            abort(404, message=f"Detector '{name}' not found")

        snap = validated_vote_snapshot()
        if not snap.safe:
            # Refuse to overwrite the on-disk labelset with an empty composition
            # when the (dataset, detector) state can't be proved consistent.
            # Surfacing 409 lets the frontend retry on a stable request instead
            # of silently destroying labels.
            abort(409, message="Cannot save labels: detector vote state is not aligned with the active dataset")
        medias_snap = snap.medias
        current_ls = LabelSet.from_clips_and_votes(
            medias_snap,
            snap.good_votes,
            snap.bad_votes,
            expand_dupes=False,
            vote_region_boxes=snap.vote_region_boxes,
            vote_provenance=snap.vote_provenance,
        )

        # Existing labelset entries that resolve into the active dataset are
        # "owned" by it and get reconciled against the current votes; entries
        # that resolve to nothing were accumulated under other datasets and are
        # preserved verbatim by the merge.
        existing_ls = LabelSet.from_dict(data.get("labelset") or {})
        labelset = merge_labelsets_across_datasets(existing_ls, current_ls, medias_snap)
        data["labelset"] = labelset.to_dict()

        # Capture the active dataset's clipper into the detector's input_spec
        # so downstream consumers (CLI autodetect, labelset-source sync) can
        # tell what input format this detector was trained on.  ``None`` means
        # "no clipper / default clipper"; we drop any previously-stored
        # input_spec in that case so the field stays in sync with reality.
        captured_spec = extract_input_spec_from_medias(medias_snap)
        if captured_spec is not None:
            data["input_spec"] = captured_spec
        elif "input_spec" in data:
            data.pop("input_spec", None)
        _write_detector(path, data)

    record_detector_training(
        entry["id"], len(labelset), dataset_id=snap.dataset_id, labeled_in_dataset=len(current_ls) > 0
    )

    return {
        "success": True,
        "name": name,
        "num_labels": len(labelset),
    }


# ---------------------------------------------------------------------------
# POST /api/detectors/<name>/import-labels/<importer_name>
#
# Plugin-field route: body shape depends on the importer plugin and isn't
# described in the OpenAPI spec.  Runtime validation goes through
# :func:`validate_plugin_args` (per-plugin schema built from the importer's
# :attr:`fields`), so missing required fields / invalid select values
# raise 422.  See "Routes with no typed schema" in ``docs/API.md``.
# ---------------------------------------------------------------------------


def _merge_entries_into_labelset(existing_ls, label_entries: list[dict]) -> tuple[int, int, list[dict]]:
    """Merge imported label entries into ``existing_ls`` in place, deduping.

    Iterates ``label_entries``, skipping entries whose label isn't ``good`` or
    ``bad``.  An entry whose media is already in the labelset **replaces** that
    element (last write wins) rather than being appended beside it, so one
    media never holds two elements under one detector (issue #3174); a re-import
    that merely restates the label it already carries is skipped instead.

    "Already in the labelset" is the union of the element's identities -
    origin *and* md5, per
    :func:`~vtscore.datasets.labelset.element_identity_keys` - so an entry
    naming the same file by a different origin still collapses onto it.

    Returns ``(applied, skipped, new_entries)``: ``new_entries`` are the raw
    dicts the caller resolves and applies to the loaded detector's votes.
    """
    from vtscore.datasets.labelset import LabeledElement, element_identity_keys

    # Map every identity an existing element answers to onto its position, so
    # an incoming entry that matches by *either* origin or md5 finds it.
    index: dict[tuple, int] = {}
    for pos, el in enumerate(existing_ls.elements):
        for key in element_identity_keys(el):
            index.setdefault(key, pos)

    applied = 0
    skipped = 0
    new_entries: list[dict] = []
    for entry in label_entries:
        label = entry.get("label", "")
        if label not in ("good", "bad"):
            skipped += 1
            continue
        elem = LabeledElement.from_dict(entry)
        keys = element_identity_keys(elem)
        pos = next((index[k] for k in keys if k in index), None)
        if pos is not None:
            if existing_ls.elements[pos].label == label:
                skipped += 1
                continue
            existing_ls.elements[pos] = elem
        else:
            pos = len(existing_ls.elements)
            existing_ls.elements.append(elem)
        for key in keys:
            index.setdefault(key, pos)
        new_entries.append(entry)
        applied += 1

    return applied, skipped, new_entries


def _apply_new_entries_if_loaded(reg_entry, applied: int, new_entries: list[dict], name: str) -> tuple[int, bool]:
    """Resolve + apply + retrain the imported entries when the detector is loaded.

    Returns ``(resolved, trained)``; ``(0, False)`` when nothing was applied
    or the detector has no loaded context.
    """
    if applied <= 0:
        return 0, False
    from vtscore.state.core import get_detector_context

    det_ctx = get_detector_context(reg_entry["id"])
    if det_ctx is None:
        return 0, False
    return _apply_and_retrain(reg_entry["id"], det_ctx, new_entries, name)


def _merge_labels_into_detector_file(path: Path, label_entries: list[dict], detector_meta: dict | None = None):
    """Merge *label_entries* into the detector JSON at *path* under the sync lock.

    The read→merge→write races the loaded-detector label sync (and the other
    detector-JSON writers), so it runs under ``label_sync_write_lock``.  The
    file is re-read inside the lock (the route's earlier read only served its
    404 check).  The training-domain summary *detector_meta* carries is kept
    too, when the detector may take it
    (:func:`~vtscore.detectors.domain_summary.adopt_domain_summary`, #5571),
    counted as holding the labels imported with it (#5572).
    Returns ``(existing_ls, applied, skipped, new_entries)``, or ``None`` if
    the detector file vanished.
    """
    from vtscore.datasets.labelset import LabelSet
    from vtscore.detectors.domain_summary import adopt_domain_summary, count_imported_labels
    from vtscore.detectors.labelset_ops import label_sync_write_lock

    with label_sync_write_lock:
        data = _read_detector(path)
        if data is None:
            return None
        existing_ls = LabelSet.from_dict(data.get("labelset") or {})
        applied, skipped, new_entries = _merge_entries_into_labelset(existing_ls, label_entries)
        data["labelset"] = existing_ls.to_dict()
        adopt_domain_summary(data, detector_meta, labels_held=count_imported_labels(label_entries))
        _write_detector(path, data)
    return existing_ls, applied, skipped, new_entries


@detectors_labels_bp.route(
    "/api/detectors/<name>/import-labels/<importer_name>",
    methods=["POST"],
)
@detectors_labels_bp.alt_response(
    400, description="Invalid request body or field value, or the importer rejected the run."
)
@detectors_labels_bp.alt_response(403, description="Access denied for the current user.")
@detectors_labels_bp.alt_response(404, description="Detector not found, or unknown label importer name.")
@detectors_labels_bp.alt_response(422, description="A required field is missing, or a field value is invalid.")
@detectors_labels_bp.alt_response(500, description="The importer failed, or did not return a list of label dicts.")
@detectors_labels_bp.alt_response(409, description=READ_ONLY_DESCRIPTION)
@refuse_linked("name")
def import_labels_into_detector(name: str, importer_name: str):
    """Run a label importer and merge results into this detector's labelset.

    Unlike the regular ``/api/label-importers/import/`` route, this does
    **not** require a dataset to be loaded.  The imported label entries are
    merged directly into the detector's persisted labelset, and the
    detector-registry entry is updated so the dashboard reflects the new
    count.

    When the detector is loaded into memory, the new labels are also resolved
    against the loaded dataset's medias, applied to the detector's votes, and
    a fresh head is trained with a cross-validated threshold, all inside the
    loaded detector context.

    Plugin-dependent body shape: the accepted keys are the named
    plugin's declared ``fields``, so they cannot be enumerated in a
    static OpenAPI schema.  Fetch them at runtime from
    ``GET /api/label-importers``, whose ``fields`` array carries each key's
    ``field_type``, ``required`` flag, and any ``options`` / bounds.

    Training takes access, not ownership, so a reader may import.  Access is
    checked before the importer runs, so a refused caller runs no plugin.
    """
    from vtscore.detectors.registry import update_detector

    entry, path = _accessible_detector(name)
    if _read_detector(path) is None:
        abort(404, message=f"Detector '{name}' not found")

    from vtscore.labels.importers import get_label_importer, list_label_importers
    from vtsearch.routes._plugins import get_plugin_or_404, run_label_importer_or_error, validate_plugin_args

    importer, err = get_plugin_or_404(get_label_importer, list_label_importers, importer_name, "label importer")
    if err:
        return err
    assert importer is not None  # narrowed by err check

    field_values = validate_plugin_args(importer)

    imported, err = run_label_importer_or_error(importer, field_values)
    if imported is None:
        return err
    label_entries, detector_meta = imported

    # ------------------------------------------------------------------
    # 1) Merge into the persisted labelset (always, whether loaded or not)
    # ------------------------------------------------------------------
    merged = _merge_labels_into_detector_file(path, label_entries, detector_meta)
    if merged is None:
        abort(404, message=f"Detector '{name}' not found")
    existing_ls, applied, skipped, new_entries = merged

    update_detector(entry["id"], num_training=len(existing_ls), last_trained_at=time.time())

    # ------------------------------------------------------------------
    # 2) If the detector is loaded, resolve + apply + retrain in context
    # ------------------------------------------------------------------
    resolved, trained = _apply_new_entries_if_loaded(entry, applied, new_entries, name)

    msg = f"Added {applied} label(s) to detector '{name}', skipped {skipped}."
    if resolved > 0:
        msg += f" Resolved {resolved} into the loaded detector."
    if trained:
        msg += " Retrained the detector."
    return jsonify(
        {
            "applied": applied,
            "skipped": skipped,
            "resolved": resolved,
            "trained": trained,
            "num_labels": len(existing_ls),
            "message": msg,
        }
    )


# ---------------------------------------------------------------------------
# GET /api/detectors/<name>/labels-detail
# ---------------------------------------------------------------------------


@detectors_labels_bp.route("/api/detectors/<name>/labels-detail", methods=["GET"])
@detectors_labels_bp.response(200, DetectorLabelsDetailResponseSchema)
@detectors_labels_bp.alt_response(403, description="Access denied for the current user.")
@detectors_labels_bp.alt_response(404, description="Detector not found.")
def get_detector_labels_detail(name: str):
    """Return the detector's saved labelset elements with right-pane render data.

    Each element gets a stable ``id`` (derived from its origin/md5 identity)
    plus ``label``, ``media_type``, display ``name``, and (when the
    element resolves into the active dataset) its current ``cid``,
    ``time`` (click time), and ``score`` (last learned-sort score). An
    element outside the active dataset also says whether it shows blurred:
    the ``blur_rules`` applied to its own stored metadata.

    This is the right pane's data source in label/train mode.  Unlike
    ``/api/votes`` it is *not* gated on the loaded dataset, so detector
    labels survive across dataset switches.
    """
    from vtscore.detectors.labelset_elements import build_labels_detail
    from vtsearch import settings  # noqa: PLC0415

    _entry, path = _accessible_detector(name)
    data = _read_detector(path)
    if data is None:
        abort(404, message=f"Detector '{name}' not found")
    return build_labels_detail(data, blur_rules=settings.get_blur_rules())


# ---------------------------------------------------------------------------
# GET /api/detectors/<name>/labels/<element_id>/preview
#
# Binary response (or a small content-only JSON for text). flask-smorest only
# describes the alt error responses; the success body is not modeled.
# ---------------------------------------------------------------------------


@detectors_labels_bp.route(
    "/api/detectors/<name>/labels/<element_id>/preview",
    methods=["GET"],
)
@detectors_labels_bp.alt_response(403, description="Access denied for the current user.")
@detectors_labels_bp.alt_response(404, description="Detector, element, or media file not found.")
def preview_detector_label(name: str, element_id: str):
    """Stream the underlying media file for a saved labelset element.

    Resolves the element via its origin (using the importer's
    ``resolve_file()`` hook) and serves the raw bytes with a mimetype
    chosen by the detector's ``media_type``.  Returns 404 if the element
    is unknown or its file cannot be located.
    """
    from vtscore.datasets.labelset import LabelSet
    from vtscore.detectors.labelset_elements import find_element_by_id, resolve_element_to_path

    _entry, path = _accessible_detector(name)
    data = _read_detector(path)
    if data is None:
        abort(404, message=f"Detector '{name}' not found")

    labelset = LabelSet.from_dict(data.get("labelset") or {})
    found = find_element_by_id(labelset.elements, element_id)
    if found is None:
        abort(404, message="Label element not found")

    _, elem = found
    media_type = data.get("media_type", "")

    from vtscore.detectors.resolver import resolve_unit_payload

    with resolve_element_to_path(elem) as file_path:
        if file_path is None or not file_path.is_file():
            abort(404, message="Element media file unavailable")

        # The unit's own bytes: a label a converter made (a page of a PDF, a
        # document's text) resolves to the file it was converted from.
        payload = resolve_unit_payload(file_path, elem.origin)
        if payload is None:
            abort(404, message="Element media file unreadable")
        file_bytes, suffix = payload

    if media_type == "text":
        # Universal newlines, as the text-mode read this replaced gave.
        content = file_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n").strip()
        return jsonify(
            {
                "content": content,
                "word_count": len(content.split()),
                "character_count": len(content),
            }
        )

    mimetype = _MIMETYPE_BY_SUFFIX.get(suffix) or _DEFAULT_MIMETYPE_BY_TYPE.get(media_type, "application/octet-stream")
    return send_file(
        io.BytesIO(file_bytes),
        mimetype=mimetype,
        download_name=elem.origin_name or elem.filename or f"label{suffix or ''}",
    )


# ---------------------------------------------------------------------------
# GET /api/detectors/<name>/labels/<element_id>/thumbnail
#
# Binary response. See note above ``preview``.
# ---------------------------------------------------------------------------


def _in_memory_thumbnail_response(media: dict, media_type: str, crop=None):
    """Build a small thumbnail send_file from an in-memory media dict.

    Images: serve the resolved media bytes via the media type's
    ``media_response``, which lazily reads from ``media_path`` / ``media_url``
    when ``media_bytes`` is not held in memory (thin-loaded datasets, e.g. a
    local folder import). This mirrors the center viewer's
    ``/api/medias/<id>/image`` byte resolution so a thumbnail never 404s for an
    item the center can display. Every other type: defer to the media type's
    ``image_response`` (cached waveform / midframe PNG / first PDF page),
    which returns ``None`` for a type with no paintable form. Returns
    ``None`` if no thumbnail can be produced.

    ``crop`` (a normalised region box) restricts an image thumbnail to the
    voted sub-region; ignored for non-image types.
    """
    from vtscore.media import get as get_media_type  # noqa: PLC0415

    try:
        mt = get_media_type(media_type)
    except KeyError:
        return None

    if media_type == "image":
        resp = mt.media_response(media)
        if not isinstance(resp.data, (bytes, bytearray)) or not resp.data:
            return None
        return image_thumbnail_response(bytes(resp.data), resp.mimetype, resp.download_name, crop=crop)

    resp = mt.image_response(media)
    # ``bytes | dict``, as in the image branch above: only bytes are paintable.
    if resp is None or not isinstance(resp.data, (bytes, bytearray)):
        return None
    return send_file(
        io.BytesIO(bytes(resp.data)),
        mimetype=resp.mimetype,
        download_name=resp.download_name,
    )


def _origin_thumbnail_response(file_path: Path, media_type: str, elem, crop=None):
    """Build a thumbnail response from an on-disk file resolved via origin.

    ``crop`` (a normalised region box) restricts an image thumbnail to the
    voted sub-region; ignored for non-image types.
    """
    if media_type == "image":
        from vtscore.detectors.resolver import resolve_unit_payload  # noqa: PLC0415

        # A page a converter rendered resolves to its PDF: paint the page.
        payload = resolve_unit_payload(file_path, elem.origin)
        if payload is None:
            abort(404, message="Element media file unreadable")
        image_bytes, suffix = payload
        mimetype = _MIMETYPE_BY_SUFFIX.get(suffix) or "image/jpeg"
        download_name = elem.origin_name or elem.filename or f"label{suffix}"
        return image_thumbnail_response(image_bytes, mimetype, download_name, crop=crop)

    if media_type == "audio":
        from vtscore.media.audio.media_type import generate_waveform_thumbnail_from_file  # noqa: PLC0415

        thumb = generate_waveform_thumbnail_from_file(file_path)
        if thumb is None:
            abort(500, message="Could not generate audio thumbnail")
        return send_file(
            io.BytesIO(thumb),
            mimetype="image/png",
            download_name=f"{file_path.stem}_waveform.png",
        )

    if media_type == "video":
        from vtscore.media.video.media_type import generate_video_thumbnail_from_file  # noqa: PLC0415

        thumb = generate_video_thumbnail_from_file(file_path)
        if thumb is None:
            abort(500, message="Could not generate video thumbnail")
        return send_file(
            io.BytesIO(thumb),
            mimetype="image/png",
            download_name=f"{file_path.stem}_frame.png",
        )

    abort(404, message=f"No thumbnail for media type '{media_type}'")


@detectors_labels_bp.route(
    "/api/detectors/<name>/labels/<element_id>/thumbnail",
    methods=["GET"],
)
@detectors_labels_bp.alt_response(403, description="Access denied for the current user.")
@detectors_labels_bp.alt_response(404, description="Detector, element, or media file not found.")
@detectors_labels_bp.alt_response(500, description="Thumbnail could not be generated.")
def thumbnail_detector_label(name: str, element_id: str):
    """Stream a small thumbnail image for a saved labelset element.

    Mirrors :func:`vtsearch.routes.media.content.media_image` for the right pane:
    audio elements get a waveform PNG, video elements a mid-frame PNG, image
    elements get the file bytes. When the element resolves into the active
    dataset we serve the cached in-memory ``thumbnail_bytes`` (fast path);
    otherwise we resolve the underlying file via the importer and generate
    on the fly. Much smaller than ``/preview`` (which serves the full file).
    """
    from vtscore.datasets.labelset import LabelSet
    from vtscore.detectors.labelset_elements import (
        find_element_by_id,
        resolve_current_dataset_cid,
        resolve_element_to_path,
    )
    from vtsearch.state import get_media

    _entry, path = _accessible_detector(name)
    data = _read_detector(path)
    if data is None:
        abort(404, message=f"Detector '{name}' not found")

    labelset = LabelSet.from_dict(data.get("labelset") or {})
    found = find_element_by_id(labelset.elements, element_id)
    if found is None:
        abort(404, message="Label element not found")

    _, elem = found
    media_type = data.get("media_type", "") or ""

    # Region boxes are only attached to good votes; show the voted crop rather
    # than the whole frame.  ``normalize_region_crop`` (inside the response
    # helper) treats a near-full or absent box as "no crop".
    crop = elem.region_box if elem.label == "good" else None

    cid = resolve_current_dataset_cid(elem)
    if cid is not None:
        media = get_media(cid)
        if media:
            resp = _in_memory_thumbnail_response(media, media_type, crop=crop)
            if resp is not None:
                return resp

    with resolve_element_to_path(elem) as file_path:
        if file_path is None or not file_path.is_file():
            abort(404, message="Element media file unavailable")

        return _origin_thumbnail_response(file_path, media_type, elem, crop=crop)


# ---------------------------------------------------------------------------
# POST /api/detectors/<name>/labels/<element_id>/vote
# ---------------------------------------------------------------------------


@detectors_labels_bp.route(
    "/api/detectors/<name>/labels/<element_id>/vote",
    methods=["POST"],
)
@detectors_labels_bp.arguments(DetectorLabelVoteRequestSchema)
@detectors_labels_bp.response(200, DetectorLabelVoteResponseSchema)
@detectors_labels_bp.alt_response(400, description="provenance is malformed.")
@detectors_labels_bp.alt_response(403, description="Access denied for the current user.")
@detectors_labels_bp.alt_response(404, description="Detector or label element not found.")
@detectors_labels_bp.alt_response(409, description=READ_ONLY_DESCRIPTION)
@refuse_linked("name")
def vote_detector_label(body: dict, name: str, element_id: str):
    """Set a saved labelset element's label to an absolute target.

    Body: ``{"target": "good"}``, ``{"target": "bad"}``, or
    ``{"target": "remove"}``.

    Absolute-target semantics mirror :func:`~vtsearch.state.set_vote`:
    ``"good"`` / ``"bad"`` set the element's label (a re-assert of the
    current label is an idempotent no-op), ``"remove"`` drops the element.
    When the element resolves into the active dataset, the detector's
    in-memory ``good_votes`` / ``bad_votes`` are kept in sync so head
    retraining and learned-sort see the change.

    An optional ``provenance`` block records how the element was surfaced,
    defaulting to ``{"flow": "labelset_review"}`` - this route is the
    dashboard's review of already-saved labels, not a draw off any ranking.
    It is written only when the label actually flips.

    Training takes access, not ownership, so a reader may vote.
    """
    from vtscore.detectors.labelset_elements import (
        apply_element_vote_in_data,
        resolve_current_dataset_cid,
    )
    from vtscore.detectors.registry import update_detector

    entry, path = _accessible_detector(name)
    target = body["target"]

    try:
        provenance = normalize_provenance(body.get("provenance") or {"flow": "labelset_review"})
    except ValueError as exc:
        abort(400, message=str(exc))

    from vtscore.datasets.labelset import LabelSet
    from vtscore.detectors.labelset_elements import find_element_by_id
    from vtscore.detectors.labelset_ops import label_sync_write_lock

    # read→apply→write races the loaded-detector label sync (and the other
    # detector-JSON writers), so it runs under the same lock.
    with label_sync_write_lock:
        data = _read_detector(path)
        if data is None:
            abort(404, message=f"Detector '{name}' not found")

        pre_labelset = LabelSet.from_dict(data.get("labelset") or {})
        pre_found = find_element_by_id(pre_labelset.elements, element_id)
        if pre_found is None:
            abort(404, message="Label element not found")
        _, pre_elem = pre_found

        cid_before = resolve_current_dataset_cid(pre_elem)

        changed, _updated, action = apply_element_vote_in_data(data, element_id, target, provenance=provenance)
        if not changed:
            return {"ok": True, "action": action}

        _write_detector(path, data)

    # Mirror into in-memory votes when the element resolves into the active
    # dataset, so the head and learned-sort stay aligned with the labelset.
    # ``set_vote`` takes the same absolute target ("remove" → "none"), so the
    # mirror stays idempotent under stale-tab duplicates.
    if cid_before is not None:
        from vtsearch.state import set_vote

        set_vote(cid_before, "none" if target == "remove" else target, provenance=provenance)

    new_count = len(LabelSet.from_dict(data.get("labelset") or {}))
    update_detector(entry["id"], num_training=new_count, last_trained_at=time.time())

    return {"ok": True, "action": action}
