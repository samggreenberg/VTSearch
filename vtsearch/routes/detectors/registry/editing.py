"""Detector-registry routes that edit a registered detector.

Endpoints
---------
PUT    /api/detectors/registry/<id>/rename            Rename a registered detector.
PUT    /api/detectors/registry/<id>/examples          Replace the detector's examples.
PUT    /api/detectors/registry/<id>/autofind          Toggle the detector's AutoFind flag.
PUT    /api/detectors/registry/<id>/readers           Set who can see the detector.
"""

from __future__ import annotations

import logging
from pathlib import Path

from flask_smorest import abort

from vtsearch.auth import get_current_user
from vtscore.detectors.store import (
    _detector_path,
    _read_detector,
    _write_detector,
)
from vtsearch.routes.detectors.registry._common import (
    _abort_if_name_taken,
    _entry_or_404,
    _require_access,
    _require_owner,
    detectors_registry_bp,
)
from vtsearch.schemas.detectors import (
    DetectorRegistryAutofindRequestSchema,
    DetectorRegistryAutofindResponseSchema,
    DetectorRegistryExamplesRequestSchema,
    DetectorRegistryExamplesResponseSchema,
    DetectorRegistryReadersRequestSchema,
    DetectorRegistryReadersResponseSchema,
    DetectorRegistryRenameRequestSchema,
    DetectorRegistryRenameResponseSchema,
)
from vtsearch.routes._read_only import READ_ONLY_DESCRIPTION, refuse_linked

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PUT /api/detectors/registry/<detector_id>/rename
# ---------------------------------------------------------------------------


@detectors_registry_bp.route("/api/detectors/registry/<detector_id>/rename", methods=["PUT"])
@detectors_registry_bp.arguments(DetectorRegistryRenameRequestSchema)
@detectors_registry_bp.response(200, DetectorRegistryRenameResponseSchema)
@detectors_registry_bp.alt_response(400, description="Empty name after stripping.")
@detectors_registry_bp.alt_response(403, description="Only the detector creator can rename it.")
@detectors_registry_bp.alt_response(404, description="Detector not found.")
@detectors_registry_bp.alt_response(
    409,
    description=(
        "A detector with the new name already exists, or the detector is a received,"
        " read-only copy (``error_code: detector_read_only``)."
    ),
)
@refuse_linked("detector_id")
def rename_registered_detector(body: dict, detector_id: str):
    """Rename a registered detector and its on-disk labelset file.

    A ``{detector_name}``-templated labelset-source file follows the rename
    (see :func:`vtscore.detectors.labelset_ops.follow_rename_with_labelset_file`).
    """
    from vtscore.detectors.labelset_ops import follow_rename_with_labelset_file
    from vtscore.detectors.registry import rename_detector
    from vtscore.state.core import get_detector_context

    new_name = body["name"].strip()
    if not new_name:
        abort(400, message="name is required")

    entry = _entry_or_404(detector_id)
    _require_owner(entry, "rename it")

    old_name = entry.get("name", "")
    # Without this guard the write below would overwrite the target detector's
    # labelset file and leave both registry entries resolving to it.  A rename
    # that only re-spells its own name keeps its own file, so it is allowed.
    _abort_if_name_taken(new_name, own_path=_detector_path(old_name), exclude_id=detector_id)

    if old_name and old_name != new_name:
        # Before the write below, which schedules a push to the new name's
        # path: a push landing first would leave the old file behind.
        follow_rename_with_labelset_file(detector_id, old_name=old_name, new_name=new_name)

        old_path = _detector_path(old_name)
        det_data = _read_detector(old_path)
        if det_data:
            new_path = _detector_path(new_name)
            det_data["name"] = new_name
            _write_detector(new_path, det_data)
            if new_path != old_path:
                # ``det_data`` already carries any queued labelset write for the
                # old path (``_read_detector`` returns queued text); drop the
                # queued entry so it cannot land after the unlink and
                # resurrect the old file (issue #3853).
                from vtscore.detectors.store import discard_pending_detector_write

                discard_pending_detector_write(old_path)
                old_path.unlink(missing_ok=True)

        # Rename AutoFind entry if present.
        try:
            from vtsearch.settings import get_autofind_detectors, set_autofind_detectors

            current = get_autofind_detectors()
            if old_name in current:
                current = [new_name if n == old_name else n for n in current]
                set_autofind_detectors(current)
        except Exception:
            logger.exception("Failed to rename AutoFind entry for %s", detector_id)

        # Update the loaded in-memory context so future syncs use the new
        # name in {detector_name} template substitution.
        ctx = get_detector_context(detector_id)
        if ctx is not None:
            ctx.name = new_name

    rename_detector(detector_id, new_name)
    # The write above scheduled its push before the registry knew the new
    # name, so it could not see an explicit binding; schedule it again now.
    from vtscore.labels.sync import schedule_labelset_push

    schedule_labelset_push(new_name, detector_id=detector_id)
    return {"ok": True, "name": new_name}


# ---------------------------------------------------------------------------
# PUT /api/detectors/registry/<detector_id>/examples
# ---------------------------------------------------------------------------


@detectors_registry_bp.route("/api/detectors/registry/<detector_id>/examples", methods=["PUT"])
@detectors_registry_bp.arguments(DetectorRegistryExamplesRequestSchema)
@detectors_registry_bp.response(200, DetectorRegistryExamplesResponseSchema)
@detectors_registry_bp.alt_response(403, description="Access denied for the current user.")
@detectors_registry_bp.alt_response(404, description="Detector not found, or its labelset file is missing.")
@detectors_registry_bp.alt_response(409, description=READ_ONLY_DESCRIPTION)
@refuse_linked("detector_id")
def set_detector_examples(body: dict, detector_id: str):
    """Set/replace the examples for a detector.

    The Train view's re-sort prompt saves its new example here (#4801).  The
    detector's ``text_query`` and ``media_example`` follow the new list - its
    first text example and its first media example, each ``""`` when there is
    none - in the detector file and the registry entry alike: under the label
    quota a typed-query detector gives its query's own set (#4758), and the
    next Train session opens on the registry entry's.  A re-sort to a media
    example therefore drops the query.

    Training a detector takes access to it, not ownership, so a reader may
    save a re-sort as they may vote.
    """
    from vtscore.datasets.labelset import LabelSet
    from vtscore.detectors.labelset_ops import label_sync_write_lock
    from vtscore.detectors.media_seeding import merge_examples_into_labelset
    from vtscore.detectors.registry import update_detector

    entry = _entry_or_404(detector_id)
    _require_access(entry)

    path = _detector_path(entry.get("name", ""))
    examples = body["examples"]
    text_query = _first_example_value(examples, "text")
    media_example = _first_example_value(examples, "media")

    # Saved mid-session, so it races the per-vote label sync: read, merge and
    # write under its lock, as every detector-JSON read-modify-write does.
    with label_sync_write_lock:
        data = _read_detector(path)
        if data is None:
            abort(404, message="Detector labelset file not found")
        data["examples"] = examples
        data["text_query"] = text_query
        data["media_example"] = media_example
        # Newly-supplied media exemplars become good labels (issue #3045).  The
        # merge is additive - replacing the examples list must not delete labels
        # the user voted, nor flip an exemplar the user has since voted Bad.  An
        # unlabeled seed (``labeled: false``, the re-sort prompt's) adds none.
        merged = merge_examples_into_labelset(LabelSet.from_dict(data.get("labelset") or {}), examples)
        data["labelset"] = merged.to_dict()
        _write_detector(path, data)

    update_detector(
        detector_id,
        num_training=len(merged),
        examples=examples,
        text_query=text_query,
        media_example=media_example,
    )
    _after_examples_write(detector_id, path, text_query)

    return {"ok": True, "examples": examples}


def _first_example_value(examples: list[dict], kind: str) -> str:
    """The stripped value of the first *kind* (``"text"`` / ``"media"``) example with one; ``""`` for none."""
    for ex in examples:
        value = str(ex.get("value") or "").strip()
        if ex.get("type") == kind and value:
            return value
    return ""


def _after_examples_write(detector_id: str, path: Path, text_query: str) -> None:
    """Keep a loaded detector's live session across an examples write.

    The cached labelset is re-pointed at the file, so the write does not read
    as an outside edit and rehydrate the session (its undo history and vote
    times with it).  A label-quota head built for another query, or a Goods'
    centroid where there now is one, is dropped: the next consumer builds the
    head for the detector's query now (#4801).
    """
    from vtscore.detectors.dataset_sync import _repoint_labelset_cache
    from vtscore.detectors.query_head import is_quota_head, query_head_text
    from vtscore.state.core import _state_lock, get_detector_context

    det_ctx = get_detector_context(detector_id)
    if det_ctx is None:
        return
    _repoint_labelset_cache(det_ctx, path)
    with _state_lock:
        if is_quota_head(det_ctx.model) and (query_head_text(det_ctx.model) or "") != text_query:
            det_ctx.model = None
            det_ctx.threshold = 0.5


# ---------------------------------------------------------------------------
# PUT /api/detectors/registry/<detector_id>/autofind
# ---------------------------------------------------------------------------


@detectors_registry_bp.route("/api/detectors/registry/<detector_id>/autofind", methods=["PUT"])
@detectors_registry_bp.arguments(DetectorRegistryAutofindRequestSchema)
@detectors_registry_bp.response(200, DetectorRegistryAutofindResponseSchema)
@detectors_registry_bp.alt_response(403, description="Access denied for the current user.")
@detectors_registry_bp.alt_response(404, description="Detector not found.")
@detectors_registry_bp.alt_response(500, description="Detector has no associated name.")
def set_detector_autofind(body: dict, detector_id: str):
    """Toggle the calling user's AutoFind flag for a registered detector.

    The flag is stored per-user under ``autofind_detectors`` (see
    :func:`vtsearch.settings.add_autofind_detector`), so each user curates their
    own AutoFind list. The CLI's ``--autodetect`` flow reads the running
    user's list (the built-in ``default`` user falls back to the server
    settings file). The user must be able to access the detector to flag it.
    """
    from vtsearch.settings import (
        add_autofind_detector,
        remove_autofind_detector,
    )

    entry = _entry_or_404(detector_id)
    _require_access(entry)

    flag = body["autofind"]

    name = entry.get("name", "")
    if not name:
        abort(500, message="Detector has no name")

    if flag:
        add_autofind_detector(name)
    else:
        remove_autofind_detector(name)
    return {"ok": True, "autofind": flag}


# ---------------------------------------------------------------------------
# PUT /api/detectors/registry/<detector_id>/readers
# ---------------------------------------------------------------------------


@detectors_registry_bp.route("/api/detectors/registry/<detector_id>/readers", methods=["PUT"])
@detectors_registry_bp.arguments(DetectorRegistryReadersRequestSchema)
@detectors_registry_bp.response(200, DetectorRegistryReadersResponseSchema)
@detectors_registry_bp.alt_response(403, description="Only the detector creator can update readers.")
@detectors_registry_bp.alt_response(404, description="Detector not found.")
def update_detector_readers(body: dict, detector_id: str):
    """Update a detector's access list. Only the creator may call this.

    Body: ``{"readers": ["alice", "bob"]}``. Use ``["*"]`` to make the
    detector visible to all users. Mirrors the dataset readers endpoint.
    """
    from vtscore.detectors.registry import update_detector_readers as _reg_update_readers
    from vtscore.security.readers import ReadersUpdate

    readers = body["readers"]
    outcome = _reg_update_readers(detector_id, readers, get_current_user())
    if outcome is ReadersUpdate.NOT_CREATOR:
        abort(403, message=outcome.message("detector"))
    if outcome is ReadersUpdate.NOT_FOUND:
        abort(404, message=outcome.message("detector"))
    return {"ok": True, "readers": readers}
