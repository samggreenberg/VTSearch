"""Flask routes for the Sync Sources API.

Built on ``flask_smorest`` so these routes appear in
``/api/openapi.json``.

Endpoints
---------
Settings sources:
    GET  /api/settings-sources              (list available source plugins)
    GET  /api/settings-sources/active       (get the active source config)
    PUT  /api/settings-sources/active       (set or clear the active source)
    POST /api/settings-sources/sync         (force import from source)

Labelset sources:
    GET  /api/labelset-sources                       (list available source plugins)
    GET  /api/labelset-sources/default               (the deployment-wide default, or null)
    POST /api/labelset-sources/field-options/<name>  (one dynamic select's options)
    POST /api/labelset-sources/field-listing/<name>  (one folder of a plugin_path field's tree)
    GET  /api/detectors/<name>/labelset-source       (get detector's source)
    PUT  /api/detectors/<name>/labelset-source       (set or clear source)
    POST /api/detectors/<name>/labelset-source/sync  (force import from source)

Schema-level validation failures surface as 422 with the standard
``errors`` envelope; handler-level rejects (unknown source, unknown
detector) keep their HTTP codes (404) with the standard ``message``
envelope.  Sending ``{}`` (empty body) clears the active source.
"""

from __future__ import annotations

from typing import NoReturn

from flask import jsonify
from flask_smorest import Blueprint, abort

from vtscore.labels.sources import get_labelset_source, list_labelset_sources
from vtsearch.routes._plugins import get_plugin_or_404, plugin_field_listing, plugin_field_options
from vtsearch.schemas.datasets.importer_fields import (
    ImporterFieldOptionsRequestSchema,
    ImporterFieldOptionsResponseSchema,
    PluginFieldListingRequestSchema,
    PluginFieldListingResponseSchema,
)
from vtsearch.schemas.settings_io import (
    DefaultLabelsetSourceSchema,
    DetectorLabelsetSourceSchema,
    LabelsetSourceEntrySchema,
    OkMessageSchema,
    SetSyncSourceRequestSchema,
    SyncFromLabelsetSourceResponseSchema,
    SyncFromSourceResponseSchema,
    SyncSourceConfigSchema,
    SyncSourceEntrySchema,
)
from vtsearch.routes._read_only import READ_ONLY_DESCRIPTION, refuse_linked

sync_sources_bp = Blueprint(
    "sync_sources",
    __name__,
    description="Manage the active settings / labelset sync sources.",
)


# ---------------------------------------------------------------------------
# Settings sources
# ---------------------------------------------------------------------------


@sync_sources_bp.route("/api/settings-sources", methods=["GET"])
@sync_sources_bp.response(200, SyncSourceEntrySchema(many=True))
def list_settings_sources_route():
    """Return a list of all registered settings source plugins."""
    from vtsearch.settings import filter_visible_plugins
    from vtsearch.settings_io.sources import list_settings_sources

    return [src.to_dict() for src in filter_visible_plugins("settings_sources", list_settings_sources())]


@sync_sources_bp.route("/api/settings-sources/active", methods=["GET"])
@sync_sources_bp.response(200, SyncSourceConfigSchema)
def get_active_settings_source():
    """Return the active settings source config (with ``inherited``), or null.

    ``inherited`` is ``true`` when the effective source is the deployment-wide
    ``default_settings_source`` rather than the user's own key. A user who has
    opted out (``{"source_name": "none"}``) or for whom no source resolves
    gets a literal ``null``.
    """
    from vtsearch import settings

    cfg, inherited = settings.get_settings_source_config_resolved()
    # ``jsonify(None)`` short-circuits flask-smorest's schema.dump, which
    # would otherwise turn ``None`` into ``{}``. The frontend expects a
    # literal ``null`` when no source is active.
    if cfg is None:
        return jsonify(None)
    return {**cfg, "inherited": inherited}


@sync_sources_bp.route("/api/settings-sources/active", methods=["PUT"])
@sync_sources_bp.arguments(SetSyncSourceRequestSchema)
@sync_sources_bp.response(200, OkMessageSchema)
@sync_sources_bp.alt_response(404, description="Unknown settings source name.")
def set_active_settings_source(body: dict):
    """Set or clear the active settings source.

    A body of ``{}`` or one with empty ``source_name`` clears the user's
    explicit source so they inherit the deployment-wide default (if any).
    ``source_name: "none"`` records an explicit opt-out (no source even when
    a default exists). Otherwise both fields specify the new source.
    """
    from vtsearch import settings
    from vtsearch.settings_io.sources import get_settings_source

    source_name = (body.get("source_name") or "").strip()
    if not source_name:
        settings.set_settings_source_config(None)
        return {"ok": True, "message": "Settings source cleared."}

    if source_name == "none":
        # Explicit opt-out: store the sentinel so the precedence resolver
        # returns no source for this user even if a deployment default exists.
        settings.set_settings_source_config({"source_name": "none"})
        return {"ok": True, "message": "Settings source opted out."}

    source = get_settings_source(source_name)
    if source is None:
        abort(404, message=f"Unknown settings source: {source_name!r}")

    config = {
        "source_name": source_name,
        "field_values": body.get("field_values") or {},
    }
    settings.set_settings_source_config(config)
    return {"ok": True, "message": f"Settings source set to {source.display_name}."}


@sync_sources_bp.route("/api/settings-sources/sync", methods=["POST"])
@sync_sources_bp.response(200, SyncFromSourceResponseSchema)
def sync_settings_from_source():
    """Force a manual import from the active settings source."""
    from vtsearch import settings

    imported = settings.sync_from_settings_source()
    if imported is None:
        # Always include ``keys`` (even empty) because marshmallow's
        # fallback ``getattr(dict, "keys")`` returns ``dict.keys`` (the
        # built-in method), which then fails to serialize.
        return {"ok": False, "message": "No settings source configured or source is empty.", "keys": []}

    return {
        "ok": True,
        "message": f"Imported {len(imported)} setting(s) from source.",
        "keys": list(imported.keys()),
    }


# ---------------------------------------------------------------------------
# Labelset sources
#
# A detector's binding is persisted on its registry entry and resolved by
# :func:`vtscore.labels.binding.resolve_labelset_source` (explicit binding >
# deployment default > none), so these routes work on any registered
# detector, loaded or not.  The ``<detector_ref>`` path segment takes the
# detector's id or, failing that, its name.
# ---------------------------------------------------------------------------


@sync_sources_bp.route("/api/labelset-sources", methods=["GET"])
@sync_sources_bp.response(200, LabelsetSourceEntrySchema(many=True))
def list_labelset_sources_route():
    """Return a list of all registered labelset source plugins.

    Each entry carries the source's derived capability flags:
    ``supports_sync`` (it can be a plain sync target), ``supports_sharing``
    and ``supports_recipient_search``.
    """
    from vtscore.labels.sources import list_labelset_sources
    from vtsearch.settings import filter_visible_plugins

    return [src.to_dict() for src in filter_visible_plugins("labelset_sources", list_labelset_sources())]


@sync_sources_bp.route("/api/labelset-sources/default", methods=["GET"])
@sync_sources_bp.response(200, DefaultLabelsetSourceSchema)
def get_default_labelset_source():
    """Return the deployment-wide labelset source, or null.

    The source every detector on this instance syncs its labels to unless it
    has a binding of its own (the ``default_labelset_source`` server setting).
    Its ``fields`` are only those the admin left for users to fill in, which
    is what the New Detector form asks for; the fixed values stay here.
    """
    from vtscore.labels.binding import deployment_default_labelset_source, fixed_field_values, unfixed_fields
    from vtscore.labels.sources import get_labelset_source
    from vtsearch import settings

    default = deployment_default_labelset_source()
    source = get_labelset_source(default["source_name"].strip()) if default else None
    if default is None or source is None:
        # ``jsonify(None)`` short-circuits flask-smorest's schema.dump (see
        # ``get_active_settings_source``).
        return jsonify(None)
    entry = source.to_dict()
    entry["fields"] = [f.to_dict() for f in unfixed_fields(source, default)]
    entry["fixed_keys"] = sorted(k for k in fixed_field_values(default) if any(f.key == k for f in source.fields))
    entry["push_interval_seconds"] = settings.get_labelset_source_push_interval_seconds()
    return entry


def _fixed_values_for(source) -> dict:
    """The values the deployment default fixes for *source*: none unless it is the default's source."""
    from vtscore.labels.binding import deployment_default_labelset_source, fixed_field_values

    default = deployment_default_labelset_source()
    if not default or default["source_name"].strip() != source.name:
        return {}
    return fixed_field_values(default)


def _with_fixed_values(source, body: dict) -> dict:
    """*body* with the admin's fixed values laid over its ``values`` snapshot.

    The form never holds those values (they stay on the server), so without
    them a field that depends on one would be looked up blank.  They win over
    whatever the snapshot says for the same key, as they do on a push: a
    client cannot point a fixed field elsewhere, even for one lookup.
    """
    fixed = {k: str(v) for k, v in _fixed_values_for(source).items()}
    if not fixed:
        return body
    return {**body, "values": {**(body.get("values") or {}), **fixed}}


def _labelset_source_or_404(source_name: str):
    """The registered labelset source *source_name*, or a 404 error tuple."""
    return get_plugin_or_404(get_labelset_source, list_labelset_sources, source_name, "labelset source")


@sync_sources_bp.route("/api/labelset-sources/field-options/<source_name>", methods=["POST"])
@sync_sources_bp.arguments(ImporterFieldOptionsRequestSchema)
@sync_sources_bp.response(200, ImporterFieldOptionsResponseSchema)
@sync_sources_bp.alt_response(400, description="Unknown or non-dynamic field key.")
@sync_sources_bp.alt_response(404, description="Unknown labelset source name.")
@sync_sources_bp.alt_response(500, description="get_field_options did not return a list.")
@sync_sources_bp.alt_response(501, description="Labelset source does not implement get_field_options.")
@sync_sources_bp.alt_response(502, description="Remote service backing dynamic options raised an error.")
def labelset_source_field_options(body: dict, source_name: str):
    """Return dropdown options for a dynamic-options field on a labelset source.

    Same contract as the other plugin families' options routes (see
    ``POST /api/label-importers/field-options/<name>``), for the auto-export
    forms.  One difference: when *source_name* is the deployment default's
    source, the values its admin fixed are laid over the ``values``
    snapshot, winning over any the snapshot carries, since the form never
    holds them.
    """
    source, err = _labelset_source_or_404(source_name)
    if err:
        return err
    assert source is not None  # narrowed by err check

    return plugin_field_options(source, _with_fixed_values(source, body))


@sync_sources_bp.route("/api/labelset-sources/field-listing/<source_name>", methods=["POST"])
@sync_sources_bp.arguments(PluginFieldListingRequestSchema)
@sync_sources_bp.response(200, PluginFieldListingResponseSchema)
@sync_sources_bp.alt_response(400, description="Unknown or non-plugin_path field key.")
@sync_sources_bp.alt_response(404, description="Unknown labelset source name.")
@sync_sources_bp.alt_response(500, description="get_field_listing did not return a listing.")
@sync_sources_bp.alt_response(501, description="Labelset source does not implement get_field_listing.")
@sync_sources_bp.alt_response(502, description="Remote service backing the listing raised an error.")
def labelset_source_field_listing(body: dict, source_name: str):
    """List one folder of a ``plugin_path`` field's tree on a labelset source.

    Same contract as ``POST /api/dataset/import/<name>/listing``, with the
    deployment default's fixed values laid over the ``values`` snapshot as
    for ``POST /api/labelset-sources/field-options/<name>``.
    """
    source, err = _labelset_source_or_404(source_name)
    if err:
        return err
    assert source is not None  # narrowed by err check

    return plugin_field_listing(source, _with_fixed_values(source, body))


def _registered_detector(detector_ref: str) -> dict:
    """The registry entry *detector_ref* names (by id, else by name), or 404."""
    from vtscore.detectors.registry import find_by_name, get_detector

    entry = get_detector(detector_ref) or find_by_name(detector_ref)
    if entry is None:
        abort(404, message=f"Detector not found: {detector_ref!r}")
    return entry


@sync_sources_bp.route("/api/detectors/<detector_ref>/labelset-source", methods=["GET"])
@sync_sources_bp.response(200, DetectorLabelsetSourceSchema)
@sync_sources_bp.alt_response(403, description="Access denied for the current user.")
@sync_sources_bp.alt_response(404, description="Detector not found.")
def get_detector_labelset_source(detector_ref: str):
    """Return the labelset source a detector syncs with, or null.

    ``field_values`` carries the detector's own values, and only for its
    owner; values the deployment default fixes are never echoed.
    """
    from vtscore.detectors.registry import can_user_access_detector
    from vtscore.labels.binding import resolve_labelset_source, stored_labelset_source
    from vtscore.state.core import get_detector_context
    from vtsearch.auth import get_current_user

    entry = _registered_detector(detector_ref)
    user = get_current_user()
    if not can_user_access_detector(entry["id"], user):
        abort(403, message="You do not have access to this detector")
    resolved = resolve_labelset_source(entry)
    if resolved is None:
        return jsonify(None)
    if resolved.inherited:
        own: dict = {}
    else:
        stored = stored_labelset_source(entry)
        if stored is None:
            ctx = get_detector_context(entry["id"])
            stored = ctx.labelset_source if ctx is not None else None
        own = dict((stored or {}).get("field_values") or {})
    own = {k: v for k, v in own.items() if k not in resolved.fixed_keys}
    source = resolved.source
    return {
        "source_name": resolved.source_name,
        "display_name": (source.display_name if source is not None else "") or resolved.source_name,
        "field_values": own if entry.get("created_by", "default") == user else {},
        "inherited": resolved.inherited,
        "fixed_keys": sorted(resolved.fixed_keys),
        "missing_fields": list(resolved.missing_fields),
    }


def _validated_binding(entry: dict, source, field_values: dict) -> dict:
    """Clean *field_values* for *source* on the detector *entry*, or abort 400.

    Keeps only the source's own, non-fixed fields (as strings), then checks
    the values the source would actually be handed - the fixed ones laid over
    them - the way a push will: required fields present, templates resolvable,
    paths and URLs allowed.
    """
    from vtscore.plugins.normalize import normalize_field_values
    from vtscore.state.core import DetectorContext, override_detector_context

    fixed = _fixed_values_for(source)
    keys = {f.key for f in source.fields}
    own = {
        str(k): "" if v is None else str(v)
        for k, v in (field_values or {}).items()
        if str(k) in keys and str(k) not in fixed
    }
    with override_detector_context(DetectorContext(entry["id"], name=entry.get("name", ""))):
        try:
            normalize_field_values(source, {**own, **fixed})
        except ValueError as exc:
            abort(400, message=str(exc))
    return own


def _abort_sharing_unavailable(entry: dict, advice: str = "") -> NoReturn:
    """Answer 409 ``sharing_unavailable`` for *entry*, whose sharing binding is not in use here.

    The message is the entry's ``sharing_note``, then *advice* (if any).
    """
    from vtscore.labels.binding import sharing_note
    from vtsearch.errors import SHARING_UNAVAILABLE

    note = sharing_note(entry) or "This detector's sharing source is not available on this server."
    abort(
        409,
        message=f"{note} {advice}".strip(),
        error_code=SHARING_UNAVAILABLE,
        detector_id=entry["id"],
    )


@sync_sources_bp.route("/api/detectors/<detector_ref>/labelset-source", methods=["PUT"])
@sync_sources_bp.arguments(SetSyncSourceRequestSchema)
@sync_sources_bp.response(200, OkMessageSchema)
@sync_sources_bp.alt_response(400, description="A field value is missing or not allowed.")
@sync_sources_bp.alt_response(403, description="Only the detector's creator can change where it syncs.")
@sync_sources_bp.alt_response(404, description="Unknown detector or labelset source.")
@sync_sources_bp.alt_response(
    409,
    description=(
        f"{READ_ONLY_DESCRIPTION} Also when the detector's binding names a shared container, whatever the body: "
        "it owns that container (``error_code: detector_shared``; stop sharing it first, with "
        "``DELETE /api/detectors/registry/<id>/share``, which archives the container), or the container's "
        "source is not this server's active sharing source (``error_code: sharing_unavailable``, the message "
        "saying why; a fork is a plain copy that can sync anywhere)."
    ),
)
@refuse_linked("detector_ref")
def set_detector_labelset_source(body: dict, detector_ref: str):
    """Set, clear, or opt a detector out of its labelset source.

    A body of ``{}`` (or an empty ``source_name``) clears the detector's own
    binding, so it follows the deployment default again, if any.
    ``source_name: "none"`` opts it out even when a default exists.
    Otherwise the detector syncs with the named source using ``field_values``
    (any values the default fixes for that source are dropped: they always
    come from the server).  Setting a source pulls what it already holds into
    the detector, then pushes the detector's labels back to it.

    A binding that names a shared container is never replaced here, by any
    body: dropping its ``remote_ref`` would leave the container's recipients
    with a copy that never updates again, and nothing would say so.  Its
    owner unshares first, which archives the container.  A sharing binding
    whose source is not the active one is refused too: it is never pointed at
    a different source, so it can resume once that source is back.
    """
    from vtscore.detectors.registry import is_detector_owner, update_detector
    from vtscore.labels.binding import OPT_OUT
    from vtscore.labels.sources import get_labelset_source
    from vtscore.labels.sync import SYNC_ROLE_OWNER, SYNC_ROLE_UNAVAILABLE, reconcile_labelset_source, sync_role
    from vtsearch.auth import get_current_user
    from vtsearch.errors import DETECTOR_SHARED

    entry = _registered_detector(detector_ref)
    if not is_detector_owner(entry["id"], get_current_user()):
        abort(403, message="Only the detector's creator can change where it syncs")

    role = sync_role(entry)
    if role == SYNC_ROLE_OWNER:
        abort(
            409,
            message=(
                f"Detector '{entry['name']}' is shared from here: its labels sync to its shared copy, and changing "
                "where it syncs would leave that copy without updates. Stop sharing it first."
            ),
            error_code=DETECTOR_SHARED,
            detector_id=entry["id"],
        )
    if role == SYNC_ROLE_UNAVAILABLE:
        _abort_sharing_unavailable(entry, "To sync its labels somewhere else, fork it.")

    source_name = (body.get("source_name") or "").strip()
    if not source_name:
        update_detector(entry["id"], labelset_source=None)
        reconcile_labelset_source(entry["name"], detector_id=entry["id"])
        return {"ok": True, "message": "Labelset source cleared."}

    if source_name == OPT_OUT:
        update_detector(entry["id"], labelset_source={"source_name": OPT_OUT})
        return {"ok": True, "message": "Labelset source opted out."}

    source = get_labelset_source(source_name)
    if source is None:
        abort(404, message=f"Unknown labelset source: {source_name!r}")

    own = _validated_binding(entry, source, body.get("field_values") or {})
    update_detector(entry["id"], labelset_source={"source_name": source_name, "field_values": own})
    pulled = reconcile_labelset_source(entry["name"], detector_id=entry["id"])
    message = f"Labels will be auto-exported to {source.display_name}."
    if pulled:
        message += f" Restored {pulled} label(s) it already held."
    return {"ok": True, "message": message}


@sync_sources_bp.route("/api/detectors/<detector_ref>/labelset-source/sync", methods=["POST"])
@sync_sources_bp.response(200, SyncFromLabelsetSourceResponseSchema)
@sync_sources_bp.alt_response(403, description="Access denied for the current user.")
@sync_sources_bp.alt_response(404, description="Detector not found.")
@sync_sources_bp.alt_response(
    409,
    description=(
        f"{READ_ONLY_DESCRIPTION} Also when the detector shares its labels through a container it owns "
        "(``error_code: detector_shared``: they are pushed there, never pulled back), or its sharing source "
        "is not this server's active one (``error_code: sharing_unavailable``, the message saying why)."
    ),
)
@refuse_linked("detector_ref")
def sync_detector_labelset_from_source(detector_ref: str):
    """Pull the labels at the detector's labelset source into it now.

    Labels the source holds and the detector lacks are added, and where the
    two disagree the source's label wins; nothing is removed.  The merged
    labels are then pushed back to the source.  Only a plain binding pulls: a
    shared detector's owner has nothing to pull (its file is what the
    container is rewritten from), and a received one changes only by refresh.
    """
    from vtscore.detectors.registry import can_user_access_detector
    from vtscore.labels.sync import SYNC_ROLE_OWNER, SYNC_ROLE_UNAVAILABLE, sync_from_labelset_source, sync_role
    from vtsearch.auth import get_current_user
    from vtsearch.errors import DETECTOR_SHARED

    entry = _registered_detector(detector_ref)
    if not can_user_access_detector(entry["id"], get_current_user()):
        abort(403, message="You do not have access to this detector")

    role = sync_role(entry)
    if role == SYNC_ROLE_OWNER:
        abort(
            409,
            message=(
                f"Detector '{entry['name']}' is shared from here: its labels are pushed to its shared copy "
                "as they change, and nothing is pulled back into it."
            ),
            error_code=DETECTOR_SHARED,
            detector_id=entry["id"],
        )
    if role == SYNC_ROLE_UNAVAILABLE:
        _abort_sharing_unavailable(entry)

    from vtscore.detectors.store import _detector_path, _read_detector

    before = _labels_of(_read_detector(_detector_path(entry["name"])))
    labels = sync_from_labelset_source(entry["id"])
    if labels is None:
        return {"ok": False, "message": "No labelset source configured or source is empty."}
    changed = _count_changed(before, _labels_of(_read_detector(_detector_path(entry["name"]))))
    return {
        "ok": True,
        "message": f"Imported {len(labels)} label(s) from source ({changed} new or changed).",
        "labels": len(labels),
        "changed": changed,
    }


def _labels_of(data: dict | None) -> dict:
    """``{element key: label}`` for a detector file's labelset."""
    from vtscore.datasets.labelset import LabelSet, element_key

    labelset = LabelSet.from_dict((data or {}).get("labelset") or {})
    return {element_key(el): el.label for el in labelset.elements}


def _count_changed(before: dict, after: dict) -> int:
    return sum(1 for key, label in after.items() if before.get(key) != label)
