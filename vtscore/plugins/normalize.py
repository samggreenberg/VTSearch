"""Framework-side normalization of plugin ``field_values``.

After marshmallow / argparse validates the *shape* of incoming field
values, this module's :func:`normalize_field_values` applies the
behaviours every plugin needs, so no plugin author implements them:

1. **Default fallback** for a field the caller left blank.  A
   :attr:`~vtscore.plugins.PluginField.default` is a *value*, not a
   placeholder: a field arriving missing, empty, or whitespace-only is
   filled from it before anything else runs, so the declared default is
   what the plugin body sees.  ``argparse`` already did this for the CLI
   (an omitted flag takes the field's ``default``); web callers send an
   untouched input as ``""``, which marshmallow's ``load_default`` does
   *not* cover, so without this pass the two ingress points would
   disagree (issue #3874).
2. **Whitespace strip** on every text-like value, so plugin bodies can
   trust ``field_values[key]`` is the trimmed form.
3. **Template variable substitution** for fields that declare
   :attr:`PluginField.template_vars`.  Recognised names -
   ``YYYYMMDD-HHMMSS``, ``YYYYMMDD``, ``YYYY``, ``MM``, ``DD``,
   ``detector_name``, ``detector_id``,
   ``username`` - are resolved and run through
   :func:`~vtscore.security.path_validation.sanitize_template_value`
   so attacker-controlled values cannot escape the directory implied
   by an admin-configured template.
4. **Field-type-driven security validation**.
   ``field_type="url"`` values are passed through
   :func:`~vtscore.security.url_validation.validate_url` (or, for a field
   declaring :attr:`~vtscore.plugins.PluginField.opened_in_browser`,
   through :func:`~vtscore.security.url_validation.validate_browser_url`);
   ``field_type="server_path"`` and ``field_type="folder"`` values are
   passed through
   :func:`~vtscore.security.path_validation.confine_server_filepath`
   anchored at the per-user data dir (no confinement in single-user mode;
   see :func:`~vtscore.security.path_validation.get_file_access_base_dir`),
   and the *approved* path is written back into ``field_values`` so the
   plugin body consumes exactly what was validated.
   ``field_type="plugin_path"`` values are deliberately *not* path-checked:
   they name an entry in a tree the plugin serves, not a server file, so
   only the plugin can say what a valid one is.

Plugin bodies are expected to trust the resulting dict - no more
``if not foo: raise ValueError`` boilerplate, no more manual
``validate_url`` / ``validate_server_filepath`` calls, no more bespoke
``str.replace("{detector_name}", ...)`` chains.

Wired into both ingress points:

- HTTP path: ``vtsearch/routes/_plugins.py:validate_plugin_args`` calls
  this after marshmallow loads the body and file uploads are populated.
- CLI path: :meth:`PluginBase.validate_cli_field_values` calls this
  after the presence check.

External plugins that still call the validators by hand keep working -
re-validation is idempotent on already-validated values, and
``sanitize_template_value`` is idempotent on already-sanitised strings.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from vtscore.plugins import inactive_field_keys

if TYPE_CHECKING:
    from vtscore.plugins import PluginBase, PluginField

_TEXT_LIKE_TYPES = frozenset({"text", "url", "email", "password", "folder", "server_path", "plugin_path", "select"})

#: strftime format per date/time template var. ``YYYYMMDD-HHMMSS`` is unique
#: per run; the date-only forms let a scheduled (e.g. daily) AutoFind write
#: to a path named after today's date - ``results_{YYYY}.{MM}.{DD}.csv``.
_DATETIME_TEMPLATE_VARS = {
    "YYYYMMDD-HHMMSS": "%Y%m%d-%H%M%S",
    "YYYYMMDD": "%Y%m%d",
    "YYYY": "%Y",
    "MM": "%m",
    "DD": "%d",
}

_KNOWN_TEMPLATE_VARS = frozenset({*_DATETIME_TEMPLATE_VARS, "detector_name", "detector_id", "username"})


def _resolve_template_var(name: str) -> str:
    """Resolve a single ``{name}`` placeholder to its current value.

    Raises :class:`ValueError` for unknown names so a typo in a plugin
    schema fails fast at the first request.
    """
    if name in _DATETIME_TEMPLATE_VARS:
        return datetime.now(timezone.utc).strftime(_DATETIME_TEMPLATE_VARS[name])

    if name in ("detector_name", "detector_id"):
        from vtscore.state.core import get_active_detector_context  # noqa: PLC0415

        ctx = get_active_detector_context()
        return ctx.name if name == "detector_name" else ctx.detector_id

    if name == "username":
        # Lazy import: keeps ``vtscore.plugins`` from pulling in the whole
        # ``vtscore.state`` package (contexts, votes, coverage) at import time.
        from vtscore.state.current_user import get_current_user  # noqa: PLC0415

        return get_current_user() or "default"

    raise ValueError(f"Unknown template variable: {{{name}}}")


def _apply_templates(value: str, template_vars: tuple[str, ...]) -> str:
    """Substitute every ``{var}`` in *value* using the framework resolver.

    Each resolved value is sanitised so user-controlled template values
    cannot escape the directory implied by the admin-configured
    template.  No-op when *template_vars* is empty.
    """
    if not template_vars:
        return value

    # Local import - sanitize lives in the security package; keep the
    # module import light.
    from vtscore.security.path_validation import sanitize_template_value  # noqa: PLC0415

    for var in template_vars:
        if var not in _KNOWN_TEMPLATE_VARS:
            raise ValueError(f"Unknown template variable declared: {{{var}}}")
        placeholder = "{" + var + "}"
        if placeholder in value:
            value = value.replace(placeholder, sanitize_template_value(_resolve_template_var(var)))
    return value


def _validated_field_value(field_type: str, value: str, *, opened_in_browser: bool = False) -> str:
    """Run the field-type-driven security validator, returning the value to store.

    Path-typed values come back **canonicalised**: under multi-user
    confinement the validator resolves a relative path against the user's
    data dir while the consuming plugin would resolve it against the process
    CWD, so storing the raw string would let ``"data/alice"`` pass Bob's
    confinement check and then read Alice's directory.  Returning the
    approved path keeps validation and consumption on one anchor (see
    :func:`~vtscore.security.path_validation.confine_server_filepath`).
    """
    if field_type == "url" and opened_in_browser:
        # The browser makes this request, not us: vet the scheme only, so a
        # ``http://localhost:9000`` viewer is not refused by the SSRF guard.
        from vtscore.security.url_validation import validate_browser_url  # noqa: PLC0415

        return validate_browser_url(value)
    if field_type == "url":
        from vtscore.security.url_validation import validate_url  # noqa: PLC0415

        validate_url(value)
    elif field_type in ("server_path", "folder"):
        from vtscore.security.path_validation import (  # noqa: PLC0415
            confine_server_filepath,
            get_file_access_base_dir,
        )

        return confine_server_filepath(value, get_file_access_base_dir())
    return value


def _is_blank(value: Any) -> bool:
    """True when *value* carries no input from the caller.

    ``None`` (key absent, or an optional field the schema left empty) and
    a string that is empty or whitespace-only both count.  A ``0``, a
    ``False``, or any other non-string value is *input* and is left alone
    - only the caller's silence is filled in.
    """
    if value is None:
        return True
    return isinstance(value, str) and not value.strip()


def _reset_inactive(f: PluginField, field_values: dict[str, Any]) -> None:
    """Discard what the caller sent for a field its ``visible_when`` switches off.

    A file becomes ``None``; anything else is blanked, so the default fill in
    :func:`normalize_field_values` treats it as untouched.
    """
    if f.field_type == "file":
        field_values[f.key] = None
    elif f.key in field_values:
        field_values[f.key] = "" if f.field_type in _TEXT_LIKE_TYPES else None


def normalize_field_values(plugin: PluginBase, field_values: dict[str, Any]) -> dict[str, Any]:
    """Normalize *field_values* against *plugin*'s declared fields.

    Mutates *field_values* in place and returns it.  Skips file uploads
    (those don't carry strings) and non-string values (numbers,
    booleans).  Raises :class:`ValueError` for an empty / missing
    required field with no declared default, an invalid URL, a
    path-traversal attempt, or an unknown template variable.

    A field left blank by the caller is filled from its declared
    :attr:`~vtscore.plugins.PluginField.default` before any other pass
    runs, so the default is templated, security-validated and
    required-checked exactly like a typed value.

    A field switched off by its
    :attr:`~vtscore.plugins.PluginField.visible_when` condition loses
    whatever the caller sent for it and carries what an untouched field
    would - its default, else blank (``None`` for a file upload) - and is
    exempt from ``required``.  The plugin never acts on a value the user
    could no longer see.

    Idempotent: running the pass twice on the same dict produces the
    same result and never raises differently the second time.
    """
    inactive = inactive_field_keys(plugin.fields, field_values)
    for f in plugin.fields:
        off = f.key in inactive
        if off:
            _reset_inactive(f, field_values)
        if f.field_type == "file":
            continue

        # A blank field takes its declared default.  This runs for *every*
        # non-file type (not just the text-like ones normalized below)
        # because it is the only place the web path applies a default at
        # all: marshmallow's ``load_default`` fires on a *missing* key,
        # and a GUI form posts an untouched input as ``""``.  Saved-settings
        # callers (the AutoFind results exporter) reach a plugin through
        # here without passing a schema at all.
        if f.default and _is_blank(field_values.get(f.key)):
            field_values[f.key] = f.default

        if f.field_type not in _TEXT_LIKE_TYPES:
            continue

        raw = field_values.get(f.key)
        if raw is None:
            value = ""
        elif isinstance(raw, str):
            value = raw.strip()
        else:
            # Non-string value already present (e.g. tests passing an int)
            # - leave it alone and let the plugin handle it.
            continue

        if not value and f.required and not off:
            raise ValueError(f"{f.label} is required.")

        if value:
            value = _apply_templates(value, tuple(f.template_vars))
            value = _validated_field_value(f.field_type, value, opened_in_browser=f.opened_in_browser)
        field_values[f.key] = value

    return field_values
