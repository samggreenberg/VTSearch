"""Schemas for importer field options, listings and suggested names.

``POST /api/dataset/import/<importer_name>/options``, ``/listing`` and
``/suggested-name`` are staging routes, but the same request and response
shapes back the label-importer, label-exporter, media and settings-io
routes, so they get a module of their own rather than one route group's.
"""

from __future__ import annotations

from marshmallow import Schema, fields, validate


class ImporterFieldOptionsRequestSchema(Schema):
    """Body for ``POST /api/dataset/import/<importer_name>/options``."""

    field_key = fields.String(required=True, validate=validate.Length(min=1))
    values = fields.Dict(load_default=dict)


class FieldOptionsSchema(Schema):
    """A single dropdown option for a dynamic-options field.

    ``value`` is what the form submits; ``label`` is the friendly text
    shown in the dropdown.  For plain-string options the two coincide; for
    ``(value, label)`` tuple options they differ so a dropdown can submit
    an opaque id while displaying a human-readable name.
    """

    value = fields.String(required=True)
    label = fields.String(required=True)


class ImporterFieldOptionsResponseSchema(Schema):
    """Response for ``POST /api/dataset/import/<importer_name>/options``."""

    options = fields.List(fields.Nested(FieldOptionsSchema), required=True)


class ImporterSuggestedNameRequestSchema(Schema):
    """Body for ``POST /api/dataset/import/<importer_name>/suggested-name``.

    Shared by ``POST /api/label-importers/suggested-name/<importer_name>``,
    which names a detector rather than a dataset.
    """

    values = fields.Dict(load_default=dict)


class ImporterSuggestedNameResponseSchema(Schema):
    """Response for ``POST /api/dataset/import/<importer_name>/suggested-name``.

    ``dataset_name`` is what the importer would name a dataset built from
    the supplied form values, i.e. the value the Dataset Name box is
    prefilled with while the user is still typing.
    """

    dataset_name = fields.String(required=True)


class PluginFieldListingRequestSchema(Schema):
    """Body for ``POST /api/dataset/import/<importer_name>/listing``.

    Shared by every plugin family's listing route.
    """

    field_key = fields.String(
        required=True,
        validate=validate.Length(min=1),
        metadata={"description": "Key of the ``plugin_path`` field being browsed."},
    )
    path = fields.String(
        load_default="",
        metadata={"description": "The folder to list, ``/``-separated from the plugin's root. Empty means the root."},
    )
    values = fields.Dict(
        load_default=dict,
        metadata={"description": "Snapshot of the form's current values, as for the options route."},
    )


class PluginPathEntrySchema(Schema):
    """One folder or file in a plugin-served listing.

    Unlike ``GET /api/browse``'s entries, the timestamp and size are
    optional: a remote API may not report them.
    """

    name = fields.String(required=True, metadata={"description": "What the browser shows on the row."})
    path = fields.String(
        required=True,
        metadata={
            "description": (
                "The entry's path from the plugin's root, ``/``-separated; what picking it submits as the "
                "field's value."
            )
        },
    )
    modified_at = fields.String(metadata={"description": "Modification time as text; empty when unknown."})
    size_bytes = fields.Integer(
        allow_none=True,
        metadata={"description": "A file's size in bytes; ``null`` when unknown. Absent on folders."},
    )


class PluginFieldListingResponseSchema(Schema):
    """Response for ``POST /api/dataset/import/<importer_name>/listing``."""

    directories = fields.List(fields.Nested(PluginPathEntrySchema), required=True)
    files = fields.List(fields.Nested(PluginPathEntrySchema), required=True)
    current_path = fields.String(
        required=True,
        metadata={"description": "The folder listed: the one asked for, unless the plugin named another."},
    )


__all__ = [
    "FieldOptionsSchema",
    "ImporterFieldOptionsRequestSchema",
    "ImporterFieldOptionsResponseSchema",
    "PluginFieldListingRequestSchema",
    "PluginFieldListingResponseSchema",
    "PluginPathEntrySchema",
]
