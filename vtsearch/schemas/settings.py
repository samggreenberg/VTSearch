"""Schemas for the Settings API (``/api/settings`` and friends).

The response shape (``AppSettingsSchema``) mirrors ``settings.get_all()``
and is the source of truth for the frontend's settings DTO.
``SettingsUpdateSchema`` is the partial-update shape accepted by
``PUT /api/settings``; every field is optional and only present keys are
modified.

Server-tier vs. per-user routing is handled inside ``vtsearch.settings``;
the schema is flat to match what the frontend sends and receives.
"""

from __future__ import annotations

from marshmallow import EXCLUDE, Schema, fields, validate

from vtscore.datasets.blur_rules import BLUR_RULE_OPS
from vtsearch.settings.models import (
    VALID_ANIMATION_MODES,
    VALID_BROWSE_GRAPHICS,
    VALID_BROWSE_LABELERS,
    VALID_BROWSE_LLM_PROVIDERS,
    VALID_FOCUS_MODES,
    VALID_GRID_ICON_SIZES,
    VALID_PROJECTION_COMPRESS,
    VALID_THEMES,
    VALID_USAGE_BARS_MODES,
)


class _PerMediaTypeStringDict(fields.Dict):
    """``{media_type_id: value}`` dict where keys and values are strings."""

    def __init__(self, **kwargs):
        super().__init__(keys=fields.String(), values=fields.String(), **kwargs)


class _PerMediaTypeNumberDict(fields.Dict):
    """``{media_type_id: number}`` dict (used for panel-percent settings)."""

    def __init__(self, **kwargs):
        super().__init__(keys=fields.String(), values=fields.Float(), **kwargs)


class _PerMediaTypeIntDict(fields.Dict):
    """``{media_type_id: int}`` dict (used for pixel-width settings)."""

    def __init__(self, **kwargs):
        super().__init__(keys=fields.String(), values=fields.Integer(), **kwargs)


class _PerMediaTypeBooleanDict(fields.Dict):
    """``{media_type_id: bool}`` dict (used for on/off browse toggles)."""

    def __init__(self, **kwargs):
        super().__init__(keys=fields.String(), values=fields.Boolean(), **kwargs)


class _PerMediaTypeStringListDict(fields.Dict):
    """``{media_type_id: [str, ...]}`` dict (custom signpost vocabularies)."""

    def __init__(self, **kwargs):
        super().__init__(keys=fields.String(), values=fields.List(fields.String()), **kwargs)


class DocsLinkSchema(Schema):
    """One entry of the server's ``docs_links`` list (a Help-modal link)."""

    label = fields.String(required=True)
    url = fields.String(required=True)


class BlurRuleSchema(Schema):
    """One entry of the server's ``blur_rules`` list.

    An image starts blurred when any rule matches its ingest metadata (see
    ``vtscore/datasets/blur_rules.py``). ``value`` is absent for ``truthy``, a
    number for the four orderings, a string / number / boolean for ``==`` and
    ``!=``, and a list of those for ``in``.
    """

    field = fields.String(required=True)
    op = fields.String(required=True, validate=validate.OneOf(BLUR_RULE_OPS))
    value = fields.Raw()


class FaceEvenOutSchema(Schema):
    """The Face compare layout's standardizations, each on or off (``face_even_out``).

    A key left out reads as its default (``FACE_EVEN_OUT_DEFAULTS`` in
    ``vtsearch/settings/models.py``); an unknown one is dropped.
    """

    class Meta:
        unknown = EXCLUDE

    exposure = fields.Boolean()
    contrast = fields.Boolean()
    white_balance = fields.Boolean()
    greyscale_either = fields.Boolean()
    greyscale_both = fields.Boolean()
    turn_matched = fields.Boolean()


class AppSettingsSchema(Schema):
    """Full settings dict returned by ``GET /api/settings`` and ``/defaults``.

    This is the schema the frontend's ``AppSettings`` interface is
    generated from. Every key is optional on read because the
    server/user split means a request can carry either tier alone.
    """

    # Per-user, scalar
    volume = fields.Float()
    # The balance (#4413): F-beta's beta, the preference every line is drawn at.
    beta = fields.Float()
    theme = fields.String(validate=validate.OneOf(VALID_THEMES))
    enrich_descriptions = fields.Boolean()
    calibrate_count = fields.Integer()
    # ``null`` = no explicit split; the per-embedder production default applies
    # (0.3 single-vector / 0.5 patch, issue #3287).
    calibration_fraction = fields.Float(allow_none=True)
    audio_playing = fields.Boolean()
    show_animations = fields.String(validate=validate.OneOf(VALID_ANIMATION_MODES))
    show_usage_bars = fields.String(validate=validate.OneOf(VALID_USAGE_BARS_MODES))
    show_metadata = fields.Boolean()
    hide_all_hints = fields.Boolean()
    hidden_hints = fields.List(fields.String())
    used_features = fields.List(fields.String())
    autopilot_enabled = fields.Boolean()
    hide_left_panel = fields.Boolean()
    hide_right_panel = fields.Boolean()
    face_compare = fields.Boolean()
    face_even_out = fields.Nested(FaceEvenOutSchema)
    autopilot_top_greens = fields.Integer()
    autopilot_hard_reds = fields.Integer()
    autopilot_resort_interval = fields.Integer()
    autopilot_goal_diversity = fields.Integer()
    enable_achievements = fields.Boolean()

    # VTSBrowse side-panel width (CSS px). Persisted but not shown as a
    # Settings-modal widget; the panel's draggable divider drives it.
    browse_panel_width = fields.Integer()

    # VTSBrowse docked bin-details panel width (CSS px). Persisted but not
    # shown as a Settings-modal widget; the panel's draggable divider drives it.
    browse_details_panel_width = fields.Integer()

    # VTSBrowse docked bin-details metadata-column width (CSS px). Persisted but
    # not shown as a Settings-modal widget; the divider between the metadata
    # column and the large item drives it.
    browse_details_metadata_width = fields.Integer()

    # VTSBrowse canvas rendering effort ("auto" detects a software-rendering
    # client; "full"/"reduced" pin the pipeline). A single scalar, not a
    # per-media dict: it describes the client's rendering capability.
    browse_graphics = fields.String(validate=validate.OneOf(VALID_BROWSE_GRAPHICS))

    # VTSBrowse per-media-type display prefs (density colormap, on-screen cell
    # size). ``{media_type_id: value}`` dicts driven by the browse-canvas
    # toolbar and the Settings → Browse Map tab. (Bin shape is not stored — it is
    # fixed by media type; see ``vtscore.projection.bin_shape_for_media_type``.)
    browse_colormap = _PerMediaTypeStringDict()
    browse_icon_size = _PerMediaTypeStringDict()
    # Pile-thumbnail border width in CSS px, per media type (0 disables).
    browse_thumbnail_border = _PerMediaTypeIntDict()
    # Wheel notches / +/- clicks per pyramid level (1..3), per media type.
    browse_mouse_zooms_per_level = _PerMediaTypeIntDict()
    # Whether the canvas draws region signposts (named "street sign" labels
    # over the map), per media type; unset falls back to on.
    browse_signposts = _PerMediaTypeBooleanDict()
    # Whether a media type's signpost texts come from the generative captioner
    # (image VLM / audio captioner) instead of the zero-shot tags; unset =tags.
    browse_signpost_captioner = _PerMediaTypeBooleanDict()

    # Per-user, per-media-type
    grid_icon_size_left = _PerMediaTypeStringDict()
    grid_icon_size_right = _PerMediaTypeStringDict()
    focus_mode_left = _PerMediaTypeStringDict()
    focus_mode_right = _PerMediaTypeStringDict()
    panel_pct_left = _PerMediaTypeNumberDict()
    panel_pct_right = _PerMediaTypeNumberDict()
    # VTSBrowse bin-popup thumbnail size, per media type. Driven by the popup's
    # own size buttons and the Settings → Browse Map tab. (The popup is grid-only.)
    grid_icon_size_popup = _PerMediaTypeStringDict()
    # New Detector's Pick-from-Dataset grid thumbnail size, per media type.
    # Driven by the picker's own size buttons.
    grid_icon_size_picker = _PerMediaTypeStringDict()
    # The Find Results list's thumbnail size, per media type. Driven by the
    # list's own size buttons.
    grid_icon_size_results = _PerMediaTypeStringDict()
    # VTSBrowse bin-popup detail-canvas (large single-item preview) size in CSS
    # px, per media type. Driven by the popup's own top-left size buttons.
    popup_preview_size = _PerMediaTypeIntDict()
    # VTSBrowse bin-popup metadata column visibility, per media type. Driven by
    # the popup's own metadata toggle button; when shown, a column left of the
    # detail preview carries the focused item's Train/Find metadata fields.
    popup_metadata_shown = _PerMediaTypeBooleanDict()
    # VTSBrowse bin-details presentation, per media type: true = docked left
    # panel, false/unset = floating right-click popup window. Driven by the
    # dock button on the floating window and the pop-out button on the panel.
    bin_details_docked = _PerMediaTypeBooleanDict()

    # Server-tier. These are fixed at server start (config file /
    # environment / CLI flags) and shared across all users; the frontend
    # surfaces them read-only in the "Server" settings tab. They are not
    # in ``SettingsUpdateSchema``, so the API rejects attempts to change
    # them.
    saved_datasets_dir = fields.String(dump_only=True)
    detectors_dir = fields.String(dump_only=True)
    max_concurrent_dataset_downloads = fields.Integer(dump_only=True)
    max_concurrent_dataset_embeddings = fields.Integer(dump_only=True)
    # Server-tier dataset retention policy. Set via the
    # ``--dataset-max-age-days`` CLI flag (process-wide, all users) or the
    # persisted settings file; surfaced read-only here so the dashboard can
    # gate its Age-Off column. Not in ``SettingsUpdateSchema`` - not
    # editable via PUT.
    dataset_max_age_days = fields.Integer(dump_only=True, allow_none=True)
    # Server-tier "Email us" recipient. Set via the ``--support-email`` CLI
    # flag / ``VTSEARCH_SUPPORT_EMAIL`` env var (process-wide, all users) or
    # the persisted settings file; surfaced read-only here so the Help modal
    # can build a pre-addressed ``mailto:`` link. Not in
    # ``SettingsUpdateSchema`` - not editable via PUT.
    support_email = fields.String(dump_only=True)
    # Server-tier list of this deployment's own documentation, rendered in the
    # Help modal as links that open in a new tab. Set by editing the persisted
    # settings file; surfaced read-only here, already normalized (entries
    # without a label or a usable URL are dropped). Not in
    # ``SettingsUpdateSchema`` - not editable via PUT.
    docs_links = fields.List(fields.Nested(DocsLinkSchema), dump_only=True)
    # Server-tier list of the ingest metadata rules that mark an image as worth
    # blurring (#5689). Set by editing the persisted settings file; surfaced
    # read-only here, already normalized (malformed rules are dropped), so the
    # Server settings tab can list them. Not in ``SettingsUpdateSchema`` - not
    # editable via PUT.
    blur_rules = fields.List(fields.Nested(BlurRuleSchema), dump_only=True)
    # Server-tier "Semantic embedders only" lock. Set via the
    # ``--semantic-only`` CLI flag / ``VTSEARCH_SEMANTIC_ONLY`` env var
    # (process-wide, all users) or the persisted settings file; surfaced
    # read-only here so the New-detector modal can hide its embedder-type
    # picker and the Server settings tab can report the restriction. Not in
    # ``SettingsUpdateSchema`` - not editable via PUT.
    semantic_only = fields.Boolean(dump_only=True)
    # Server-tier switch that locks Train and Tune to their Autopilot tabs
    # (#4666). Set via the ``--autopilot-only`` CLI flag /
    # ``VTSEARCH_AUTOPILOT_ONLY`` env var (process-wide, all users) or the
    # persisted settings file; surfaced read-only here so the SPA can drop the
    # Manual and Review tabs and the Server settings tab can report it. Not in
    # ``SettingsUpdateSchema`` - not editable via PUT.
    autopilot_only = fields.Boolean(dump_only=True)
    # Server-tier solo-mediaType restriction. Set via the
    # ``--solo-media-type`` CLI flag (process-wide, all users) or the
    # persisted settings file; surfaced read-only here as the value actually
    # in force, so the importer / new-detector / import-defaults surfaces can
    # lock their mediaType pickers and the Server settings tab can report the
    # restriction. Not in ``SettingsUpdateSchema`` - not editable via PUT.
    solo_media_type = fields.String(dump_only=True, allow_none=True)
    # Server-tier per-media-type tag vocabulary used to name map regions in
    # Tags mode, replacing the built-in AudioSet-527 / OpenImages-600 lists.
    # An operator's term list for the whole instance, set by editing the
    # persisted settings file; surfaced read-only here so the Server settings
    # tab can report which types carry a custom vocabulary. Not in
    # ``SettingsUpdateSchema`` - not editable via PUT.
    browse_signpost_vocab = _PerMediaTypeStringListDict(dump_only=True)
    # Server-tier usage-metrics switch (#5475). Set by editing the persisted
    # settings file; surfaced read-only here so the Server settings tab can
    # report whether ``POST /api/metrics`` records anything. Not in
    # ``SettingsUpdateSchema`` - not editable via PUT.
    enable_metrics = fields.Boolean(dump_only=True)
    # Server-tier Browse "Compress" level: how tightly maps are snapped onto a
    # grid after the UMAP fit (``off`` / ``mostly`` / ``fully``). Set by
    # editing the persisted settings file; surfaced read-only here so the
    # Server settings tab can report it. Not in ``SettingsUpdateSchema`` - not
    # editable via PUT.
    projection_compress = fields.String(dump_only=True, validate=validate.OneOf(VALID_PROJECTION_COMPRESS))
    # Server-tier signpost labeler (#5797): which namer letters Browse map
    # regions (``keyphrase`` / ``llm``) and, for ``llm``, its client and model.
    # Set by editing the persisted settings file; surfaced read-only here so
    # the Server settings tab can report them. ``browse_llm_base_url`` is
    # deliberately absent (an endpoint is infrastructure, like a sharing
    # source's connection values), and the API key is never a setting. Not in
    # ``SettingsUpdateSchema`` - not editable via PUT.
    browse_labeler = fields.String(dump_only=True, validate=validate.OneOf(VALID_BROWSE_LABELERS))
    browse_llm_provider = fields.String(dump_only=True, validate=validate.OneOf(VALID_BROWSE_LLM_PROVIDERS))
    browse_llm_model = fields.String(dump_only=True)

    # AutoFind (per-user, editable from the AutoFind settings tab).
    # ``autofind_detectors`` is each user's own list of detectors that auto-run
    # on import; ``autofind_exporter`` is the chosen results-exporter name
    # ("" = none); ``autofind_exporter_field_values`` keeps each exporter's
    # field values under its own name so switching the picker preserves config.
    autofind_detectors = fields.List(fields.String())
    autofind_exporter = fields.String()
    autofind_exporter_field_values = fields.Dict(
        keys=fields.String(),
        values=fields.Dict(keys=fields.String(), values=fields.String()),
    )
    # Whether a web import runs the user's AutoFind detectors once the dataset
    # is saved; the Add Dataset dialog's "Run AutoFind" checkbox starts from it,
    # and each import that sends the box remembers its state here.
    autofind_on_import = fields.Boolean()
    # Whether a command-line AutoFind deletes the dataset it imported once its
    # detectors have run (#4674); the AutoFind settings tab's checkbox.
    autofind_cli_delete_dataset = fields.Boolean()
    # Whether a web AutoFind run sends its results to ``autofind_exporter``
    # (#5170); off pauses the export and keeps the exporter's configuration.
    autofind_export_enabled = fields.Boolean()
    # Whether this user wants the server's import hooks to alert them (#5170);
    # handed to each hook as ``DatasetImported.notify``.
    import_alerts_enabled = fields.Boolean()
    # Server-tier: whether an admin named any ``--on-dataset-imported`` hooks.
    # The Settings modal offers ``import_alerts_enabled`` only when it is
    # true. The hooks themselves are never published. Read-only.
    import_hooks_configured = fields.Boolean(dump_only=True)
    # Effective ``{plugin_family: [name, ...]}`` hide map (the persisted
    # ``hidden_plugins`` server setting unioned with any ``--hide-plugin``
    # CLI flags). Populated by the route from
    # ``settings.get_effective_hidden_plugins()``; read-only.
    hidden_plugins = fields.Dict(keys=fields.String(), values=fields.List(fields.String()), dump_only=True)

    # Per-user, ``{media_type_id: embedder_name}``; the dataset-importer
    # modal pre-selects the last embedder the user picked for each media
    # type from this map when no loaded dataset is around to supply the
    # same hint via ``guessedMediaEmbedder``.
    last_embedder_per_media_type = _PerMediaTypeStringDict()

    # Per-user, ``{media_type_id: {embedder, clipper, clipper_params,
    # source_specs, cleaners}}``, which defaults the Add Dataset modal auto-fills when
    # the user picks an importer whose output is the matching mediaType.
    # See ``UserSettings.import_defaults_by_media_type`` for the value
    # shape; the field is declared as a free-form dict here because the
    # nested values are heterogeneous (string, dict, list).
    import_defaults_by_media_type = fields.Dict(keys=fields.String(), values=fields.Raw())

    # Solo mediaEmbedder per mediaType. ``solo_embedder_per_media_type`` is
    # the user's raw map (``{media_type_id: embedder_name}``);
    # ``effective_solo_embedder_per_media_type`` is the resolver's view
    # (user map layered over the ``--solo-embedder`` CLI fallback), and is
    # what the frontend reads to decide whether to hide the embedder
    # picker for a given type.
    solo_embedder_per_media_type = _PerMediaTypeStringDict()
    effective_solo_embedder_per_media_type = _PerMediaTypeStringDict(dump_only=True)

    class Meta:
        # Allow extra keys on dump so transitional fields (e.g.
        # ``settings_source`` config blobs, ``achievement_state``) flow
        # through without dropping. They'll be tightened as the rest of
        # the API is migrated.
        unknown = "include"


class SettingsUpdateSchema(Schema):
    """Partial-update body for ``PUT /api/settings``.

    Every field is optional; only keys present in the request body are
    applied. Field-level validation runs here (range clamps stay in the
    setters so the truth lives in one place).
    """

    volume = fields.Float()
    # The balance (#4413): F-beta's beta, the preference every line is drawn at.
    beta = fields.Float()
    theme = fields.String(validate=validate.OneOf(VALID_THEMES))
    enrich_descriptions = fields.Boolean()
    calibrate_count = fields.Integer()
    # ``null`` = no explicit split; the per-embedder production default applies
    # (0.3 single-vector / 0.5 patch, issue #3287).
    calibration_fraction = fields.Float(allow_none=True)
    audio_playing = fields.Boolean()
    show_animations = fields.String(validate=validate.OneOf(VALID_ANIMATION_MODES))
    show_usage_bars = fields.String(validate=validate.OneOf(VALID_USAGE_BARS_MODES))
    show_metadata = fields.Boolean()
    hide_all_hints = fields.Boolean()
    hidden_hints = fields.List(fields.String())
    used_features = fields.List(fields.String())

    grid_icon_size_left = fields.Raw()
    grid_icon_size_right = fields.Raw()
    focus_mode_left = fields.Raw()
    focus_mode_right = fields.Raw()
    panel_pct_left = fields.Raw()
    panel_pct_right = fields.Raw()
    grid_icon_size_popup = fields.Raw()
    grid_icon_size_picker = fields.Raw()
    grid_icon_size_results = fields.Raw()
    popup_preview_size = fields.Raw()
    popup_metadata_shown = fields.Raw()
    bin_details_docked = fields.Raw()

    autopilot_enabled = fields.Boolean()
    hide_left_panel = fields.Boolean()
    hide_right_panel = fields.Boolean()
    face_compare = fields.Boolean()
    face_even_out = fields.Nested(FaceEvenOutSchema)
    autopilot_top_greens = fields.Integer()
    autopilot_hard_reds = fields.Integer()
    autopilot_resort_interval = fields.Integer()
    autopilot_goal_diversity = fields.Integer()
    enable_achievements = fields.Boolean()

    browse_panel_width = fields.Integer()
    browse_details_panel_width = fields.Integer()
    browse_details_metadata_width = fields.Integer()
    browse_graphics = fields.String(validate=validate.OneOf(VALID_BROWSE_GRAPHICS))

    # Per-media-type dicts; the setters in ``vtsearch.settings`` validate each
    # value against its enum (BrowseColormap / BrowseIconSize), so these are
    # declared ``Raw`` here like the other per-media settings.
    browse_colormap = fields.Raw()
    browse_icon_size = fields.Raw()
    browse_thumbnail_border = fields.Raw()
    browse_mouse_zooms_per_level = fields.Raw()
    browse_signposts = fields.Raw()
    browse_signpost_captioner = fields.Raw()
    # NB: browse_signpost_vocab is intentionally absent - it is a server-tier
    # tag vocabulary set by the operator in the settings file, not editable via
    # PUT /api/settings. It is dump_only in AppSettingsSchema.

    autofind_detectors = fields.List(fields.String())
    # AutoFind results exporter. ``autofind_exporter`` is validated against the
    # exporter registry in the route layer; ``autofind_exporter_field_values``
    # is a free-form ``{exporter_name: {field_key: value}}`` map (per-field
    # validation runs at export time against the chosen plugin's schema).
    autofind_exporter = fields.String()
    autofind_exporter_field_values = fields.Raw()
    autofind_on_import = fields.Boolean()
    autofind_cli_delete_dataset = fields.Boolean()
    autofind_export_enabled = fields.Boolean()
    import_alerts_enabled = fields.Boolean()

    # NB: saved_datasets_dir and detectors_dir are intentionally absent - they
    # are server-tier storage paths for every user, set by the operator in the
    # settings file, not editable via PUT /api/settings (#4965). They are
    # dump_only in AppSettingsSchema.
    # NB: dataset_max_age_days is intentionally absent - it is a server-tier
    # retention policy set via --dataset-max-age-days (or the settings file),
    # not editable via PUT /api/settings. It is dump_only in AppSettingsSchema.
    # NB: docs_links is intentionally absent too - it is the operator's list of
    # Help-modal doc links, set in the settings file. It is dump_only in
    # AppSettingsSchema.
    # NB: blur_rules is intentionally absent as well - it is the operator's
    # list of ingest-metadata blur rules, set in the settings file. It is
    # dump_only in AppSettingsSchema.

    last_embedder_per_media_type = fields.Raw()
    import_defaults_by_media_type = fields.Raw()

    # NB: solo_media_type is intentionally absent - it is a server-tier
    # restriction set by the admin via --solo-media-type (or the settings
    # file), not editable via PUT /api/settings. It is dump_only in
    # AppSettingsSchema.

    # ``{media_type_id: embedder_name}`` map. The route layer validates
    # each entry against the embedder registry and rejects unknown
    # type/embedder pairs with a 400. Sending ``null`` or an empty dict
    # clears every per-type lock. Sending ``{"image": ""}`` clears just
    # the image lock while leaving the rest in place.
    solo_embedder_per_media_type = fields.Raw(allow_none=True)

    class Meta:
        # Reject keys we don't know; the frontend should never send
        # settings the backend can't apply.
        unknown = "exclude"


# Note: per-side dict fields (grid_icon_size_left etc.) are declared as
# ``fields.Raw`` on the *update* schema because the existing setters
# accept either ``"M"``/``{media_type: "M"}`` and the validators
# inside ``vtsearch.settings`` are the source of truth. Tightening these to
# ``fields.Dict(...)`` is a follow-up once the per-side setters are
# unified.

# Grid sizes / focus modes are re-exported for the few call sites that import
# them from here when checking PUT body values directly (test helpers).
__all__ = [
    "AppSettingsSchema",
    "SettingsUpdateSchema",
    "VALID_FOCUS_MODES",
    "VALID_GRID_ICON_SIZES",
    "VALID_THEMES",
]
