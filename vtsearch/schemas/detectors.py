"""Schemas for the detector CRUD, registry, scoring, find, and label APIs.

CRUD endpoints (``vtsearch/routes/detectors/crud.py``):

* ``GET    /api/detectors``                 -> :class:`DetectorsListResponseSchema`
* ``POST   /api/detectors``                 -> :class:`DetectorCreateRequestSchema` ->
                                              :class:`DetectorCreateResponseSchema`
* ``GET    /api/detectors/<name>``          -> :class:`DetectorDetailSchema`
* ``DELETE /api/detectors/<name>``          -> :class:`DetectorDeleteResponseSchema`
* ``PUT    /api/detectors/<name>/rename``   -> :class:`DetectorRenameRequestSchema` ->
                                              :class:`DetectorRenameResponseSchema`
* ``PUT    /api/detectors/<name>/examples`` -> :class:`DetectorExamplesRequestSchema` ->
                                              :class:`DetectorExamplesResponseSchema`
* ``POST   /api/detectors/combine``         -> :class:`DetectorCombineRequestSchema` ->
                                              :class:`DetectorCombineResponseSchema`

Registry endpoints (``vtsearch/routes/detectors/registry/``):

* ``GET    /api/detectors/registry``                   -> :class:`DetectorRegistryListResponseSchema`
* ``POST   /api/detectors/registry``                   -> :class:`DetectorRegistryCreateRequestSchema` ->
                                                         :class:`DetectorRegistryCreateResponseSchema`
* ``POST   /api/detectors/registry/load``              -> :class:`DetectorRegistryLoadRequestSchema` ->
                                                         :class:`DetectorRegistryLoadResponseSchema`
* ``POST   /api/detectors/registry/<id>/unload``       -> :class:`DetectorRegistryUnloadResponseSchema`
* ``DELETE /api/detectors/registry/<id>``              -> :class:`DetectorRegistryDeleteResponseSchema`
* ``PUT    /api/detectors/registry/<id>/rename``       -> :class:`DetectorRegistryRenameRequestSchema` ->
                                                         :class:`DetectorRegistryRenameResponseSchema`
* ``PUT    /api/detectors/registry/<id>/autofind``      -> :class:`DetectorRegistryAutofindRequestSchema` ->
                                                         :class:`DetectorRegistryAutofindResponseSchema`
* ``POST   /api/detectors/cancel/<task_id>``           -> :class:`DetectorCancelResponseSchema`

Scoring endpoints (``vtsearch/routes/detectors/scoring.py``):

* ``POST /api/find-label`` -> :class:`FindLabelRequestSchema` ->
                              :class:`FindLabelResponseSchema`
* ``POST /api/auto-detect`` -> :class:`AutoDetectRequestSchema` ->
                              :class:`AutoDetectResponseSchema`

Find endpoints (``vtsearch/routes/detectors/find.py``):

* ``POST /api/find/check-labels`` -> :class:`FindCheckLabelsRequestSchema` ->
                                    :class:`FindCheckLabelsResponseSchema`
* ``POST /api/find`` -> :class:`FindRequestSchema` ->
                      :class:`FindResponseSchema`
* ``POST /api/find/cancel`` -> :class:`FindCancelResponseSchema`
* ``POST /api/find/end-session`` -> :class:`FindEndSessionResponseSchema`

Label endpoints (``vtsearch/routes/detectors/labels.py``):

* ``POST /api/detectors/<name>/labels`` -> :class:`DetectorSaveLabelsResponseSchema`
* ``GET  /api/detectors/<name>/labels-detail`` -> :class:`DetectorLabelsDetailResponseSchema`
* ``POST /api/detectors/<name>/labels/<element_id>/vote`` ->
        :class:`DetectorLabelVoteRequestSchema` -> :class:`DetectorLabelVoteResponseSchema`
* ``GET  /api/detectors/<name>/labels/<element_id>/preview`` and
  ``GET  /api/detectors/<name>/labels/<element_id>/thumbnail`` serve binary
  responses (or a text-content JSON for text media). These routes declare
  their non-default JSON responses via ``alt_response``; the success body is
  not described in the spec.

Sharing endpoints (``vtsearch/routes/detectors/sharing.py``):

* ``GET    /api/detectors/sharing``                   -> :class:`DetectorSharingCapabilitySchema`
* ``GET    /api/detectors/sharing/received``          -> :class:`DetectorSharingReceivedResponseSchema`
* ``POST   /api/detectors/sharing/receive``           -> :class:`DetectorSharingReceiveRequestSchema` ->
                                                       :class:`DetectorSharingReceiveResponseSchema`
* ``POST   /api/detectors/sharing/search-recipients`` -> :class:`DetectorSharingSearchRequestSchema` ->
                                                       :class:`DetectorSharingSearchResponseSchema`
* ``GET    /api/detectors/registry/<id>/sharing``     -> :class:`DetectorSharingViewSchema`
* ``POST   /api/detectors/registry/<id>/share``       -> :class:`DetectorShareRequestSchema` ->
                                                       :class:`DetectorShareResponseSchema`
* ``DELETE /api/detectors/registry/<id>/share``       -> :class:`DetectorUnshareResponseSchema`
* ``POST   /api/detectors/registry/<id>/refresh``     -> :class:`DetectorSharingRefreshRequestSchema` ->
                                                       :class:`DetectorSharingRefreshResponseSchema`
* ``POST   /api/detectors/registry/<id>/fork``        -> :class:`DetectorForkRequestSchema` ->
                                                       :class:`DetectorForkResponseSchema`

The ``POST /api/detectors/<name>/import-labels/<importer_name>`` and
``POST /api/detectors/registry/from-labelset/<importer>`` routes declare no
request schema: their request shape depends on the chosen label importer's
plugin fields, which don't fit a static marshmallow schema (see "Routes with
no typed schema" in ``docs/API.md``).

The labelset-element shape is shared with :mod:`vtsearch.schemas.labels`.
"""

from __future__ import annotations

from marshmallow import Schema, fields, validate

from vtsearch.schemas.common import OriginRowSchema, PluginExtrasSchema, list_of_strings
from vtsearch.schemas.datasets.registry import DatasetDomainShiftResponseSchema
from vtsearch.schemas.labels import LabeledElementSchema
from vtsearch.schemas.line_test import LineTestVerdictSchema
from vtsearch.schemas.media import MediaEntrySchema, OriginSchema, VoteProvenanceSchema
from vtsearch.schemas.settings_io import LabelsetSourceStatusSchema
from vtsearch.schemas.sorting import BalanceStateSchema

#: Upper bound on user-supplied detector names.  A name this long is already
#: past any reasonable display use, and capping it here keeps the derived
#: ``<slug>.json`` (plus its longer ``.tmp`` sibling) comfortably under the
#: filesystem ``NAME_MAX`` (255) so a rename/create can never raise an uncaught
#: ``OSError`` whose message would leak the absolute server path.  The
#: ``_slug`` truncation in ``vtscore.detectors.store`` is the filesystem-level
#: backstop for names that reach the store by other paths.
MAX_NAME_LENGTH = 128


class _ExampleSchema(Schema):
    """An entry in a detector's ``examples`` list.

    ``type`` is ``"text"`` (the value is a query string) or ``"media"``
    (the value is a filename in ``data/example_media/``). The shape is
    intentionally permissive; the route does not validate inner keys
    today, and unknown keys round-trip through.
    """

    type = fields.String(required=True, validate=validate.OneOf(["text", "media"]))
    value = fields.String(required=True)

    class Meta:
        unknown = "include"


class _DetectorSummarySchema(Schema):
    """Summary entry returned by ``GET /api/detectors``."""

    name = fields.String(required=True)
    text_query = fields.String(required=True)
    media_example = fields.String(required=True)
    media_type = fields.String(required=True)
    examples = fields.List(fields.Dict())
    num_labels = fields.Integer(required=True)
    created_at = fields.Float(required=True)
    # The detector's locked embedder type (the *kind* of vector space it
    # trains/scores in): "semantic" / "patch_semantic" / "structural".  Chosen at
    # create time, immutable.  Empty for a legacy detector that has neither a
    # type nor a (migratable) primary name.  See docs/ARCHITECTURE.md →
    # "Per-detector embedder type".
    embedder_type = fields.String()


class DetectorsListResponseSchema(Schema):
    """Response for ``GET /api/detectors``."""

    detectors = fields.List(fields.Nested(_DetectorSummarySchema), required=True)


class _LabelSetSchema(Schema):
    """The ``labelset`` field of an on-disk detector JSON file."""

    labels = fields.List(fields.Nested(LabeledElementSchema), required=True)

    class Meta:
        unknown = "include"


class DetectorDetailSchema(Schema):
    """Full detector returned by ``GET /api/detectors/<name>``.

    Mirrors the on-disk JSON written by ``_write_detector``.
    """

    name = fields.String(required=True)
    text_query = fields.String()
    media_example = fields.String()
    media_type = fields.String()
    examples = fields.List(fields.Dict())
    created_at = fields.Float()
    embedder_type = fields.String()
    labelset = fields.Nested(_LabelSetSchema)
    combined_from = fields.List(fields.String())

    class Meta:
        # Detector files may carry transitional / extension fields; tolerate
        # them on ``load`` instead of raising.  This is load-only: ``dump``
        # emits the declared fields and nothing else, here and everywhere
        # else a schema does not inherit
        # :class:`~vtsearch.schemas.common.PluginExtrasSchema`.
        unknown = "include"


class DetectorCreateRequestSchema(Schema):
    """Body for ``POST /api/detectors``.

    The route requires ``name`` and ``media_type``; at least one of
    ``text_query``, ``media_example``, or ``examples`` must be present
    (enforced inside the handler; marshmallow can't express
    "at least one of these three" as a single declaration).
    """

    name = fields.String(required=True, validate=validate.Length(min=1, max=MAX_NAME_LENGTH))
    media_type = fields.String(required=True, validate=validate.Length(min=1))
    text_query = fields.String(load_default="")
    media_example = fields.String(load_default="")
    examples = fields.List(fields.Dict(), load_default=None, allow_none=True)
    # The detector's locked embedder type ("semantic" / "patch_semantic" /
    # "structural").  Empty lets the server pick: the sole type a
    # single-type dataset supplies, or a 400 on a multi-type dataset (the client
    # must choose).  A concrete embedder name is also accepted and classified.
    embedder_type = fields.String(load_default="")


class DetectorCreateResponseSchema(Schema):
    """Response for ``POST /api/detectors``."""

    success = fields.Boolean(required=True)
    name = fields.String(required=True)
    text_query = fields.String(required=True)
    media_example = fields.String(required=True)
    media_type = fields.String(required=True)
    examples = fields.List(fields.Dict(), required=True)
    num_labels = fields.Integer(required=True)


class DetectorDeleteResponseSchema(Schema):
    """Response for ``DELETE /api/detectors/<name>``."""

    success = fields.Boolean(required=True)
    name = fields.String(required=True)


class DetectorRenameRequestSchema(Schema):
    """Body for ``PUT /api/detectors/<name>/rename``."""

    new_name = fields.String(required=True, validate=validate.Length(min=1, max=MAX_NAME_LENGTH))


class DetectorRenameResponseSchema(Schema):
    """Response for ``PUT /api/detectors/<name>/rename``."""

    success = fields.Boolean(required=True)
    old_name = fields.String(required=True)
    new_name = fields.String(required=True)


class DetectorExamplesRequestSchema(Schema):
    """Body for ``PUT /api/detectors/<name>/examples``."""

    examples = fields.List(fields.Dict(), required=True)


class DetectorExamplesResponseSchema(Schema):
    """Response for ``PUT /api/detectors/<name>/examples``."""

    success = fields.Boolean(required=True)
    name = fields.String(required=True)
    examples = fields.List(fields.Dict(), required=True)


class DetectorCombineRequestSchema(Schema):
    """Body for ``POST /api/detectors/combine``."""

    names = fields.List(
        fields.String(),
        required=True,
        validate=validate.Length(min=2, error="names must be a list of at least 2 detector names"),
    )
    new_name = fields.String(required=True, validate=validate.Length(min=1, max=MAX_NAME_LENGTH))
    conflict_policy = fields.String(load_default="drop")


class DetectorCombineResponseSchema(Schema):
    """Response for ``POST /api/detectors/combine``."""

    success = fields.Boolean(required=True)
    name = fields.String(required=True)
    media_type = fields.String(required=True)
    num_labels = fields.Integer(required=True)
    combined_from = fields.List(fields.String(), required=True)
    source_label_counts = fields.List(fields.Integer(), required=True)
    examples = fields.List(fields.Dict(), required=True)


# ---------------------------------------------------------------------------
# Registry schemas (vtsearch/routes/detectors/registry/)
# ---------------------------------------------------------------------------


class DetectorSharingIntegritySchema(Schema):
    """Whether anyone but a container's owner wrote to it, as of the last refresh."""

    status = fields.String(required=True, metadata={"description": "``clean`` or ``foreign_modifications``"})
    count = fields.Integer(required=True, metadata={"description": "Foreign records, plus one for a foreign manifest"})


class DetectorSharingStateSchema(Schema):
    """The container a detector mirrors (received) or owns (shared), as ``GET /api/detectors/registry`` lists it.

    Carries none of the binding's field values, which may be the sharing
    service's connection values.  ``remote_owner`` is the owner of a received
    detector's container as the sharing source reports identities (an opaque
    string, shown as it is); ``integrity`` is set by the last refresh and
    ``sync_error`` by the last owner push.
    """

    source_name = fields.String(required=True)
    remote_ref = fields.String(required=True)
    remote_owner = fields.String(allow_none=True)
    last_synced = fields.Float(allow_none=True)
    integrity = fields.Nested(DetectorSharingIntegritySchema, allow_none=True)
    sync_error = fields.String(allow_none=True)


class DetectorForkedFromSchema(Schema):
    """Where a forked detector came from."""

    detector_id = fields.String(required=True)
    name = fields.String(required=True)
    owner = fields.String(allow_none=True)
    source_name = fields.String()
    remote_ref = fields.String()


class DetectorRegistryEntrySchema(Schema):
    """One entry in the in-memory detector registry.

    The ``loaded`` / ``detector_loaded`` / ``autofind`` / ``last_trained_at``
    fields are added by ``GET /api/detectors/registry`` (they are not
    persisted on the registry entry itself). They are absent on the
    response from ``POST /api/detectors/registry`` (registration). Both
    cases reuse this schema; consumers should treat all four as optional.
    """

    id = fields.String(required=True)
    name = fields.String(required=True)
    media_type = fields.String(required=True)
    num_training = fields.Integer()
    text_query = fields.String()
    media_example = fields.String()
    # Seed-example list (``[{"type": "text"|"media", "value": ...}, ...]``),
    # mirroring the detector JSON.  The dashboard hands it to the label
    # session so Autopilot's example sort can use every media example.
    examples = fields.List(fields.Dict())
    created_by = fields.String()
    created_at = fields.Float()
    # Access list (mirrors datasets): usernames allowed besides the creator,
    # ``["*"]`` = public. ``is_owner`` is computed per-request for the caller.
    readers = fields.List(fields.String())
    is_owner = fields.Boolean()
    loaded = fields.Boolean()
    detector_loaded = fields.Boolean()
    autofind = fields.Boolean()
    last_trained_at = fields.Float(allow_none=True)
    # Ids of the datasets the detector holds labels from (#5142): the
    # Dashboard sends a user who selects one of them elsewhere to Tune or
    # Find, since the detector has already seen those items.
    trained_on = fields.List(fields.String())
    # Stamped the first time a detector trains against a dataset and
    # persisted on the registry entry, so the smart preload predictor and
    # the dashboard's cross-embedder check both see it without having to
    # load the detector.  Loaded contexts override the persisted value
    # when present.  Empty string for detectors that have never trained.
    embedder = fields.String()
    # The detector's locked embedder type ("semantic" / "patch_semantic" /
    # "structural"), chosen at create time.  Drives the dashboard's
    # type-based detector/dataset compatibility gate.  See docs/ARCHITECTURE.md →
    # "Per-detector embedder type".
    embedder_type = fields.String()
    # The newest test verdict the detector keeps (#4526), which the AutoFind
    # tab shows beside it: present on AutoFind detectors only, ``null`` for
    # one never tested.
    test_verdict = fields.Nested(LineTestVerdictSchema, allow_none=True)
    # Where the detector's labels sync to (#4913): its own labelset-source
    # binding or the deployment default it inherits, ``null`` when it syncs
    # nowhere.  The raw binding on the registry entry (``labelset_source``,
    # with its field values) is deliberately not dumped.
    labelset_source_status = fields.Nested(LabelsetSourceStatusSchema, allow_none=True)
    # Detector sharing (docs/ARCHITECTURE.md, "Detector sharing"): ``local`` (also an
    # entry with no ``sync_mode``), ``linked`` for a received, read-only copy,
    # or ``forked``.  ``sharing`` is the container it mirrors or owns,
    # ``sharing_note`` why that container is not in use on this server (its
    # source is not the active one, or sharing is off), and ``forked_from`` a
    # fork's provenance.  Set by ``GET /api/detectors/registry``.
    sync_mode = fields.String(validate=validate.OneOf(["local", "linked", "forked"]))
    sharing = fields.Nested(DetectorSharingStateSchema, allow_none=True)
    sharing_note = fields.String(allow_none=True)
    forked_from = fields.Nested(DetectorForkedFromSchema, allow_none=True)
    # The detector's label-vector cache (vtscore/detectors/label_vector_cache.py),
    # the dashboard's Age-Off column.  Set by ``GET /api/detectors/registry``,
    # which first deletes any cache past its age-off; the detector itself never
    # ages off.  ``vectors_cached`` is whether any label's vectors are kept on
    # disk; ``vectors_expires_at`` is when the cache of the detector's
    # ``embedder`` ages off, else the earliest of its other caches' dates,
    # ``null`` when that cache never ages off or nothing is cached.
    vectors_cached = fields.Boolean()
    vectors_expires_at = fields.Float(allow_none=True)

    class Meta:
        # Registry entries may carry extension keys (e.g. future per-row
        # status flags); tolerate them on ``load`` rather than raising.
        # Load-only — ``dump`` still emits only the declared fields.
        unknown = "include"


class DetectorRegistryListResponseSchema(Schema):
    """Response for ``GET /api/detectors/registry``."""

    detectors = fields.List(fields.Nested(DetectorRegistryEntrySchema), required=True)


class DetectorRegistryCreateRequestSchema(Schema):
    """Body for ``POST /api/detectors/registry``.

    The route requires a non-empty ``name`` and a specific ``media_type``
    (not the ``"any"`` placeholder). ``media_type='any'`` is rejected
    inside the handler to keep the error message specific.
    """

    name = fields.String(required=True, validate=validate.Length(min=1, max=MAX_NAME_LENGTH))
    media_type = fields.String(required=True, validate=validate.Length(min=1))
    text_query = fields.String(load_default="")
    media_example = fields.String(load_default="")
    examples = fields.List(fields.Dict(), load_default=None, allow_none=True)
    # The detector's locked embedder type ("semantic" / "patch_semantic" /
    # "structural").  Empty lets the server pick (sole type a single-type
    # dataset supplies, else 400 on a multi-type dataset).  A concrete embedder
    # name is also accepted and classified.  See docs/ARCHITECTURE.md →
    # "Per-detector embedder type".
    embedder_type = fields.String(load_default="")
    # The detector's balance, F-beta's beta (#4665): which way its line leans
    # between false positives and false negatives, kept on the detector and
    # what Autopilot runs at.  Clamped to [0.25, 4] as ``POST /api/balance``
    # clamps it.  Omitted or null keeps none: the detector takes the user's
    # balance (their last pick) when it is loaded.
    beta = fields.Float(load_default=None, allow_none=True)


class DetectorRegistryCreateResponseSchema(Schema):
    """Response for ``POST /api/detectors/registry``."""

    ok = fields.Boolean(required=True)
    detector = fields.Nested(DetectorRegistryEntrySchema, required=True)


class DetectorRegistryLoadRequestSchema(Schema):
    """Body for ``POST /api/detectors/registry/load``.

    ``detector_id`` is optional and may be ``null``; passing ``null`` (or
    omitting the field) unloads the currently-active detector instead of
    loading a new one.
    """

    detector_id = fields.String(load_default=None, allow_none=True)


class DetectorRegistryLoadResponseSchema(Schema):
    """Response for ``POST /api/detectors/registry/load``.

    The shape varies based on the requested operation:

    * Unload (``detector_id`` was null) → ``labels_restored`` / ``examples_seeded``.
    * Already-loaded detector → same as unload (zero counts).
    * Fresh load → ``task_id`` (the background loader's tracker) + ``message``.

    All four optional keys are declared here so the spec covers every
    branch; consumers should check whichever fields they need.
    """

    ok = fields.Boolean(required=True)
    labels_restored = fields.Integer()
    examples_seeded = fields.Integer()
    message = fields.String()
    task_id = fields.String()


class DetectorRegistryUnloadResponseSchema(Schema):
    """Response for ``POST /api/detectors/registry/<id>/unload``."""

    ok = fields.Boolean(required=True)
    message = fields.String()


class DetectorRegistryDeleteResponseSchema(Schema):
    """Response for ``DELETE /api/detectors/registry/<id>``."""

    ok = fields.Boolean(required=True)


class DetectorRegistryRenameRequestSchema(Schema):
    """Body for ``PUT /api/detectors/registry/<id>/rename``.

    Note the field name: the registry rename uses ``name`` (matching the
    frontend's call site, not ``new_name`` as in the CRUD rename route.
    Renaming both endpoints would be a frontend-visible breaking change,
    so the discrepancy is deliberate.
    """

    name = fields.String(required=True, validate=validate.Length(min=1, max=MAX_NAME_LENGTH))


class DetectorRegistryRenameResponseSchema(Schema):
    """Response for ``PUT /api/detectors/registry/<id>/rename``."""

    ok = fields.Boolean(required=True)
    name = fields.String(required=True)


class DetectorRegistryAutofindRequestSchema(Schema):
    """Body for ``PUT /api/detectors/registry/<id>/autofind``."""

    autofind = fields.Boolean(required=True)


class DetectorRegistryAutofindResponseSchema(Schema):
    """Response for ``PUT /api/detectors/registry/<id>/autofind``."""

    ok = fields.Boolean(required=True)
    autofind = fields.Boolean(required=True)


class DetectorRegistryReadersRequestSchema(Schema):
    """Body for ``PUT /api/detectors/registry/<id>/readers``.

    Declared as ``fields.Raw`` with a custom validator (rather than
    ``fields.List(fields.String())``) so non-string items are rejected as 422
    instead of being silently coerced. Mirrors the dataset readers schema.
    """

    readers = fields.Raw(
        required=True,
        validate=list_of_strings,
        metadata={
            "description": 'List of usernames; ``["*"]`` makes the detector public.',
            "type": "array",
            "items": {"type": "string"},
        },
    )


class DetectorRegistryReadersResponseSchema(Schema):
    """Response for ``PUT /api/detectors/registry/<id>/readers``."""

    ok = fields.Boolean(required=True)
    readers = fields.List(fields.String(), required=True)


class DetectorImportRecordSchema(Schema):
    """How a detector was imported (#5334), for one a label importer created.

    ``params`` holds the importer's field values as it ran, minus ``file`` and
    ``password`` fields (the policy a dataset origin follows).
    """

    importer = fields.String(required=True, metadata={"description": "Name of the label importer."})
    params = fields.Dict(keys=fields.String(), values=fields.String(), required=True)
    imported_at = fields.Float(required=True, metadata={"description": "Unix time of the import."})


class DetectorRegistryStatsResponseSchema(Schema):
    """Response for ``GET /api/detectors/registry/<id>/stats``.

    Counts and metadata only — never embeddings or head weights (see the
    "No Persisted Vectors" rule). ``num_positive_resolved`` is how many of
    the detector's positive labels currently resolve into the active
    dataset (the set the Browse button would project), with
    ``active_dataset_name`` naming that dataset (``""`` when none is loaded).
    """

    name = fields.String(required=True)
    media_type = fields.String(required=True)
    num_positive = fields.Integer(required=True)
    num_negative = fields.Integer(required=True)
    num_total = fields.Integer(required=True)
    num_positive_resolved = fields.Integer(required=True)
    active_dataset_name = fields.String(required=True)
    embedder = fields.String(required=True)
    embedder_display_name = fields.String(
        required=True,
        metadata={"description": "The display name of ``embedder``; empty when the detector has none."},
    )
    # The detector's locked embedder type ("semantic" / "patch_semantic" /
    # "structural"); ``""`` for a legacy detector with neither type nor a
    # migratable primary name.
    embedder_type = fields.String(required=True)
    text_query = fields.String(required=True)
    media_example = fields.String(required=True)
    clipper = fields.String(required=True)
    created_at = fields.Raw(allow_none=True)
    last_trained_at = fields.Raw(allow_none=True)
    created_by = fields.String(required=True)
    readers = fields.List(fields.String(), required=True)
    autofind = fields.Boolean(required=True)
    # Every test verdict the detector keeps, one per tested dataset, newest
    # first (#4526): the *Tested on* section.
    test_verdicts = fields.List(fields.Nested(LineTestVerdictSchema), required=True)
    # The label importer that created the detector, its fields and when
    # (#5334); ``None`` for a detector made any other way.
    imported = fields.Nested(DetectorImportRecordSchema, required=True, allow_none=True)
    # The Import section's rows, worded for a person (#5620): the label
    # importer's display name, and the fields it ran with under its own labels.
    importer_display_name = fields.String(
        required=True,
        metadata={
            "description": "The display name of ``imported``'s label importer; empty when no importer created the detector."
        },
    )
    imported_rows = fields.List(
        fields.Nested(OriginRowSchema),
        required=True,
        metadata={
            "description": (
                "``imported.params`` worded for display, in recorded order; empty when no importer created the "
                "detector. Empty values are left out."
            )
        },
    )


class DetectorBrowsePositivesResponseSchema(Schema):
    """Response for ``POST /api/detectors/registry/<id>/browse-positives``.

    ``dataset_id`` is the synthetic, in-memory browse context the canvas
    navigates to; ``task_id`` is the detector-loading task whose progress the
    dashboard row renders while the positives are resolved + embedded.
    """

    ok = fields.Boolean(required=True)
    dataset_id = fields.String(required=True)
    task_id = fields.String(required=True)
    media_type = fields.String(required=True)


class DetectorBrowsePositivesReleaseResponseSchema(Schema):
    """Response for ``POST /api/detectors/registry/<id>/browse-positives/release``."""

    ok = fields.Boolean(required=True)
    released = fields.Boolean(required=True)


class DetectorCancelResponseSchema(Schema):
    """Response for ``POST /api/detectors/cancel/<task_id>``."""

    ok = fields.Boolean(required=True)


# ---------------------------------------------------------------------------
# Scoring schemas (vtsearch/routes/detectors/scoring.py)
# ---------------------------------------------------------------------------


class _FindLabelResultSchema(Schema):
    """One ``{id, score}`` entry in the ``results`` list returned by find-label.

    Patch-region-aware datasets (DINOv2/v3, EUPE) additionally carry
    ``best_region`` - the normalised ``[x0, y0, x1, y1]`` box of the region
    that drove this media's score - so the gallery thumbnails and focus-view
    Highlight overlay can outline it.  Omitted for single-vector datasets.
    """

    id = fields.Integer(required=True)
    score = fields.Float(required=True)
    best_region = fields.List(fields.Float(), required=False)


class FindLabelRequestSchema(Schema):
    """Body for ``POST /api/find-label``.

    The dataset to score against comes from the request-scoped context
    set by ``before_request`` from the ``X-Dataset-Id`` header (or the
    ``dataset_id`` query param for browser-native requests). The body
    intentionally does not carry a dataset selector; letting the body
    override the header allowed a confused client to score one dataset
    while ``replace_all=True`` wiped a different detector's votes.
    """

    detector_id = fields.String(required=True, validate=validate.Length(min=1))


class LabelQuotaSchema(Schema):
    """Which detector a labelset gave, and the labels it still owes (#4643).

    Built by :func:`vtscore.detectors.label_quota.served_quota`.  Under the
    label quota (``good_quota`` Goods and ``bad_quota`` Bads, or a Good and
    ``dry_bad_quota`` Bads, #4731) a labelset gives the Goods' centroid, not a
    trained head, and a detector made from a typed query gives that query's own
    set instead, from before its first label (#4758); ``goods_owed`` /
    ``bads_owed`` are what the first quota still takes (both 0 once a head is
    given).  Past the quota, a typed-query detector on a single-vector space
    keeps its query's set until it has ``hold_labels`` labels (#4736), and
    ``hold_owed`` is then the labels still owed (#4889).
    """

    tier = fields.String(
        required=True,
        validate=validate.OneOf(["none", "centroid", "query", "trained"]),
        metadata={
            "description": (
                "``query``: under the quota, on a detector made from a typed query, the text sort's own "
                "set for that query at the detector's balance (#4758); "
                "``centroid``: under the quota, on a detector with no typed query, the Goods' centroid, "
                "keeping the unvoted media that stand out at the balance; "
                "``trained``: the trained head; ``none``: no Good and no typed query to sort toward."
            )
        },
    )
    n_good = fields.Integer(required=True)
    n_bad = fields.Integer(required=True)
    goods_owed = fields.Integer(required=True)
    bads_owed = fields.Integer(required=True)
    good_quota = fields.Integer(required=True)
    bad_quota = fields.Integer(required=True)
    dry_bad_quota = fields.Integer(
        required=True,
        metadata={"description": "Bads that give a single Good the trained head (#4731)."},
    )
    hold_labels = fields.Integer(
        required=True,
        metadata={
            "description": "Labels a typed-query detector on a single-vector space keeps its query's set until (#4736)."
        },
    )
    hold_owed = fields.Integer(
        required=True,
        metadata={
            "description": (
                "On a ``query`` tier whose labels meet the quota, the labels (Good or Bad) still owed before "
                "the hold gives the trained head; 0 when the hold is not why (#4889)."
            )
        },
    )


class FindLabelResponseSchema(Schema):
    """Response for ``POST /api/find-label`` (success path)."""

    ok = fields.Boolean(required=True)
    results = fields.List(fields.Nested(_FindLabelResultSchema), required=True)
    # The ranking's handle for ``GET /api/sort/collapsed`` (#4751).  Find sends
    # the whole ranking, so nothing pages it through ``/api/sort/page``.
    sort_token = fields.String(required=True)
    threshold = fields.Float(required=True)
    # What the balance says about ``threshold`` (#4247, #4272, #4413).
    balance = fields.Nested(BalanceStateSchema, required=True)
    good_count = fields.Integer(required=True)
    bad_count = fields.Integer(required=True)
    detector_name = fields.String(required=True)
    # Which detector the labels gave: the trained head, or under the quota the
    # Goods' centroid (#4643) or a typed-query detector's own query (#4758),
    # with the labels still owed.
    label_quota = fields.Nested(LabelQuotaSchema, required=True)


class FindQueueIdsQuerySchema(Schema):
    """Query for ``GET /api/find/queue-ids``."""

    filter = fields.String(
        load_default="unverified_good",
        validate=validate.OneOf(["unverified_good", "good"]),
        metadata={
            "description": (
                "Which Find positive set to return: ``unverified_good`` (the "
                "left work queue — above-cutoff items not yet verified) or "
                "``good`` (verified-good + unverified positives)."
            )
        },
    )

    class Meta:
        # Tolerate request-context params (dataset_id / detector_id) smuggled in
        # as query args, matching the other GET query schemas.
        unknown = "exclude"


class FindQueueIdsResponseSchema(Schema):
    """Response for ``GET /api/find/queue-ids`` — the work-queue ids in rank order."""

    ids = fields.List(fields.Integer(), required=True)
    count = fields.Integer(required=True)


class FindBoundaryNextQuerySchema(Schema):
    """Query for ``GET /api/find/boundary-next``."""

    side = fields.String(
        load_default="above",
        validate=validate.OneOf(["above", "below"]),
        metadata={"description": "Preferred face of the cutoff to serve next; falls back to the other side."},
    )
    # Named ``exclude_id`` (not ``exclude``) because ``exclude`` is a reserved
    # attribute on ``marshmallow.Schema``; ``data_key`` keeps the query param
    # ``?exclude=``.
    exclude_id = fields.Integer(
        data_key="exclude",
        load_default=None,
        allow_none=True,
        metadata={
            "description": "Media id to skip (the item just voted, if its verified-state may not be observed yet)."
        },
    )

    class Meta:
        unknown = "exclude"


class FindBoundaryNextResponseSchema(Schema):
    """Response for ``GET /api/find/boundary-next``.

    ``id``/``side`` are both ``null`` when no unverified item remains on either
    side of the cutoff (the done state).
    """

    id = fields.Integer(required=True, allow_none=True)
    side = fields.String(required=True, allow_none=True, validate=validate.OneOf(["above", "below"]))


class _HitSchema(MediaEntrySchema):
    """One scored media entry inside an auto-detect ``hits`` list.

    A media dict augmented with a ``score``.  It reuses
    :class:`~vtsearch.schemas.media.MediaEntrySchema` so the media half
    is enumerated exactly once, in the place that already vetted which media
    fields are safe to serve.

    That enumeration is load-bearing, not cosmetic: a declared schema **drops**
    undeclared keys on dump (``unknown = "include"`` is load-only), and that is
    the last line of defence keeping a media's embedding vectors out of the
    response.  Do not add a ``post_dump`` passthrough here — it would serve the
    whole media dict, vectors included.
    """

    score = fields.Float(required=True)
    origin = fields.Nested(
        OriginSchema,
        allow_none=True,
        metadata={"description": "Where this item was ingested from; rendered as the results table's Origin column."},
    )


class FindTrainingDomainResponseSchema(Schema):
    """Response for ``GET /api/find/training-domain``.

    The training-domain overlap check for the active detector on the active
    dataset, against the dataset it was trained on: the dataset holding the
    most of its Good / Bad examples, among the loaded ones and the one
    recorded on the detector (#5501), which need not be loaded.  Every
    Find / AutoFind result carries the same report per detector.
    ``domain_shift`` is null when there is nothing to compare, and ``reason``
    says why.
    """

    # The inferred training dataset; empty when no dataset to compare with
    # holds any of the detector's labelled examples.
    reference_dataset_id = fields.String(required=True)
    reference_dataset_name = fields.String(required=True)
    # What the inference rests on: the detector's Good / Bad examples, and how
    # many of them name a media in the reference and in the active dataset.
    labels_total = fields.Integer(required=True)
    labels_in_reference = fields.Integer(required=True)
    labels_in_active = fields.Integer(required=True)
    domain_shift = fields.Nested(DatasetDomainShiftResponseSchema, required=True, allow_none=True)
    # Why ``domain_shift`` is null; empty when it is not.
    reason = fields.String(required=True)


class _BalanceLineSchema(Schema):
    """A detector's cut at one of the Threshold's presets (#5540)."""

    beta = fields.Float(required=True, metadata={"description": "The preset: F-beta's beta (4, 1 or 1/4)."})
    threshold = fields.Float(
        required=True,
        metadata={"description": "The score at or above which an item is Good at this preset."},
    )


class _AutoDetectResultSchema(Schema):
    """One entry in ``AutoDetectResponseSchema.results``."""

    detector_name = fields.String(required=True)
    threshold = fields.Float(required=True)
    # What the balance says about ``threshold`` (#4272, #4413); ``null`` for a
    # detector with no trained context to ask.
    balance = fields.Nested(BalanceStateSchema, allow_none=True)
    beta = fields.Float(
        allow_none=True,
        metadata={"description": "The balance ``threshold`` was cut at; null for a detector with no balance to ask."},
    )
    lines = fields.List(
        fields.Nested(_BalanceLineSchema),
        metadata={
            "description": (
                "The cut at each Threshold preset, from false positives to false negatives "
                "(#5540): re-derived without a retrain, so the Find Results dialog can split "
                "``hits`` and ``negative_hits`` at another notch. The detector's own balance "
                "keeps ``threshold``; a preset no balance moves does too. Absent from a "
                "caller that does not report it (the CLI)."
            )
        },
    )
    # Which detector the labels gave (#4643): under the quota, the Goods'
    # centroid, or a typed-query detector's own query (#4758); ``null`` from a
    # caller that does not report it.
    label_quota = fields.Nested(LabelQuotaSchema, allow_none=True)
    total_hits = fields.Integer(required=True)
    hits = fields.List(fields.Nested(_HitSchema), required=True)
    negative_hits = fields.List(fields.Nested(_HitSchema), required=True)
    # The training-domain overlap check Tune warns with, run for this detector
    # on the scored dataset (#5501); ``null`` when the check itself failed or
    # from a caller that does not run it.
    training_domain = fields.Nested(FindTrainingDomainResponseSchema, allow_none=True)


class _AutoFindExportStatusSchema(PluginExtrasSchema):
    """Outcome of auto-exporting an AutoFind run's results.

    Built by ``vtsearch.runtime.autofind.run_autofind_export``: a fixed
    ``{exporter, exporter_display_name, success}`` base
    plus ``message`` on success / ``error`` on failure, and then whatever extra
    keys the chosen exporter's outcome dict carried (``filepath`` for
    file-based exporters, and so on).  Those extras are exporter-specific, so
    the base is enumerated and the rest passed through, same as the clipper
    descriptors in :mod:`vtsearch.schemas.datasets.listings`.
    """

    exporter = fields.String(required=True)
    exporter_display_name = fields.String(
        required=True,
        metadata={
            "description": (
                "The exporter's display name, for messages to the user (#5463); the "
                "``exporter`` name itself when that names no registered exporter."
            )
        },
    )
    success = fields.Boolean(required=True)
    message = fields.String(metadata={"description": "Human-readable outcome; present on success."})
    error = fields.String(metadata={"description": "Failure reason; present instead of ``message`` on failure."})
    open_url = fields.String(
        metadata={
            "description": (
                "An ``http(s)`` URL the exporter formatted for the browser to open, "
                "offered as a link in the Auto-Detect Results modal. Declared rather "
                "than left to the pass-through below because the frontend acts on it."
            )
        }
    )


#: Response for ``POST /api/autofind/runs/<run_id>/export`` (#5584): the Find
#: Results dialog's AutoFind tab sending a kept run through the AutoFind
#: exporter by hand gets back the same status block a finished run records as
#: its ``auto_export``.  The same schema, so the browser reads both alike.
AutoFindRunExportResponseSchema = _AutoFindExportStatusSchema


class AutoDetectRequestSchema(Schema):
    """Body for ``POST /api/auto-detect``.

    The body is optional; omitting ``detector_name`` runs every AutoFind
    detector for the active dataset's media type. Passing a name restricts
    the run to that one detector (which must already be flagged for
    AutoFind; otherwise the handler returns 404).
    """

    detector_name = fields.String(load_default="")


class AutoDetectResponseSchema(Schema):
    """Response for ``POST /api/auto-detect`` (success path).

    ``results`` is keyed by detector name. flask-smorest dumps ``Dict``
    fields as ``additionalProperties`` in the OpenAPI spec.
    """

    media_type = fields.String(required=True)
    detectors_run = fields.Integer(required=True)
    results = fields.Dict(
        keys=fields.String(),
        values=fields.Nested(_AutoDetectResultSchema),
        required=True,
    )
    # Names from the caller's ``autofind_detectors`` list whose detector file
    # no longer exists on disk (deleted out from under the list, or a stale
    # reference from another user's deletion). Reported so a scheduled run
    # never silently drops a detector the user thinks is still active.
    missing_detectors = fields.List(fields.String(), required=True)
    # Present only when an AutoFind results exporter is configured and the
    # user has not paused it: the outcome of auto-exporting these results.
    auto_export = fields.Nested(_AutoFindExportStatusSchema)


class AutoFindRunResponseSchema(AutoDetectResponseSchema):
    """Response for ``GET /api/autofind/runs/<run_id>``: one background AutoFind's results.

    The ``POST /api/auto-detect`` body for the run, plus which dataset it
    scored and what started it.  Served only to the user who started the run,
    and only while it is among the most recent runs the server keeps.
    """

    run_id = fields.String(required=True)
    dataset_id = fields.String(required=True)
    dataset_name = fields.String(required=True)
    trigger = fields.String(
        required=True,
        validate=validate.OneOf(["import", "manual", "find"]),
        metadata={
            "description": (
                "``import`` when a finished web import started the run, ``manual`` when "
                "the dataset's Run AutoFind action did, ``find`` when the Dashboard's "
                "Find button did, with its picked detectors."
            )
        },
    )
    created_at = fields.Float(required=True, metadata={"description": "Unix seconds the run finished."})


class AutoFindBrowsePrepResponseSchema(Schema):
    """Response for ``POST /api/autofind/runs/<run_id>/browse-prep``.

    Where getting the run's Good results ready to Browse stands.  Never an
    error: the request is a hint, and Browse's own build reports any failure
    when it is pressed.
    """

    status = fields.String(
        required=True,
        validate=validate.OneOf(["ready", "building", "busy", "skipped"]),
        metadata={
            "description": (
                "``ready`` when the map is built, ``building`` when its fit is under "
                "way, ``busy`` when other work is in flight and nothing was started "
                "(ask again later), ``skipped`` when there is nothing to prepare."
            )
        },
    )
    job_id = fields.String(
        load_default=None,
        metadata={"description": "The fit's projection job, while ``building``."},
    )
    projection_id = fields.String(
        load_default=None,
        metadata={"description": "The built layout, when ``ready``."},
    )
    reason = fields.String(
        load_default=None,
        metadata={"description": "What is in the way, when ``busy`` or ``skipped``."},
    )


# ---------------------------------------------------------------------------
# Find schemas (vtsearch/routes/detectors/find.py)
# ---------------------------------------------------------------------------


class FindCheckLabelsRequestSchema(Schema):
    """Body for ``POST /api/find/check-labels``.

    Both arrays default to empty; the route returns an empty
    ``warnings`` list when either is missing.
    """

    dataset_ids = fields.List(fields.String(), load_default=list)
    detector_ids = fields.List(fields.String(), load_default=list)


class _FindCheckLabelsWarningSchema(Schema):
    """One per-detector resolution warning."""

    detector_name = fields.String(required=True)
    total_labels = fields.Integer(required=True)
    resolved_labels = fields.Integer(required=True)
    failed_labels = fields.Integer(required=True)


class FindCheckLabelsResponseSchema(Schema):
    """Response for ``POST /api/find/check-labels``."""

    warnings = fields.List(fields.Nested(_FindCheckLabelsWarningSchema), required=True)


class FindRequestSchema(Schema):
    """Body for ``POST /api/find``.

    Empty arrays are accepted at the schema layer; the handler rejects
    them with a 400 + ``message`` so it can reset ``find_progress`` to
    idle on the way out (schema-level validation skips the handler
    entirely, leaving the tracker stale).
    """

    dataset_ids = fields.List(fields.String(), load_default=list)
    detector_ids = fields.List(fields.String(), load_default=list)


class _FindVerdictSchema(Schema):
    """One entry in a result row's ``detector_verdicts`` map.

    Verdict is ``"Good"``, ``"Bad"``, ``"Error"``, or ``"N/A"``.
    """

    verdict = fields.String(required=True, validate=validate.OneOf(["Good", "Bad", "Error", "N/A"]))
    score = fields.Float(required=True)


class _FindResultRowSchema(Schema):
    """One row in ``FindResponseSchema.results`` / ``negative_results``."""

    id = fields.Integer(required=True)
    filename = fields.String(required=True)
    md5 = fields.String(required=True)
    origin_name = fields.String(required=True)
    origin = fields.Nested(OriginSchema, allow_none=True)
    dataset_name = fields.String(required=True)
    detector_verdicts = fields.Dict(
        keys=fields.String(),
        values=fields.Nested(_FindVerdictSchema),
        required=True,
    )


class FindResponseSchema(Schema):
    """Response for ``POST /api/find`` (success path)."""

    results = fields.List(fields.Nested(_FindResultRowSchema), required=True)
    negative_results = fields.List(fields.Nested(_FindResultRowSchema), required=True)
    datasets = fields.List(fields.String(), required=True)
    detectors = fields.List(fields.String(), required=True)
    media_type = fields.String(required=True)
    multiple_datasets = fields.Boolean(required=True)
    multiple_detectors = fields.Boolean(required=True)
    total_hits = fields.Integer(required=True)


class FindCancelResponseSchema(Schema):
    """Response for ``POST /api/find/cancel``.

    Signals every in-flight scoring path that reads ``find_progress``
    (``/api/find``, ``/api/find-label``, and ``/api/auto-detect``) to stop
    cooperatively. The progress tracker holds a single cancel event that
    long-running loops poll between iterations.
    """

    ok = fields.Boolean(required=True)


class FindEndSessionResponseSchema(Schema):
    """Response for ``POST /api/find/end-session``.

    ``ended`` is ``True`` when a live Find session was discarded and the
    detector's votes re-derived from its labelset, ``False`` when there was
    no session to end (the common case: the Train window says so on every
    entry, whether or not Find ever ran).
    """

    ok = fields.Boolean(required=True)
    ended = fields.Boolean(required=True)


# ---------------------------------------------------------------------------
# Label schemas (vtsearch/routes/detectors/labels.py)
# ---------------------------------------------------------------------------


class DetectorSaveLabelsResponseSchema(Schema):
    """Response for ``POST /api/detectors/<name>/labels``."""

    success = fields.Boolean(required=True)
    name = fields.String(required=True)
    num_labels = fields.Integer(required=True)


class _DetectorLabelViewSchema(Schema):
    """One element in a detector's labels-detail response.

    Mirrors :func:`vtscore.detectors.labelset_elements.build_element_view`.
    """

    id = fields.String(required=True)
    label = fields.String(required=True, validate=validate.OneOf(["good", "bad"]))
    media_type = fields.String(required=True)
    name = fields.String(required=True)
    filename = fields.String(required=True)
    origin_name = fields.String(required=True)
    md5 = fields.String(required=True)
    cid = fields.Integer(allow_none=True)
    time = fields.Float(required=True)
    score = fields.Float(required=True)
    # Normalised [x0, y0, x1, y1] region box for a region vote, else null. The
    # thumbnail route crops to this box; the frontend uses it only to bust the
    # cached tile when the box changes.
    region_box = fields.List(fields.Float(), allow_none=True)
    blurred = fields.Boolean(
        allow_none=True,
        metadata={
            "description": (
                "For an element outside the active dataset (``cid`` null): whether it shows blurred, "
                "i.e. whether any ``blur_rules`` rule matches its own stored metadata. Null when ``cid`` "
                "is set, where the dataset's blur state (``GET /api/medias/blurred``) decides."
            )
        },
    )


class DetectorLabelsDetailResponseSchema(Schema):
    """Response for ``GET /api/detectors/<name>/labels-detail``."""

    good = fields.List(fields.Nested(_DetectorLabelViewSchema), required=True)
    bad = fields.List(fields.Nested(_DetectorLabelViewSchema), required=True)
    media_type = fields.String(required=True)


class DetectorLabelVoteRequestSchema(Schema):
    """Body for ``POST /api/detectors/<name>/labels/<element_id>/vote``.

    ``target`` is the absolute end state for the element, not a clicked
    direction: ``"good"`` / ``"bad"`` set the element's label, ``"remove"``
    drops it from the labelset. Sending an absolute target makes repeated
    requests from stale tabs idempotent (logical-bug-audit H1).

    The optional ``provenance`` block records how the element came to be in
    front of the user; it defaults to ``{"flow": "labelset_review"}``, which
    is what this surface is - a correction to an already-saved label, not a
    fresh draw off any ranking.  Recorded only when the label actually
    flips.
    """

    target = fields.String(required=True, validate=validate.OneOf(["good", "bad", "remove"]))
    provenance = fields.Nested(
        VoteProvenanceSchema,
        allow_none=True,
        metadata={"description": "Optional surfacing context; see :class:`VoteProvenanceSchema`."},
    )

    class Meta:
        unknown = "exclude"


class DetectorLabelVoteResponseSchema(Schema):
    """Response for ``POST /api/detectors/<name>/labels/<element_id>/vote``.

    ``action`` is one of ``"removed"``, ``"flipped"``, ``"unchanged"``, or
    ``"not_found"``.
    """

    ok = fields.Boolean(required=True)
    action = fields.String(required=True)


class FindStatsPrecisionPointSchema(Schema):
    """One point on the Stats precision-vs-returned curve: the top ``n_returned`` by score."""

    n_returned = fields.Integer(required=True)
    # Score of the n-th item: the cut that returns this many.
    threshold = fields.Float(required=True)
    # Items in the top n the user checked by hand, and how many of those they kept Good.
    checked = fields.Integer(required=True)
    checked_good = fields.Integer(required=True)
    # checked_good / checked; null when nothing in the top n was checked.
    verified_precision = fields.Float(required=True, allow_none=True)


class FindStatsResponseSchema(Schema):
    """Response for ``GET /api/find/stats`` (detector evaluation over the
    adopted Find label set)."""

    # Adopted totals over ALL items (unverified flood-filled at the current
    # cutoff, like Export/Browse/ToDataset); verified_count is how many of
    # those the human actually checked.
    total_good = fields.Integer(required=True)
    total_bad = fields.Integer(required=True)
    verified_count = fields.Integer(required=True)
    # 2x2 confusion of adopted label vs. the detector's call (find_initial_labels).
    confirmed_good = fields.Integer(required=True)
    confirmed_bad = fields.Integer(required=True)
    culled_false_pos = fields.Integer(required=True)
    rescued_false_neg = fields.Integer(required=True)
    # Derived rates.
    agreements = fields.Integer(required=True)
    corrections = fields.Integer(required=True)
    agreement_rate = fields.Float(required=True)
    # The "Kept rate": of the items the detector called Good that the user
    # checked by hand, the share they kept Good.  Unchecked items are not
    # counted as right.  Null when no such item was checked.
    verified_precision = fields.Float(required=True, allow_none=True)
    verified_called_good = fields.Integer(required=True)
    verified_kept_good = fields.Integer(required=True)
    # Run context: the line, and what the balance says about it - the beta it
    # was cut at, its state and the spot check's likely ranges (#4272, #4413).
    threshold = fields.Float(required=True)
    balance = fields.Nested(BalanceStateSchema, required=True)
    # How many items the Find run scored, and how many clear the current cut.
    n_scored = fields.Integer(required=True)
    n_returned = fields.Integer(required=True)
    # True when the detector's labelset changed (Find corrections folded in +
    # retrain) after this evaluation was scored, so these numbers reflect the
    # previous detector version.  Drives the "out of date" note in the UI.
    stale = fields.Boolean(required=True)
    # Precision against the number returned, at log-spaced counts plus the
    # current cut's: verified precision only, no model-based estimate (#4360).
    precision_curve = fields.List(fields.Nested(FindStatsPrecisionPointSchema), required=True)


class FindEvidenceCoverageResponseSchema(Schema):
    """Response for ``GET /api/find/evidence-coverage``.

    The cross-user complement to the domain-shift report: how much of the
    active dataset the detector is calling *without labeled evidence behind the
    call*, measured from the detector's own labelset (re-embedded in memory at
    load), so it fires even when the training haystack was never handed over.
    See docs/plans/coverage-atlas.md §6.1 (phase v0).
    """

    # False until the report could be computed (a scored Find run plus a
    # resolvable labelset with cached embeddings); the UI hides the section
    # when False rather than showing zeroes.
    available = fields.Boolean(required=True)
    # Number of scored items the report covers, and the labelset sizes it was
    # calibrated against.
    n_items = fields.Integer(required=True)
    n_pos_labels = fields.Integer(required=True)
    n_neg_labels = fields.Integer(required=True)
    # kNN rank and significance level (mirrors the domain-shift report's scale).
    k = fields.Integer(required=True)
    alpha = fields.Float(required=True)
    # Share with support p-value D < alpha — an evidence vacuum for the predicted
    # class, calibrated on the votes' own spread — alpha, and the binomial z of
    # the excess.  Reported, but no longer what the verdict reads (#5089).
    frac_unsupported = fields.Float(required=True)
    expected_unsupported = fields.Float(required=True)
    z_score = fields.Float(required=True)
    median_support = fields.Float(required=True)
    # Share with trust-score TS < 1 (closer to the other class's evidence) and
    # the median TS.
    frac_low_trust = fields.Float(required=True)
    median_trust = fields.Float(required=True)
    # What the verdict ranks against (#5089): "training" when the detector's
    # training haystack gave a baseline (drawn here on the training dataset, or
    # recorded on the detector there), "none" when it did not.  n_baseline is
    # the training items it was drawn from, and baseline_dataset_* the dataset.
    baseline = fields.String(required=True)
    n_baseline = fields.Integer(required=True)
    baseline_dataset_id = fields.String(required=True)
    baseline_dataset_name = fields.String(required=True)
    # Share farther from its predicted class's votes than 95% of the training
    # haystack's items called that class, and its binomial z; null with no baseline.
    frac_beyond = fields.Float(required=True, allow_none=True)
    z_beyond = fields.Float(required=True, allow_none=True)
    # Headline: that excess is both statistically clear and practically large
    # (z_beyond > 3 and frac_beyond >= 2*alpha); always false with no baseline.
    unsupported = fields.Boolean(required=True)


class FindCorrectionsToDetectorResponseSchema(Schema):
    """Response for ``POST /api/find/corrections-to-detector``.

    Reports how many corrections were folded into the active detector's
    labelset and the resulting labelset size.  The current Find session stays
    frozen; the retrained detector applies on the next scoring pass.
    """

    ok = fields.Boolean(required=True)
    name = fields.String(required=True)
    corrections_added = fields.Integer(required=True)
    num_labels = fields.Integer(required=True)


# ---------------------------------------------------------------------------
# Sharing schemas (vtsearch/routes/detectors/sharing.py)
# ---------------------------------------------------------------------------

#: The refresh policies a receive or refresh takes, the default first
#: (``vtscore.labels.sharing.FOREIGN_POLICIES``).
_FOREIGN_POLICIES = ("abort", "import", "skip")


def _foreign_field():
    return fields.String(
        load_default="abort",
        validate=validate.OneOf(_FOREIGN_POLICIES),
        metadata={
            "description": (
                "What to do when someone other than the owner wrote to the container: ``abort`` (the default) "
                "reports it and changes nothing, ``import`` takes every record, ``skip`` only the owner's."
            )
        },
    )


class DetectorSharingCapabilitySchema(Schema):
    """Response for ``GET /api/detectors/sharing``: whether detector sharing is on, and through what.

    ``enabled`` is false while the ``detector_sharing_source`` setting is null
    (or names a source that is not installed or cannot share); the other
    fields are then null or empty.  ``missing_fields`` lists required fields
    of the source the setting leaves without a value.
    """

    enabled = fields.Boolean(required=True)
    name = fields.String(allow_none=True, metadata={"description": "The active sharing source's registered name"})
    display_name = fields.String(allow_none=True)
    icon = fields.String(allow_none=True)
    supports_recipient_search = fields.Boolean(required=True)
    missing_fields = fields.List(fields.String(), required=True)


class DetectorSharingSummarySchema(Schema):
    """One container shared with the caller, as ``GET /api/detectors/sharing/received`` lists it."""

    remote_ref = fields.String(required=True, metadata={"description": "The container's opaque reference"})
    name = fields.String(required=True)
    owner = fields.String(required=True, metadata={"description": "Its owner, as the sharing source names people"})
    media_type = fields.String(required=True)
    record_count = fields.Integer(required=True)
    updated_at = fields.Float(required=True)
    shared_via = fields.String(
        required=True,
        validate=validate.OneOf(["owner", "direct", "group", "public"]),
        metadata={"description": "How the caller can see it: ``direct``, ``group`` or ``public``"},
    )
    detector_id = fields.String(
        allow_none=True,
        metadata={"description": "The caller's detector that already holds this container, or null"},
    )


class DetectorSharingReceivedResponseSchema(Schema):
    """Response for ``GET /api/detectors/sharing/received``."""

    received = fields.List(fields.Nested(DetectorSharingSummarySchema), required=True)


class DetectorSharingReceiveRequestSchema(Schema):
    """Body for ``POST /api/detectors/sharing/receive``."""

    remote_ref = fields.String(required=True, validate=validate.Length(min=1))
    foreign = _foreign_field()


class DetectorSharingReceiveResponseSchema(Schema):
    """Response for ``POST /api/detectors/sharing/receive``.

    201 with ``applied: true`` and the new read-only ``detector``; or 200 with
    ``applied: false`` and ``detector: null`` when the ``abort`` policy met
    records someone other than the owner wrote, so the client can ask the user
    whether to ``import`` or ``skip`` them.
    """

    ok = fields.Boolean(required=True)
    applied = fields.Boolean(required=True)
    message = fields.String(required=True)
    integrity = fields.Nested(DetectorSharingIntegritySchema, required=True)
    remote_ref = fields.String(required=True)
    name = fields.String(required=True, metadata={"description": "The container's name"})
    owner = fields.String(required=True, metadata={"description": "The container's owner"})
    detector = fields.Nested(DetectorRegistryEntrySchema, allow_none=True)


class DetectorSharingSearchRequestSchema(Schema):
    """Body for ``POST /api/detectors/sharing/search-recipients``."""

    query = fields.String(required=True)


class DetectorSharingRecipientSchema(Schema):
    """One person or group a recipient search found."""

    id = fields.String(required=True, metadata={"description": "The identity to pass in ``add``"})
    display_name = fields.String(required=True)
    kind = fields.String(required=True, validate=validate.OneOf(["user", "group"]))


class DetectorSharingSearchResponseSchema(Schema):
    """Response for ``POST /api/detectors/sharing/search-recipients``."""

    suggestions = fields.List(fields.Nested(DetectorSharingRecipientSchema), required=True)


class DetectorSharingViewSchema(Schema):
    """Response for ``GET /api/detectors/registry/<id>/sharing``: a detector's container.

    ``sharing`` is the binding's state as the registry listing shows it (no
    field values); ``owner``, ``recipients`` and ``public`` are read from the
    container now.  When the binding's source is not the active one,
    ``sharing_note`` says why and those three are null: the container is not
    read.
    """

    detector_id = fields.String(required=True)
    sync_mode = fields.String(required=True, validate=validate.OneOf(["local", "linked", "forked"]))
    is_owner = fields.Boolean(
        required=True,
        metadata={"description": "The caller owns the container: it is their detector, not a received one"},
    )
    sharing = fields.Nested(DetectorSharingStateSchema, required=True)
    sharing_note = fields.String(allow_none=True)
    owner = fields.String(allow_none=True)
    recipients = fields.List(fields.String(), allow_none=True)
    public = fields.Boolean(allow_none=True)


class DetectorShareRequestSchema(Schema):
    """Body for ``POST /api/detectors/registry/<id>/share``.

    The first call shares the detector (creating its container); any call
    then adds and removes recipients (people or groups, as the sharing source
    names them) and, when ``public`` is given, shares it with everyone or
    stops.  ``{}`` only shares it.
    """

    add = fields.List(fields.String(validate=validate.Length(min=1)), load_default=list)
    remove = fields.List(fields.String(validate=validate.Length(min=1)), load_default=list)
    public = fields.Boolean(load_default=None, allow_none=True)


class DetectorShareResponseSchema(DetectorSharingViewSchema):
    """Response for ``POST /api/detectors/registry/<id>/share``: the container afterwards, and what was done."""

    ok = fields.Boolean(required=True)
    created = fields.Boolean(required=True, metadata={"description": "This call created the container"})
    message = fields.String(required=True)


class DetectorUnshareResponseSchema(Schema):
    """Response for ``DELETE /api/detectors/registry/<id>/share``."""

    ok = fields.Boolean(required=True)
    message = fields.String(required=True)
    detector = fields.Nested(DetectorRegistryEntrySchema, required=True)


class DetectorSharingRefreshRequestSchema(Schema):
    """Body for ``POST /api/detectors/registry/<id>/refresh``."""

    foreign = _foreign_field()


class DetectorSharingRefreshResponseSchema(Schema):
    """Response for ``POST /api/detectors/registry/<id>/refresh``.

    ``applied`` is false when the ``abort`` policy met records someone other
    than the owner wrote: nothing changed, and ``integrity`` says how many.
    ``added`` / ``changed`` / ``removed`` count the labels the local copy
    gained, changed and lost.
    """

    ok = fields.Boolean(required=True)
    applied = fields.Boolean(required=True)
    message = fields.String(required=True)
    integrity = fields.Nested(DetectorSharingIntegritySchema, required=True)
    added = fields.Integer(required=True)
    changed = fields.Integer(required=True)
    removed = fields.Integer(required=True)
    detector = fields.Nested(DetectorRegistryEntrySchema, required=True)


class DetectorForkRequestSchema(Schema):
    """Body for ``POST /api/detectors/registry/<id>/fork``.

    ``name`` is the fork's; omitted, null or blank, it is ``"<name> (fork)"``,
    suffixed until free.
    """

    name = fields.String(load_default=None, allow_none=True, validate=validate.Length(max=MAX_NAME_LENGTH))


class DetectorForkResponseSchema(Schema):
    """Response for ``POST /api/detectors/registry/<id>/fork``.

    ``remote_sync`` is null when the fork was shared anew through the active
    sharing source, and otherwise says why it is local only: sharing is off,
    or creating its container failed.
    """

    ok = fields.Boolean(required=True)
    message = fields.String(required=True)
    detector = fields.Nested(DetectorRegistryEntrySchema, required=True)
    remote_sync = fields.String(allow_none=True)


__all__ = [
    "AutoDetectRequestSchema",
    "AutoDetectResponseSchema",
    "AutoFindBrowsePrepResponseSchema",
    "AutoFindRunExportResponseSchema",
    "AutoFindRunResponseSchema",
    "DetectorBrowsePositivesReleaseResponseSchema",
    "DetectorBrowsePositivesResponseSchema",
    "DetectorCancelResponseSchema",
    "DetectorCombineRequestSchema",
    "DetectorCombineResponseSchema",
    "DetectorCreateRequestSchema",
    "DetectorCreateResponseSchema",
    "DetectorDeleteResponseSchema",
    "DetectorDetailSchema",
    "DetectorExamplesRequestSchema",
    "DetectorExamplesResponseSchema",
    "DetectorLabelsDetailResponseSchema",
    "DetectorLabelVoteRequestSchema",
    "DetectorLabelVoteResponseSchema",
    "DetectorRegistryAutofindRequestSchema",
    "DetectorRegistryAutofindResponseSchema",
    "DetectorRegistryCreateRequestSchema",
    "DetectorRegistryCreateResponseSchema",
    "DetectorRegistryDeleteResponseSchema",
    "DetectorForkedFromSchema",
    "DetectorRegistryEntrySchema",
    "DetectorSharingIntegritySchema",
    "DetectorSharingStateSchema",
    "DetectorForkRequestSchema",
    "DetectorForkResponseSchema",
    "DetectorShareRequestSchema",
    "DetectorShareResponseSchema",
    "DetectorSharingCapabilitySchema",
    "DetectorSharingReceiveRequestSchema",
    "DetectorSharingReceiveResponseSchema",
    "DetectorSharingReceivedResponseSchema",
    "DetectorSharingRecipientSchema",
    "DetectorSharingRefreshRequestSchema",
    "DetectorSharingRefreshResponseSchema",
    "DetectorSharingSearchRequestSchema",
    "DetectorSharingSearchResponseSchema",
    "DetectorSharingSummarySchema",
    "DetectorSharingViewSchema",
    "DetectorUnshareResponseSchema",
    "DetectorRegistryListResponseSchema",
    "DetectorRegistryLoadRequestSchema",
    "DetectorRegistryLoadResponseSchema",
    "DetectorRegistryRenameRequestSchema",
    "DetectorRegistryRenameResponseSchema",
    "DetectorRegistryStatsResponseSchema",
    "DetectorRegistryUnloadResponseSchema",
    "DetectorRenameRequestSchema",
    "DetectorRenameResponseSchema",
    "DetectorSaveLabelsResponseSchema",
    "DetectorsListResponseSchema",
    "FindBoundaryNextQuerySchema",
    "FindBoundaryNextResponseSchema",
    "FindCancelResponseSchema",
    "FindCheckLabelsRequestSchema",
    "FindCheckLabelsResponseSchema",
    "FindCorrectionsToDetectorResponseSchema",
    "FindEvidenceCoverageResponseSchema",
    "FindLabelRequestSchema",
    "FindLabelResponseSchema",
    "FindQueueIdsQuerySchema",
    "FindQueueIdsResponseSchema",
    "FindRequestSchema",
    "FindResponseSchema",
    "FindStatsResponseSchema",
]
