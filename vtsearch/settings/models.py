"""Pydantic models for VTSearch settings.

These models are the source of truth for setting types, defaults, ranges,
and enum membership. :mod:`vtsearch.settings` reads ``model_fields`` to
generate the ``get_<key>`` / ``set_<key>`` accessor pairs, and the JSON
schema is available for free via :meth:`pydantic.BaseModel.model_json_schema`.

Two models, mirroring the two storage tiers:

* :class:`ServerSettings` - keys persisted to ``data/settings.json``
  (shared across users; loaded once at startup).
* :class:`UserSettings` - keys persisted to
  ``<get_user_data_dir(user)>/user_settings.json`` (per-user; resolved
  per-request via :func:`vtsearch.auth.get_current_user`).

The settings module keeps storage as plain ``dict[str, Any]`` so
free-form sub-objects (``achievement_state``, ``settings_source``) can
live alongside the typed keys. The Pydantic models only validate the
typed keys; ``extra = "allow"`` is set so extra keys round-trip without
loss.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

# Not typing's: pydantic refuses a typing.TypedDict as a model field below
# Python 3.12, and the floor is 3.11 (FaceEvenOut, the app failed to start).
from typing_extensions import TypedDict

from vtscore.config import (
    DATA_DIR,
    DEFAULT_CALIBRATE_COUNT,
    DEFAULT_BETA,
    PROJECTION_COMPRESS_DEFAULT,
    PROJECTION_MIN_DIST,
    PROJECTION_N_NEIGHBORS,
)

__all__ = [
    "BROWSE_MOUSE_ZOOMS_PER_LEVEL",
    "BROWSE_THUMBNAIL_BORDER_PX",
    "POPUP_PREVIEW_SIZE_PX",
    "AnimationMode",
    "BrowseColormap",
    "BrowseGraphics",
    "BrowseIconSize",
    "BrowseLabeler",
    "BrowseLlmProvider",
    "FACE_EVEN_OUT_DEFAULTS",
    "FaceEvenOut",
    "FocusMode",
    "GridIconSize",
    "ProjectionCompress",
    "ServerSettings",
    "Theme",
    "UsageBarsMode",
    "UserSettings",
    "VALID_ANIMATION_MODES",
    "VALID_BROWSE_COLORMAPS",
    "VALID_BROWSE_GRAPHICS",
    "VALID_BROWSE_ICON_SIZES",
    "VALID_BROWSE_LABELERS",
    "VALID_BROWSE_LLM_PROVIDERS",
    "VALID_FOCUS_MODES",
    "VALID_GRID_ICON_SIZES",
    "VALID_PANEL_PX",
    "VALID_PROJECTION_COMPRESS",
    "VALID_THEMES",
    "VALID_USAGE_BARS_MODES",
]


Theme = Literal["dark", "light", "highviz", "system"]


# Decorative-motion master switch. ``"show"`` forces animations on even when the
# OS asks for reduced motion; ``"hide"`` always suppresses them; ``"os"`` defers
# to the platform ``prefers-reduced-motion`` preference.
AnimationMode = Literal["show", "hide", "os"]
# Visibility of the Dashboard's RAM / Disk usage bars. ``"view"`` always shows
# them, ``"hide"`` never does, and ``"default"`` shows each one only while it
# matters: when its free space would hold fewer than a few more datasets the
# size of the largest one registered (the ``low`` flag on the
# ``/api/dashboard/*-usage`` probes), so the Dashboard isn't cluttered with
# server gauges that have nothing to say.
UsageBarsMode = Literal["hide", "default", "view"]
GridIconSize = Literal["XS", "S", "M", "L", "XL"]
FocusMode = Literal["click", "hover"]
# VTSBrowse density colormap preset. ``auto`` follows the active theme (Ocean
# in light mode, Heat in dark/high-viz); the rest lock to a specific map.
BrowseColormap = Literal["auto", "heat", "ocean", "gray"]
# VTSBrowse on-screen cell size. Extends the grid icon size label set with four
# larger steps (2XL..5XL): the browse canvas's bigger/smaller buttons walk nine
# zoom levels, index-aligned with the frontend ``ICON_SIZES`` array. The largest
# steps render a cell close to the full media, so the canvas serves the original
# image rather than a low-res thumbnail at those sizes.
BrowseIconSize = Literal["XS", "S", "M", "L", "XL", "2XL", "3XL", "4XL", "5XL"]
# VTSBrowse canvas rendering effort. The browse canvas's pan/zoom animations
# lean on operations a GPU does for free but a software rasterizer does not
# (smoothed full-canvas blits, overscanned snapshot buffers, shadow blurs), so
# a browser running without hardware acceleration pans and zooms badly.
# ``full`` always runs the rich pipeline, ``reduced`` always runs the cheap one
# (same animations, minus the effects a CPU rasterizer can't afford), and
# ``auto`` (the default) picks per client — probing the WebGL renderer for a
# software rasterizer and, failing that, latching on measured frame costs.
BrowseGraphics = Literal["auto", "full", "reduced"]
# Browse "Compress" (server tier): how tightly each map is snapped onto a grid
# after the UMAP fit. ``fully`` is a solid grid with one cell per item;
# ``mostly`` gives the grid 40% spare cells, so thin seams of empty cells stay
# between clusters and items move less; ``off`` keeps the UMAP layout.
ProjectionCompress = Literal["off", "mostly", "fully"]
# Which namer letters the Browse map's region signposts (server tier):
# ``keyphrase`` names each region by its top contrastive keyphrase, no model;
# ``llm`` has a language model name it, falling back to keyphrases whenever the
# model can't be reached.
BrowseLabeler = Literal["keyphrase", "llm"]
# The client the ``llm`` labeler talks through: ``openai`` (any
# OpenAI-compatible endpoint: OpenAI, vLLM, Ollama's ``/v1``, llama.cpp, LM
# Studio), ``ollama`` (Ollama's own client, when its package is installed) or
# ``huggingface`` (a local transformers model, run in-process).
BrowseLlmProvider = Literal["openai", "ollama", "huggingface"]

VALID_THEMES: tuple[str, ...] = ("dark", "light", "highviz", "system")
VALID_ANIMATION_MODES: tuple[str, ...] = ("show", "hide", "os")
VALID_USAGE_BARS_MODES: tuple[str, ...] = ("hide", "default", "view")
VALID_GRID_ICON_SIZES: tuple[str, ...] = ("XS", "S", "M", "L", "XL")
VALID_FOCUS_MODES: tuple[str, ...] = ("click", "hover")
VALID_BROWSE_COLORMAPS: tuple[str, ...] = ("auto", "heat", "ocean", "gray")
VALID_BROWSE_GRAPHICS: tuple[str, ...] = ("auto", "full", "reduced")
VALID_BROWSE_ICON_SIZES: tuple[str, ...] = ("XS", "S", "M", "L", "XL", "2XL", "3XL", "4XL", "5XL")
# The Browse "Compress" levels, mildest first; the library's
# ``vtscore.projection.gridsnap.COMPRESS_LEVELS`` (a test keeps the two equal).
VALID_PROJECTION_COMPRESS: tuple[str, ...] = ("off", "mostly", "fully")
# The signpost labelers and LLM providers; the library's
# ``vtscore.projection.signpost_namers.LABELERS`` / ``LLM_PROVIDERS`` (a test
# keeps the pairs equal).
VALID_BROWSE_LABELERS: tuple[str, ...] = ("keyphrase", "llm")
VALID_BROWSE_LLM_PROVIDERS: tuple[str, ...] = ("openai", "ollama", "huggingface")
# Allowed range (CSS px) for the saved left/right panel widths. The floor keeps
# a panel usable; the ceiling is a sanity bound only. The frontend resize logic
# already constrains a panel to the available layout space (viewport minus the
# dividers, the center column, and the opposite panel), so legitimate widths
# never approach this ceiling even on very large displays. Out-of-range values
# raise on write and clamp on read.
VALID_PANEL_PX: tuple[int, int] = (150, 10000)
# Allowed range (CSS px) for the VTSBrowse pile-thumbnail border width. ``0``
# disables the border; values are clamped into this range on read/write.
BROWSE_THUMBNAIL_BORDER_PX: tuple[int, int] = (0, 8)
# Allowed range for the VTSBrowse "mouse-zooms per pyramid level" setting: how
# many wheel notches / +/- button clicks it takes to cross one pyramid level
# (a full 2x of zoom). The per-click/per-notch width factor is ``2 ** (1 / n)``,
# so ``1`` ⇒ 2x per step (one step = one level), ``2`` ⇒ √2 (the default, two
# steps per level), ``3`` ⇒ ∛2 (three steps per level). Clamped on read/write.
BROWSE_MOUSE_ZOOMS_PER_LEVEL: tuple[int, int] = (1, 3)
# Allowed range (CSS px) for the VTSBrowse bin-popup detail-canvas (the large
# single-item preview) side. The popup's own size buttons drive it; values are
# clamped into this range on read/write. The floor keeps a usable preview; the
# ceiling matches the frontend's absolute preview cap.
POPUP_PREVIEW_SIZE_PX: tuple[int, int] = (96, 720)

# Default recipient for the Help modal's "Email us" affordance. A per-instance
# operator can override it with the ``--support-email`` CLI flag or the
# persisted ``support_email`` server setting (see
# ``vtsearch.settings.get_effective_support_email``).
DEFAULT_SUPPORT_EMAIL: str = "sam.greenberg@gmail.com"


def _clamp(lo: float, hi: float):
    """Return a :class:`BeforeValidator` that clamps numeric input to ``[lo, hi]``."""

    def _coerce(v: Any) -> Any:
        try:
            return max(lo, min(hi, float(v)))
        except (TypeError, ValueError):
            return v

    return BeforeValidator(_coerce)


def _clamp_min(lo: float):
    """Return a :class:`BeforeValidator` that clamps numeric input to ``>= lo``."""

    def _coerce(v: Any) -> Any:
        try:
            return max(lo, float(v))
        except (TypeError, ValueError):
            return v

    return BeforeValidator(_coerce)


def _upper(v: Any) -> Any:
    """Uppercase incoming strings (used for case-insensitive grid icon sizes)."""
    return v.upper() if isinstance(v, str) else v


def _strip_str(v: Any) -> Any:
    """Trim incoming strings, so a stray space in a hand-edited value is not part of it."""
    return v.strip() if isinstance(v, str) else v


#: Cap the per-media-type custom signpost vocabulary. Each term costs one text
#: embed at build time, so an unbounded list would let a single setting write
#: stall every projection build; AudioSet-527 / OpenImages-600 sit well under it.
SIGNPOST_VOCAB_MAX_TERMS = 2000


def _normalize_signpost_vocab(v: Any) -> Any:
    """Clean a ``{media_type: [term, ...]}`` custom-vocabulary map.

    Strips whitespace, drops blank/duplicate terms (order-preserving), caps each
    list at :data:`SIGNPOST_VOCAB_MAX_TERMS`, and drops media types left with no
    terms so an empty list reads as "use the built-in vocabulary". Non-dict or
    non-list input is passed through untouched for Pydantic to reject.
    """
    if not isinstance(v, dict):
        return v
    out: dict[str, list[str]] = {}
    for media_type, terms in v.items():
        if not isinstance(terms, list):
            return v
        seen: set[str] = set()
        clean: list[str] = []
        for term in terms:
            if not isinstance(term, str):
                continue
            stripped = term.strip()
            if not stripped or stripped in seen:
                continue
            seen.add(stripped)
            clean.append(stripped)
        if clean:
            out[str(media_type)] = clean[:SIGNPOST_VOCAB_MAX_TERMS]
    return out


def _dedupe_strings(v: Any) -> Any:
    """Drop blank and repeated entries from a list of strings, keeping order.

    Anything other than a list of strings is passed through untouched for
    Pydantic to reject.
    """
    if not isinstance(v, list) or not all(isinstance(s, str) for s in v):
        return v
    return list(dict.fromkeys(s for s in v if s.strip()))


def _docs_link_url_ok(url: str) -> bool:
    """True for an absolute ``http``/``https`` URL or a root-relative ``/path``.

    Anything else (``javascript:``, ``data:``, a protocol-relative ``//host``,
    a bare relative path whose meaning would depend on where the SPA is
    mounted) is refused, since the value ends up as a link's ``href``.
    """
    parts = urlsplit(url)
    if parts.scheme:
        return parts.scheme in ("http", "https") and bool(parts.netloc)
    return not parts.netloc and url.startswith("/")


def partition_docs_links(entries: list[Any]) -> tuple[list[dict[str, str]], list[Any]]:
    """Split a raw ``docs_links`` list into ``(usable links, rejected entries)``.

    An entry is usable when it is an object whose ``label`` and ``url`` are
    non-blank strings and whose ``url`` passes :func:`_docs_link_url_ok`.
    Usable entries come back as ``{"label": ..., "url": ...}`` with
    surrounding whitespace stripped and any other keys dropped, in the order
    the operator wrote them (the order is the Help modal's order).
    """
    kept: list[dict[str, str]] = []
    rejected: list[Any] = []
    for entry in entries:
        label = entry.get("label") if isinstance(entry, dict) else None
        url = entry.get("url") if isinstance(entry, dict) else None
        if isinstance(label, str) and isinstance(url, str) and label.strip() and _docs_link_url_ok(url.strip()):
            kept.append({"label": label.strip(), "url": url.strip()})
        else:
            rejected.append(entry)
    return kept, rejected


def _normalize_docs_links(v: Any) -> Any:
    """Keep only the usable entries of a ``docs_links`` list (see :func:`partition_docs_links`).

    Non-list input is passed through untouched for Pydantic to reject.
    """
    if not isinstance(v, list):
        return v
    return partition_docs_links(v)[0]


def _normalize_blur_rules(v: Any) -> Any:
    """Keep only the usable rules of a ``blur_rules`` list, normalized.

    See :func:`vtscore.datasets.blur_rules.partition_blur_rules`, which owns
    what a well-formed rule is. Non-list input is passed through untouched for
    Pydantic to reject.
    """
    if not isinstance(v, list):
        return v
    # Imported here, not at the top: ``vtscore.datasets`` is a heavy package
    # to load at settings-model import time.
    from vtscore.datasets.blur_rules import partition_blur_rules

    return partition_blur_rules(v)[0]


def _default_concurrent_downloads() -> int:
    """Lazily resolve the hardware-derived default for parallel downloads.

    Imported lazily to avoid pulling :mod:`vtscore.embedding.loader` (and
    transitively torch) at settings-model import time.
    """
    from vtscore.embedding.loader import default_concurrent_downloads

    return default_concurrent_downloads()


def _default_concurrent_embeddings() -> int:
    """Lazily resolve the hardware-derived default for parallel embeddings."""
    from vtscore.embedding.loader import default_concurrent_embeddings

    return default_concurrent_embeddings()


class FaceEvenOut(TypedDict, total=False):
    """The Face compare layout's standardizations, each on or off (#5674, #5675).

    Each evens out one way two photos of a person can differ, on the two
    panes only: exposure, contrast and colour cast (white balance), greyscale
    for both faces when either is or always, and the reference turned the way
    the candidate is. A key left out reads as its default
    (:data:`FACE_EVEN_OUT_DEFAULTS`), on the frontend as here, so a
    standardization added later starts at its default for everyone.
    """

    # A key no standardization has is dropped, rather than kept the way
    # ``UserSettings`` keeps an unknown top-level key.
    __pydantic_config__ = ConfigDict(extra="ignore")  # type: ignore[misc]

    exposure: bool
    contrast: bool
    white_balance: bool
    greyscale_either: bool
    greyscale_both: bool
    turn_matched: bool


# Every standardization on but the manual "Both in greyscale"
# (``docs/FRONTEND.md``, "Face compare layout"). The frontend's
# ``EVEN_OUT_DEFAULTS`` (``face-even-out/even-out.ts``) mirrors it.
FACE_EVEN_OUT_DEFAULTS: FaceEvenOut = {
    "exposure": True,
    "contrast": True,
    "white_balance": True,
    "greyscale_either": True,
    "greyscale_both": False,
    "turn_matched": True,
}


class ServerSettings(BaseModel):
    """Server-tier (shared) settings persisted in ``data/settings.json``."""

    model_config = ConfigDict(extra="allow")

    saved_datasets_dir: str = Field(default_factory=lambda: str(DATA_DIR / "saved_datasets"))
    detectors_dir: str = Field(default_factory=lambda: str(DATA_DIR / "detectors"))
    # Defaults derive from cores/GPUs at first read (not persisted to disk);
    # a manual override in ``data/settings.json`` always wins.
    max_concurrent_dataset_downloads: Annotated[int, _clamp(1, 16)] = Field(
        default_factory=_default_concurrent_downloads
    )
    max_concurrent_dataset_embeddings: Annotated[int, _clamp(1, 16)] = Field(
        default_factory=_default_concurrent_embeddings
    )
    # Admin-side plugin hiding. Maps a plugin-family id (e.g.
    # ``"converters"``, ``"embedders"``, ``"importers"`` - the keys used by
    # :mod:`vtscore.plugins.inventory`) to a list of plugin ``name``s that
    # should be omitted from picker / listing API responses for this
    # deployment. Hidden plugins remain importable and callable by name
    # via execution endpoints; this is a UI-declutter setting, not a
    # security boundary. Merged at read time with any
    # ``--hide-plugin family:name`` flags passed on the CLI - see
    # :func:`vtsearch.settings.get_effective_hidden_plugins`.
    hidden_plugins: dict[str, list[str]] = Field(default_factory=dict)

    # Maximum age (in days) for datasets created on this server.  New
    # datasets are stamped with an ``expires_at`` timestamp based on this
    # value.  ``None`` (the default) means datasets never expire.
    dataset_max_age_days: int | None = None

    # Recipient address for the Help modal's "Email us" contact affordance.
    # Shared across all users (single-file server tier); a per-instance
    # operator overrides it with the ``--support-email`` CLI flag (which wins
    # for the process lifetime) or by editing this key in the settings file.
    # The frontend reads the effective value from ``/api/settings`` to build
    # the ``mailto:`` link. See
    # :func:`vtsearch.settings.get_effective_support_email`.
    support_email: str = DEFAULT_SUPPORT_EMAIL

    # This deployment's own documentation, listed in the Help modal beside the
    # built-in user guide: an ordered list of ``{"label": ..., "url": ...}``
    # objects, each opened in a new browser tab. It is how an operator who
    # adds plugins or extensions points users at the docs for them. Shared
    # across all users and read-only over the API; set it by editing this key
    # in the settings file. Normalized on read and write (see
    # :func:`partition_docs_links`): an entry without a label, or whose URL is
    # not an absolute ``http(s)`` URL or a root-relative ``/path``, is dropped,
    # and the startup log names each one it drops.
    docs_links: Annotated[list[dict[str, str]], BeforeValidator(_normalize_docs_links)] = Field(default_factory=list)

    # Which ingest metadata fields mark an image as worth blurring (#5689): an
    # ordered list of ``{"field": ..., "op": ..., "value": ...}`` rules, and an
    # image starts blurred when any rule matches its raw ``custom_metadata``.
    # Shared across all users and read-only over the API; set it by editing
    # this key in the settings file. Normalized on read and write (see
    # :func:`vtscore.datasets.blur_rules.partition_blur_rules`): a malformed
    # rule is dropped, and the startup log names each one it drops and why.
    blur_rules: Annotated[list[dict[str, Any]], BeforeValidator(_normalize_blur_rules)] = Field(default_factory=list)

    # Lock this deployment to **Semantic** embedders only.  The Patch Semantic
    # and Structural embedder types are still prototypes; an operator running a
    # production instance can hide them wholesale rather than naming each
    # prototype embedder in ``hidden_plugins``.  When true, ``GET
    # /api/embedders`` drops every patch/structural embedder (so the Add Dataset
    # "Advanced" block shows no Region / Instance embedder pickers), the
    # New-detector modal offers no embedder-type choice, and the dataset-load /
    # detector-create routes reject a non-semantic type outright.  Set with the
    # ``--semantic-only`` CLI flag / ``VTSEARCH_SEMANTIC_ONLY`` env var
    # (process-wide, wins for the process lifetime) or by editing this key in
    # the settings file.  See
    # :func:`vtsearch.settings.get_effective_semantic_only`.
    semantic_only: bool = False

    # Lock Train and Tune to their **Autopilot** tabs (#4666).  An operator who
    # wants users on the guided flow only can drop Train's Manual tab and
    # Tune's Review tab; the tab bars then do not render at all, so the left
    # pane is just the Autopilot panel.  A UI simplification, not a permission
    # boundary: the backend serves the same routes either way.  Set with the
    # ``--autopilot-only`` CLI flag / ``VTSEARCH_AUTOPILOT_ONLY`` env var
    # (process-wide, wins for the process lifetime) or by editing this key in
    # the settings file.  See
    # :func:`vtsearch.settings.get_effective_autopilot_only`.
    autopilot_only: bool = False

    # Solo-mediaType streamlining. An admin-set restriction: when set, the
    # importer and new-detector flows hide their mediaType pickers and lock to
    # this type, the converter picker filters to converters whose output is
    # this type, and the mediaType-picking step in tabbed UIs is skipped.
    # ``None`` (the default) means "show everything" (the non-streamlined
    # experience). Users cannot change it - it exists so an operator can
    # narrow the app down to the one media type their deployment is for,
    # both to show less and to ask fewer questions. Set with the
    # ``--solo-media-type`` CLI flag (process-wide, wins for the process
    # lifetime) or by editing this key in the settings file. See
    # :func:`vtsearch.settings.get_effective_solo_media_type`.
    solo_media_type: str | None = None

    # Browse UMAP projection knobs (Stage 1).  They change the map layout, so
    # a per-deployment operator may want to tune them.  The persisted
    # projection is keyed on these values (see
    # ``vtscore.projection.store.projection_params_match``), so a change
    # forces a recompute instead of serving a layout fit under the old params.
    projection_n_neighbors: Annotated[int, _clamp(2, 200)] = PROJECTION_N_NEIGHBORS
    projection_min_dist: Annotated[float, _clamp(0.0, 0.99)] = PROJECTION_MIN_DIST
    # Browse "Compress": snap each map onto a grid, one item per bin, after
    # the UMAP fit (ShuffleSnap; ``vtscore.projection.gridsnap``), ``mostly``
    # or ``fully`` (see ``ProjectionCompress``). Fills the frame where UMAP
    # leaves empty oceans between clusters, at the price of moving every item
    # a little off its UMAP position. Keyed into the persisted projection like
    # the knobs above, so changing it refits a map on its next build.
    # Read-only over the API, like every server-tier key.
    projection_compress: ProjectionCompress = PROJECTION_COMPRESS_DEFAULT

    # Per-media-type zero-shot tag vocabulary used to name map regions in Tags
    # mode, replacing the built-in AudioSet-527 / OpenImages-600 lists (one
    # entry per media type, a list of terms). Server-tier and read-only over
    # the API: a term list is a deployment-level choice an operator makes for
    # the whole instance (a domain-specific taxonomy — bird species, machine
    # faults, product categories), not a preference an individual arrives
    # with, and every user of an instance should read the same region names.
    # Set it by editing this key in the settings file. Normalized on write
    # (trimmed, de-duplicated, capped at
    # :data:`SIGNPOST_VOCAB_MAX_TERMS`); a media type with an empty or absent
    # list falls back to the shipped vocabulary. Takes effect on the next
    # projection build / Re-project, since signpost texts are cached.
    browse_signpost_vocab: Annotated[dict[str, list[str]], BeforeValidator(_normalize_signpost_vocab)] = Field(
        default_factory=dict
    )

    # Which namer letters Browse map regions (#5797): ``keyphrase`` (the
    # default; no model) or ``llm``. Server-tier because the signs persist in
    # the dataset container and every user of an instance reads the same set:
    # per-user choices would relabel each other's maps (an LLM bill each time).
    # ``llm`` falls back to ``keyphrase`` whenever the model below is not
    # configured, its client package is missing or the endpoint does not
    # answer. Switching invalidates persisted signs (the labeler is part of
    # their signature), so the next Browse open relabels the map.
    browse_labeler: BrowseLabeler = "keyphrase"
    # The ``llm`` labeler's model: its client (``BrowseLlmProvider``), model id
    # (required; an empty one leaves the LLM unavailable) and endpoint. The
    # endpoint is the OpenAI-compatible base URL (empty = OpenAI itself) or the
    # Ollama host; ``huggingface`` ignores it. The API key is never a setting:
    # it comes from the ``VTSEARCH_LLM_API_KEY`` environment variable (or
    # ``OPENAI_API_KEY``), so it stays out of this file and off the API. The
    # endpoint is not surfaced over the API either.
    browse_llm_provider: BrowseLlmProvider = "openai"
    browse_llm_model: Annotated[str, BeforeValidator(_strip_str)] = ""
    browse_llm_base_url: Annotated[str, BeforeValidator(_strip_str)] = ""

    # Deployment-wide default settings sync source. Same
    # ``{"source_name": ..., "field_values": ...}`` shape as the per-user
    # ``settings_source`` key, but shared across the whole instance. A user
    # with no explicit ``settings_source`` of their own inherits this; a user
    # whose ``settings_source`` is ``{"source_name": "none"}`` explicitly opts
    # out (no source, even when a default exists). ``None`` (the default)
    # means there is no deployment-wide source. The precedence
    # (user-explicit > deployment-default > none) is resolved in one place -
    # :meth:`vtsearch.settings.store.UserSettingsStore.resolve_settings_source` -
    # so every sync path agrees. To personalise per user, template the
    # ``field_values`` (e.g. ``{"filepath": "data/user-settings/{username}.json"}``)
    # just as with the per-user key.
    default_settings_source: dict[str, Any] | None = None

    # Deployment-wide labelset source (#4913): every detector on this instance
    # keeps its labels synced to it, so the copy outside the server stays
    # current as the user labels rather than only when they remember to export.
    # Same ``{"source_name": ..., "field_values": ...}`` shape as a detector's
    # own binding. Each *non-empty* value here is fixed by the admin - users
    # never see or override it - and the New Detector form asks for the rest
    # (the source's fields left out here), storing them on the detector's
    # registry entry. A detector with an explicit binding of its own keeps it
    # (``{"source_name": "none"}`` opts out); the precedence (detector-explicit
    # > deployment-default > none) is resolved in one place,
    # :func:`vtscore.labels.binding.resolve_labelset_source`. ``None`` (the
    # default) means detectors sync only where a binding was set by hand.
    default_labelset_source: dict[str, Any] | None = None

    # Detector sharing (docs/ARCHITECTURE.md, "Detector sharing"): the labelset source
    # detectors are shared through, same ``{"source_name": ..., "field_values":
    # ...}`` shape as ``default_labelset_source``, and the same rule for its
    # values: each non-empty one is fixed by the admin (the service's connection
    # values) and laid into every sharing binding. The source must implement
    # sharing; one that does not, or an unknown name, leaves sharing off with a
    # warning. ``None`` (the default) is off: sharing is a deployment-level
    # integration, so installing a source that can share never switches it on.
    # Resolved in one place, :func:`vtscore.labels.sharing.active_sharing_source`.
    detector_sharing_source: dict[str, Any] | None = None

    # Shortest gap, in seconds, between two pushes of one detector's labels to
    # its labelset source. A push never overlaps the previous one for the same
    # detector; changes made meanwhile ride the next push, so a burst of votes
    # costs one write per window however slow the target is. ``0`` pushes as
    # soon as the previous push lands (after a 200 ms debounce).
    labelset_source_push_interval_seconds: Annotated[float, _clamp(0.0, 86400.0)] = 60.0

    # Usage metrics (#5475). When True, the SPA's default metrics provider
    # batches UI events (views opened, datasets imported, results exported,
    # settings changed, tagged clicks) to ``POST /api/metrics``, which appends
    # them to ``data/metrics/events-YYYY-MM.jsonl``; :mod:`vtsearch.metrics`
    # owns the sink. False turns the sink off: the route records nothing, and
    # the frontend stops sending once a response says so. Set by editing the
    # settings file; surfaced read-only at ``GET /api/settings``.
    enable_metrics: bool = True


class UserSettings(BaseModel):
    """Per-user settings persisted in ``<user_data_dir>/user_settings.json``."""

    model_config = ConfigDict(extra="allow")

    volume: Annotated[float, _clamp(0.0, 1.0)] = 1.0
    # The balance (#4413): F-beta's beta, the preference every detector's line
    # is drawn at.  Each detector keeps its own, seeded from this value the
    # first time it reads one.  Clamped to ``[0.25, 4]`` (the presets are 1/4
    # precision-leaning, 1 balanced, 4 recall-leaning, #4448).
    beta: Annotated[float, _clamp(0.25, 4.0)] = DEFAULT_BETA
    # ``"system"`` resolves to the OS ``prefers-color-scheme`` value
    # (dark or light) at render time on the frontend. Users can pick a
    # concrete theme to opt out and return to "system" to opt back in.
    theme: Theme = "system"
    enrich_descriptions: bool = False
    calibrate_count: Annotated[int, _clamp(1, 100)] = DEFAULT_CALIBRATE_COUNT
    # ``None`` (the default) means "no explicit split": training resolves it
    # to the per-embedder production default - 0.3 when the detector learns in
    # a single-vector space, 0.5 on a patch grid (issue #3287).  A stored
    # float is an explicit user choice and always wins; clearing the field in
    # the GUI writes ``None`` and returns to automatic.
    calibration_fraction: Annotated[float | None, _clamp(0.0, 1.0)] = None
    audio_playing: bool = True
    # Master switch for decorative motion (vote swipe, icon spins/waggles/tilts,
    # toast/banner slide-ins, smooth scrolling, projection-browser zoom tweens).
    # ``"show"`` (the default) forces motion on even against an OS reduce-motion
    # request, ``"hide"`` always suppresses it, and ``"os"`` follows the
    # platform ``prefers-reduced-motion`` preference. See the "Show Animations"
    # pulldown in the appearance settings.
    show_animations: AnimationMode = "show"
    # Dashboard RAM / Disk usage bars: ``"hide"``, ``"view"``, or ``"default"``
    # (each shown only while its free space is low for your datasets). See the
    # "RAM / Disk bars" pulldown in the appearance settings.
    show_usage_bars: UsageBarsMode = "default"
    show_metadata: bool = False
    # Toasty's hints (#4680): the speech bubbles King Toasty shows beside the
    # control a new user should click next ("Click + to add a dataset", ...).
    # ``hide_all_hints`` is the bubble's "Hide all hints" checkbox (and the
    # Settings modal's Hide All); ``hidden_hints`` lists the ids of hints hidden
    # one by one with "Hide this hint". The ids are owned by the frontend
    # (``HINT_IDS`` in ``hints.service.ts``), so an id this list does not know
    # is kept rather than rejected. Settings' Show All clears both.
    hide_all_hints: bool = False
    hidden_hints: Annotated[list[str], BeforeValidator(_dedupe_strings)] = Field(default_factory=list)
    # The features the user has tried at least once (#5360), by the ids the
    # frontend owns (``FEATURE_IDS`` in ``hints.service.ts``). A hint that
    # teaches a feature stays up until the feature's first use, and the next
    # hint takes over, as on the Browse map. Settings' Show All clears this
    # with the two above, so those hints teach again.
    used_features: Annotated[list[str], BeforeValidator(_dedupe_strings)] = Field(default_factory=list)
    autopilot_enabled: bool = True
    # Whether Train and Tune open with each side panel folded to a thin
    # strip (#4673). The left folds only on the Autopilot tab, where the
    # centre already serves every pick; Manual and Review keep their list.
    # The right folds on every tab. Both default to hidden, leaving the
    # item in the middle; each strip's arrow opens its side and writes the
    # choice back here.
    hide_left_panel: bool = True
    hide_right_panel: bool = True
    # Whether voting on a Face dataset shows a reference face beside the
    # candidate (#5642). The centre panel's Compare toggle writes it; it only
    # has an effect on a face with a detector active.
    face_compare: bool = True
    # The compare layout's on/off checkboxes under "Even out the photos"
    # (#5674, #5675); see :class:`FaceEvenOut`. A PUT replaces the whole dict.
    face_even_out: FaceEvenOut = Field(default_factory=lambda: FaceEvenOut(**FACE_EVEN_OUT_DEFAULTS))
    # When False, the Achievements tab/button and unlock pop-ups are
    # hidden, every ``record_*`` hook is a no-op, and ``get_full_state``
    # returns zeroed counters with no pending announcements. Flipping it
    # off also wipes any stored ``achievement_state`` so the counters
    # start at zero if the user ever turns the feature back on. Defaults
    # to True (achievements on). See the ``enable_achievements`` route
    # handler in ``vtsearch/routes/settings/api.py``.
    enable_achievements: bool = True
    autopilot_top_greens: Annotated[int, _clamp_min(1)] = 3
    autopilot_hard_reds: Annotated[int, _clamp_min(1)] = 4
    autopilot_resort_interval: Annotated[int, _clamp_min(1)] = 10
    # Atlas nodes Autopilot's Diversity step must cover before Done.  0 (the
    # default since #5473) skips the step: Done waits on Smart and Stable only.
    # Diversity's value depends on the embedder and the data, so a positive
    # goal (40 was the default before) turns the step back on.
    autopilot_goal_diversity: Annotated[int, _clamp_min(0)] = 0

    # AutoFind: each user's own list of detectors that auto-run against a newly
    # imported dataset, plus what to do with the results. Per-user (everyone
    # curates their own favorites from the shared detector pool). For the
    # built-in "default" user, reads fall back to the server settings file when
    # absent here, so the CLI ``--settings`` flat file and single-user
    # deployments keep working (see ``_DEFAULT_USER_FALLBACK_KEYS`` and the
    # read-through in ``vtsearch.settings.tiers._read_value``).
    #
    # - ``autofind_detectors``: detector names flagged for AutoFind (each maps
    #   to a JSON file under ``data/detectors/``).
    # - ``autofind_exporter``: results-exporter name run after an AutoFind
    #   (``""`` = no auto-export; CLI then falls back to the ``gui`` exporter).
    # - ``autofind_exporter_field_values``: per-exporter field values
    #   (``{exporter_name: {field_key: value}}``) so switching the picker
    #   preserves each exporter's configuration.
    autofind_detectors: list[str] = Field(default_factory=list)
    autofind_exporter: str = ""
    autofind_exporter_field_values: dict[str, dict[str, str]] = Field(default_factory=dict)
    # Whether a web import runs the user's AutoFind detectors on the new dataset
    # once it is saved. Not a Settings-modal widget: the Add Dataset dialog's
    # "Run AutoFind" checkbox starts from it and each import that sends the
    # checkbox writes the choice back, so the box comes up the way the user
    # left it last time. Defaults on - moving a detector to AutoFind is the
    # user saying they want it run on what they import.
    autofind_on_import: bool = True
    # Whether a command-line AutoFind (``--autodetect`` / ``--pipeline``)
    # deletes the dataset it imported once its detectors have run (#4674).
    # Off by default: the CLI keeps what it imports on the dashboard.  Only the
    # CLI reads it - a run from the web app never deletes - and a run that
    # detected nothing (no AutoFind detectors, or none for the media type)
    # keeps its dataset, because there the import was the whole point.
    autofind_cli_delete_dataset: bool = False
    # Whether a web AutoFind run sends its results to ``autofind_exporter``
    # (#5170). Off pauses the export without forgetting which exporter is
    # picked or how it is configured, so a user can mute an emailing exporter
    # and turn it back on later. Only the web app reads it: a command-line
    # AutoFind still falls back to ``autofind_exporter``, since there the
    # export is where the run's results go.
    autofind_export_enabled: bool = True
    # Whether this user wants the server to alert them when an import they
    # started finishes (#5170). The alerts are the admin's
    # ``--on-dataset-imported`` hooks; this reaches them as
    # ``DatasetImported.notify`` and the hooks decide what to do with it (see
    # ``vtsearch.runtime.import_hooks``). The Settings modal shows it only on a server
    # with hooks configured.
    import_alerts_enabled: bool = True

    # VTSBrowse side-panel width (CSS px). The browse view docks a
    # selection panel (selected-item grid + the legend and overview
    # minimap) to the right of the canvas, separated by a draggable
    # divider; this persists the width the user dragged it to so the
    # panel comes back the same way on the next visit. Not surfaced as a
    # Settings-modal widget - the divider drives it. Clamped to a sane
    # on-screen range.
    browse_panel_width: Annotated[int, _clamp(260, 800)] = 360

    # VTSBrowse docked bin-details panel width (CSS px). When the bin-details
    # window is docked (``bin_details_docked``), it renders as a left panel
    # beside the canvas, separated by a draggable divider; this persists the
    # width the user dragged it to. Not surfaced as a Settings-modal widget -
    # the divider drives it. Clamped to a sane on-screen range.
    browse_details_panel_width: Annotated[int, _clamp(220, 800)] = 340

    # VTSBrowse docked bin-details metadata-column width (CSS px). When the
    # docked bin-details panel shows its metadata column, a draggable divider
    # separates that column from the large item beside it; this persists the
    # width the user dragged the metadata column to. The large item takes
    # whatever the panel leaves after the metadata column, so it always grows
    # to fill the space (there is no per-item size control in the docked panel).
    # Defaults to just enough for an MD5 digest to wrap onto two rows. Not
    # surfaced as a Settings-modal widget - the divider drives it. Clamped to a
    # sane on-screen range.
    browse_details_metadata_width: Annotated[int, _clamp(120, 600)] = 150

    # VTSBrowse canvas rendering effort. Unlike the per-media-type prefs below
    # this is a single scalar, because it describes the *client's* rendering
    # capability rather than anything about the data: a browser without
    # hardware acceleration rasterizes every canvas paint on the CPU, where the
    # animation pipeline's smoothed full-canvas blits, overscanned snapshots and
    # shadow blurs cost tens of ms per frame and make pan/zoom lag. ``reduced``
    # keeps every animation but strips those effects; ``full`` always runs the
    # rich pipeline; ``auto`` (the default) detects per client. Surfaced as the
    # "Graphics" pulldown at the top of the Settings -> Browse Map tab.
    browse_graphics: BrowseGraphics = "auto"

    # VTSBrowse per-media-type display preferences. Each is a
    # ``{media_type_id: value}`` dict so a user can tune the projection
    # browser independently for, say, audio vs. image datasets. Empty
    # entries fall back to the per-type default on the frontend
    # (``auto`` colormap, ``M`` size). Driven by the toolbar toggles on the
    # browse canvas AND the Settings → Browse Map tab; both write the same
    # maps keyed by the active dataset's media type.
    #
    # (The bin shape — hexagons vs squares — is *not* a stored preference: it
    # is fixed by the media type, squares for browsable-thumbnail media
    # (image/video/document) and hexes otherwise. See
    # ``vtscore.projection.bin_shape_for_media_type``.)
    #
    # - ``browse_colormap``: density colormap preset (``auto`` follows the
    #   theme — Ocean in light mode, Heat in dark/high-viz).
    # - ``browse_icon_size``: on-screen cell size (XS…XL), the named form of
    #   the canvas's bigger/smaller buttons.
    # - ``browse_thumbnail_border``: width in CSS px of the colormap-coloured
    #   border drawn around multi-item ("pile") thumbnails. The band's colour is
    #   the density colour for the pile's item count, so its hue/brightness reads
    #   as the stack height under the tile. Only affects media types that paint
    #   thumbnails (image, video); ``0`` disables it. Clamped to 0..8 px.
    # - ``browse_mouse_zooms_per_level``: how many wheel notches / +/- button
    #   clicks cross one pyramid level (a full 2x). The per-step width factor is
    #   ``2 ** (1 / n)``, so 1 ⇒ 2x, 2 ⇒ √2 (default), 3 ⇒ ∛2. Clamped to 1..3;
    #   empty entries fall back to 2 on the frontend.
    # - ``browse_signposts``: whether the canvas draws region signposts — the
    #   named "street sign" labels lettered over the map (see
    #   docs/plans/vtsbrowse-toponymy.md) — when the projection has labels.
    #   Toggled by the signpost button on the browse canvas; empty entries
    #   fall back to on (true) on the frontend.
    browse_colormap: dict[str, BrowseColormap] = Field(default_factory=dict)
    browse_icon_size: dict[str, Annotated[BrowseIconSize, BeforeValidator(_upper)]] = Field(default_factory=dict)
    browse_thumbnail_border: dict[str, Annotated[int, _clamp(*BROWSE_THUMBNAIL_BORDER_PX)]] = Field(
        default_factory=dict
    )
    browse_mouse_zooms_per_level: dict[str, Annotated[int, _clamp(*BROWSE_MOUSE_ZOOMS_PER_LEVEL)]] = Field(
        default_factory=dict
    )
    browse_signposts: dict[str, bool] = Field(default_factory=dict)
    # - ``browse_signpost_captioner``: whether a media type's signpost texts come
    #   from the generative captioner (image VLM / audio captioner) instead of
    #   the default zero-shot tags. Empty entries fall back to tags (false).
    browse_signpost_captioner: dict[str, bool] = Field(default_factory=dict)

    grid_icon_size_left: dict[str, Annotated[GridIconSize, BeforeValidator(_upper)]] = Field(default_factory=dict)
    grid_icon_size_right: dict[str, Annotated[GridIconSize, BeforeValidator(_upper)]] = Field(default_factory=dict)
    focus_mode_left: dict[str, FocusMode] = Field(default_factory=dict)
    focus_mode_right: dict[str, FocusMode] = Field(default_factory=dict)

    # VTSBrowse bin-popup thumbnail size, per media type. The right-click bin
    # popup renders the bin's members as a thumbnail grid (always grid; there is
    # no list mode) beside a large hover-preview pane, with its own size control
    # independent of the left/right panels. Empty entries fall back on the
    # frontend to ``M``. Driven by the popup's own size buttons AND the
    # Settings → Browse Map tab; both write the same map keyed by the active
    # dataset's media type, so tuning the popup while browsing one bin becomes
    # the default for every future popup of that media type. Unlike
    # ``grid_icon_size_{left,right}`` this is a plain per-media-type dict (no
    # per-side machinery): the popup is a single, third context, so it uses the
    # generic Pydantic-driven accessors.
    grid_icon_size_popup: dict[str, Annotated[GridIconSize, BeforeValidator(_upper)]] = Field(default_factory=dict)
    # New Detector's Pick-from-Dataset grid thumbnail size, per media type
    # (#5465): a fourth grid with its own size buttons, so sizing the picker
    # leaves the panels and the bin popup alone. Same plain per-media-type dict
    # as ``grid_icon_size_popup``; empty entries fall back on the frontend to ``M``.
    grid_icon_size_picker: dict[str, Annotated[GridIconSize, BeforeValidator(_upper)]] = Field(default_factory=dict)
    # The Find Results list's thumbnail size, per media type (#5464): the
    # thumbnail column's own size buttons, so sizing the results leaves every
    # other grid alone. Same plain per-media-type dict; empty falls back to ``M``.
    grid_icon_size_results: dict[str, Annotated[GridIconSize, BeforeValidator(_upper)]] = Field(default_factory=dict)
    # VTSBrowse bin-popup detail-canvas size, per media type (CSS px). The popup
    # opens its hovered/representative item in a large square preview pane beside
    # the member grid; this is the user's chosen side for that pane, driven by the
    # popup's own top-left size buttons (independent of the grid thumbnail size in
    # ``grid_icon_size_popup``). Empty entries fall back on the frontend to a size
    # derived from the main-canvas thumbnail radius. Clamped to
    # ``POPUP_PREVIEW_SIZE_PX``.
    popup_preview_size: dict[str, Annotated[int, _clamp(*POPUP_PREVIEW_SIZE_PX)]] = Field(default_factory=dict)
    # VTSBrowse bin-popup metadata column, per media type. The popup can show a
    # column to the left of the detail-canvas preview carrying the same
    # name/media-type/custom-metadata/MD5 fields the Train/Find center panel
    # shows for the focused item; this remembers whether that column is shown for
    # each media type. Empty entries fall back on the frontend to shown (mirroring
    # the center panel's default). Only image/video popups have a preview pane and
    # thus a focused item to attach the column to, but the flag is stored per media
    # type generically.
    popup_metadata_shown: dict[str, bool] = Field(default_factory=dict)
    # VTSBrowse bin-details presentation, per media type. When true, the bin
    # details open docked as a left panel beside the canvas (large item +
    # metadata on top, the bin's member grid below) instead of the floating
    # right-click popup window. Driven by the dock button on the floating
    # window and the pop-out button on the docked panel; empty entries fall
    # back to the docked left panel (true) — the pop-out button persists an
    # explicit ``false`` for a media type the user chose to float instead.
    bin_details_docked: dict[str, bool] = Field(default_factory=dict)
    panel_pct_left: dict[str, int] = Field(default_factory=dict)
    panel_pct_right: dict[str, int] = Field(default_factory=dict)

    # Per-media-type memory of the last embedder the user picked, used by the
    # dataset importer modal to pre-select a sensible default when no loaded
    # dataset is around to supply the same hint via ``guessedMediaEmbedder``.
    # Keys are canonical media-type ids (e.g. ``"image"``, ``"audio"``).
    last_embedder_per_media_type: dict[str, str] = Field(default_factory=dict)

    # Per-media-type default settings for the Add Dataset advanced panel -
    # the embedder, clipper (+ params), source-spec converter rows, cleanup
    # gates, ingest toggles and Multi-Dataset kinds the user wants applied
    # automatically every time they import a dataset of that output mediaType.
    # Set from the Settings > Data Imports tab (cleanup gates and Multi-Dataset
    # kinds only via the post-import "Save as default" offer) and silently
    # auto-filled into the importer form when an importer is selected. Keys
    # are canonical media-type ids; each value is a free-form dict shaped like:
    #     {
    #       "embedder": "<embedder name>" | "",
    #       "clipper": "<clipper name>" | "",
    #       "clipper_params": {"<key>": <value>, ...},
    #       "source_specs": [{"source_type": "...", "converter": "..."|null,
    #                         "params": {...}}, ...],
    #       "cleaners": {"<cleaner name>": {"enabled": true|false,
    #                                       "params": {...}}, ...},
    #       "build_projection": true,        # only present when on
    #       "merge_near_duplicates": true,   # only present when on
    #       "multi_dataset": ["<media type id>", ...],
    #     }
    # ``multi_dataset`` opens the dialog in Multi-Dataset mode with those kinds
    # ticked; a Multi-Dataset import is filed under the type it started from.
    # Any missing sub-key falls back to the importer's existing default.
    import_defaults_by_media_type: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # Solo mediaEmbedder streamlining (per mediaType). When a media-type id
    # appears as a key here, the dataset-importer modal hides its embedder
    # picker for that type and locks it to the named embedder. Types not
    # present in the dict keep the normal embedder dropdown. ``None`` /
    # empty-string values are treated as "not set" (no lock).
    #
    # Resolution at read time layers ``solo_embedder_per_media_type``
    # (user explicit) over the process-level CLI fallback set by
    # :func:`vtsearch.settings.set_cli_solo_embedder` - user entries win
    # per-key, missing keys fall through to the CLI value. The full merged
    # view is exposed at ``/api/settings`` as
    # ``effective_solo_embedder_per_media_type``. A stored embedder id
    # that no longer matches the registry is treated as absent by the
    # frontend (it falls back to the normal picker), so renaming or
    # removing an embedder never strands the user.
    solo_embedder_per_media_type: dict[str, str] = Field(default_factory=dict)

    # Rolling list of recent (dataset_id, detector_id, last_activity)
    # entries, capped at MAX_RECENT_SESSIONS by the route handler. Most
    # recent first. last_activity is epoch seconds (float). The
    # "Recent sessions" burger-menu submenu reads this and filters out
    # entries whose ids no longer resolve in the registries.
    recent_sessions: list[dict[str, Any]] = Field(default_factory=list)
