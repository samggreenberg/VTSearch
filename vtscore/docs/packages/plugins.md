# `vtscore.plugins`

The extensibility framework that every other plugin family in `vtscore`
builds on. It bundles three things: a generic auto-discovering registry
(`PluginRegistry`), a shared mixin every plugin subclasses (`PluginBase`),
and a uniform field-descriptor dataclass (`PluginField`) used to declare
the configurable inputs each plugin exposes. Plus an inventory layer
(`vtscore.plugins.inventory`) that lets tooling enumerate every installed
plugin across every family in one call, and a small marshmallow schema
builder (`vtscore.plugins.schema`) used by HTTP routes to validate
incoming plugin payloads.

If you only use `vtscore` for its dataset / detector primitives you can
ignore this package. If you want to ship a third-party importer,
exporter, converter, media source, or sync source, this is the surface
you implement against.

**Related package docs:** [exporters](exporters.md) ·
[sync](sync.md). The repo-level [`docs/EXTENDING-plugins.md`](../../../docs/EXTENDING-plugins.md)
covers the same machinery from the app side and walks through one
end-to-end example per family.

## Contents

| Module | Concern |
|--------|---------|
| `vtscore/plugins/__init__.py` | Re-exports the public names of `base.py`, `browse.py`, `field.py` and `registry.py`; import them from `vtscore.plugins` |
| `vtscore/plugins/base.py` | `PluginBase` and the default `name` / `display_name` / `description` / `icon` it derives for each subclass |
| `vtscore/plugins/browse.py` | `PathEntry` / `PathListing`, the shape `get_field_listing()` returns for a [`"plugin_path"` field](#plugin-served-path-fields), and `normalize_path_listing`, which turns it into the wire shape |
| `vtscore/plugins/field.py` | `PluginField`, the `FieldType` / `FieldOption` / `ConditionValue` types, `parse_checkbox`, the `visible_when` evaluator `inactive_field_keys` |
| `vtscore/plugins/inventory.py` | Enumerate every installed plugin across every family in one call |
| `vtscore/plugins/normalize.py` | Framework-side normalisation of incoming `field_values` |
| `vtscore/plugins/origin_rows.py` | A plugin's recorded params (an origin's or an import record's) as the `OriginRow`s a Stats window shows: `param_rows`, `describe_field_value` |
| `vtscore/plugins/registry.py` | `PluginRegistry`, `make_plugin_registry`, `EntryPointTombstone`, sentinel + entry-point discovery |
| `vtscore/plugins/schema.py` | Build marshmallow schemas from `PluginField` declarations |
| `vtscore/plugins/uploads.py` | The normalised upload type shared by library-tier plugin bases |

- [Architecture in one paragraph](#architecture-in-one-paragraph)
- [`PluginField`](#pluginfield)
- [Field-value normalization](#field-value-normalization)
- [`PluginBase`](#pluginbase)
- [`PluginRegistry`](#pluginregistry)
- [`make_plugin_registry()` factory](#make_plugin_registry-factory)
- [Sentinel auto-discovery](#sentinel-auto-discovery)
- [Entry-point integration](#entry-point-integration)
- [Inventory (`vtscore.plugins.inventory`)](#inventory)
- [Schema helpers (`vtscore.plugins.schema`)](#schema-helpers)
- [File uploads](#file-uploads)
- [End-to-end: writing a third-party plugin](#end-to-end-writing-a-third-party-plugin)

---

## Architecture in one paragraph

Every sentinel-discovered plugin family - dataset importers, datasource
importers, seed importers, results exporters, label importers, labelset
sources, media sources, media converters (and, app-side, settings
importers/exporters/sources) - is one `PluginRegistry` instance over a
Python package. (Media types, embedders, clippers and cleaners use the
separate registry in [`vtscore.media`](media.md#registry-api).) The registry scans the
package directory at construction time (eager, by default), imports
each sub-package or flat module, and registers any module-level
sentinel attribute (`IMPORTER`, `EXPORTER`, `LABEL_IMPORTER`, …) as a
plugin keyed by `plugin.name`. It then walks the matching
`importlib.metadata` entry-point group so third-party packages can drop
plugins in without forking the repo. Built-ins take precedence on name
clashes; a third-party entry point whose own import raises warns and is
registered as a tombstone (deferring the original error to first use)
without disturbing the rest of the registry. The result is exposed as a
standard `(get, list)` accessor pair every family re-exports.

## `PluginField`

`vtscore/plugins/field.py` - a dataclass that describes one
user-configurable input on a plugin. Each plugin declares its inputs as
`fields: list[PluginField]` on the class; the frontend renders a form
from those, the CLI derives flags from those, and the marshmallow
schema builder validates POST bodies against those. The same dataclass
is used by every family; each family's base module re-exports
`PluginField` so plugins can import it alongside their base class.

### Constructor parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `key` | `str` | - | Dict key used in `field_values` payloads and as the CLI flag stem |
| `label` | `str` | - | Display label shown next to the input in the UI |
| `field_type` | `FieldType` | - | One of the literals listed below |
| `description` | `str` | `""` | Helper text under the field (also fed into the placeholder for CLI `--help`) |
| `accept` | `str` | `""` | For `"file"` fields: comma-separated extensions, e.g. `".pkl,.json"` |
| `options` | `list[str]` | `[]` | For `"select"` fields: allowed dropdown values |
| `default` | `str` | `""` | Pre-filled **value** (not a placeholder — that's `placeholder`): the UI renders it into the widget, and `normalize_field_values` fills it in for any field that still arrives blank, so a declared default satisfies `required`. Checkboxes use `"true"` / `"false"` |
| `required` | `bool` | `True` | Whether the field must be non-empty after `str.strip()` |
| `placeholder` | `str` | `""` | Placeholder text inside the input widget |
| `hint` | `str` | `""` | Format-hint chip rendered below the input (separate from `description`) |
| `dynamic_options` | `bool` | `False` | `"select"` fields whose options come from `plugin.get_field_options()` at runtime |
| `depends_on` | `list[str]` | `[]` | Other field keys that, when changed, trigger a re-fetch of this field's options (a `"plugin_path"` dependent is blanked and its browser closed instead) |
| `allow_free_text` | `bool` | `False` | `"select"` fields: render as a combobox accepting an arbitrary typed value |
| `min` | `str` | `""` | `"number"` fields: minimum value (string form; empty = unbounded) |
| `max` | `str` | `""` | `"number"` fields: maximum value |
| `step` | `str` | `""` | `"number"` fields: step increment; non-integer step → `float` CLI parsing |
| `clears` | `list[str]` | `[]` | Field keys blanked in the UI when this field gets a non-empty value ("supply A *or* B") |
| `hidden` | `bool` | `False` | Render no GUI widget for this field; its value is fixed by the plugin author in `default` and filled in by `normalize_field_values` like any other blank field. A GUI affordance only — the CLI flag, the wire payload, validation and normalization are all unchanged, so never hide a secret behind it. All-hidden plugins present as a bare action button |
| `visible_when` | `dict[str, ConditionValue \| list[ConditionValue]]` | `{}` | Show the field only while each named field holds one of the given values; see [Conditional fields](#conditional-fields). While the condition fails the field is inactive: not rendered, not required, and reset to its default before the plugin runs |
| `opened_in_browser` | `bool` | `False` | `"url"` fields only: the value is opened by the user's browser and never fetched by the server, so `normalize_field_values` checks it with `validate_browser_url` (scheme allowlist; `localhost` / LAN hosts pass) instead of the SSRF guard `validate_url` |
| `include_in_origin` | `bool \| None` | `None` | Copy into the persisted origin dict, or a label importer's detector import record. `None` = field-type default (`False` for `"file"` / `"password"`, `True` otherwise) |
| `origin_serializer` | `Callable[[Any], str] \| None` | `None` | Custom value → origin-string conversion for list/dict values |
| `template_vars` | `tuple[str, ...]` | `()` | Template placeholders the framework substitutes into this field's value; see [Field-value normalization](#field-value-normalization) |
| `pick` | `"file" \| "folder"` | `"file"` | `"plugin_path"` fields only: whether the browser picks a file or a folder; see [Plugin-served path fields](#plugin-served-path-fields) |

### `FieldType` values

Defined as `Literal[...]` in `vtscore/plugins/field.py`:

| Value | Frontend widget | Notes |
|-------|-----------------|-------|
| `"file"` | OS file picker | Value arrives as an [`UploadedFile`](#file-uploads); skipped by `vtscore.plugins.schema` and by normalization |
| `"folder"` | Path text input / OS folder picker | Plain string |
| `"url"` | Text input pre-validated as URL | Plain string |
| `"text"` | Generic single-line input | Plain string |
| `"password"` | Masked text input | Plain string |
| `"email"` | Email input | Plain string; loosely validated |
| `"number"` | Numeric input with min/max/step | `int` or `float` per `PluginField.is_integer_number()` |
| `"select"` | Dropdown | `options` must be populated, or `dynamic_options=True` |
| `"server_path"` | Server filesystem path picker | Confined by `vtscore.security.path_validation.confine_server_filepath` in the normalization pass, which writes the approved path back (so is `"folder"`) |
| `"checkbox"` | Boolean tickbox | `default` is `"true"` / `"false"`; coerce with `vtscore.plugins.parse_checkbox(value)` |
| `"plugin_path"` | Text input plus a folder browser the plugin serves | Plain string, opaque to the framework: stripped and defaulted like `"text"`, never path-confined. The browser lists what `get_field_listing()` returns; see [Plugin-served path fields](#plugin-served-path-fields) |

### Number-field type inference

`PluginField.is_integer_number()` returns `True` only when `step`,
`default`, `min`, and `max` all lack a decimal point. That decides
whether the auto-generated CLI argument is parsed as `int` or `float`
and whether the marshmallow schema yields `fields.Integer` or
`fields.Float`. If you want a float field, give any one of those values
a decimal - e.g. `step="0.1"` or `default="1.0"`.

### Dynamic-options fields

A `"select"` field marked `dynamic_options=True` has its options
computed at runtime by the plugin's `get_field_options(field_key,
current_values) -> list[FieldOption]` method, which `PluginBase`
declares (the default raises `NotImplementedError`, naming the field).
List dependencies in `depends_on=[...]` so the frontend re-fetches
whenever any depended-on field changes.

Each option is a plain string or a `(value, label)` tuple (`FieldOption`).
Delegate to `super()` for keys you don't handle. A dynamic select's declared `options` are only a seed for the first
render, so the CLI does *not* pin the generated flag's `choices` to them
and the request schema does not validate against them - the value a
plugin resolves at runtime is by definition not in the declared list.

### Plugin-served path fields

A `"plugin_path"` field is a path the **plugin** resolves, in a tree only
the plugin can see: an API that returns folder-structured datasets, a
bucket, an archive index. The form renders a text box with a *Browse*
button; the browser walks the tree by calling the plugin's
`get_field_listing(field_key, path, current_values)` one folder at a time,
and the picked entry's `path` becomes the field's value. `pick="folder"`
makes the browser pick a folder (it offers *Use this folder* for any
folder below the root); the default `pick="file"` picks a file.

```python
from vtscore.plugins import PathEntry, PathListing, PluginField

fields = [
    PluginField("dataset", "Dataset", "plugin_path", pick="folder"),
]

def get_field_listing(self, field_key, path, current_values):
    if field_key != "dataset":
        return super().get_field_listing(field_key, path, current_values)
    node = self._client.list(path)  # your API, with your server-side key
    return PathListing(
        directories=[PathEntry(d.name, d.path) for d in node.folders],
        files=[PathEntry(f.name, f.path, f.modified, f.size) for f in node.files],
    )
```

Paths are `/`-separated and relative to the plugin's root, which is the
empty string `""`; the browser builds its breadcrumb and its *Up* button by
splitting on `/`. An entry may be a `PathEntry`, a mapping with the same
keys, or a bare name (its `path` is then the requested folder joined with
the name). `modified_at` may be a `datetime` or a preformatted string;
`size_bytes` is shown for files. A plain mapping `{"directories": [...],
"files": [...]}` is accepted in place of a `PathListing`.
`normalize_path_listing(listing, path)` coerces any of these into the wire
shape, raising `ValueError` on a malformed one.

The value is **opaque**: `normalize_field_values` strips it and fills its
default, but never confines it, because only the plugin knows what it
names. A plugin that turns it into a filesystem path must confine it
itself, or use a `"server_path"` field instead. `depends_on` works as for a
dynamic select, except that a change blanks the field and closes its
browser instead of fetching anything. Under the CLI the field is a plain
`--<key>` string flag. The default `get_field_listing` raises
`NotImplementedError`, so a field nobody serves degrades to a text box with
a browser that reports the 501.

Media converters honour neither this nor dynamic options: no route serves
either hook for them, so their forms show a text box and the declared
`options`. [Writing a `MediaConverter` §
Parameters](../extending/converters.md#parameters) says why.

### Conditional fields

`visible_when` maps a controlling field's key to the value (or list of
values) that switches this field on. Every entry must match; list several
values under one key for "any of these":

```python
fields = [
    PluginField("enable_email", "Send e-mail", "checkbox", default="false"),
    PluginField("email", "Address", "email", visible_when={"enable_email": True}),
    PluginField("source", "Source", "select", options=["s3", "gcs", "local"]),
    PluginField("bucket", "Bucket", "text", visible_when={"source": ["s3", "gcs"]}),
]
```

Values compare as strings after stripping (`True` / `False` mean
`"true"` / `"false"`, and a `"checkbox"` controller reads both sides
through `parse_checkbox`). A blank controller counts as its `default`, and
so does a controller that is itself switched off, since that default is
what the plugin will receive for it. A key naming no field is ignored.

An inactive field is more than hidden. No form renders it, and it is not
`required`. The marshmallow schema drops whatever was submitted for it
before validating, so a stale select choice cannot fail `OneOf`.
`normalize_field_values` resets it to its default, or to blank (`None` for a
file). The CLI and the label-importer YAML stop asking for it too. The
evaluator is `vtscore.plugins.inactive_field_keys(fields, values)`, which
returns the switched-off keys, so a plugin body that wants the same answer can
call it rather than re-deriving it.

`PluginField.to_dict()` returns the JSON shape served by every plugin
listing endpoint; the keys mirror the dataclass attributes 1-to-1 (with
the exception of `include_in_origin`, `origin_serializer` and
`opened_in_browser`, which are server-side only).

## Field-value normalization

`vtscore/plugins/normalize.py::normalize_field_values(plugin, field_values)`
runs after the *shape* check (marshmallow / argparse). It mutates
*field_values* in place and returns it, skips `"file"` fields and
non-string values, and is idempotent, so calling the validators again by
hand is harmless. Per declared field it fills blanks from `default`,
strips whitespace and enforces `required`, substitutes `template_vars`,
and runs the field-type security validator, writing a confined path back.

The rules in full, where the pass runs, the template-variable names, and
the two families outside it (converter `params`, clipper `parameters`)
are stated once, in the plugin-author guide: [`extending/README.md` §
Framework-side
normalization](../extending/README.md#framework-side-normalization).

## `PluginBase`

`vtscore/plugins/base.py` - the mixin every plugin class
inherits from (directly or via a family-specific ABC like
`ResultsExporter`). It supplies the CLI-flag, JSON-serialisation, and
field-validation glue that's identical across families.

### Class attributes the subclass sets

| Attribute | Type | Required | Description |
|-----------|------|----------|-------------|
| `name` | `str` | No* | Snake-case identifier; the registry key |
| `display_name` | `str` | No* | Human-readable label |
| `description` | `str` | No* | One-sentence subtitle |
| `icon` | `str` | No* | Emoji / icon glyph |
| `fields` | `list[PluginField]` | Yes | Ordered list of user-facing inputs (may be empty) |
| `ui_mode` | `str` | No | Listing filter: `"form"` (default); shipped importers also use `"file_upload"` and `"custom"` |
| `hidden_from_picker` | `bool` | No | When `True`, omitted from generic family pickers; useful for scaffolds and special-cased plugins |

\* Auto-derived when not declared anywhere in the MRO: `name` is the class
name with the family-base suffix (e.g. `ResultsExporter`,
`DatasetImporter`) stripped and snake-cased (`MyShinyExporter` →
`"my_shiny"`); `display_name` is the title-cased `name`; `description` is
the first docstring line; `icon` is the first letter of `display_name`
(rendered as a boxed letter). Explicit declarations always win. A family
base opts out of derivation with `_is_plugin_family_base = True`.

`ui_mode="form"` declares that the plugin is driven by the generic form
built from `fields`. `"file_upload"` declares a native file picker instead
(the pickle importer). `"custom"` declares that the frontend has a
dedicated UI block (the local-folder, local-files, demo and
combine-datasets importers). `"none"` means the plugin has no user-facing
UI at all; no shipped plugin sets it (the GUI exporter is kept out of
pickers with `hidden_from_picker` instead). Today the one reader is
`GET /api/dataset/importers`, which lists only `"form"` importers; the
dataset-import modal picks its view from `ImporterBase.picker_view`.

### Inherited methods

| Method | Description |
|--------|-------------|
| `resolve_display_name(field_values) -> str` | Returns `display_name`. Dataset importers override it (user-typed `dataset_name`, else `default_display_name(field_values)`); see `vtscore/datasets/importers/base/core.py::ImporterBase`. |
| `get_field_options(field_key, current_values)` | Options for a `dynamic_options` field; default raises `NotImplementedError`. |
| `get_field_listing(field_key, path, current_values)` | One folder of a `"plugin_path"` field's tree, as a `PathListing` or a mapping; default raises `NotImplementedError`. See [Plugin-served path fields](#plugin-served-path-fields). |
| `add_cli_arguments(parser)` | Adds one `argparse` flag per field (`key` with `_` → `-`). `"checkbox"` → `BooleanOptionalAction` (`--<key>` / `--no-<key>`); static `"select"` (not `allow_free_text` / `dynamic_options`) → `choices`; `"number"` → `type=int` or `float` per `is_integer_number()`. |
| `validate_cli_field_values(field_values)` | Raises `ValueError("Missing required argument: --<flag>")` for a required, default-less, non-checkbox field that is empty, then runs [`normalize_field_values`](#field-value-normalization). |
| `to_dict()` | Returns the JSON-serialisable plugin metadata used by listing endpoints: `{name, display_name, description, icon, fields, ui_mode, hidden_from_picker}`. |
| `notify(message, *, level="info", detail=None, items=None) -> Notification` | Shows the user a one-off message (a toast in the app, a printed line under the CLI) with `display_name` as the source, and keeps going. For the recoverable problem that shouldn't fail the run - see [`concurrency.md`](concurrency.md#user-notifications). Never raises. |

Subclasses normally only override `to_dict()` if they need to attach
family-specific metadata (e.g. converters expose `source_type` /
`target_type`).

## `PluginRegistry`

`vtscore/plugins/registry.py` - generic auto-discovering registry.
One instance per plugin family.

### Constructor

```python
PluginRegistry(
    package: str,
    sentinel: str,
    label: str,
    *,
    discover_modules: bool = False,
    entry_point_group: str | None = None,
    eager: bool = True,
)
```

| Parameter | Description |
|-----------|-------------|
| `package` | Dotted package name to scan, e.g. `"vtscore.exporters"`. Normally just `__name__` when called from the package's `__init__.py`. |
| `sentinel` | Module-level attribute name to look for, e.g. `"EXPORTER"` or `"IMPORTER"`. The found attribute is registered keyed by `attr.name`. |
| `label` | Human-readable noun used in warning messages, e.g. `"labelset exporter"`. |
| `discover_modules` | When `True`, scan flat `.py` files in addition to sub-packages. Used by families where each plugin is a single module (media sources, converters). |
| `entry_point_group` | Optional `importlib.metadata` group name for third-party plugins. See [Entry-point integration](#entry-point-integration). |
| `eager` | `True` (default) runs discovery at construction time. `False` defers until the first `get()` / `list()` call - only needed by tests that want to inspect the pre-discovery state or simulate concurrent first access. |

### Public API

```python
registry.get(name: str) -> T | None     # None if not found; may return an EntryPointTombstone
registry.list() -> list[T]              # discovery order (alphabetical built-ins, then entry points); no tombstones
registry.package -> str                 # constructor arguments, read-only; reading them never triggers discovery
registry.sentinel -> str
registry.entry_point_group -> str | None
```

Both methods trigger lazy discovery on first call if `eager=False`. A
re-entrancy guard (`_discovering`) prevents infinite recursion when a
plugin module's import side-effects call `get()` / `list()` on the same
registry; in that window the caller sees a partial registry, which is
filled in once the outer discovery completes.

### Discovery mechanics

Discovery walks `package_dir.iterdir()` in sorted order (so output is
deterministic) and skips dot/underscore prefixes. Sub-packages
(directories with `__init__.py`) are always scanned; flat `.py`
modules (other than `base.py`) are scanned only when `discover_modules=True`. Symlinked
entries are loaded via `importlib.util.spec_from_file_location`
because Python's default `FileFinder` can miss symlinks on some
platforms. Directories whose name contains a `.` are skipped to avoid
nested-module-path misinterpretation. A module that fails to import
emits a `UserWarning` and is skipped; the partial `sys.modules` entry
is cleaned up so a retry can succeed.

`eager=True` is the default because every consumer wants a populated
registry immediately. The mode exists for tests that want to inspect
pre-discovery state.

## `make_plugin_registry()` factory

`vtscore/plugins/registry.py` - collapses the per-family
boilerplate. Returns the `(get, list)` accessor pair every plugin
family re-exports.

```python
# vtscore/exporters/__init__.py
from vtscore.plugins import make_plugin_registry

get_exporter, list_exporters = make_plugin_registry(
    package=__name__,
    sentinel="EXPORTER",
    label="labelset exporter",
    entry_point_group="vtscore.exporters",
)
```

The factory keeps the `PluginRegistry` instance alive as a closure;
external code only ever sees the two accessors. If you need the
registry object itself, instantiate `PluginRegistry` directly.

## Sentinel auto-discovery

Every plugin module declares its plugin **at module top level** as a
sentinel constant whose name matches what the registry was constructed
with:

```python
# vtscore/exporters/sftp/__init__.py
class SftpResultsExporter(ResultsExporter):
    name = "sftp"
    display_name = "SFTP Upload"
    description = "Upload results to an SFTP server."
    fields = [...]
    def export_find_results(self, results, field_values): ...

EXPORTER = SftpResultsExporter()
```

The convention is one plugin per module. The sentinel attribute is the
single source of truth - the registry doesn't inspect class names or
walk module contents, it just reads `getattr(module, sentinel, None)`.
This means a single module can host multiple classes (a helper, a base
class, the plugin) without confusing the registry, and you can swap
plugin implementations without renaming the constant.

Every family's package, sentinel, base class and third-party hook are
in the generated table below (`ResultsExporter` keeps its permanent
alias `LabelsetExporter`). The media registries' `register*` functions
are documented in [media.md](media.md#registry-api). The app-tier
settings families live in `vtsearch/` and keep their own entry-point
prefix; they are not part of the library tier.

<!-- BEGIN GENERATED: plugin-families -->
<!-- Generated by scripts/gates/gen-docs-inventories.py; do not edit by hand. Refresh with: python scripts/gates/gen-docs-inventories.py -->

A **plugin family** is a registry enumerated by `vtscore.plugins.inventory` (`python app.py --list-plugins`): 12 library families self-register when the library imports, and 3 app-tier families (settings importers/exporters/sources) are added by `vtsearch.seam_wiring.register_app_plugin_families()` at app startup — 15 in total. Counts below are the built-in plugins shipped in-tree; third-party entry-point plugins add to them.

| Family | Tier | Package | Sentinel | Base class | Third-party hook | Built-in plugins |
|---|---|---|---|---|---|---|
| Dataset importers (`importers`) | library | `vtscore.datasets.importers` | `IMPORTER` | `ImporterBase` / `DatasetImporter` | entry-point group `vtscore.importers` | 10 |
| Datasource importers (`datasource_importers`) | library | `vtscore.datasource_importers` | `DATASOURCE_IMPORTER` | `DataSourceImporter` | entry-point group `vtscore.datasource_importers` | 2 |
| Results exporters (`exporters`) | library | `vtscore.exporters` | `EXPORTER` | `ResultsExporter` | entry-point group `vtscore.exporters` | 7 |
| Label importers (`label_importers`) | library | `vtscore.labels.importers` | `LABEL_IMPORTER` | `LabelImporter` | entry-point group `vtscore.label_importers` | 2 |
| Seed importers (`seed_importers`) | library | `vtscore.seed_importers` | `SEED_IMPORTER` | `SeedImporter` | entry-point group `vtscore.seed_importers` | 0 |
| Labelset sources (`labelset_sources`) | library | `vtscore.labels.sources` | `LABELSET_SOURCE` | `LabelsetSource` | entry-point group `vtscore.labelset_sources` | 2 |
| Media converters (`converters`) | library | `vtscore.converters` | `CONVERTER` | `MediaConverter` | entry-point group `vtscore.converters` | 8 |
| Media sources (`media_sources`) | library | `vtscore.datasets.sources` | `SOURCE` | `MediaSource` | entry-point group `vtscore.media_sources` | 6 |
| Media types (`media_types`) | library | `vtscore.media` | `MEDIA_TYPE` | `MediaType` | call `vtscore.media.register()` | 6 |
| Media embedders (`embedders`) | library | `vtscore.media` | `EMBEDDER` | `MediaEmbedder` | call `vtscore.media.register_embedder()` | 29 |
| Media clippers (`clippers`) | library | `vtscore.media` | `CLIPPERS` | `MediaClipper` | call `vtscore.media.register_clipper()` | 16 |
| Media cleaners (`cleaners`) | library | `vtscore.media` | `CLEANERS` | `MediaCleaner` | call `vtscore.media.register_cleaner()` | 8 |
| Settings importers (`settings_importers`) | app | `vtsearch.settings_io.importers` | `SETTINGS_IMPORTER` | `SettingsImporter` | entry-point group `vtsearch.settings_importers` | 2 |
| Settings exporters (`settings_exporters`) | app | `vtsearch.settings_io.exporters` | `SETTINGS_EXPORTER` | `SettingsExporter` | entry-point group `vtsearch.settings_exporters` | 2 |
| Settings sources (`settings_sources`) | app | `vtsearch.settings_io.sources` | `SETTINGS_SOURCE` | `SettingsSource` | entry-point group `vtsearch.settings_sources` | 1 |

Package, sentinel and entry-point group are read off each family's live `PluginRegistry`. The four media registries are not `PluginRegistry` families: they scan `vtscore/media/` sub-packages, and out-of-tree code calls the `register*` function named in the table instead of declaring an entry point.

<!-- END GENERATED: plugin-families -->

## Entry-point integration

Third-party packages register plugins by declaring an
`importlib.metadata` entry point in the family's group. The value must
resolve to an already-instantiated plugin object (the same object the
in-tree sentinel attribute holds) - typically you point directly at
the sentinel.

```toml
# my_pkg/pyproject.toml
[project.entry-points."vtscore.importers"]
my_importer = "my_pkg.importer:IMPORTER"

[project.entry-points."vtscore.exporters"]
my_exporter = "my_pkg.exporter:EXPORTER"
```

After `pip install` of your package, the plugin appears in
`list_importers()` / `list_exporters()` / etc. without any code change
to `vtscore`. The discovery routine is
`vtscore/plugins/registry.py::PluginRegistry._discover_entry_points`.

### Invariants

- **Built-ins win on name clash.** If an entry point's `plugin.name`
  matches a name already registered by the package scan, the entry
  point is skipped and a `UserWarning` is emitted. This prevents an
  installed third-party package from accidentally shadowing a core
  plugin.
- **Broken entry points warn and defer to first use.** When
  `entry_point.load()` raises — typically the plugin's *own* import
  failing on a missing optional dependency (e.g. `open_clip` absent for
  a `siglip_l` embedder) — the registry emits a `UserWarning` and
  registers an `EntryPointTombstone` under the entry-point name. The
  tombstone resolves via `get(name)` but re-raises the original error the
  moment it's actually invoked, and is kept out of `list()` so
  serialising the family never trips over it. One broken third-party
  plugin cannot block discovery of the rest of the registry, and the
  original error is surfaced (not swallowed) when someone tries to use
  the plugin.
- **No name attribute → rejected.** Entry-point objects that load
  successfully but expose no truthy `.name` attribute warn and skip -
  there's no fallback to the entry-point name on the registry side.

If you need to verify your entry point is registering correctly, the
inventory CLI is the fastest check:

```bash
python -W default -c "from vtscore.exporters import list_exporters; \
  print([e.name for e in list_exporters()])"
```

`-W default` is important - `UserWarning` is what surfaces a
malformed entry point.

## Inventory

`vtscore/plugins/inventory.py` collects every plugin family into one
data structure so tooling (the `python app.py --list-plugins` CLI,
shell-completion scripts, dashboards) can enumerate everything in one
call without knowing the family list in advance.

### Registering a family

A family is a `FamilyProvider(key, label, loader, entry_builder)`
record. `key` is the snake-case identifier used as the dict key and
CLI flag; `label` is the human-readable heading; `loader` is a
zero-arg callable returning the raw plugins; `entry_builder` maps one
raw plugin to a `PluginEntry` (default reads `name` / `display_name` /
`description` off the plugin).

```python
from vtscore.plugins.inventory import FamilyProvider, register_plugin_family
from my_pkg import list_my_plugins

register_plugin_family(FamilyProvider(
    key="my_plugins", label="My plugins", loader=list_my_plugins,
))
```

Library-tier families self-register at module import (see
`_LIBRARY_FAMILIES` in `vtscore/plugins/inventory.py`). App-tier
families are registered by the host application at startup, so
`vtscore` stays free of app imports.

### `FAMILIES`, `gather_plugins()`, formatters

`FAMILIES` is a module-level `__getattr__` returning a tuple of the
registered family keys at access time - including families the host
registers after `vtscore` imports. `gather_plugins()`
runs each family's loader inside `_safe_list()`, swallowing
`ImportError` / `ModuleNotFoundError` so missing optional deps in one
family can't block the rest. Three formatters (`format_plain`,
`format_names`, `format_json`) render the inventory for humans, shell
completion scripts, and tooling respectively.

`register_family_shortcuts(parser)` adds `--list-<family>` flags (name from
`family_flag(family)`) to
an `argparse.ArgumentParser`, one per registered family - each
equivalent to `--list-plugins --plugin-family <family>`.

## Schema helpers

`vtscore/plugins/schema.py` builds a marshmallow `Schema` class from a
plugin's declared `fields`, caches it on the plugin instance, and is what
a host's HTTP layer uses to validate incoming POST bodies.

The mapping is:

| `field_type` | Marshmallow field |
|--------------|-------------------|
| `text`, `url`, `password`, `folder`, `server_path`, `plugin_path`, `email` | `fields.String` (with non-empty-after-strip validator when required) |
| `number` (integer-looking) | `fields.Integer`, plus `validate.Range` from `min` / `max` |
| `number` (float-looking) | `fields.Float`, plus `validate.Range` from `min` / `max` |
| `select` | `fields.String` + `validate.OneOf(options)` (static options only; not for `allow_free_text`) |
| `checkbox` | `fields.Function` deserialising `"true"`/`"false"`/bool/int → `bool` |
| `file` | skipped (populated from `request.files` after schema load) |

`make_plugin_arg_schema(plugin)` returns a `Schema` *class*;
`get_plugin_arg_schema(plugin)` returns a cached instance (cached on
the plugin instance, so the schema-build cost is paid once per
process). Unknown keys are dropped (`Meta.unknown = "exclude"`).
`make_plugin_route_schema(...)` builds the route-level wrapper schema.
Library consumers don't typically call this module directly.

## File uploads

`field_type="file"` inputs reach a plugin body as an `UploadedFile`
(`vtscore/plugins/uploads.py`), a **structural protocol** carrying
`.filename`, `.read()` / `.stream`, and `.save(dst)`. It exists so the
library tier never has to import Werkzeug's `FileStorage`.

Three implementations satisfy it, one per ingress:

| Path | Implementation |
|------|----------------|
| Flask request | Werkzeug's `FileStorage`, passed straight through - it already has the surface |
| CLI (`--file <path>`) | `CliUploadedFile`, backed by a local filesystem path |
| Background-thread upload | `BytesIOUploadedFile`, holding the bytes in memory so the thread can still read them after the request context is torn down |

Write plugin bodies against the `UploadedFile` surface and they work on
all three. `wrap_cli_file_fields(fields, field_values)` does the CLI
wrapping; the default `run_cli` of dataset and label importers calls it for you.

## End-to-end: writing a third-party plugin

A complete example of a third-party labelset exporter shipped as a
separate distribution. The same shape (sentinel constant + entry
point) applies to every family - substitute `IMPORTER` /
`LABEL_IMPORTER` / `CONVERTER` / `LABELSET_SOURCE` / `SOURCE` as
appropriate.

```python
# my_vtscore_plugins/exporter.py
from __future__ import annotations
from typing import Any
import json

from vtscore.exporters.base import PluginField, ResultsExporter


class StdoutResultsExporter(ResultsExporter):
    name = "stdout"
    display_name = "Stdout (JSON)"
    description = "Print the labelset as JSON to stdout."
    icon = "\U0001f4dd"
    fields = [
        PluginField(
            key="indent",
            label="Indent",
            field_type="number",
            default="2",
            min="0",
            max="8",
            step="1",
        ),
    ]

    def export_find_results(self, results: dict[str, Any], field_values: dict[str, Any]) -> dict[str, Any]:
        print(json.dumps(results, indent=int(field_values["indent"])))
        return {"message": "Printed to stdout."}

    def export_labelset(self, labelset: dict[str, Any], field_values: dict[str, Any]) -> dict[str, Any]:
        return self.export_find_results(labelset, field_values)


EXPORTER = StdoutResultsExporter()
```

```toml
# my_vtscore_plugins/pyproject.toml
[project]
name = "my-vtscore-plugins"
version = "0.1.0"
dependencies = ["vtscore"]

[project.entry-points."vtscore.exporters"]
stdout = "my_vtscore_plugins.exporter:EXPORTER"
```

After `pip install -e .`:

```python
>>> from vtscore.exporters import get_exporter, list_exporters
>>> [e.name for e in list_exporters()]
['email_smtp', 'gui', 'open_url', 'portable_detector', 'server_csv_file', 'server_json_file', 'webhook', 'stdout']
>>> exp = get_exporter("stdout")
>>> exp.export_find_results({"detectors_run": 1, "results": {}}, {"indent": "4"})
{
    "detectors_run": 1,
    "results": {}
}
{'message': 'Printed to stdout.'}
```

A CLI driver gets the auto-generated `--indent` flag for free via
`PluginBase.add_cli_arguments()`. See [exporters.md](exporters.md) for
the full exporter contract.

### Common pitfalls

- **Forgetting the sentinel.** The registry reads `getattr(module,
  sentinel, None)`. `EXPORTER = MyExporter()` works; `exporter =
  MyExporter()` does not.
- **Module-level import errors.** Failures emit a `UserWarning` and
  are skipped - run Python with `-W default` to surface them.
- **Name collision with a built-in.** Third-party entry points lose
  on name clash; pick a unique `name` (e.g. prefix with your package
  name).
- **Mutable `fields` default.** Declare `fields` as a class attribute
  list literal; don't share a list across plugin classes.
- **Plugin-instance state.** Plugin instances are long-lived (one per
  process). Don't stash request-scoped data on `self`; pass it through
  `field_values`.

## Cross-references

- [`vtscore.exporters`](exporters.md) - the results-exporter family
  built on this framework.
- [`vtscore.sync`](sync.md) - the bidirectional-sync ABC that
  `LabelsetSource` (in `vtscore.labels.sources`) and `SettingsSource`
  (app-tier) inherit from.
- The repo-level
  [`docs/EXTENDING-plugins.md`](../../../docs/EXTENDING-plugins.md)
  walks through every other family end-to-end.
