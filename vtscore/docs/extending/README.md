# Writing plugins for `vtscore`

`vtscore`'s plugin families (the generated inventory in
[concepts.md § Plugin](../concepts.md#8-plugin) is the authoritative
list) share one machinery: a
`PluginRegistry` per family scans its package directory at import time,
registers every sub-package or flat module that exposes a sentinel
attribute (`IMPORTER`, `EXPORTER`, `CONVERTER`, …), and then walks the
matching `importlib.metadata` entry-point group so third-party
distributions can drop plugins in without forking the repo. Each
plugin subclasses one base ABC (`DatasetImporter`, `ResultsExporter`,
`MediaConverter`, …) that inherits from `PluginBase`, declares its
user-facing inputs as a list of `PluginField`s, and implements one or
two abstract methods. Media sources register a factory rather than a
`PluginBase` plugin, and the four media families (media types,
embedders, clippers, cleaners) are the exception to all of this: plain
registries filled by the `vtscore.media` sub-package scan, with plain-ABC
bases and no entry-point group (see the table below).

**This doc set is the library contract**, written for someone shipping a
plugin as a separate distribution against the semver'd `vtscore` package.
The repo's own front door is
[`docs/EXTENDING.md`](../../../docs/EXTENDING.md), whose
`EXTENDING-*.md` guides cover the same ABCs plus the app-tier wiring
(routes, forms, the pickers the frontend renders) that an in-repo
contributor needs. Every page here names its app-side counterpart, and
`scripts/gates/check-extension-docs.py` holds both sets to the code so they
cannot drift apart unnoticed.

If you're contributing a plugin to the `vtscore` source tree, drop it
in the family's package; if you're shipping a separate distribution,
declare an `importlib.metadata` entry point in the family's group. Both
discovery paths converge on the same registry, and built-ins win on
name clashes so a stray third-party package can't silently shadow a
core plugin. See [`vtscore/plugins/registry.py`](../../plugins/registry.py)
for the registry and its entry-point loader (`PluginRegistry`), and the
[plugins package doc](../packages/plugins.md) for the lower-level API
surface.

## The families

Library-tier families live inside `vtscore` and need no app code to
run. App-tier families (`vtsearch.*`) wrap user-preferences I/O and are
listed here only so third-party developers know which entry-point
group to pick.

### Library tier (in `vtscore`)

| Family | Entry-point group | Sentinel | Base class | Purpose |
|--------|-------------------|----------|------------|---------|
| Dataset importers | `vtscore.importers` | `IMPORTER` | `DatasetImporter` | Pull media into a dataset from a source (folder, archive, API, etc.) |
| Datasource importers | `vtscore.datasource_importers` | `DATASOURCE_IMPORTER` | `DataSourceImporter` | Fetch *one* media item on demand, so a user can supply an exemplar from a URL, a server path, a service |
| Seed importers | `vtscore.seed_importers` | `SEED_IMPORTER` | `SeedImporter` | Contribute a *batch* of unlabeled seed media ("close but not quite") to a new blank detector |
| Results exporters | `vtscore.exporters` | `EXPORTER` | `ResultsExporter` | Send autodetect results or labels somewhere (file, webhook, email, …). `LabelsetExporter` is a permanent alias for the old name |
| Label importers | `vtscore.label_importers` | `LABEL_IMPORTER` | `LabelImporter` | One-shot pull of `(md5, label)` pairs from an external source |
| Labelset sources | `vtscore.labelset_sources` | `LABELSET_SOURCE` | `LabelsetSource` | Bidirectional sync of a detector's labelset with an external store |
| Media converters | `vtscore.converters` | `CONVERTER` | `MediaConverter` | Cross-format access: image → text (OCR), audio → image (spectrogram), … |
| Media sources | `vtscore.media_sources` | `SOURCE` | `MediaSource` (via factory) | Low-level file-resolution for an origin (local folder, HTTP archive, …) |
| Media types | - (in-tree only) | `MEDIA_TYPE` | `MediaType` | A whole new content kind (file extensions, HTTP serving, demos) |
| Media embedders | - (in-tree only) | `EMBEDDER` | `MediaEmbedder` | A new encoder for an existing or new media type |
| Media clippers | - (in-tree only) | `CLIPPERS` (list) | `MediaClipper` | Split one media into many (tiling, sentence-split, scene-split) |
| Media cleaners | - (in-tree only) | `CLEANERS` (list) | `MediaCleaner` | Strip content-free regions in place, 1 → 1 (letterbox bars, leading silence) |

Media types, embedders, clippers, and cleaners do not currently expose
an entry-point group - they discover via the `vtscore.media`
sub-package scan. To ship one out-of-tree, symlink the
`embedder_<name>.py` (or media-type sub-package) into the appropriate
directory under `vtscore/media/`, or call the `register*()` functions in
`vtscore.media` directly. A symlinked embedder file or directory is loaded
via `importlib.util.spec_from_file_location`; a symlinked media-type
directory is followed and imported like any other sub-package
([`vtscore/media/__init__.py`](../../media/__init__.py)).

### App tier (in `vtsearch`)

These are documented in the repo-level [`EXTENDING-plugins.md`](../../../docs/EXTENDING-plugins.md)
(indexed from [`docs/EXTENDING.md`](../../../docs/EXTENDING.md)).
Settings sources share their base, `vtscore.sync.SyncSource`, with the
library-tier labelset sources.

| Family | Entry-point group | Sentinel | Base class |
|--------|-------------------|----------|------------|
| Settings importers | `vtsearch.settings_importers` | `SETTINGS_IMPORTER` | `SettingsImporter` |
| Settings exporters | `vtsearch.settings_exporters` | `SETTINGS_EXPORTER` | `SettingsExporter` |
| Settings sources | `vtsearch.settings_sources` | `SETTINGS_SOURCE` | `SettingsSource` |

## Per-family guides

- [Dataset importers](dataset-importers.md) - pull media into the system
- [Media types](media-types.md) - add a whole new content kind
- [Embedders](embedders.md) - add a new encoder for a media type
- [Clippers](clippers.md) - split media into sub-clips
- [Converters](converters.md) - transform media between types
- [Results exporters](results-exporters.md) - send results/labels out
- [Label importers](label-importers.md) - one-shot label pull
- [Labelset sources](labelset-sources.md) - bidirectional label sync
- [Media sources](media-sources.md) - resolve an origin back to a file

Datasource importers, seed importers and media cleaners have no
library-tier guide. Their contracts are documented with their packages -
[datasource-importers](../packages/datasource-importers.md),
[seed-importers](../packages/seed-importers.md), and the cleaner section
of [media](../packages/media.md) - and the authoring walkthroughs live in
the repo-level guides:
[`EXTENDING-plugins.md` § Adding a Datasource Importer](../../../docs/EXTENDING-plugins.md#adding-a-datasource-importer),
[§ Adding a Seed Importer](../../../docs/EXTENDING-plugins.md#adding-a-seed-importer), and
[`EXTENDING-media.md` § Adding a Media Cleaner](../../../docs/EXTENDING-media.md#adding-a-media-cleaner).

## Shared rules for every plugin

These cut across every family and apply to both in-tree and
third-party plugins.

**Declare inputs as `PluginField`s.** Most families' base modules
re-export `PluginField` so you can import it alongside the family's
base class; the datasource and seed importer bases do not, and
`from vtscore.plugins import PluginField` works for every family. The frontend renders a form from `fields`, the CLI
derives `argparse` flags from `fields`, and the marshmallow schema
builder validates POST bodies against `fields`. See [`vtscore/plugins/field.py`](../../plugins/field.py)
for the full dataclass and the [plugins package doc](../packages/plugins.md#pluginfield)
for the field-type matrix.

**Never persist vectors or trained model weights.** Embeddings are
re-derived from origins on demand. The detector head is retrained from the
linked labelset on each detector load. Plugins must not write either
to disk, to `data/settings.json`, to detector JSON files, or to any
other store. If your plugin appears to need a cache for vectors, put
it on a process-scoped data structure (e.g. a field on
`DetectorContext`), not a file. The exceptions (dataset pickles, which
are by design a snapshot of media + their embeddings, the derived caches
written beside them, and a detector's label-vector cache) are all
framework-owned; none is a place for a plugin to write.

**No hardcoded `data/` paths.** A plugin that needs a default path
should interpolate `vtscore.config.DATA_DIR` (the resolved data
directory honouring `VTSEARCH_DATA_DIR`) into its default field value
rather than hard-coding `"data/foo"`. Models go under
`vtscore.config.MODELS_CACHE_DIR` (honouring `VTSEARCH_MODELS_DIR`).

**No Flask imports, no `vtsearch.settings` imports.** Library-tier
plugins must be importable in a Flask-free environment - the
`tests_lib/` test tier is verified by `./run-tests.sh vtscore-clean`,
which installs a meta-path import hook that refuses `flask`,
`werkzeug`, and `flask_smorest`. Read configuration with
`vtscore.config.get_setting(name)`, one `CoreConfig` field at a time
([`vtscore/config/core_config.py`](../../config/core_config.py)); the app answers it
from its settings, and a library-only process from the `CoreConfig` it
registered.

**Trust `field_values`; don't re-validate declared fields.** Every
plugin family whose inputs arrive as `field_values` gets a framework
normalization pass before your body runs — see [Framework-side
normalization](#framework-side-normalization) below. Blanks are filled
from the field's declared `default`, whitespace is
stripped, required-but-empty-and-undefaulted raises, declared `template_vars` are
substituted and sanitised, `url` fields are SSRF-checked, and
`server_path` / `folder` fields are confined to the user's data dir and
written back canonicalised. Writing that boilerplate again is redundant;
skipping the framework by reading a raw value from somewhere else is a
bug.

**But validate paths and URLs you construct yourself.** The pass keys
off *declared field types*. A URL you build by joining a configured base
with a path segment, or a filesystem path you join from a field plus a
filename, is not a declared field value and still needs
`vtscore.security.url_validation.validate_url`
([`vtscore/security/url_validation.py`](../../security/url_validation.py))
or `validate_server_filepath` with
`base_dir=get_file_access_base_dir()`
([`vtscore/security/path_validation.py`](../../security/path_validation.py))
before you use it. Fetch a server-side URL through `fetch_validated_url`
or `open_validated_stream` (same module) rather than a bare HTTP client:
they re-check every redirect hop and the connected peer, which a single
up-front `validate_url` cannot.

## Framework-side normalization

`vtscore/plugins/normalize.py` owns the boilerplate plugin bodies would
otherwise repeat. `normalize_field_values(plugin,
field_values)` walks the plugin's declared `fields` and, for every
non-`file` type:

1. **Applies the declared `default`** to a value that arrives missing,
   empty, or whitespace-only. A `default` is a value, not a placeholder:
   the form pre-fills it, an omitted CLI flag takes it, and a field the
   user never touched reaches your body as it rather than as `""`. Your
   body never needs `field_values.get(key) or MY_DEFAULT`.

Then, for every text-like type (`text`, `url`, `email`, `password`,
`folder`, `server_path`, `select`):

2. **Strips whitespace**, then raises `ValueError("<Label> is
   required.")` if a `required=True` field is *still* empty or missing —
   i.e. it declares no default either. Your body never needs `.strip()`
   or a presence check.
3. **Substitutes declared `template_vars`** (see below).
4. **Runs the field-type security validator.** `url` → `validate_url`
   (or the scheme-only `validate_browser_url` for a field declaring
   `opened_in_browser`). `server_path` / `folder` →
   `confine_server_filepath` anchored at the per-user data dir, whose
   *approved* path is written back into `field_values`. A value that arrived as a default goes through this
   like any other, so a default cannot smuggle an unchecked destination
   past the guard.

That write-back matters. Under multi-user confinement the validator
resolves a relative path against the user's data dir, while your plugin
would resolve the same string against the process CWD — so re-deriving
the path from the raw value can read a different user's directory even
though the check passed. Consume `field_values[key]`, nothing else.

The pass is idempotent, so an external plugin that still calls the
validators by hand keeps working; it is simply doing no additional work.

### Where it runs

| Ingress | Hook |
|---------|------|
| HTTP, flat plugin body | `validate_plugin_args()` (`vtsearch/routes/_plugins.py`) |
| HTTP, `{"..._name", "field_values"}` body | `validate_exporter_field_values()` (same module) |
| CLI | `PluginBase.validate_cli_field_values()` |
| Sync sources | `SyncSource.load()` / `save()` / `peek_version()` normalize a copy before dispatching to `_do_load` / `_do_save` / `_do_peek_version` ([`vtscore/sync.py`](../../sync.py)) |
| Saved settings | The app's AutoFind results exporter runs with a persisted `field_values` map and no schema in the loop, so this pass is the only one it gets |

**Two families are outside it.** Media converter `params` and media
clipper `parameters` ride in as pass-through payloads, not plugin form
bodies. Converter params are validated against the `fields` schema by
`MediaConverter.convert_normalized()` — types, ranges, and `select`
whitelists, but no URL or path guard. A converter or clipper that takes
a URL or a server path must validate it itself.

### Template variables

Substitution is **opt-in per field**. A `PluginField` that does not
declare `template_vars` passes `{detector_name}` through as a literal
string, a silent no-op that reads as a plugin bug:

```python
PluginField(
    key="filepath",
    label="Save to (server path)",
    field_type="server_path",
    placeholder=f"{DATA_DIR}/labels/{{detector_name}}.labels.json",
    template_vars=("detector_id", "detector_name"),
)
```

| Variable | Resolves to |
|----------|-------------|
| `{YYYYMMDD-HHMMSS}` | Current UTC timestamp; unique per run, so consecutive exports don't overwrite each other |
| `{YYYYMMDD}` / `{YYYY}` / `{MM}` / `{DD}` | Current UTC date parts, for date-stamped paths from scheduled runs |
| `{detector_name}` / `{detector_id}` | The active `DetectorContext`'s name / id |
| `{username}` | The current user; `"default"` on single-user installs |

Declaring a name outside that set raises `ValueError` on the first
request, so a typo fails fast instead of shipping a literal placeholder
into a filename. Every resolved value passes through
`sanitize_template_value`, so a detector named `../../etc/passwd`
cannot escape the directory the admin-configured template implies.
Declaring is also what makes the GUI show the resolved value; see
[results-exporters.md § Template-variable interpolation](results-exporters.md#template-variable-interpolation).

Resolving a template for something *other* than the active context —
the detector-rename flow needs both the old and the new path — can't use
the per-field pass, because the identity isn't the active one. Do it by
hand with the same primitives; [`vtscore/labels/sources/server_json_file/__init__.py`](../../labels/sources/server_json_file/__init__.py)'s
`resolve_filepath_for()` is the worked example.

## Entry-point registration in `pyproject.toml`

A third-party distribution registers a plugin by adding one line per
plugin to the family's entry-point group. The value resolves to an
already-instantiated plugin object - the same shape the in-tree
sentinel attribute holds. For example, a third-party dataset importer:

```toml
[project.entry-points."vtscore.importers"]
my_importer = "my_pkg.my_module:IMPORTER"
```

A third-party results exporter and labelset source from the same
package:

```toml
[project.entry-points."vtscore.exporters"]
my_exporter = "my_pkg.exporters.thing:EXPORTER"

[project.entry-points."vtscore.labelset_sources"]
my_source = "my_pkg.sources.thing:LABELSET_SOURCE"
```

After `pip install` of your distribution, the plugin appears in
`list_importers()` (or the corresponding `list_*` function),
`gather_plugins()`, and `python app.py --list-plugins` without any
core-repo changes. The registry key is the loaded object's `name`
attribute, not the entry-point name; an object with no (or an empty)
`name` is skipped with a warning. Built-in plugins take precedence on name clashes (the
clashing entry point is skipped with a warning). An entry point whose own
import raises is logged as a warning and kept as a *tombstone*: it is
omitted from `list_*()`, while `get_*()` still returns it and re-raises the
original error on first use - so one broken plugin cannot break discovery
of the rest.

## Testing your plugin

The library-tier test suite (`tests_lib/`) exercises plugins through
the library API only - no Flask, no `vtsearch.settings`, no
`vtsearch.routes`. Its folders mirror `vtscore`'s packages, so a
plugin's test goes in the folder named for the package its contract
lives in:

- `tests_lib/datasets/` for dataset importers, media sources and load behaviour
- `tests_lib/exporters/` for results exporters
- `tests_lib/labels/` for label importers and labelset sources
- `tests_lib/media/` for media types, embedders and clippers
- `tests_lib/converters/` for converters (see [converters.md](converters.md#testing-pattern))
- `tests_lib/plugins/` for registry behaviour

Drop a file in the matching folder and pytest picks it up, with the
`./run-tests.sh` group that folder maps to (the table is in
[`docs/TESTING.md`](../../../docs/TESTING.md#test-groups)). See [`tests_lib/datasets/test_synthetic_importer.py`](../../../tests_lib/datasets/test_synthetic_importer.py)
for a complete importer-registration + run-behaviour test that does
not touch any app code, and [`tests_lib/conftest.py`](../../../tests_lib/conftest.py)
for the autouse fixtures every test inherits (`reset_contexts`,
`_stub_embedding_models`, the test-tmp-path allowance for
`validate_server_filepath`).

## Inventory and listing

`vtscore.plugins.inventory.gather_plugins()` returns every registered
plugin grouped by family - useful for tooling, shell completion, and
the `python app.py --list-plugins` CLI. Library families
self-register at module import; app-only families are injected via
`vtsearch.seam_wiring.register_app_plugin_families()` so the inventory module
stays free of cross-tier imports. See [`vtscore/plugins/inventory.py`](../../plugins/inventory.py)
and the [plugins package doc](../packages/plugins.md#inventory) for
the public API.
