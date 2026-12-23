# Settings files

What goes in VTSearch's two settings files, key by key. Both live in the data
directory; where that is, and which of its files to back up, is in
[DEPLOYMENT.md § Data directory layout](DEPLOYMENT.md#data-directory-layout).

Settings live in **two tiers, in two different files**. Editing the wrong one
is the most common settings mistake on a fresh deployment, so start here:

| Tier | File | Holds | Model |
|------|------|-------|-------|
| **Server** | `data/settings.json` | Deployment-wide infrastructure and operator locks. Loaded once at startup, before any user logs in. | `ServerSettings` (`vtsearch/settings/models.py`) |
| **Per-user** | `<user data dir>/user_settings.json` | Every user preference — theme, volume, autopilot, AutoFind, panel layout, browse prefs. Resolved per request from the logged-in user. | `UserSettings` (same module) |

The per-user file lives at `data/user_settings.json` in a single-user
deployment and at `data/<username>/user_settings.json` under a multi-user login
provider. Both files are auto-created on first use and auto-saved on every
change. Both models accept extra keys, so an unrecognised key is preserved
rather than dropped.

A key the model *does* know but whose value it rejects — a hand-edit out of
range, or a value written before the field changed shape — is **ignored on
load**: the field reads as unset, so its default applies. Nothing is rewritten,
so the file keeps whatever you put in it; fix the value and it takes effect on
the next start. VTSearch does not migrate old settings shapes forward.

**If you are changing a user preference, edit `user_settings.json`, not
`settings.json`.** A `theme` or `autopilot_enabled` key placed in
`data/settings.json` is simply ignored. The one deliberate exception is the
CLI-facing AutoFind keys (`autofind_detectors`, `autofind_exporter`,
`autofind_exporter_field_values`, `autofind_cli_delete_dataset`): for the
built-in `default` user only, a read
that misses in `user_settings.json` falls through to `data/settings.json`, which
is what lets the CLI's `--settings` flat file and single-user deployments keep
working.

**Only the operator sets the server tier.** No user's own write reaches it:
`PUT /api/settings` drops server-tier keys, and a settings import or a
settings-source sync skips them, so a file a user imports can neither repoint
the storage directories nor lift an operator lock. Change these keys here, or
through their CLI flag or environment variable.

## Server tier — `data/settings.json`

```json
{
  "saved_datasets_dir": "data/saved_datasets",
  "detectors_dir": "data/detectors",
  "max_concurrent_dataset_downloads": 4,
  "max_concurrent_dataset_embeddings": 2,
  "hidden_plugins": {},
  "dataset_max_age_days": null,
  "support_email": "ops@example.org",
  "docs_links": [
    {"label": "Acme plugin guide", "url": "https://docs.example.org/acme-plugin"},
    {"label": "Lab data policy", "url": "/wiki/data-policy"}
  ],
  "blur_rules": [
    {"field": "Porn", "op": ">=", "value": 0.8},
    {"field": "Gore", "op": "truthy"},
    {"field": "Rating", "op": "in", "value": ["R", "X"]}
  ],
  "semantic_only": false,
  "autopilot_only": false,
  "solo_media_type": null,
  "projection_n_neighbors": 15,
  "projection_min_dist": 0.1,
  "projection_compress": "off",
  "browse_signpost_vocab": {},
  "browse_labeler": "keyphrase",
  "browse_llm_provider": "openai",
  "browse_llm_model": "",
  "browse_llm_base_url": "",
  "default_settings_source": null,
  "default_labelset_source": null,
  "detector_sharing_source": null,
  "labelset_source_push_interval_seconds": 60,
  "enable_metrics": true
}
```

- `saved_datasets_dir`, `detectors_dir`: infrastructure directories
  (overridable here for custom data layouts; the Settings dialog shows them
  read-only).
- `max_concurrent_dataset_downloads` / `max_concurrent_dataset_embeddings`:
  concurrency gates for dataset loading. The download gate covers the
  bandwidth/disk-bound import phase; the embed gate covers CPU/GPU-bound
  embedding plus post-load clipping, dedup, and coverage-atlas construction.
  Unset, they autodetect from hardware on every start, as described under
  [Dataset-ingest concurrency](DEPLOYMENT.md#dataset-ingest-concurrency); the autodetected
  value is **not** persisted. An explicit value here (clamped to `[1, 16]`)
  wins over both the autodetect and the env vars. Changes take effect on
  queued and future loads (running tasks are never preempted).
- `hidden_plugins`, `dataset_max_age_days`, `support_email`, `semantic_only`,
  `solo_media_type`: the persisted half of the operator restrictions whose
  flags are described in [CLI.md § Web server modes](CLI.md#web-server-modes)
  (`--hide-plugin`, `--dataset-max-age-days`, `--support-email`,
  `--semantic-only`, `--solo-media-type`). `hidden_plugins` maps a plugin
  family (`"converters"`, `"embedders"`, … as `--list-plugins` prints them) to
  a list of names and is *unioned* with the flag/env hides;
  `dataset_max_age_days: null` (the default) means datasets never expire;
  the same age-off applies to a detector's cached label vectors, never to the
  detector itself;
  `support_email` defaults to the built-in project address. For the others a
  flag or env var overrides the persisted value for the process lifetime
  (`semantic_only` can only be switched *on* that way). None of them is
  editable through `PUT /api/settings`; `GET /api/settings` reports the
  effective values.
- `docs_links`: this deployment's own documentation, for when you add plugins
  or extensions users need to read up on. An ordered list of
  `{"label": ..., "url": ...}` objects; the Help modal lists them, in this
  order, under **Docs for this server** at the bottom of every tab, and each
  opens in a new browser tab. `url` must be an absolute `http://` / `https://`
  URL or a root-relative `/path` on the VTSearch host; an entry whose URL is
  anything else, or whose `label` is blank, is dropped, and the startup log
  prints an `Ignoring docs_links entry …` line for each one (a good entry is
  listed on a `Help-modal docs: …` line). Empty (the default) shows nothing.
  Settings-file only (there is no flag or env var); surfaced read-only at
  `GET /api/settings`, not editable via `PUT`. Read at startup, so restart
  after editing it.
- `blur_rules`: which metadata fields from your ingest service mark an image as
  sensitive. An image whose `custom_metadata` matches **any** rule starts
  blurred. Each rule is `{"field": ..., "op": ..., "value": ...}`:
  - `op` is one of `truthy` (takes no `value`), `==`, `!=` (a string, number
    or boolean), `>`, `>=`, `<`, `<=` (a number), or `in` (a non-empty list of
    strings, numbers or booleans).
  - `field` matches a metadata key case-insensitively, after trimming
    whitespace and any trailing colon, so a rule on `porn` catches an ingest
    field named `"Porn:"`.
  - Values are read leniently. A threshold reads the string `"0.93"` as a
    number. `truthy` reads `"false"`, `"no"`, `"off"`, `"none"`, `"null"`, a
    string spelling zero, the empty string, `0`, `false`, `null` and an empty
    list as false, and anything else as true. `==`, `!=` and `in` compare
    strings case-insensitively, and read a value the rule's way (`"5"` equals
    `5`; `"yes"` equals `true`).
  - A missing field, or a value the rule cannot compare (a word against a
    threshold, a list against `==`), does not match under any operator, `!=`
    included.

  A malformed rule (unknown `op`, missing or wrong-typed `value`, blank
  `field`) is dropped, and the startup log prints an
  `Ignoring blur_rules entry … : <why>` line for it; the good rules beside it
  are kept and listed on a `Blur rules: …` line. Empty (the default) blurs
  nothing. The rules are applied to each image's raw ingest metadata when
  asked, never stored on it, so a changed rule re-decides every image.
  Settings-file only (there is no flag or env var); shown read-only on the
  Settings dialog's **Server** tab and at `GET /api/settings`, not editable
  via `PUT`. Read at startup, so restart after editing it. Worked examples,
  what happens to the images users have overruled, and why this is no access
  control: [Blurring sensitive images](DEPLOYMENT.md#blurring-sensitive-images).
- `semantic_only`: locks the deployment to Semantic embedders, hiding the
  prototype Patch Semantic and Structural types from every picker and rejecting
  them at the dataset-load / detector-create routes. Also settable with
  `--semantic-only` / `VTSEARCH_SEMANTIC_ONLY`.
- `autopilot_only`: keeps **Train** and **Tune** on their Autopilot tabs. Train
  loses its Manual tab and Tune its Review tab, and neither view shows a tab
  bar, so users only see the guided flow. Train starts in Autopilot whatever a
  user's own `autopilot_enabled` preference says. With Tune's Review tab gone,
  its Browse / To Dataset / Export actions for unverified matches are gone too.
  Autopilot needs a first sort to start from, and on a dataset that can't search by
  text that has to be an example item, which the New Detector dialog
  requires. A detector that reaches Train without one (opened on such a
  dataset with only a text description and too few labels to train) shows a
  note instead of the Autopilot panel. A UI simplification, not a permission
  boundary. Also settable with `--autopilot-only` / `VTSEARCH_AUTOPILOT_ONLY`.
- `solo_media_type`: narrows the whole instance to one media type. The importer
  and new-detector flows hide their media-type pickers and lock to it, the
  converter picker filters to converters that output it, media-type steps
  in tabbed UIs are skipped, and fields that could only name it (Find Results,
  the metadata panes, the Dashboard's Type columns) are hidden. `null` shows
  everything. Users cannot change it;
  also settable with `--solo-media-type` / `VTSEARCH_SOLO_MEDIA_TYPE`, either of
  which wins for the process lifetime.
- `projection_n_neighbors`, `projection_min_dist`: UMAP knobs for the VTSBrowse
  map. The persisted projection is keyed on these, so changing one forces a
  recompute rather than serving a layout fit under the old params. Clamped to
  `[2, 200]` and `[0.0, 0.99]`.
- `projection_compress`: Browse "Compress", one of `"off"` (the default),
  `"mostly"` or `"fully"`. When on, each map is snapped onto a grid after the
  UMAP fit, one item per bin, by
  [ShuffleSnap](https://arxiv.org/abs/2612.06808), and each item lands in the
  free cell nearest where UMAP put it, so the map's large-scale arrangement
  survives. `"fully"` packs a solid rectangle with exactly one cell per item:
  the map fills its frame edge to edge, items shift up to a few cells, and
  clusters that UMAP kept apart end up touching. `"mostly"` gives the grid 40%
  more cells than items and leaves the spare ones empty where UMAP had space,
  so thin seams stay between clusters and items move less. Any other value is
  ignored and reads as `"off"`. Keyed into the persisted projection like the
  UMAP knobs, so a map saved under another level is refit when its dataset is
  next loaded. A map already open in a running
  server keeps its layout until then. Server-tier, so the Settings dialog shows
  it read-only (Server tab).
- `browse_signpost_vocab`: per-media-type zero-shot tag vocabulary used to name
  map regions in Tags mode, replacing the built-in AudioSet-527 list — the hook
  for a domain-specific taxonomy (bird species, machine faults, product
  categories). An `image` entry is stored but unused: image maps carry no
  signposts (#5741). Server-tier and read-only over the API,
  since every user of an instance should read the same region names. Normalized
  on write (trimmed, de-duplicated, capped at 2000 terms); a media type with an
  empty or absent list falls back to the shipped vocabulary. Takes effect on the
  next projection build / Re-project, since signpost texts are cached.
- `browse_labeler`: what names the Browse map's regions (#5797). `"keyphrase"`
  (the default) builds each name from the words its region's items share,
  with no model call. `"llm"` asks a language model instead, set up by the
  three `browse_llm_*` keys below, with an English-only, six-words-or-fewer
  prompt; names read more like a person wrote them. Any other value reads as
  `"keyphrase"`. The LLM falls back to keyphrases without failing the build:
  when it is not set up (no model, no client package, no key for a hosted
  endpoint), when it does not answer the connection check, or when it fails
  four calls in a row during the fit. The map's meta reports which labeler
  named it (`labeler`) and which ones this server can use now
  (`available_labelers`). Names are saved with the namer that wrote them, so
  changing this key, the provider or the model relabels each map once, in the
  background, the next time it is opened; a map that fell back is tried with
  the LLM again after a restart. Server-tier, so the Settings dialog shows it
  read-only (Server tab).
- `browse_llm_provider`: the client `"llm"` uses: `"openai"` (any
  OpenAI-compatible endpoint, including vLLM, LM Studio and llama.cpp's
  server, through the `openai` package), `"ollama"` (an Ollama server, needs
  the `ollama` package) or `"huggingface"` (a local model run in-process,
  needs `transformers`; slow without a GPU). Default `"openai"`.
- `browse_llm_model`: the model name the provider knows, e.g.
  `"gpt-4o-mini"` or `"llama3.1:8b"`. Empty (the default) leaves the LLM
  unconfigured, so `"llm"` names with keyphrases.
- `browse_llm_base_url`: the endpoint, for `"openai"` (e.g.
  `"http://localhost:8000/v1"`) or `"ollama"` (e.g.
  `"http://localhost:11434"`). Empty means the provider's own default
  (OpenAI's hosted API, or Ollama on localhost). Not published over the API,
  since an internal host name is the operator's business. The API key is not
  a setting at all: put it in the `VTSEARCH_LLM_API_KEY` environment variable
  (the `"openai"` provider also reads `OPENAI_API_KEY`). A self-hosted
  endpoint with a `browse_llm_base_url` needs no key.
- `default_settings_source`: deployment-wide default for settings sync, same
  `{"source_name": ..., "field_values": ...}` shape as the per-user
  `settings_source`. A user with no explicit source of their own inherits this;
  a user whose `settings_source` is `{"source_name": "none"}` explicitly opts
  out. Template the `field_values` (e.g.
  `{"filepath": "data/user-settings/{username}.json"}`) to personalise it per
  user.
- `default_labelset_source`: auto-export every detector's labels (#4913). Same
  `{"source_name": ..., "field_values": ...}` shape as a detector's own
  labelset-source binding; every detector without one keeps its whole
  labelset synced to this source as it is labelled, and pulls it back (merging)
  when it loads. That makes the source the copy that survives losing this
  server: re-create a detector under the same name and loading it restores its
  labels. Each **non-empty** value in `field_values` is fixed - users never see
  or change it - and the New Detector form asks for the source's other fields,
  storing them on the detector (the Dashboard's **Auto-export…** action edits
  them later, and flags a detector still missing one). For example, to keep
  one JSON file per detector on a mounted backup volume, with nothing for
  users to fill in:
  `{"source_name": "server_json_file", "field_values": {"filepath": "/mnt/backup/vtsearch/{detector_name}.labels.json"}}`.
  In a multi-user deployment a `server_path` value is confined to the
  detector creator's data directory, like every server path a user supplies.
  `null` (the default) auto-exports nothing.
- `detector_sharing_source`: the labelset source detectors are shared through
  ([ARCHITECTURE.md](ARCHITECTURE.md#detector-sharing); what users see is
  [Share a detector](user/howto/share-a-detector.md)). Same `{"source_name": ..., "field_values":
  ...}` shape as `default_labelset_source`, with the same fixed-values rule: each
  **non-empty** value in `field_values` is fixed by the admin - typically the
  sharing service's connection values - and laid into every detector's sharing
  binding, never sent to a browser. The source must implement sharing (its
  `supports_sharing` is true); an unknown name, or a source that cannot share,
  leaves sharing off and logs a warning once. `null` (the default) is off:
  sharing is a deployment-level integration with its own service, so it is
  switched on here and never by installing a source that can share. The
  built-in `shared_folder` source shares through a directory, for tests and
  local development:
  `{"source_name": "shared_folder", "field_values": {"folder": "/srv/vtsearch/shared-detectors"}}`.
  Its `folder` is a server path, so under a multi-user login provider it is
  confined to each user's own data directory and cannot be shared between
  users; use it single-user.
- `labelset_source_push_interval_seconds`: the shortest gap between two pushes
  of one detector's labels to its labelset source (default 60). Pushes for one
  detector never overlap, and changes made meanwhile ride the next push, so a
  slow target or a burst of votes costs one write per window; pending pushes
  are flushed on a normal shutdown. `0` pushes as soon as the previous push
  lands. Clamped to `[0, 86400]`.
- `enable_metrics`: whether the server records usage metrics (default `true`):
  the views people open, the datasets they import and results they export, the
  settings they change and the tagged controls they click, appended to
  `data/metrics/events-YYYY-MM.jsonl`. `false` records nothing, and the SPA
  stops sending once the server says so. Settings-file only (there is no flag or
  env var); surfaced read-only at `GET /api/settings` and on the Settings
  dialog's Server tab. What a line holds is in
  [DEPLOYMENT.md § Usage metrics](DEPLOYMENT.md#usage-metrics).

## Per-user tier — `user_settings.json`

An abridged example; the full field list is `UserSettings` in
`vtsearch/settings/models.py`.

```json
{
  "volume": 1.0,
  "beta": 1.0,
  "theme": "system",
  "enrich_descriptions": false,
  "calibrate_count": 2,
  "calibration_fraction": null,
  "audio_playing": true,
  "show_animations": "show",
  "show_usage_bars": "default",
  "show_metadata": false,
  "hide_all_hints": false,
  "hidden_hints": [],
  "used_features": [],
  "enable_achievements": true,
  "autopilot_enabled": true,
  "hide_left_panel": true,
  "hide_right_panel": true,
  "face_compare": true,
  "face_even_out": {
    "exposure": true,
    "contrast": true,
    "white_balance": true,
    "greyscale_either": true,
    "greyscale_both": false,
    "turn_matched": true
  },
  "autopilot_top_greens": 3,
  "autopilot_hard_reds": 4,
  "autopilot_resort_interval": 10,
  "autopilot_goal_diversity": 0,
  "autofind_detectors": [],
  "autofind_exporter": "",
  "autofind_exporter_field_values": {},
  "autofind_on_import": true,
  "autofind_cli_delete_dataset": false,
  "autofind_export_enabled": true,
  "import_alerts_enabled": true,
  "focus_mode_left": {},
  "focus_mode_right": {},
  "grid_icon_size_left": {},
  "grid_icon_size_right": {},
  "panel_pct_left": {},
  "panel_pct_right": {},
  "browse_graphics": "auto",
  "browse_panel_width": 360,
  "browse_colormap": {},
  "browse_icon_size": {},
  "import_defaults_by_media_type": {},
  "recent_sessions": []
}
```

- `autopilot_goal_diversity`: how many Coverage Atlas regions Autopilot's
  **Explore Diversity** step asks your votes to cover before Done. `0` (the
  default) skips the step, so Done waits on the Smart and Stable
  lights alone; any positive goal (e.g. `40`) turns it on. Skipping it stopped sessions about 20 votes sooner with the same
  F-beta on faces and slightly less on COCO
  ([report](experiments/2026-10-30-skip-diversity-5473/REPORT.md)); what it is
  worth depends on the embedder and the data. Clamped to ≥ 0.
- `theme`: `"system"` (the default — follows the OS `prefers-color-scheme`),
  `"dark"`, `"light"`, or `"highviz"`.
- `autofind_detectors`: detector names to run on each web import, from a
  dataset's **Run AutoFind**, during `/api/auto-detect`, and in the CLI
  `--autodetect` flow, each mapping to a JSON file under `data/detectors/`.
  Every user curates their own list on the Dashboard's AutoFind detector tab
  (`PUT /api/detectors/registry/<id>/autofind`). `autofind_exporter` names the
  results exporter run afterwards (`""` = no auto-export; the CLI then falls
  back to the `gui` exporter), and `autofind_exporter_field_values` keeps each
  exporter's configuration around when the picker switches between them.
  `autofind_cli_delete_dataset` (default `false`) makes a CLI `--autodetect`
  run delete the dataset it imported once its detectors have run (see
  [`docs/CLI.md`](CLI.md#saving-the-dataset-to-the-dashboard---tempimport)).
  These four read through to `data/settings.json` for the `default` user.
  `autofind_on_import` (default `true`) is whether a web import runs them: the
  Add Dataset dialog's **Run AutoFind** checkbox starts from it and each import
  writes it back. `autofind_export_enabled` (default `true`) is whether a web
  AutoFind sends its results to `autofind_exporter`; `false` pauses the export
  without forgetting the exporter or its configuration.
- `import_alerts_enabled` (default `true`): whether the user wants to be
  alerted when an import they started finishes. It reaches the
  `--on-dataset-imported` hooks as `DatasetImported.notify`; a hook that emails
  should skip the user when it is `false` (see
  [EXTENDING.md § Dataset-Import Hooks](EXTENDING.md#dataset-import-hooks)).
  Settings › Import offers it only when hooks are configured.
- `grid_icon_size_*`, `focus_mode_*`, `panel_pct_*`, and the `browse_*` maps:
  per-media-type UI preferences, keyed by media-type id, so a user can tune
  audio and image datasets independently. Empty entries fall back to the
  frontend's per-type default.
- `import_defaults_by_media_type`: the embedder, clipper (+ params),
  converter rows, cleanup gates and ingest toggles (`build_projection`,
  `merge_near_duplicates`, each present only when on) to auto-fill into the
  Add Dataset advanced panel for each output media type, plus
  `multi_dataset`: the kinds (media type ids, e.g. `["image", "face"]`) that
  open the dialog in Multi-Dataset mode, filed under the type the import
  started from (a demo's own type, or the importer's media type). Set from
  Settings → Import, or by the **Save as default** offer after an import (the
  only way to save the cleanup gates or a `multi_dataset` list; Settings can
  only clear the latter).
- `settings_source` (not shown; excluded from the defaults endpoint): opt-in
  bidirectional sync. Set it to a plugin name + field values to auto-export
  every settings change and auto-import on the user's first settings access
  (again whenever the source changes). See `vtsearch/settings_io/sources/`.
