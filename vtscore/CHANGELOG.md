# Changelog - `vtscore`

All notable changes to the `vtscore` library are documented here. The
project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`vtscore` versions are tracked manually in `vtscore/__init__.py` and move
only when a release is cut - there is no auto-bump on commit. (The companion
[`vtsearch`](../README.md) application uses a git-derived timestamp version
instead, since every commit on `dev` is effectively a new app release.)

## [Unreleased]

### Added

- **`vtscore.projection.cluster_tree`: a dataset as a tree of groups** (issue #5850). `fit_cluster_tree(matrix, ids,
  *, order=None, embedder="", random_state=None, on_heartbeat=None)` returns a `ClusterTree`: one permutation of the
  ids plus `ClusterNode`s that each own a contiguous slice of it, so a group's sub-groups and its Other always add up.
  A 5-D UMAP and Toponymy's layered clusterer find the groups, needing no text, and full-space neighbours decide who is
  in them. Without `toponymy` it raises `ClusteringUnavailable`. `vtscore.projection.cluster_service` keeps one per
  dataset: `cluster_tree_for`, `ensure_cluster_tree`, and `request_cluster_tree` for a view to poll.
  `fit_and_install_layout` now fits it after every layout, best-effort, which makes a Browse build longer but not the
  wait for its map. A whole dataset's is stored in the container (`container.append_cluster_tree` /
  `read_cluster_tree`, ids only). `DatasetContext.reset_derived_caches` gains the `clusters=True` family, and
  `similarity_order.stored_similarity_order` (the stored order, never a fit) is now public. All additive. See
  [`docs/packages/projection.md` § The tree of groups](docs/packages/projection.md#the-tree-of-groups).

- **Browse signposts can be named by an LLM** (issue #5797). New `vtscore.projection.signpost_namers` module:
  the `signpost_labeler` knob (`"keyphrase"`, the default, or `"llm"`) picks the namer, and
  `signpost_llm_provider` / `signpost_llm_model` / `signpost_llm_base_url` set up one of Toponymy's bundled
  namers (`OpenAINamer`, `OllamaNamer`, `HuggingFaceNamer`), all four new defaulted `CoreConfig` fields. The key
  comes from the `VTSEARCH_LLM_API_KEY` environment variable. `build_llm_for_fit()` returns a namer only when
  one is configured, installed and answers a connection check, and `guard_llm_namer()` raises the new
  `LlmNamerTripped` after four failed calls in a row, so `build_region_labels` (new keyword `llm_namer=`)
  refits with keyphrases instead of stalling: the order is llm → keyphrase → none and nothing raises.
  `_fit_topic_layers` gains a `namer_factory=` hook (type alias `signpost_build.NamerFactory`).
  `RegionLabelSet.labeler` names the namer that produced a set, `signpost_prep.labeler_signature` gains an
  optional `labeler=` and now starts with the namer (`keyphrase` or `llm:<provider>:<model>:v<n>`), so stored
  sets are relabelled once when the namer changes, and `signpost_serve.labeler_meta` feeds the projection meta's
  new `labeler` / `available_labelers` fields. Runtime dependencies `openai` (for `OpenAINamer`) and `httpx`
  (which Toponymy imports but no longer gets through `huggingface_hub` 2.x) are now declared. All additive:
  the default `"keyphrase"` names maps exactly as before. See
  [`docs/packages/projection.md` § Naming with an LLM](docs/packages/projection.md#naming-with-an-llm-and-falling-back).

- **`vtscore.projection.gridsnap`: compress a Browse layout onto a grid.** `snap_to_grid(coords, shape, *, room=1.0)`
  moves every item of an `(N, 2)` layout to its own cell of a grid with about `room · N` cells (exactly `N` at the
  default, a solid block), built in the geometry of the pyramid's `"square"` or `"hex"` bins, choosing the
  assignment that moves the items least. It is solved by [ShuffleSnap](https://arxiv.org/abs/2612.06808), a new
  runtime dependency (`shufflesnap~=0.6.0`, MIT, numpy-only; imported on first use). The Compress levels
  `"off"`, `"mostly"` and `"fully"` map to a room through `COMPRESS_ROOM` / `compress_room()`. `fit_projection`
  gains keyword-only `compress=` (a level name) and `grid_shape=`, `Projection` gains trailing `grid` and
  `grid_room` fields (the lattice a layout was snapped onto and its room, `None` otherwise) that persistence
  round-trips and the freshness guard checks, `ProjectionParams` gains a trailing `compress` field read from the
  new `CoreConfig.projection_compress` setting, and `build_pyramid` sizes the levels of a snapped layout with
  `grid_base_radius` so its bins line up with the grid. All additive: the new fields default to `"off"` and `None`,
  positional constructions of `Projection` and `ProjectionParams` keep their meaning, and `compact_layout` is
  unchanged. See [`docs/packages/projection.md` § Compress](docs/packages/projection.md#compress-snap-onto-a-grid).

- **`"plugin_path"` field type and `PluginBase.get_field_listing()`** (issue #5834). A `PluginField` of type
  `"plugin_path"` holds a path into a tree only the plugin can list (an API's folders, a bucket), and the host
  renders a browser for it by calling `get_field_listing(field_key, path, current_values)` one folder at a time.
  The hook returns a `PathListing` of `PathEntry` directories and files, or a mapping of the same shape, with paths
  `/`-separated and relative to the root `""`; `vtscore.plugins.browse.normalize_path_listing` coerces either into
  the wire shape. `PluginField` gains `pick: "file" | "folder"` (default `"file"`), which `to_dict()` now emits.
  The value is opaque to the framework: `normalize_field_values` strips and defaults it like `"text"` but never
  confines it, so a plugin that maps it onto a filesystem must confine it itself. All of this is additive: the
  default `get_field_listing` raises `NotImplementedError`, like `get_field_options`, and no existing plugin
  changes behaviour. See [`docs/packages/plugins.md` § Plugin-served path fields](docs/packages/plugins.md#plugin-served-path-fields).

- **`vtscore.media.image.display`** (issue #5771). `browser_display_bytes(data)` returns a lossless PNG stand-in,
  `(png_bytes, "image/png")`, for an image in a format browsers cannot draw (TIFF, Netpbm, JPEG 2000, …): the
  first frame, upright, within `MAX_DECODE_PIXELS`. It returns `None` for the formats in `BROWSER_FORMATS` and for
  bytes Pillow cannot read either, which the caller serves as they are. `to_eight_bit(img)` scales a 16-bit integer
  image (`I;16*`, `I`) to 8-bit `L` instead of letting `convert` clip it; `make_image_thumbnail` now applies it,
  so a 16-bit image's thumbnail is no longer white.

- **Signpost texts computed after a dataset is saved persist with it** (issue #5806). A new
  `signpost_texts.json` container entry (`container.append_signpost_texts` / `read_signpost_texts`) holds the
  per-media signpost text fields of a dataset, keyed by media id with each item's `md5`, and `read_container` folds
  it into the medias it returns: a record replaces all three fields of its media, and a record for an id the pickle
  lacks, or whose `md5` differs, is skipped. `ensure_signpost_texts` takes a keyword-only `on_stamped` callback,
  called once with the ids whose texts it computed, and `signpost_prep` uses it to write the entry whenever a lazy
  Browse build, a Find→Browse subset build or a relabel of a registered dataset computes texts. Until now those
  texts lasted only as long as the process, so the next one ran the tag or caption models over the same items
  again. The entry is deflated, and container edits in one process are now serialised by a lock.
- **The image media type claims TIFF** (issue #5771). `ImageMediaType.file_extensions` adds `*.tif` and `*.tiff`, so
  folder imports, `get_by_extension` and the converters' source scans take TIFF files as images, and
  `media_response` serves them as `image/tiff`.

### Changed

- **The folder-scan glob helpers ignore case** (issue #5782). `rglob_follow_symlinks`, `glob_top_level` and their
  `iter_*` forms in `vtscore.security.path_validation` now match *pattern* regardless of case on every platform, so
  `"*.jpg"` finds `PHOTO.JPG`. They used `fnmatch.fnmatch`, which is case-sensitive on POSIX and not on Windows,
  and folder imports, converter source scans, PDF expansion and `find_archives` silently skipped files with an
  upper-case extension. A new keyword-only `case_sensitive=True` gives an exact-case match on every platform, which
  is the old POSIX behaviour. The folder loader drops a media type's `file_extensions` entries that repeat an
  earlier one ignoring case, and the converter source scan lists each file once, so a type that listed both
  `*.jpg` and `*.JPG` to work around the old scan does not import a file twice. `get_by_extension` now also
  lowercases the type's globs, so a type listing `*.XYZ` is found for `.xyz`.

- **Labelset passes read and write the detector label-vector cache** (issue #5763).
  `populate_label_embeddings` and `populate_label_local_features` now read a label's training vector, score-row
  stack and local features from `vtscore.detectors.label_vector_cache` after the scored and other loaded datasets
  miss it and before its origin is fetched and embedded, and write back every part they resolve that the cache does
  not already hold. A completed pass prunes the entries of elements no longer in the labelset. The cache is
  addressed by the new `DetectorContext.label_cache_id` (a keyword argument, default `""`), never by `detector_id`;
  a context without one, as every context built before this change is, neither reads nor writes, so the eval
  harness sees no change. A new cache's age-off comes from `get_setting("dataset_max_age_days")`. The new
  `vtscore.detectors.labelset_vector_cache` holds one pass's view of the cache (`LabelVectorDiskCache`) and the
  helpers that find a registry id for it (`cache_id_for_registry_id`, `cache_id_for_detector_name`) and count
  cached labels (`cached_vector_element_ids`). The private resolvers take an optional `disk=`; without it they
  behave as before. `resolve_or_train_detector` and the CLI's autodetect now use the cache for a registered
  detector.

- **The labelset tier borrows label vectors from every loaded dataset** (issue #5761).
  `populate_label_embeddings` and `populate_label_local_features` now look a label up in the other loaded datasets
  (`vtscore.state.list_loaded_dataset_ids`) after it misses the `snap` they are given and before its origin is
  fetched and embedded. A vector is borrowed only from `media["embeddings"][<keying embedder>]`, and a `patch_grid`
  or `local_features` only from a media whose patch or structural slot is that embedder, so two embedders of one
  type never lend to each other. A detector whose registry entry lists `trained_on` datasets tries those first.
  The new `vtscore.detectors.labelset_borrow.LoadedDatasetBorrow` holds one pass's view of the loaded datasets,
  and the private resolvers it plugs into take an optional `borrow=`; without it they behave as before. A caller
  with no dataset contexts registered (the eval harness) sees no change.

- **Image signposts are switched off** (issue #5741). `vtscore.projection.signpost_texts.provider_for("image")` now
  answers `None`, outranking the registered image providers, a `register_signpost_text_provider("image", …)` or
  `register_signpost_captioner("image", …)` call, the `signpost_captioner` opt-in and a custom `signpost_vocab`
  list. The new `signposts_enabled(media_type)` says which types may be lettered at all, and
  `signpost_serve.label_set_for` serves no set over an image layout, whether built earlier, persisted in the
  container or derived from category paths. A projection build over a media type with no signpost text provider
  now reports two phases rather than three (`BUILD_STEPS` stays 3, the most a build walks). The `image` media
  type's `synthetic_world_image` demo is removed; `vtscore.media._toponymy_demo` stays for the audio one.

- **A folder's PDFs become pages through `document2image` only** (issue #5680). The `server_folder` importer and
  the archive loader (`iter_archive_chunks_deferred`, `load_archive_into`) no longer call
  `vtscore.datasets.pdf.load_pdf_images_into` beside their converter rows, which gave every page twice when a
  request named the `document` → `document2image` row. A request with no `source_specs` and an `image` output
  still renders the folder's PDFs, now through that converter: a page is named `doc.pdf→doc_page_1.png` (was
  `doc.pdf-1`) and its origin is the `converter` recipe (was `{"importer": "pdf"}`, which resolved to the whole
  PDF). A request that names its own rows gets those rows and nothing more, so an explicit image-only row no
  longer picks up PDFs. The archive loader takes the document row from its caller's `specs`.
  `load_pdf_images_into` itself is unchanged and stays for library callers.

- **A clipper-chain converter step returns storable media** (issue #5680). `apply_chain_to_clips` now fills
  `file_size`, `md5`, `embeddings`, `embedder`, `category` and `duration` on a converter step's outputs and
  carries the source's `category` and `media_path` over; before, a chain ending in a converter could not be
  saved (`KeyError: 'file_size'`). `_apply_clipper` takes `embed=False` to leave the clips for the caller's
  embed stage.

- **`download_ucsf_documents` raises when nothing was downloaded** (issue #5680): a `RuntimeError` naming the
  first failed index query and the first failed PDF (with its HTTP status), where it used to return an empty
  folder. A category that comes up short is still tolerated.

- **`UCSF_IDL_DOWNLOAD_URL` is the library's S3 bucket** (issue #5681):
  `https://ucsf-idl-dataset.s3.us-east-1.amazonaws.com`, where it was `https://download.industrydocuments.ucsf.edu`,
  which refused downloads with a CloudFront 403 and which the library's own viewer no longer uses. The `<a>/<b>/<c>/<d>/<id>/<id>.pdf` path under it is unchanged, so
  `download_ucsf_documents` fetches the same documents; `UCSF_IDL_API_URL` is unchanged.

- **`positives_browse` previews the unit, not its source file**: a positive a converter made is served and
  embedded from the output its recipe rebuilds (`resolve_unit_payload`), where the PDF's own bytes were handed
  over as an image.

- **`image2face` keeps each face's five landmarks on its crop** (issue #5644). A converter output may now carry
  the top-level `face_landmarks`: five `[x, y]` points (left eye, right eye, nose tip, left and right mouth
  corners) as fractions of the output image as stored, named by the new
  `vtscore.media.provenance.FACE_LANDMARKS_FIELD` (`N_FACE_LANDMARKS` is 5). `image2face` sets it on every crop
  whose detection had usable landmarks, measured after the `align` turn by the new
  `vtscore.converters.image2face.crop_landmarks(det, align)`, and leaves it off otherwise. A point is not clamped,
  so one may lie outside `[0, 1]`. The folder and demo conversion path carries it, and
  `export_dataset_to_file` / `load_dataset_from_pickle` persist it beside `source_box`. Read it through the new
  `provenance.face_landmarks_of(media)`, which returns fresh float lists or `None` for a missing or malformed
  value. Face datasets built before keep loading and lack the field until re-imported.

- **`vtscore.media.face.face_ball.face_ball_path()` resolves beside the face pipeline config in use** (issue
  #5621): `FACE_BALL_NAME` (`face_ball.json`) in the directory of the new
  `vtscore.media.face.imagekit_bridge.config_path()`, which is the file `IMAGEKIT_FACE_CONFIG` names, else
  `default_config_path()`. With the variable unset nothing moves (`FACE_BALL_RELPATH`, `face_ball.json` in the
  `imagekit` directory under the models folder, is still the default place); with it set, the entries are read
  beside the named config instead of the models folder's `imagekit` directory. `write_entry`'s default target
  and `uncalibrated_detail`'s wording follow.

- **A typed-query detector hands over to the trained head at the label quota** (issue #5556).
  `vtscore.detectors.label_quota.QUERY_HOLD_LABELS` is `0` (was `30`, #4736), so `query_holds` is false at the
  app's count and `served_quota`'s `hold_owed` is `0`. `query_holds`' `hold` keyword now defaults to `None`, which
  reads `QUERY_HOLD_LABELS` at call time. `simulate_voting_iterations`' `query_hold` default follows (`0`);
  `query_hold=30` is the arm before.

- **Smart and Stable can read fewer than 5 Goods after a dry run** (issue #5477). New in
  `vtscore.detectors.stability`: `HARD_DRY_RUN` (16), `HardDryRun` (the run of votes past the opening with no
  Good, latched) and `goods_minimum`. `stable_status_from_entries`, `rising_status_from_scores` and
  `smart_status_from_costs` take a `min_good` keyword (default `MIN_PER_CLASS`), and `compute_labeling_status`
  takes `vote_provenance`, from which `labeling_progress.hard_ran_dry` reads the run. `AutopilotFlow` takes
  `min_good` and `hard_dry_run` (default `HARD_DRY_RUN`), and so does `simulate_voting_iterations`, where
  `hard_dry_run=0` is the default arm before #5477.

- **The Span light's default goal is 0** (issue #5473). `autopilot_flow.SPAN_GREEN_DEFAULT` is 0, the app's new
  `autopilot_goal_diversity` default: `span_status` reads green at a goal of 0, and `AutopilotFlow` (and so
  `simulate_voting_iterations`'s default arm) never enters `new`. The new `SPAN_GREEN_ON` (40) is the goal with the
  Diversity step on, and `span_green=SPAN_GREEN_ON` restores the earlier default arm.

- **The loose top-level modules moved into packages** (issue #5398). `vtscore.io` is now
  `vtscore.utils.io`, `vtscore.gpu_backends` is `vtscore.config.gpu_backends`, `vtscore.single_instance` is
  `vtscore.concurrency.single_instance`, and the two host-seam modules form the new `vtscore.host` package:
  `vtscore.host_seams` is `vtscore.host.seams` and `vtscore.achievements_hooks` is
  `vtscore.host.achievements`. Every old name still imports, as a deprecated alias that warns and hands back
  the moved module itself (as `vtscore.cli_pipeline` does), so a recorder registered or a stub patched
  through either name is the one the library uses. `cuml_enabled`, `umap_fit_transform` and
  `kmeans_fit_predict` are also re-exported from `vtscore.config`, which stays numpy-free: the two fits
  import numpy when called. A test that stubs `cuml_enabled` for the fits patches
  `vtscore.config.gpu_backends`, and the cuML fallback warning logs under that name. See `packages/utils.md`,
  `config.md` and `concurrency.md`; the `packages/runtime-modules.md` page is gone.

- **`vtscore/media/`'s loose root modules moved into sub-packages** (issue #5401). The clipping
  machinery is now `vtscore.media.clipping` (`clipper`, `cleaner`, `clip_recipe`, `lazy_clip`), the
  torch helpers `vtscore.media.torch_utils` (`torch_ops`, `torch_setup`), and the structural pipeline
  the `vtscore.media.structural` package: its core keeps the `vtscore.media.structural` path, while
  `structural_geometry`, `structural_splg` and `structural_tiles` now sit inside it. The image
  embedders moved to `vtscore.media.image.embedders` (`embedder_siglip`, …, with their shared bases),
  and the image demo sources and categories to `vtscore.media.image.demo`. Embedder and clipper
  registry names are unchanged, and `MediaClipper` / `MediaCleaner` still import from `vtscore.media`.
  **The old public paths are deprecated, not removed:** `from vtscore.media.clipper import MediaClipper`,
  `import vtscore.media.image.embedder_siglip` and the rest still work through the `_MOVED_MODULES`
  table in `vtscore/media/__init__.py`, each emitting a `DeprecationWarning` that names the new path,
  and resolve to the very same module object. The alias is runtime-only, so a static type checker
  (pyright, mypy) reports an old path as unresolved: move the import. Embedder discovery now also
  scans a media type's `embedders/` sub-package, so the name `embedders` is reserved for that container. A flat
  `embedder_<name>.py` (or `embedder_<name>/` package) dropped straight into the media-type package is
  still discovered as before. See `packages/media.md`.

- **The load pipeline drops an item any of its embedders could not read** (issue #3798). In a multi-embedder load
  an item one embedder declined kept another's vector (or the one its importer shipped), passed the finalize
  stage's check for a primary vector, and was saved with a hole in one of the dataset's spaces, so
  `get_embedding_matrix` raised for that embedder on every load. `_embed_missing_stage` now empties such an item
  (keeping the reason its embedder recorded), and the finalize stage drops it with the rest. An embedder that
  produced no vector for any item is not counted as one of the dataset's spaces, and a vector the load never ran
  (one an importer shipped for a few items) marks nobody incomplete. `embed_missing` now returns the name of the
  embedder it resolved and ran, or `None`.

- **`vtscore.state.core` is split into sibling modules and kept as their re-export hub** (issue #5416).
  The two locks, the errors and the frozen containers moved to `vtscore.state.primitives`; the host hooks and
  the thread-local to `vtscore.state.resolution`; `DatasetContext` / `MediasDict` and `DetectorContext` to
  `vtscore.state.dataset_context` and `vtscore.state.detector_context`; the two registries and their
  request-missing sentinels to `vtscore.state.dataset_registry` and `vtscore.state.detector_registry`; the
  line helpers (`recut_detector_threshold`, `detector_balance_state`, `detector_acquisition_threshold`, …) to
  `vtscore.state.detector_lines`. Every public name still imports from `vtscore.state.core` (and
  `vtscore.state` re-exports what it did), so a caller that only imports needs no change. Two things do:
  - **The resolver hook globals moved, and `core` no longer carries them.** `register_request_context_predicate`
    / `register_dataset_context_resolver` / `register_detector_context_resolver` rebind
    `_request_context_predicate` / `_dataset_context_resolver` / `_detector_context_resolver` in
    `vtscore.state.resolution`. Code that read or assigned them as `vtscore.state.core._…` now gets an
    `AttributeError` rather than a copy that goes stale on the next `register_*`; read them from `resolution`.
    `_thread_local` and `_default_context_resolver` live there too.
  - **A `monkeypatch` of a `core` attribute applies only where the caller looks it up through `core`.**
    `recompute_detector_thresholds` now finds `recut_detector_threshold` in `vtscore.state.detector_lines`, so
    patch it there. The private helpers `_iter_slots`, `_empty_dataset_context`, `_contexts` and
    `_detector_contexts` are reachable only from their own modules; `_state_lock` and
    `_empty_detector_context` are still re-exported from `core`.

- **`vtscore.concurrency.progress` is split along its seams** (issue #5429). `ProgressTracker`,
  `CancelledError`, `PROGRESS_COMMON_EXTRAS` and the `sort_progress` / `eval_progress` / `find_progress`
  singletons now live in `vtscore.concurrency.progress_tracker`; `LoadingTasksTracker`, `CANCELLED_ERROR`,
  `DEFAULT_MAX_KEPT_FAILURES`, `ingest_eta_hidden` and the `loading_tasks` / `detector_loading_tasks` singletons
  in `vtscore.concurrency.loading_tracker`; `cancel_dataset_progress`, `cancel_dataset_task` and
  `CANCEL_ACK_GRACE_SECONDS` in `vtscore.concurrency.progress_cancel`. `vtscore.concurrency.progress` keeps the
  per-thread sink and the free-function API, and re-exports every one of those names as the same object, so
  imports from it are unchanged and its singletons are still the only ones. The private helpers (`_ETA_LADDER`,
  `_cancel_report`, `_CANCEL_POLL_SECONDS`, ...) moved with their code and are no longer reachable as
  `vtscore.concurrency.progress._name`; a test that patches one patches the module that defines it. The module
  no longer imports `time`, so a patch through `vtscore.concurrency.progress.time.monotonic` raises; patch
  `time.monotonic`, which is what that string reached. See `packages/concurrency.md`.

- **The labels line is four modules** (issue #5426). The 1,300-line `vtscore.training.thresholds.labels_line`
  is split along its layers: `class_model` (`ClassScoreModel`, `class_score_model`, the logit helpers and the
  prevalence range), `corpus_model` (the corpus fits, `corpus_posteriors`, `corpus_cut`, the parametric cut and
  the folds' scale transfer), `head_count` (the head's count line and the cues Autopilot reads beside the line:
  `STOP_LEVEL`, `weak_check_due`, `done_check_due`) and `labels_line` itself (`LabelsLine`, `fit_labels_line`).
  Every public name still imports from `labels_line` (its `__all__` now lists all of them) and from
  `vtscore.training.thresholds`, and behaves as before. Two things change for code that reaches further in:
  the private helpers (`_finite_unit`, `_norm_pdf`, `_excess_depth`, `_top_under`, ...) import from their new
  module only, and a knob swapped at run time must be swapped where it is read. `BAD_COMPONENT` is read in
  `corpus_model`, the `HEAD_COUNT_*` knobs in `head_count`, and `_BOUND_MARGIN` and `corpus_sigma_floor` in
  `labels_line`; setting `labels_line.HEAD_COUNT_BADS` now changes nothing. The eval harness's swaps
  (`vtscore.eval.live_threshold_rules`) do this already. See `packages/training.md`.

- **The calibration folds left `thresholds.conformal` for `thresholds.fold_orderings`** (issue #5428).
  The Train/Calibrate splits and the per-fold fits (`compute_fold_orderings`,
  `compute_grouped_fold_node_scores`, `nearest_holdout`, `CALIBRATION_SPLIT_SEED` and their private helpers)
  now live in `vtscore.training.thresholds.fold_orderings`; `conformal` keeps the quantile rule, the fold
  combiners and the fold cache. Every name still imports from `vtscore.training.thresholds`, and the public
  fold names still import from `vtscore.training.thresholds.conformal`. The private helpers (`_grouped_folds`,
  `_split_train_counts`, ...) and the module's `time` are no longer reachable as `conformal._name`: a stub for
  anything the fold code reads (its per-fold clock, the split sizing) patches `fold_orderings`, while a stub for
  `compute_fold_orderings` that should reach `calibration_folds` still patches `conformal`. Behaviour is
  unchanged.

- **`vtscore.cli` is a package, one module per stage** (issue #5397). The 3,800-line `vtscore.cli`
  module is now the `vtscore/cli/` package: `autodetect` (the four entry points), `run`, `sources`, `detectors`, `scoring`,
  `export`, `streaming`, `resumable`, `datasets`, `dry_run` and `labels`, with `cli_pipeline`,
  `cli_progress` and `cli_resume` moved in as `vtscore.cli.pipeline`, `.progress` and `.resume`. The
  public names - `autodetect_main`, `autodetect_importer_main`, `autodetect_main_chunked`,
  `autodetect_importer_main_chunked`, `import_labels_into_detector`,
  `import_labels_into_detector_from_file` and `DetectorNotFoundError` - still import from `vtscore.cli`
  and behave as before. The private helpers (`_SourceSpec`, `_run_source`, `_load_and_train_detectors`,
  ...) moved to their stage's module and are no longer reachable as `vtscore.cli._name`; a test that
  stubs one patches the module that calls it (the package docstring says which that is). See
  `packages/cli.md`.
- **`vtscore.training.thresholds.spot_check` is four modules** (issue #5425). The 1,446-line module
  keeps the ranking and the walk (`LineRanking`, `SpotCheck`). The balance's presets, the bands and the
  check's schedule (`balance_schedule`, `band_edges`, `check_shape`, `resolve_line_knobs`, the `CHECK_*` /
  `BALANCE_*` / `WALK_*` constants, ...) moved to `vtscore.training.thresholds.check_schedule`. The
  likely range (`likely_range`, `LikelyRange`, the hypergeometric and Clopper-Pearson bounds,
  `range_tail`) moved to `.ranges`, and the mixture's counts and the balance's state
  (`mixture_posterior`, `walk_positives`, `fbeta_count`, `balance_count`, `balance_state`,
  `BalanceState`, ...) to `.balance`. Every public name still imports from `thresholds.spot_check` and
  from `vtscore.training.thresholds`, as the same object. `spot_check.__all__` now also lists the eight
  public names it had left out (`LINE_DECIMALS`, `MIXTURE_MIN_STD_SHARE`, `acquisition_count`,
  `acquisition_threshold`, `aim_words`, `band_edges_fine`, `resolve_line_knobs`, `walk_positives`).
  The private `_mixture_is_sound` is reachable only from `.balance`. A test that stubs a moved name
  patches the module that defines it: patching `spot_check.mixture_posterior` no longer reaches
  `walk_positives`. See `packages/training.md`.

- **`vtscore.datasets.load_pipeline` is split into four modules along its seams** (issue #5422). The
  1,375-line module keeps the load entry points (`_run_importer_in_background`, `consume_chunks_into`,
  `auto_chunk_size`). The rest moved to three siblings: `load_workers` holds what every load flow shares (the
  download / embed concurrency gates and `_LoadGateController`, the task harness, the field parsers, the
  failure and terminal-state handling, the last-embedder persistence hook). `load_origin` holds the
  single-dataset load (`_run_origin_load_in_background`, `_finish_dataset_load`), and `load_staging` the
  combine flow's staging import. The public names `register_last_embedder_persistence_hook`, `clear_dataset`,
  `reset_load_gates_for_tests`, `consume_chunks_into`, `auto_chunk_size` and `STAGING_DIR` still import from
  `vtscore.datasets.load_pipeline` and behave as before. The private helpers now live in the module that
  owns them; import them from there, and a test that stubs one patches the module that calls it. The
  rebound globals `_download_gate`, `_embed_gate` and `_last_embedder_persistence_hook` are no longer
  attributes of `load_pipeline`: read them off `vtscore.datasets.load_workers`, which is where
  `reset_load_gates_for_tests` and `register_last_embedder_persistence_hook` rebind them. See
  `packages/datasets.md`.

- **The test sample's vocabulary is its own module, `vtscore.training.thresholds.line_test_types`** (issue
  #5427). The constants (`TEST_ALPHA`, `TEST_DRAWS`, `TEST_DRAW_SEED`, `JEFFREYS`, `MODEL_FLOOR`,
  `TEST_PROVENANCE`, the sides, phases and stop reasons, `FOUND_WORDS`), `LineBudgets` and `DEFAULT_BUDGETS`,
  `Band` and `line_bands`, `Estimate`, `EdgeEstimate`, `LineEstimates` and `found_words`, `PhaseReport` and
  `RoundAhead` moved there unchanged. `LineTest`, `line_phase` and the pool's knobs (`POOLED_WEIGHT`,
  `POOL_RADIUS`, `FIRST_PASS_BEFORE_BUDGET`, `pooled_weight`) stay in `line_test`, which re-exports every
  moved name, so `vtscore.training.thresholds.line_test.X` and `vtscore.training.thresholds.X` resolve as
  before, and a study that rebinds a pool knob still patches `line_test`. The one name lost is `band_edges`,
  which `line_test` only imported: take it from `vtscore.training.thresholds.check_schedule`. See
  `packages/training.md`.

- **`vtscore.detectors.labelset_training` is split along its seams** (issue #5423). The 1,400-line
  module keeps the two training entry points, `train_from_labelset` and `labelset_train_and_score`; its
  helpers move verbatim to four sibling modules, none of which reads back: `labelset_embeddings`
  (`populate_label_embeddings` and the label-embedding caches it fills, plus `ProgressCallback`),
  `labelset_matrix` (`build_xy_from_labelset`, `labeled_media_ids`, `labeled_media_labels`,
  `hard_view_good_vectors`, `labelset_resolution_report`, `labelset_calibrating_groups`),
  `labelset_structural` (`populate_label_local_features`, `maybe_labelset_structural_rerank`) and
  `labelset_heads` (`Haystack`, `install_centroid_head`, `install_query_head`). Every public name is
  re-exported, so `labelset_training.X` imports and behaves as before. The private helpers (`_embed_one`,
  `_resolve_uncached_embedding`, `_LabelVector`, `_labelset_feature_snapshot`, ...) live in their new
  module only; a test that stubs one patches the module that calls it (the module docstring says which).
  The cross-dataset embedding and local-feature warnings now log under
  `vtscore.detectors.labelset_embeddings` and `vtscore.detectors.labelset_structural`, prefixed with the
  same names. See `packages/detectors.md`.

- **`vtscore.detectors.training` is split into its stages** (issue #5418). The 1,770-line module keeps the
  pipeline entry points (`train_and_threshold`, `train_and_score`, `train_detector_from_origins`,
  `collect_media_origins`, `serialize_weights`), and the stages they call move to four sibling modules:
  `training_snap` (which embedding space a snapshot trains and scores in: `detector_score_embedder`,
  `validate_good_bad_split`), `training_scoring` (`ScoringRows`, `scoring_rows_for_snap`,
  `score_rows_with_model`, `scoring_progress`, `score_media_with_model`), `training_votes`
  (`pool_box_from_media`, `bad_negative_vecs`, `inference_score_rows`) and `training_calibration`
  (`resolve_calibration_fraction`, and the deprecated `calibration_rows_for` and `vote_calibrating_groups`).
  Every public name still imports from `vtscore.detectors.training` and behaves as before. The private
  helpers moved with their stage; a test that stubs one patches the module that looks it up, which for
  `_patch_space_for` is now `training_calibration` (the `training` module docstring says which). See
  `packages/detectors.md`.

- **`vtscore.plugins` is split into `field`, `base` and `registry` modules** (issue #5417). `PluginField`,
  its value types, `parse_checkbox` and `inactive_field_keys` now live in `vtscore.plugins.field`;
  `PluginBase` in `vtscore.plugins.base`; `PluginRegistry`, `make_plugin_registry` and `EntryPointTombstone`
  in `vtscore.plugins.registry`. Every name in `vtscore.plugins.__all__` still imports from
  `vtscore.plugins` and behaves as before; only the moved classes' `__module__` changes. The private
  name-derivation helpers (`_LEGACY_PLUGIN_NAME_SUFFIXES`, `_default_plugin_name`, `_snake_case`, ...) moved
  to `vtscore.plugins.base` and are no longer reachable as `vtscore.plugins._name`. See `packages/plugins.md`.

- **`vtscore.training.thresholds.gmm` is split into four modules** (issue #5424): `gmm_core` (`GmmFit1D`,
  the crossing solvers and `CUT_KIND_*`, `gmm_fit_array`, `scored_ordering`, `snap_cut_to_sample`), `gmm_em`
  (the plain and anchored EM fits and their stopping rules), `gmm_threshold` (`gmm_cut_from_fit`,
  `fit_gmm_threshold`, `calculate_gmm_threshold`) and `text_sort` (the typed-query sort's lines). Every name
  still imports from `vtscore.training.thresholds` and from `vtscore.training.thresholds.gmm`, now a
  re-export facade, and behaves bit for bit as before. A stub that rebinds a module global has to patch the
  module whose function reads it: `gmm_em._EM_LOGLIK_TOL` / `_ANCHORED_EM_LOGLIK_TOL`,
  `text_sort.TEXT_SORT_CUT_RULE`, `gmm_core._GMM_MAX_SAMPLES`; a rebind on `gmm` is now ignored.

- **The trained head weighs a hard-view face's Good at ¼** (issue #5413). A face under its space's Face
  Quality cut (`imagekit_bridge.is_hard_view`) that is voted Good now counts
  `svm_prior.HARD_VIEW_GOOD_WEIGHT` (0.25) in the head's fit, while some other Good is clear: in the loss
  (each class keeps the mass `class_weight="balanced"` gives it) and in the Goods' centroid the head starts
  from. `svm_prior.hard_view_rows(vectors)` names a training pass's hard-view rows by value, so every
  calibration fold takes the weight; `labelset_training.hard_view_good_vectors` is what the app hands it,
  and the eval harness names its pool's hard faces (`voting_iterations._fits_weigh_hard_views`).
  `goods_centroid` takes optional `weights`. The calibration cache key carries the weights. A detector with
  no hard-view Good, or on any media type without a Face Quality verdict, fits exactly as before. On FHIBE's
  four-photo sessions with one hard starting face: F at 50 votes +0.02 / +0.04 at beta 4, +0.02 / +0.01 at
  beta 1 (1024 / 640 px), nothing worse at any balance
  (`docs/experiments/2026-10-29-hard-face-train-weight-5413`).

- **The find-results contract says an exporter exports `hits` and treats `negative_hits` as informational**
  (issue #5283). `ResultsExporter.export_find_results` now says how the two sides of the threshold reach an
  exporter. Whoever builds the payload picks the side: the Find Results dialog moves the side it lists into
  `hits`, and a CLI or background AutoFind run sends the above-threshold side. When `hits` holds both sides,
  each hit carries `label` (`"good"` / `"bad"`), like a streamed run's records. An exporter should not export
  `negative_hits` too. The old text said the CLI fills `negative_hits` only under `--keep-negatives`, which
  was wrong: a non-streamed run always fills it. `total_hits` is `len(hits)`. No signature changes; an
  exporter that ignores `negative_hits` already follows the contract.
- **`server_csv_file` writes a `label` column for a find-results payload whose hits carry one** (issue
  #5283), after `score`, where the streamed CSV puts it. Before, a GUI **Both** export to CSV lost which rows
  were good and which were bad. A payload with only one side has no labels, so its CSV is unchanged.

- **The labeling-session analyzer replays the label history on top of the restored labels** (issue #5358).
  `DetectorContext.label_history_base` holds the good and bad ids in force before `label_history[0]`;
  `restore_labels_from_detector` records it, and a `_ProgressCache`'s running label sets start from it, so a
  model `inject_live_model` keyed by the full votes is found again. The new `drop_progress_cache(dataset_id,
  detector_id)` drops one pair's cache, which `ensure_votes_match_active_dataset` now does when it restarts that
  pair's history. `learned_sort.model_matches_local_votes` no longer refuses a model trained with labels the
  dataset does not hold; its `has_cross_dataset` argument is accepted and ignored.

- **The face embedder is the `imagekit` provider seam's, under the name `face`** (issue #5320).
  `vtscore.media.face.embedder_imagekit.ImagekitFaceEmbedder` is now the face type's only embedder and its
  default, registered as `face` (display name "Face identity (512d)"); `imagekit_bridge.EMBEDDER_NAME` is
  `"face"`. **Breaking for saved data:** vectors stored under `face` before this change are FaceNet's.
- **`image2face` finds faces only through the face provider** (issue #5320). `Image2FaceMediaConverter`'s
  `provider` and `sideways` fields are gone, `ALIGN_MODES` is `("none", "roll")`, and `roll` fits the landmarks
  to `imagekit.face.face_align.ARCFACE_TEMPLATE`. `FaceParams` is `(threshold, padding, min_size, align)`, and
  `_imagekit_faces` is `_find_faces`. A server without face models makes `convert` raise
  `FaceProviderUnconfigured` instead of returning no faces.
- **A resume checkpoint is `vtsearch-stream-checkpoint/v2`** (issue #5314). A chunk with an importer `key` is
  fingerprinted by `key_digest` rather than by its media's md5; a `v1` checkpoint is refused as unreadable.
  `server_folder`'s `run_chunked` and `iter_archive_chunks` now build each chunk outside the walk that skips a
  source type with no files, so a `ValueError` raised while building a file reaches the caller, where it used to
  end that source type's walk at the file without a word.

- **The head's count line keeps 0.71·β times what stands out at a balance of 1 and below, not β^0.708** (issue
  #5084). While the class model holds fewer than `HEAD_COUNT_GOODS` held-out Goods, `head_count_cut` now keeps
  `HEAD_COUNT_PRECISION_SCALE * beta ** HEAD_COUNT_PRECISION_EXPONENT` (new constants in
  `vtscore.training.thresholds.labels_line`, 0.71 and 1) times the larger of #4603's count and the top's widest
  drop, never fewer than that drop: 0.18x at beta 1/4 (was 0.375x) and 0.71x at beta 1 (was 1x). Beta above 1 is
  unchanged. A weak head's bulk is heavier than a Gaussian above 3 spreads, so the count read its tail as
  positives. Measured (`docs/experiments/2026-10-24-head-bulk-5084/`): offline F-beta +0.007 to +0.084 on Region
  Photo at every prevalence, +0.007 to +0.037 on Binary Photo at 0.44% and 0.1% and -0.014 / -0.004 at 1%, faces
  within 0.008; closed loop, Find's mean F-beta over clicks 0-50 +0.0093 / +0.021 on Region Photo (beta 1 / 1/4)
  and +0.0030 / +0.0014 on Binary Photo. Both constants at `None` (or
  `vtscore.eval.live_threshold_rules.head_count_precision("off", "off")`) restore the old count.
- **Domain shift is a split-conformal kNN against the reference dataset's vectors, not the Coverage Atlas's
  typicality** (issue #3348). The new `vtscore.coverage.domain_shift.domain_shift_report(reference, matrix,
  alpha=0.05)` (also exported as `vtscore.coverage.domain_shift_report`) splits the reference in half by a fixed
  seed, scores each item by its mean cosine to the 5 nearest fit-half vectors, and ranks that among the
  calibration half's scores. A reference item's p-value is therefore uniform on every embedder, patch embedders
  included. The return keys and the `shifted` rule (z > 3 and >= 2 alpha) are unchanged. At most
  `DOMAIN_SHIFT_MAX_QUERY` (4 000) rows of *matrix* are scored, so `n_items` can be smaller than the matrix. A
  reference under 40 vectors raises `ReferenceTooSmall`. Measured
  (`docs/experiments/2026-10-23-atlas-node-model-3348/`): KS 0.021-0.033 from uniform on five embedders against
  the atlas's 0.11-0.13, and on `dinov3_patch` 0 false alarms on own held-out data (was 0.60) and separation
  1.00 (was 0.36). **Breaking:** the atlas-based `domain_shift_report(atlas, matrix)` is removed from
  `vtscore.coverage.atlas`, along with `CoverageAtlas.typicality_pvalues` / `typicality_pvalue` and the per-node
  `t_quantiles` calibration grid. They had no consumer besides the report, and `next_sample` never read them.
  New atlas snapshots carry no `t_quantiles`, and `from_serializable` ignores them on an older snapshot (same
  `coverage-atlas/1` format). `vtscore.state.coverage_atlas` no longer re-exports `domain_shift_report`. The eval
  harness's `find_corpus.training_domain_flags(reference, matrix)` now takes the sim pool's vectors instead of an
  atlas, and so reads the `shift_*` columns on patch embedders and non-Autopilot strategies too, where they were
  NaN before.

- **An exported labelset no longer carries numbers measured by one embedder or head** (issue #5131). A labelset
  export is references to the Good and Bad labels, so it can rebuild the detector under another embedder; a number
  from this server's embedder space or trained head means nothing at the other end. The new
  `vtscore.datasets.labelset.labelset_for_export(payload)` is the form every labelset export takes, and both export
  paths use it: a `LabelsetSource` push and the payload VTSearch hands an exporter's `export_labelset()`. It drops
  `threshold` from `detector_meta` and `rank_at_vote` / `score_at_vote` from each element's `vt:provenance`
  (`vote_provenance.NON_PORTABLE_FIELDS`, via the new `vote_provenance.portable_metadata`), and passes everything
  else through. **Format change:** `detector_meta` is no longer emitted with a `threshold`; it holds `media_type` and
  `input_spec` only. `build_detector_meta(..., threshold=...)` still accepts the keyword, now ignored with a
  `DeprecationWarning`. The detector's own JSON keeps the full provenance, and `apply_detector_meta` still ignores a
  `threshold` arriving from an older server.

- **Smart's green reasons drop "You can likely stop labeling."** (issue #5137).
  `cost_trend.rising_status_from_scores` and `smart_status_from_costs` return the same statuses and numbers; their
  green `reason` now says only what the rule read (F-beta stopped rising, or the error cost levelled off, and whether
  within the noise). Stopping is the phase machine's `done`.

- **Demo downloads fall back to mirrors.** `download_file_with_progress` (and so `download_file_atomic` and every
  demo downloader built on them) now tries the canonical URL first, then each mirror its `downloader.core._MIRRORS`
  entry lists, restarting the file for each. A source is abandoned after `_FAILOVER_AFTER_ATTEMPTS` (3) attempts that
  never received a byte, at once on a non-retryable status or 401/403, or when it serves something other than the
  archive its filename names (a host that is mid-transfer keeps the full retry budget). When every source fails, one
  `RemoteUnreachableError` gives each one's reason in order. A URL with no mirrors behaves exactly as before.
  `_validate_archive` now raises `InvalidArchiveError`, a `RuntimeError` subclass, so existing handlers still catch
  it.
- **A converted demo load no longer embeds its source media** (issue #5176). `load_demo_dataset` now passes
  `MediaType.load_demo_source(skip_embedding=True)` whenever a converter is set, as it already did for a clipper: the
  converter replaces every loaded media, and the framework embed stage embeds its outputs. An override that honours
  `skip_embedding` skips that wasted pass; its `embedder` may then belong to the converter's target type. The load's
  `AdaptiveLoadPacer` paces a conversion (status `"converting"`) as its own `convert` phase within step 2, after
  `load`, so the bar keeps moving through it. Additive.
- **Smart reads F-beta going flat, not FPR + FNR** (issue #5134; owner, 2026-10-20). Smart re-scores its last 10
  cached detectors on the current votes; each point is now the detector's best F-beta over every cut at the session's
  balance (F1 with none), green once it stops rising: `cost_trend.rising_status_from_scores` (#3832's test with its
  sign turned over, `SMART_RISE_THRESHOLD`), `best_fbeta`, `smart_beta`, `SMART_NO_BALANCE_BETA`. Each point was the
  detector's FPR + FNR at its own Inclusion 0 cut, green once it stopped falling; the A/B found the two a tie
  (`docs/experiments/2026-10-20-smart-fbeta-5134`). **Breaking:** `labeling_progress.calculate_error_cost_over_time`
  is replaced by `calculate_fbeta_over_time(..., beta=None)`, whose points are `{time_index, num_labels, fbeta}`;
  `analyze_labeling_progress` returns `fbeta_over_time` in place of `error_cost_over_time`; `compute_labeling_status`,
  `cached_indicator_history` and `analyze_labeling_progress` take `beta=`. `inject_live_model(smart_threshold=)` is
  deprecated and ignored, and the cache keeps no Smart cut. `smart_status_from_costs`, `smart_cut` and
  `SMART_INCLUSION` stay for the eval's `cost` arm.
- **The eval harness has Smart's readings as arms** (issue #5134). `AutopilotFlow(smart_signal=, record_readings=)`
  (`SMART_SIGNALS`, `APP_SMART_SIGNAL` = `fbeta_best`, the app; `cost`, the app before; `ap`, `fbeta`, `heldout_ap`,
  `heldout_fbeta`, `line`) and `record_step(windows=, history=)`; `simulate_voting_iterations(smart_signal=,
  smart_readings=)`; `step_trainers._labelset_window_readings` scores Smart's window. Every row gains
  `smart_<reading>_{slope,mean,t,last}` (`SMART_READING_COLUMNS`), NaN unless `smart_readings`. The default arm's
  Smart is the app's F-beta light.
- **A learned sort leaves the Evidence verdict's training baseline to be drawn once the votes stop** (issue #5120).
  The baseline was drawn only by the evidence route on the training dataset, after a Find there.
  `vtscore.detectors.evidence_baseline` now holds the draw both share (`scored_queries`, `labelset_evidence`,
  `draw_baseline`), and a deferred one: `PendingDraw` carries a sort's labels, scores and line and draws them when the
  detector has not moved on since, `defer_baseline_draw` draws it on a timer once a detector's sorts have been quiet for
  `DRAW_QUIET_SECONDS` (a newer one replaces it), `flush_baseline_draw` lands it at once, `discard_baseline_draw` drops
  it, and a normal exit lands any still waiting. `record_baseline` takes `det_ctx=`, re-pointing that context's cached
  labelset after the write so it does not read as an outside edit. Additive.
- **The Evidence coverage verdict ranks against the training haystack, not the votes' own spread** (issue #5089).
  `evidence_coverage_report` drew `unsupported` from the share with support p-value `D < alpha`, `D` ranked against the
  labelset's leave-one-out distances; active learning picks the votes, so on #4739's bench it fired on 81-83% of
  in-domain runs by vote 150, and below 20 votes of a class it could not fire at all. It now takes `baseline`, the
  training haystack's `reference_cutoffs` (per predicted class, the distance past 95% of the haystack's media called
  that class), and draws `unsupported` from the share beyond them (`frac_beyond`, `z_beyond`; `beyond_reference`):
  in-domain it fires on 1 of 4,320 runs at vote 150, and on the 22% screens mix and on screens alone on 99.6-100% of
  runs from vote 10 (`docs/experiments/2026-10-19-evidence-chip-5089`). Without a baseline `unsupported` is `False`;
  `frac_unsupported`, `z_score` and `median_support` keep their meaning. New module `vtscore.detectors.evidence_baseline`
  stamps the cuts (embedder, width, labelset signature, k, alpha) for the detector JSON (`evidence_baseline`) and refuses
  a stale stamp; `training_domain.labelled_media_ids` names a labelset's media in a dataset. The eval harness's Find
  corpus ranks against the sim pool's unvoted media (`find_corpus.pool_baseline`, `FindCorpus.pool_ids`), and its flag
  rows gain `evidence_frac_beyond` and the counts behind the shares (`evidence_n*`, `evidence_pool_n*`,
  `evidence_n_{pos,neg}_beyond_pool`; `unsupported_counts`, `reference_vacuum_counts`).
- **On a patch space a typed-query detector gives the Goods' centroid once its query has missed** (issue #4800).
  Under the label quota, a detector made from a typed query gives that query's own set (#4758). On a patch space,
  once a Bad comes before the Goods quota with a Good in hand (`label_quota.query_missed`: 1-2 Goods and 1-15 Bads,
  `QUERY_MISS_BADS`), it now gives the Goods' centroid instead, until the quota. `_query_tier` gives the centroid there only
  where a Good resolved; `cached_head_is_current` takes a cached centroid there and refuses a cached query head. A
  single-vector space, and an embedder the registry does not know, keep the query. On the Region path (COCO
  Better, DINOv3 learning on SigLIP's typed query, 864 sessions) Find's mean F-beta gains
  +0.011 / +0.009 / +0.012 over votes 1-10 and +0.0053 / +0.0038 / +0.0047 over 1-50 at beta 1/4, 1 and 4
  (every seed; `docs/experiments/2026-10-19-region-missed-query-4800`). The eval harness follows (`query_miss`,
  `CALIB_QUERY_MISS=0` is the arm before). Its priced centroid lines (`centroid_line_variants`) score a click's
  media once and draw every line off that pass (`step_trainers._centroid_cut_step`), the same sets as before, and
  `query@<beta>` prices the typed query's own set beside them in a typed-query run.

- **Above beta 1 the head's count line keeps 1.3x what stands out at beta 4, and reaches deeper where a held-out Good
  sits below it** (issue #5039). While the class model holds fewer than `HEAD_COUNT_GOODS` held-out Goods the labels
  line is the head's count (#4786, #4798). Its count now grows as `beta ** HEAD_COUNT_RECALL_EXPONENT` (0.18925) above
  beta 1 instead of `beta ** 0.708`, and where the class model's deepest held-out Good ranks below the count at beta 1,
  `head_count_cut` keeps at least as deep as the head's excess curve's expected F-beta peaks, from
  `HEAD_COUNT_RECALL_Z` (2.75) bulk spreads up (`_excess_depth`). `head_count_cut` takes the held-out Goods' logits
  (`held_out_goods=`, which `LabelsLine.threshold` passes); `ClassScoreModel.pos_logits` carries them (`None` on the
  in-sample stand-in and on a model built by hand). Beta 1 and below are unchanged, and the line stays monotone in
  beta. `vtscore.eval.live_threshold_rules.head_count_recall(exponent, z)` sets either piece for a run (`"off"` is the
  line before #5039). Closed loop at beta 4: +0.0035 Find mean F-beta over a Binary Photo session, +0.015 to +0.017
  over a FHIBE face session (`docs/experiments/2026-10-18-head-count-5039`).

- **`SortResultsCache` holds a ranking as columns, and holds four times the rows** (issue #5012). A
  stored ranking was a list of row dicts, about 250 bytes a row (336 with `best_region`). It is now an
  int64 id column, a float64 score column and, on a region sort, an index into a table of the distinct
  boxes: 16 bytes a row, or 20. `SORT_CACHE_MAX_ROWS` rises from 2,000,000 to 8,000,000, so all eight
  of the most recent sorts of a 1M-item dataset stay pageable (two did) in about 160 MB at most (#4978's
  cap allowed about 0.6 GB). `page()` builds fresh dicts for the window it returns, and `derived()`
  hands `build` the whole ranking as a fresh `list[dict]`. Both are equal to the rows stored, keys in the
  order `id`, score key, `best_region`, but they are no longer the stored objects. A row with another key
  or value type is kept whole and comes back as stored. `store()` copies the rows, so a caller may now
  change its list after handing it off. Scores stay float64, so `redraw()` counts rows at the line
  exactly as `count_above_threshold` does. Signatures unchanged.

- **A folder load width-checks every named pre-computed vector** (issue #4966). `load_dataset_from_folder` /
  `load_dataset_from_folder_chunked` check a `content_vectors` entry filed under `content_embedder_name`, and
  each column of a per-embedder `{embedder: vector}` entry, against the width that embedder declares
  (`vtscore.embedding.binding.expected_dim_for_embedder`, no model load), as the `.npz` readers already did,
  and raise `MismatchedVectorError` naming both widths. A vector with no embedder name, or one naming an
  unregistered embedder or one that declares no width, is not width-checked there.

- **An import width-checks every named vector the importer hands in** (issue #4966). Before anything is
  embedded, the load pipeline's embed stage, its staging import and the CLI's import embed pass check each
  vector filed under a registered embedder's name against that embedder's declared width, so a plugin
  importer's `media["embeddings"] = {name: vec}` from a `fetch_record` / `fetch_source_media` hook or a `run()`
  override is held to the same rule as the folder and `.npz` paths. A mismatch raises `MismatchedVectorError`
  naming the media and both widths. Shape only; a nameless vector, an unregistered name and an embedder that
  declares no width are not checked, and `embed_missing` itself does not re-check vectors the app made.

- **`VideoXClipEmbedder.embedding_dim` is 512** (issue #4966). X-CLIP returns its 512-wide `projection_dim`
  for both videos and text; the declared 768 was the vision tower's hidden width, so a width check rejected
  genuine X-CLIP vectors.

- **`detector_balance_state` counts what a trained head's fallback line keeps** (issue #4966). A trained head
  whose labels give no class model (no `labels_line`: too few votes, one class) is cut at the retrain's
  fallback, and the state's `count` is now how many unvoted items of `line_ranking` that threshold keeps, as
  it already was under the labels line and a quota head's line. It was the count rule's (the mixture's F-beta
  argmax under the balance's cap), a set that line never keeps. Only a context with no head reads the count
  rule. A headless CLI run's `detector_unchecked` event and `balance` entry carry the same count.

- **Library code reads one setting at a time: `vtscore.config.get_setting`** (issue #4997). `CoreConfig`
  was meant to be built once per request and passed down; instead 28 call sites built one with
  `CoreConfig.from_settings()` to read a field or two, each a snapshot of every setting. They now call the
  new `get_setting(name)`, where `name` is a `CoreConfig` field, which answers from a host getter registered
  with the new `register_setting_getter(name, fn)`, else that field of the `CoreConfig` a registered builder
  returns, else the field's default; a required field with none of these raises `RuntimeError`, as
  `from_settings()` did, and a name that is not a setting raises `ValueError`. The new
  `register_settings_path_redirect(fn)` / `redirect_settings_path(path)` carry the CLI's `--settings`
  redirect, which `from_settings(settings_path)` used to (with no redirect hook, a registered builder is still
  handed the path). **`CoreConfig` keeps its name and its uses**: a library-only consumer still constructs
  one and registers a builder returning it, unchanged, and `CoreConfig.from_settings()` still returns the
  whole bundle - the builder's config when that is all there is, else one assembled from `get_setting`. An
  out-of-tree plugin that read `CoreConfig.from_settings().<field>` keeps working; `get_setting("<field>")`
  is the narrow read. The VTSearch app now registers a getter per setting instead of a builder.
  `vtscore.host_seams.HostSeams` gains `setting_getters` and `settings_path_redirect`. **Behaviour change**:
  a setting with a `CoreConfig` default now reads that default in a process that configured nothing, so
  there `vtscore.state.core.user_beta` returns `DEFAULT_BETA` (it returned `None`), and
  `vtscore.state.detector_beta` / `seed_detector_beta` seed `DEFAULT_BETA` (they raised `RuntimeError`).

- **A head the label quota gives keeps the ranking its line is counted on** (issue #5048). The Goods'
  centroid (#4643) and a typed query's head (#4758) used to install with `line_ranking = None`, so
  `detector_balance_state` reported the balance's cap (32 at beta 1 or below, 128 above) as their
  `count` wherever no Find pass had ranked them: the Train view's balance, and a headless CLI run's
  `detector_unchecked` event, while the run exported what the head's line kept. Installing one now
  scores it over the corpus its line was drawn on and parks that `LineRanking`, the labelled media
  marked voted as a trained head's retrain marks them, so the count is what the line keeps.
  `install_centroid_head` takes `ids=` (one per score its `score` returns; without them it keeps no
  ranking, as before) and `install_query_head` takes `voted=` (the labelled media, in the scored
  snapshot's ids). Both are additive. The Train view's learned-sort cache still misses while a quota
  head is on the context, as it did when that head had no ranking.

- **A converter output a clipper or cleaner changed replays converter first** (issue #5041). The new
  `vtscore.media.clipping.clip_recipe.converter_trail(params)` composes a flat `run_converters_on_folder` origin with
  the `clipper_chain` that ran on its output: the converter's step, then that chain (`None` when either cannot
  be read). `lazy_clip.clip_recipe` returns it as a `("chain", …)` recipe for an audio / image / text
  converter output some clipper cut or cleaner rewrote; it used to return the converter recipe, which rebuilds
  the whole output, so every tile of a page served the whole page. The replay hands the converter the
  source's name and path, as a reference import does. `recipe_is_exclusive` is now true for converter
  recipes too, and for a converter output with no replayable recipe, so `_resolve_media_bytes` /
  `_resolve_media_string` and `embed_view` never fall through to the file it was converted from.
  `_relazify_reference_clips_stage` drops any chain-replayed unit's payload (and Original) only after a dry
  run reproduces it, and keeps a converter output it cannot replay. In the label resolver,
  `_apply_clip_and_embed` replays a converter origin converter first (`_converter_origin_to_chain` returns the
  whole composed trail) and `_embed_resolved_label` sends converter origins through it; the chain on such an
  origin used to be replayed on the source file itself. No plugin contract changes.

- **A failed import's task stays listed until it is dismissed** (issue #4973). A failed import
  produces no dataset, so its task row was the only trace of the failure, and it lapsed 30 seconds
  after it. `LoadingTasksTracker.create_task(keep_failure=True)` keeps a failed task (its `error`
  set and not the new `CANCELLED_ERROR`) until the new `dismiss_task(task_id)` removes it; the
  tracker holds at most `max_kept_failures` (new constructor argument, default 20), dropping the
  oldest first, and `dismiss_task` refuses a task that is still running. Every import's task sets
  `keep_failure`, so code that waited for a failed import's task to age out must dismiss it; other
  tasks lapse as before. `create_task` also takes `created_by=` (defaulting to the current user)
  and `source=` (what the task reads; imports set it from their origin), and a snapshot carries
  `created_by`, `source`, `keep_failure` and, once the task has finished, `finished_at`.
  `LoadingTasksTracker.visible_to(tasks, viewer)` drops other users' kept failures from a snapshot,
  and `initial_snapshot(viewer)` / `stream_progress_events(viewer=)` apply it per SSE connection.
  The rest is additive.

- **The structural embedders detect SIFT once per image at load** (issue #4996). `sift_vlad` and
  `sift_vlad_doc`'s `embed_media_bulk` keeps the features each VLAD vector was aggregated from and stores
  them, compact, as `media["local_features"]` on the dict it was handed, so `embed_missing`'s local-feature
  back-fill skips those media instead of decoding and detecting them again. A lazy unit is embedded
  through a copy (`embed_view`), so the embed pass copies any side channel the embedder stored on that
  copy back onto the media. The back-fill still derives features for media that arrive embedded without
  them (a pickle reload). Vectors, features and `sift_vlad_doc`'s tile vectors are bit-identical to the
  two-pass output; the embed stage is ~2.5x faster on CPU.

  **For library consumers:** calling `embed_media_bulk` on a structural embedder now also writes
  `local_features` onto each media dict it embeds.

- **A reference import's cleaned units are lazy: they replay their chain trail** (issue #4992).
  `vtscore.media.clipping.lazy_clip.clip_recipe` gains a `("chain", media_type, trail_json)` recipe for an audio /
  image / text unit some cleaner changed: the source is reloaded with the new `load_reference_source` (the
  same loader the import hydrates thin parents with, now for text too), every recorded step is re-run
  through the new `clipper_chain.replay_chain_on_media` (the loop factored out of `replay_chain_on_file`,
  which keeps its behaviour), and the result is served only if it still hashes to the trail's last
  `content_hash`. `lazy_original_bytes` replays the trail before its first cleaner and checks it against
  the new `original_hash` trail key, which the gate that takes the `original_*` snapshot now records
  (`original_hash(trail)` / `pre_clean_steps(trail)` read it). These recipes are exclusive
  (`recipe_is_exclusive`): `MediaType._resolve_media_bytes` / `_resolve_media_string` return nothing when
  the replay no longer matches, never the source file; `_resolve_media_string` now consults lazy recipes
  at all. `has_original_payload` is also true for such a unit (`has_lazy_original`).
  `_relazify_reference_clips_stage` drops a cleaned unit's payload and snapshot only after a dry run
  rebuilds both byte for byte. The embed and side-channel back-fill passes hand embedders
  `embed_view(media)`, which resolves a lazy unit's payload from its recipe instead of exposing its
  `media_path`. `_ByteBoundedLRU.put` takes an optional `nbytes`. Additive for plugins: a cleaner that is
  not deterministic only keeps its units materialized.

- **`Audio2TextMediaConverter` and `Image2TextMediaConverter` cache their model on the instance** (issue
  #4979). Each keeps one model in a private `ModelSlot`, keyed by the loader (`whisper.load_model`, the
  `PaddleOCR` class) plus the model size or language and the resolved device: a new key frees the old model
  before loading the next, and a failed load is not cached. The slot's lock is held across inference as
  well as the load, because the module-level `CONVERTER` singleton runs on every dataset-load thread and
  neither engine runs two inferences at once on one model. The private `_make_paddleocr` now takes the
  resolved device instead of resolving it.

- **A `JobManager` job whose dataset or detector is no longer loaded fails instead of running** (issue
  #4976). The worker used to skip binding a context its `dataset_id` / `detector_id` no longer resolved to
  and run the target anyway, so a job parked while its dataset was unloaded computed over the empty
  fallback context, ended `done` and was cached for its signature. It now ends `status = "error"` with
  `job.error` naming the missing context (`"dataset <id> is no longer loaded"`), never runs the target,
  and still promotes the pending slot. New keyword `JobManager(..., binds_context=True)`: a manager whose
  targets name every context they touch, using the ids only as a tag, passes `False` to bind nothing and
  require nothing. `archive_thumbnail_jobs` does, since its sweep warms every loaded dataset.

  **For library consumers:** a job started under ids that name no registered context now errors rather
  than running unbound. Register the contexts first, omit the ids, or build the manager with
  `binds_context=False`.

- **`eval_learned_sort` no longer fits its threshold on the items it scores** (issue #5003). It handed
  `train_and_score` the whole pool, so the threshold was fitted over the held-out test items it was
  then measured on (they were the unvoted haystack). Each category is now split into a simulation half
  and a held-out test half first (new `sim_fraction`, default `0.5`, the same default as
  `simulate_voting_iterations`); `train_fraction` is now the fraction of the **simulation half** that is
  voted, its unvoted rest is the haystack, and only that half reaches `train_and_score`. The test half is
  scored with the returned model (`score_media_with_model`). `num_train` counts the votes, so
  `num_train + num_test` no longer covers the pool. Reported `python -m vtscore.eval --mode learned`
  metrics will move: the leak is gone and, at the default fractions, a quarter of the pool is voted
  rather than half. A structural dataset is now refused with a `ValueError`, since its threshold is
  the Stage-2 gate's and the held-out half is scored by the head.

- **`AudioMediaType.media_response` types the payload by its container** (issue #4981). It returned
  `audio/wav` and a `media_<id>.wav` download name whatever the bytes, though an MP3 / FLAC / OGG / M4A
  import keeps its file verbatim. New `vtscore.media.audio.sniff.sniff_audio_format(data)` returns
  `(mimetype, extension)` from the leading bytes (`RIFF`, `fLaC`, `OggS`, `ftyp` at offset 4, `ID3` or an
  MPEG frame sync, an ADTS frame sync), defaulting to `("audio/wav", ".wav")`; `media_response` uses it,
  keeping the `media_<id>` stem. Additive for callers; a WAV payload is served exactly as before.

- **A spot check's ranges are exact per band, unsplit, over the set the line kept when it started** (issue
  #4483). `likely_range` bounds a band of known size with the exact hypergeometric bound (new
  `hypergeometric_lower` / `hypergeometric_upper`) instead of Clopper-Pearson, and `range_tail` returns
  `alpha` whatever the bands (#4272's union split is dropped). `SpotCheck.start_balance(kept=)` records how
  many unvoted items the line kept as the check starts (`SpotCheck.kept`); `range_over(top)` /
  `recall_range_over(top)` bound any top set from the picks that fell in it (`parts_over`), `range_count` is
  the set a finished check's ranges describe, and `is_stale` watches that set. `BalanceState` gains
  `kept_at_check`, and its `precision` / `recall` describe that set; the eval harness passes the line's count
  and logs it as `check_kept`. `range()` / `recall_range()` still describe the walk's own set. Priced at
  `docs/experiments/2026-10-15-check-range-4483/REPORT.md`.

- **`ratio_test_matches` ranks on `|b|^2 - 2ab`, in cache-sized blocks on a CPU** (issue #4515).
  SIFT descriptors are integers in `[0, 255]`, so every partial sum of the expanded squared distance
  is an integer below `2**24` and float32 holds it exactly. The two nearest neighbours are found on
  `|b|^2 - 2ab` (one `baddbmm` with `+inf` on padded rows, then `min`, `scatter_` and `amin`), and
  `|a|^2` and the square root are added for those two alone, so the pairs are the old `cdist` +
  `topk` path's, pair for pair. On a CPU a block is `_MATCH_CHUNK_ELEMENTS_CPU` (2M) elements, about
  a page against a template; the GPU budget stays `_MATCH_CHUNK_ELEMENTS` (32M).
  `_stored_descriptors` replaces `_device_descriptors`: candidates are widened from their stored
  dtype straight into the batch. A 1,000-page shortlist takes 2.95 s on 8 EPYC 7713 cores (was
  6.55 s) and 0.24 s on a V100 (was 0.37 s).

- **The weak-separation check prompts once** (issue #4909). New
  `vtscore.training.thresholds.WEAK_CHECK_REPEAT` (`None`) is `weak_check_due`'s default `cooldown`, so a
  check is due only while none has ended (it was `WEAK_CHECK_COOLDOWN`, 25: again 25 votes after the last
  check). `WEAK_CHECK_COOLDOWN` stays 25 and now governs only `done_check_due`. The harness follows:
  `simulate_voting_iterations(weak_repeat=)` defaults to 0 (once), and 25 is the arm before. Priced at
  `docs/experiments/2026-10-15-weak-repeat-4909/REPORT.md`.

- **A click cap backs every stop rule** (issue #4903). `vtscore.eval.autopilot_flow.STOP_CAP` (200) mirrors the
  app's `STOP_CAP_VOTES`: `stop_lights(..., at_cap=)` says stop under every rule, `AutopilotFlow(stop_cap=)` and
  `simulate_voting_iterations(stop_cap=)` default to it (`None` is no cap), and `capped_in_opening(phase,
  good_count, bad_count)` reads the app's display-only stop for a session still in its opening at the cap. It
  never binds inside the eval's 150 clicks.

- **Labelset sources push the detector file's whole labelset, paced, and pull by merging** (issue #4913).
  `vtscore.labels.sync` is rewritten. Every detector-file write (`vtscore.detectors.store._write_detector` /
  `queue_detector_write`, through the new `note_detector_written` hook) schedules a push, and the payload
  is the file's labelset from every dataset plus `detector_meta` - it was the active dataset's votes, so a
  push from one dataset erased the others' labels at the source. Pushes for one detector never overlap,
  start at least `CoreConfig.labelset_source_push_interval` seconds apart (new field, default
  `DEFAULT_LABELSET_SOURCE_PUSH_INTERVAL` = 60), skip a payload the source already holds, run as the
  detector's creator, and resolve `{detector_*}` templates for that detector rather than the request's;
  a detector's first push in a process pulls first, and a source that cannot be read is not pushed to.
  `sync_from_labelset_source(detector_id=None, *, prefer="source")` now merges the source into the
  detector file (adds what is missing, `prefer` decides a disagreement, removes nothing) and re-derives a
  loaded detector's votes from it, instead of only voting the active dataset's matches; it needs the
  detector's JSON file. `sync_to_labelset_source()` keeps its signature and schedules a push for the active
  detector. Removed: the private `_syncing` / `_sync_lock` re-export guard (a pull now writes once, and the
  resulting push is a no-op when nothing changed), `_run_pending_sync`, `_push_with_thread_context` and
  `_push_to_labelset_source`. `DetectorContext.labelset_source` still links a source (in memory), below a
  registry binding.

- **The labels line reads its own F-beta, and Autopilot's Done stops on it** (issue #4878).
  `LabelsLine.expected_fbeta(beta)` is the expected F-beta at the line's cut over the corpus's unvoted
  items (what `corpus_cut` maximises), `LabelsLine.expected_fbeta_fresh(beta)` the class model's on a
  fresh corpus like it; `corpus_expected_fbeta` and `parametric_expected_fbeta` are the two functions
  behind them, factored out of `corpus_cut` and `labels_line_threshold`, whose cuts are unchanged.
  `stop_level_reading(line, beta)` / `stop_level_met` read a line against `STOP_LEVEL` (0.5), and never
  while the head's count line serves. The eval harness's default stop rule follows the app:
  `simulate_voting_iterations(stop_rule="lights|level", stop_level=STOP_LEVEL)` and
  `AutopilotFlow(stop_rule=)`, with `"lights"`, `"level"` and `"lights+level"` as arms; the calibration
  frame's base row carries `line_efbeta`, `line_efbeta_corpus`, `line_efbeta_fresh`, `line_separation`,
  `line_head_count` and the diagnostic `find_efbeta`.

- **The calibration folds hold out each class's nearest whole share; the split no longer draws a coin**
  (issue #4864). `_split_train_counts` sizes each class's holdout as `nearest_holdout(count, fraction)`:
  the share rounded to the nearest whole vote, halves up, kept between 1 and count − 1, with no
  whole-labelset stage first. The labels line therefore takes over at one count of Goods and stays (9 on a
  single-vector space, 5 on a patch space, at two folds); before, a coin seeded from the labelset decided it
  over a band of Goods counts, redrawn at every vote. Every trained line's fold sizes move by up to one vote
  per class, on both fold paths. A share that would leave fewer than two votes to train still returns the
  caller's sentinel. The split sizes no longer read the training vectors' bytes, so #4892's reload drift can
  no longer move them. Removed: `_dithered_count`, `_split_dither_rng` and `_DITHER_SAMPLE_ROWS` from
  `vtscore.training.thresholds`; the dithered rule lives on as the eval arm
  `vtscore.eval.arms_split_rounding.split_rounding("dither")`. New: `nearest_holdout`. The fifth argument
  of `_split_train_counts` is now the labelset `(X, y)`, which the shipped rule does not read.

- **Folds that rank the held-out Goods at or below the Bads read as no separation** (issue #4899).
  `fit_labels_line` still draws the line from the head's in-sample scores of the labels there, as before
  (the owner's ruling), but the folds' own model now rides on the line as `LabelsLine.held_out` (a new
  trailing field, default `None`; floored on the corpus, and re-floored by `on_corpus`), and
  `LabelsLine.separation` reads it: the folds' gap, 0 or below. The in-sample model separates the labels
  its head trained on by construction, so such labels used to read as separating strongly (2.69 on
  #4892's), and `weak_check_due` never came due on them. `class_score_model` is unchanged. The eval
  harness's weak-check arm reads the same `separation`, so it follows. Additive: every existing
  construction of `LabelsLine` keeps its meaning.

- **`l2_normalize` is idempotent bit for bit** (issue #4892). A vector already unit-norm to within 1e-6
  is returned with the bytes it came in with (as a new array), and a vector that is not is divided by its
  norm in `float64` and rounded to `float32` once. A second pass used to divide by the `float32` norm
  again, which moved the last bit of about a third of a dataset's vectors: the pickle loader normalises
  what ingest stored, so a reloaded dataset held other bytes than the process that imported it, and the
  calibration folds' split sizes, dithered by an RNG seeded from those bytes (`_split_dither_rng`), could
  differ. The same labels then gave another labels line and another separation (2.69 against 0.13 on the
  issue's labels). Fresh embeddings' last bits move once with the new arithmetic; a stored vector now
  reloads unchanged.

- **`FaceEmbedder` caches its weights in `MODELS_CACHE_DIR`** (issue #4886). Loading now sets
  `TORCH_HOME` to the model cache when it is unset, as the EUPE and speech-clipper loaders already
  did, so FaceNet's VGGFace2 checkpoint lands in `<MODELS_CACHE_DIR>/checkpoints` instead of under
  `$HOME` (where it used to go unless one of those loaders had run first in the process). An explicit
  `TORCH_HOME` still wins.

- **`predict_embedders_to_preload` resolves a convert-out half type to its conversion target** (issue
  #4868). A media type with no embedder of its own that declares `converts_to` (`document`) now
  predicts the default embedder of `converts_to[0]` (the image default for `document`), both for
  `extra_media_types` and for a registry entry of that type with no `embedder`. It used to predict
  nothing, so a server locked to `document` warmed no model at startup. Convert-in types (`face`) and
  full types are unchanged.

- **A typed-query detector's head starts from its typed query too** (issue #4859, priced in #4384). On the
  query's own single-vector space (`vtscore.detectors.query_head.typed_query_prior_applies`), every fit of a
  training pass adds the typed query's unit embedding as a second cheap feature beside the Goods' centroid,
  at `vtscore.training.svm_prior.QUERY_PRIOR_SCALE` (10), inside `svm_prior.typed_query_prior(direction,
  text)` (a `ContextVar`, so threads never share it). `labelset_train_and_score` and `train_from_labelset`
  enter it with `query_head.typed_query_prior_vector(text_query, embedder, media_type)`. The learned sort
  passes its detector's registry query (`learned_sort.resolve_active_text_query`). Fitted heads carry the
  query (`svm_prior.fitted_query_prior_text`). `cached_head_is_current` refuses a trained head fitted
  without the detector's query, and the calibration cache key includes it. The harness follows:
  `simulate_voting_iterations(query_vector=...)` fits every head from it on a typed-query single-vector
  run, `run_voting_iterations_eval(query_vectors=...)` takes them from
  `build_seed_scores(vectors_out=...)`, and `arms_query_prior.query_prior_scale(0)` is the arm before.
  Priced on COCO Better's Binary opening: the objective over votes 1-150 +0.013 / +0.013 / +0.018 at beta
  1/4, 1, 4, and Goods by vote 150 about -0.6 of 28.

- **Autopilot checks the line before Done, and the harness's default arm does too.** The app's Autopilot
  runs the spot check as one of its steps (phase `spot`): once a run, the first time every quality light
  is green, and then reports Done; a weak-separation check (#4496) is the same step mid-run. There is no
  user-started check any more. New `vtscore.training.thresholds.done_check_due(n_votes,
  votes_at_last_check, *, cooldown=WEAK_CHECK_COOLDOWN)`: due unless a check ended in the last 25 votes
  (on every media type, face crops included); the app's balance payload carries it as `done_check_due`.
  In `vtscore.eval.autopilot_flow`: `Phase` gains `"spot"`, and so does `TRAINED_PHASES`; `next_phase`
  takes `checking` (a check running reads `spot`) and `done_checked` (default `True`, which reads all
  green as `done` as before; `False` reads it as `spot`); `AutopilotFlow(done_check=True)` holds
  `spot_check` and `done_checked` and gains `begin_spot_check(kind)`, `end_spot_check()` and
  `skip_done_check()`. **A caller driving its own loop over `AutopilotFlow` now meets `spot` when every
  light goes green**: run the check and call `end_spot_check()`, call `skip_done_check()`, or pass
  `done_check=False` for the previous behavior. `simulate_voting_iterations(done_check=True)` runs the
  check before Done as clicks (`phase == "prompt"` rows, inside the budget; skipped when a check ended
  in the last 25 votes or its opening bands do not fit the budget left), so the first `done` row now
  follows the check; `done_check=False` (`CALIB_DONE_CHECK=0`) is the arm before. The end-of-budget
  check (`spot_check="end"` / `"weak"`, `phase == "check"` rows past `max_steps`) stays as the
  harness's measurement of the final line. Not priced.

- **The labels line keeps the head's count until the class model holds 6 held-out Goods, whatever its
  Bads** (issue #4798). `HEAD_COUNT_BADS` is unbounded (it was 32), so `head_count_serves` is the Goods
  half alone. With two to five held-out Goods past 32 Bads, the class model's cut ran to the corpus's
  end at beta 4 on 2.5% of FHIBE face clicks; no fix to `corpus_cut`'s positives total won on COCO.
  Priced as full sessions: Find's mean F-beta over votes 1-150 +0.008 to +0.032 on faces at beta 1/4 and
  1 and +0.004 / +0.014 at beta 4; COCO Better's Binary opening +0.001 at beta 1/4 and at 1,
  -0.002 at beta 4. `head_count_bads(32)` (`CALIB_HEAD_COUNT_BADS=32`) is #4786's gate.

- **A typed-query detector keeps its query's set past the quota until 30 labels on a single-vector
  space** (issue #4736). New `label_quota.QUERY_HOLD_LABELS` (30) and `query_holds(n_good, n_bad, *,
  patch_space, hold=QUERY_HOLD_LABELS)`: true on a known single-vector space (`training._patch_space_for`
  is `False`) below that many labels. `labelset_training._query_tier` (so `train_from_labelset` and
  `labelset_train_and_score(label_quota=True)`) gives the typed query's head while it holds, and
  `cached_head_is_current` refuses a cached trained head then. A patch space, or an unknown embedder, hands
  over at the quota as before. The eval harness's `simulate_voting_iterations(query_hold=)` (default the
  app's 30; `CALIB_QUERY_HOLD=0` is the hand-over at the quota) writes a held click's untagged row as the
  typed query's set with `app_trained` 0 and tags the head's rows `hold:head`. Priced as full sessions on
  COCO Better's Binary opening: +0.025 / +0.037 / +0.050 at beta 1/4, 1 and 4 over votes 1-25, +0.004 / +0.006 / +0.009, in every seed over 1-150.

- **While the class model is thin, the labels line is the head's count** (issue #4786).
  `LabelsLine.threshold` keeps, at every balance, what the Goods' centroid's count rule finds standing
  out in the head's own logit scores (`head_count_cut`) while the class model holds fewer than
  `HEAD_COUNT_BADS` (32) held-out Bads and fewer than `HEAD_COUNT_GOODS` (6) held-out Goods;
  `head_count_serves` is the gate. Train, Find, the no-refit re-cut and the eval harness all take it.
  Priced as full sessions at beta 1/4, 1 and 4: Find's mean F-beta over votes 1-50 +0.016 to +0.066
  on FHIBE faces and +0.003 to +0.011 on COCO Better's Binary opening, positive in every set. The harness's
  `vtscore.eval.live_threshold_rules.head_count_bads(0)` (`CALIB_HEAD_COUNT_BADS=0`) is the line before.

- **A detector made from a typed query gives that query's own set until it has a trained head** (issue
  #4758). Under the label quota, and before the first Good, `train_from_labelset(..., text_query=)` and
  `labelset_train_and_score(..., label_quota=True, text_query=)` install the typed query's head
  (`labelset_training.install_query_head`, new module `vtscore.detectors.query_head`) in place of the
  Goods' centroid or nothing: the query's unit vector as a `Linear(D, 1)` in the snapshot's text slot,
  cut at `text_sort_cuts`' display line at the detector's balance. `resolve_or_train_detector` reads the
  query off the detector's data (`detector_text_query`: `text_query`, else its first text example) and now
  returns a head for a detector with a query and no labels; `cached_head_is_current(det_ctx, labelset,
  text_query=None)` refuses a query head built from another query, and a centroid cached for a detector
  that now has one. `label_quota.TIER_QUERY` (`"query"`) is the tier `served_quota` reports for it.
  `is_quota_head` (the centroid or a query's head) replaces `is_centroid_head` where a head's own line
  is redrawn (`state.core`, `labels.sync`), and every scorer asks `head_score_embedder` for the space.
  The CLI scores such a detector as its query and emits `detector_query`. A detector without a query,
  or a snapshot with no text slot, gives the centroid and nothing as before. The eval harness follows:
  a run that opens on a typed query writes a row from its first vote, `detector_tier="query"` until
  the quota (`_query_test`, `step_trainers._query_step`, `StepModel.id_scores`);
  `simulate_voting_iterations(query_tier=False)` is the arm before. Priced on COCO Better's Binary
  opening: Find's F-beta over votes 1-10 +0.08 / +0.09 / +0.14 at beta 1/4, 1, 4.
- **No prompted spot check on face crops** (issue #4799). `detector_check_prompt` never reports
  `check_due` on a detector whose `media_type` is in the new
  `vtscore.training.thresholds.WEAK_CHECK_OFF_MEDIA_TYPES` (`{"face"}`, read by `weak_check_prompts`), so
  Autopilot runs no weak-separation check there and the Train tab does not call for one; `separation` is
  still reported, and the end-of-run check and the Check button stay. The eval harness's `spot_check`
  now defaults to `None`, resolved per run by `vtscore.eval.voting_iterations.production_spot_check`
  from the medias' `media_type`: `"weak"`, or `"end"` on faces, so a face study's default arm changes and
  `spot_check="weak"` is the arm before. Priced in #4778: on FHIBE's faces the prompt cost +0.007 to
  +0.018 of the objective's mean over votes 1-50 and nothing after the check; on COCO it pays, and most
  where it starts with fewest Goods, so no Good-count gate replaces the media type.
- **The trained head starts from the Goods' centroid** (issue #4785). Every production fit in
  `vtscore.detectors.training` (`train_and_threshold`, the vote path, the saved-origins path) now
  passes `LINEAR_SVM_PRIOR_HEAD` instead of `LINEAR_SVM_HEAD`, in every space. The eval harness's
  default head follows (`vtscore.eval.step_model.PRODUCTION_HEAD = "linear_svm_prior"`), so every
  study's default arm changes; `head="linear_svm"` is the arm before. Priced in #4776 and #4785:
  Find's mean F-beta over votes 1-50 +0.037 to +0.073 on FHIBE face crops, +0.004 to +0.007 on COCO
  Better's Binary opening; on its Region path AP +0.005 and F-beta -0.002 +- 0.002.
- **`python -m vtscore.eval --mode learned` measures the app's line** (issue #4971).
  `eval_learned_sort` and `run_eval` take `beta` (default `None`, resolved by `resolve_line_knobs` to
  `DEFAULT_BETA`) and pass it to `train_and_score`, so precision, recall and F1 are measured at the
  labels line the app draws under its default balance (#4452). They were measured at the Inclusion 0
  cut, which no user sees; `beta="off"` (the CLI's new `--beta off`) is that arm. A number pins a
  balance in `[0.25, 4]`. `LearnedSortMetrics` gains `threshold` and `beta`, the cut each category was
  measured at and the balance that drew it, and `DatasetResult.to_dict` writes both.
- **`SortResultsCache` bounds the rows it holds, not only its entries** (issue #4978). `store()`
  evicted only beyond `max_entries` (8), so re-sorting a 1M-item dataset a few times kept about 2 GB
  of ranking rows. It now also evicts least-recently-used rankings until those left hold at most
  `max_rows` rows between them; the newest ranking always stays, even alone over the cap, so a fresh
  sort can be paged. `SortResultsCache.__init__` takes `max_rows: int = SORT_CACHE_MAX_ROWS`, the new
  module constant (2,000,000). Additive.

- **The Goods' centroid's line counts the unvoted media only** (issue #4779). `fit_centroid` and
  `fit_centroid_head` take `line_mask` (one flag per score: which media the line counts); the app's
  `install_centroid_head` passes the media the labelset does not label (`_unvoted_mask`).
  `query_sort.cosine_sort_cuts` takes `exclude_ids` (default: the active detector's voted media) and leaves
  them, and any media at `EXAMPLE_SELF_COSINE` (0.9999) or above, out of an example sort's display line;
  the acquisition cut still reads every media. The harness's priced lines take a corpus,
  `<rule>~pool@<beta>` or `<rule>~unvoted@<beta>` (`CENTROID_LINE_CORPORA`), drawn over every media of
  the cell with the voted ones in or out.
- **The Goods' centroid's line looks past a standout first cosine from beta 1 up** (issue #4783).
  `CENTROID_LINE_RULE` is now `count_gap_floor_skip25_b1`: `count_gap_floor` below beta 1, and from
  beta 1 up the same composition with the drop `skip25` (when the widest drop is the first, the widest
  one below the second cosine if at least a quarter as wide). New: `CENTROID_DROPS` (each candidate's
  drop: `skip25`, `skip50`, `rank5`), `_top_gap_count(..., drop=)`, and `CENTROID_GATED` (a rule gated on
  beta 1, resolved by `centroid_cut` at the line's beta, so `CentroidLine.threshold_at` redraws the right
  one). Candidates `count_gap_floor_skip25`, `_skip50` and `_rank5` join `CENTROID_LINE_RULES`.
  `CALIB_CENTROID_LINE=count_gap_floor` is the harness arm before this change.
- **The Goods' centroid's line counts the widest drop too, and never cuts through it** (issue #4759).
  `CENTROID_LINE_RULE` is now `count_gap_floor`: `beta ** 0.708` times the larger of #4603's bulk excess
  and the number of cosines above the widest drop between neighbours in the top 11
  (`CENTROID_GAP_TOP` = 10), never keeping fewer than that drop's count. `CENTROID_LINE_RULES` gains the
  candidates priced beside it (`count_z3`, `count_z3.5`, `mirror_z3.5`, `gap`, `count_gap`, `gap_floor`,
  `count_gap_floor`; `CENTROID_COUNTS` lists the counts). `thresholds._count_line` splits into
  `_count_estimate(scores, z=, bulk=)` (n-hat, now at any bar and with a `"mirror"` bulk) and
  `_count_keep_line(scores, beta, n_hat)`; the typed query's line is unchanged. `count` stays available
  as the #4732 line, and `CALIB_CENTROID_LINE=count` is the harness arm before this change.
- **The Goods' centroid's line is the count line, at the balance** (issue #4732). `centroid_cut` takes
  `rule` (`CENTROID_LINE_RULES`: `midpoint`, the line before #4732; `text`; `guarded`; `count`, the
  app's `CENTROID_LINE_RULE`) and `beta`. `fit_centroid` returns the head, its threshold and a
  `CentroidLine` (the corpus cosines the line was drawn on: `threshold_at(beta)` redraws it,
  `acquisition_threshold()` is their midpoint); `fit_centroid_head` keeps its signature and gains
  `rule` / `beta`. The cut sits in the middle of the gap the line falls in, so a float32 head keeps
  exactly what the line keeps. `install_centroid_head` draws at the detector's own balance and keeps
  the line on `DetectorContext.centroid_line`, which `recut_detector_threshold` redraws and
  `detector_acquisition_threshold` samples at the midpoint of. `query_sort.cosine_sort_cuts` and
  `example_sort_cuts_from_paths` return an example sort's two lines (`TextSortCuts`: the centroid's
  display line and the midpoint). `simulate_voting_iterations` takes `centroid_line` (`None` the app,
  `"midpoint"` the line before) and `centroid_line_variants` (`"<rule>@<beta>"` rows tagged
  `gmm_variant="centroid_line:<rule>@<beta>"`). Behaviour change: a centroid head keeps far fewer
  media on a rare target.
- **A Good and 16 Bads get the trained head, and Autopilot's Good walk can run dry** (issue #4731).
  `vtscore.detectors.label_quota` gains a second quota, `DRY_BAD_QUOTA` (16, Autopilot's
  `moreDryRun`): a labelset with a Good and that many Bads is `TIER_TRAINED`. `LabelQuota` takes
  `dry_bad_quota` (default `DRY_BAD_QUOTA`; `None` is the pre-#4731 rule), `label_quota()` takes it
  as a keyword, `as_dict()` reports it, and `goods_owed` / `bads_owed` are 0 whenever a head is
  given. Behaviour change for a library caller: `train_from_labelset` trains the head for 1-2 Goods
  with 16 or more Bads, where it stored the centroid. The eval harness ports Autopilot's new Good-phase
  exit - `moreDryRun` picks in a row without a Good, with a Good in hand, end the Good phase and spend
  the More walk - as `autopilot_flow.next_phase(good_ran_dry=)` and `AutopilotFlow(good_dry_run=)`
  (default `MORE_DRY_RUN`, `None` the pre-#4731 arm), and `simulate_voting_iterations` takes
  `good_dry_run` / `quota_dry_bads` (`None` the app, `"off"` the pre-#4731 arm, or a count).

- **Autopilot's photo opening drops the More walk** (issue #4740, from #4671). `vtscore.eval.autopilot_flow.MORE_TARGET`
  is `0` (was `20`) and `vtscore.eval.startup_schedule.PRODUCTION_STARTUP` is `"g3@top,b4@mid"` (was
  `"g3@top,b4@mid,g20+dry1/16@top"`), mirroring the app's `moreToStart: 0`: on a photo dataset the phase machine goes
  Good, Bad, then Hard. #4671 scored the walk against the opening without it on the objective, every run at every
  vote: the walk won votes 1-25 and lost from vote 23 on, at every preset. `MORE_DRY_RUN` still ends a document
  dataset's walk (#4488), and an explicit `more_target` still runs one. A study whose control arm should keep the
  walk passes `CALIB_STARTUP_SCHEDULE=g3@top,b4@mid,g20+dry1/16@top`.

- **`SiftMatcher.verify_many` fits a batch's RANSAC pairs on a thread pool** (issue #4516).
  `_fit_similarity` is now `_ransac` (the `cv2.estimateAffinePartial2D` call) followed by
  `_similarity_stats`. The stats make the same ufunc calls that `np.median`,
  `np.linalg.norm`/`det` and `mean` made, so every `MatchStats` field is bit-identical.
  `_fit_similarity_many` runs the cv2 calls of a batch of 128 or more pairs on up to 4 threads
  (`_ransac_workers`: the affinity mask, capped), then computes the stats in the calling thread.
  RANSAC per Good on a V100 drops from ~0.8 s to ~0.3 s.

- **A detector keeps its balance on its JSON** (issue #4665). The new `vtscore.detectors.balance`
  stores F-beta's beta as a top-level `"beta"` (`BETA_KEY`) beside the labelset: `stored_beta(data)`,
  `valid_beta(raw)`, `detector_stored_beta(detector_id)` and `keep_beta(det_ctx, value)`.
  `vtscore.state.get_beta()` now seeds the active detector's first read from the balance its
  detector keeps, and only then from `CoreConfig.from_settings().beta`; the new
  `vtscore.state.detector_beta(ctx)` does the same for any context, and
  `seed_detector_beta(ctx, data)` seeds one the registry cannot name from the JSON its caller holds.
  `set_beta` writes the active detector's file as well as persisting the `"beta"` setting.
  Behaviour change for a library caller: `train_and_threshold(det_ctx=...)` cuts at `det_ctx`'s own
  balance rather than the active detector's (they are the same context on every live path), and
  `resolve_or_train_detector`'s throwaway context and the CLI's per-detector context are seeded
  from the detector's JSON, so a cold train, an AutoFind and `--autodetect` draw each detector's line
  at the balance it keeps. `recompute_detector_thresholds(beta)` cuts a detector that has not read
  its balance yet at the one it keeps, `beta` only when it keeps none. A detector JSON with no
  `"beta"` behaves exactly as before.

- **The eval harness can draw a share of Autopilot's picks the way the spot check does** (issue #4482).
  `simulate_voting_iterations` takes `band_share` (`None`, the default and the app; or N: one in N of the
  picks past the opening is drawn uniformly within one band of the unvoted ranking, cycling through the bands
  a check starts from, and logged with phase `"band"`), with the pick rule in
  `vtscore.eval.al_strategies.band_pick`. An experiment arm; the app is unchanged.

- **The eval harness can walk Autopilot's More on the detector's top** (issue #4637). `simulate_voting_iterations`
  takes `more_walk` (`"seed"`, the default and the app: the top of the typed query's sort; or `"detector"`: the More
  walk takes the top of the step's detector ranking, and its steps record `app_trained = 1`), and
  `vtscore.eval.autopilot_flow.app_has_detector` takes `more_shown`. An experiment arm; the app is unchanged.

- **Under the label quota a labelset gives the Goods' centroid, not a trained head** (issue #4643).
  `vtscore.detectors.labelset_training.train_from_labelset` - the app's Test, AutoFind,
  detector load and CLI - now follows the new `vtscore.detectors.label_quota`: with no Good that
  resolved it returns `False`; under `GOOD_QUOTA` (3) Goods or `BAD_QUOTA` (4) Bads (Autopilot's
  quorum) it stores the Goods' centroid head and returns `True`, **one Good and no Bad
  included**; with both met it trains as before. Behaviour change for a library caller: at 1-2
  Goods or 1-3 Bads the stored model is a centroid head, not the SVM, and there is no switch
  back: a head fitted to that few labels is what the rule exists to stop. The centroid is the new
  `vtscore.detectors.centroid_head`: `fit_centroid_head(goods, score)` returns a `Linear(D, 1)`
  ranking by cosine to the unit mean of the Goods, cut at the two-Gaussian midpoint of those
  cosines on the scored corpus (threshold `CENTROID_THRESHOLD`, 0.5, balance-blind), so every
  scoring path and a portable weight export take it as they take the linear SVM;
  `is_centroid_head` tells them apart. `labelset_train_and_score` takes `label_quota`
  (default `False`, the Train view's learned sort; a cold Find passes `True`), and
  `model_loading.cached_head_is_current` refuses a trained head while its labelset is under the
  quota. `install_centroid_head` drops the trained head's re-cut caches, so a balance change
  leaves the centroid's line where it is. The eval harness's default arm follows
  (`simulate_voting_iterations(label_quota=None)`): a row from the first Good, the centroid's
  test metrics under the quota, and a `detector_tier` column; `label_quota=False` is the
  pre-#4643 arm.

- **The eval harness can hold Autopilot's Smart light yellow** (issue #4359). `simulate_voting_iterations`
  and `vtscore.eval.autopilot_flow.AutopilotFlow` take `smart_gate` (`"app"`, the default and the app,
  or `"never"`: the phase decision reads Smart as yellow, so a session stays in `hard`). A bound
  for re-keying Smart; the app is unchanged.

- **Autopilot samples at a target pick precision under the balance** (issue #3546). `vtscore.state.core.detector_acquisition_threshold`
  now returns the score where the labels line's corpus posterior falls below the new
  `vtscore.training.thresholds.ACQUISITION_TARGET_PRECISION` (0.5), via the new
  `target_precision_threshold(line, p)` read off `ctx.labels_line`; the line - 4 re-cut
  (`ACQUISITION_INCLUSION_OFFSET`, unchanged) is its fallback with no labels line. Set the
  constant to `None` to restore the re-cut. The eval harness's default arm follows
  (`resolve_acquisition_target`); `simulate_voting_iterations` takes `acq_target_p` (`None` = the app,
  `"off"` = the offset cut, a number pins it) and `acq_origin` (`"line"`, or `"inclusion"`: the old
  Inclusion-knob origin for the offset). Priced in `docs/experiments/2026-10-07-acquisition-cut-3546/`.

- **A typed-query sort's display line takes the balance** (issue #4603).
  `text_sort_cuts(scores, rule=None, beta=None)` and `text_sort_threshold(..., beta=None)`:
  at `beta <= TEXT_SORT_COUNT_MAX_BETA` (1) the guarded rule draws the line by count
  (branch `"count"`). It keeps the top `round(beta ** TEXT_SORT_COUNT_EXPONENT * n_hat)`, where
  `n_hat` is the excess over a Gaussian bulk (median, 1.4826 x MAD) above
  `median + TEXT_SORT_COUNT_Z * sigma` (z = 4) and the exponent puts c at 3/8 for beta 1/4.
  `beta=None`, beta above 1, a sort under `TEXT_SORT_COUNT_MIN_SCORES` (50), or one with no
  spread keeps the guarded line. `acq_threshold` never moves with beta.
  `query_sort.text_sort_active(query_vec, snap=None, beta=None)` reads the active balance
  (`vtscore.state.get_beta`) when `beta` is `None`.

- **The CLI calls the settings' detector list AutoFind** (issue #4615). The
  app renamed its AutoRun (and the Settings' *Auto-Find*) to AutoFind, so
  `vtscore.cli`'s plan heading reads `AutoFind detectors (N):` and its two
  no-detector messages say *AutoFind*. Only printed text changed: the
  `autofind_detectors` settings key and every function name are as before.

- **A typed-query sort draws two lines, and the guarded one is the display default** (issue #4136).
  `vtscore.training.thresholds.text_sort_cuts(scores, rule=None)` returns a frozen
  `TextSortCuts(threshold, acq_threshold, branch)` from one mixture fit: `threshold` is the
  display line under `TEXT_SORT_CUT_RULE`, and `acq_threshold` is the shipped midpoint
  (`calculate_gmm_threshold`) under every rule, which `text_sort_acquisition_threshold(scores)`
  also returns on its own. `TEXT_SORT_CUT_DEFAULT` is `"guarded_tail"`: `text_sort_threshold`
  now draws #3826's guarded line unless `VTSEARCH_TEXT_SORT_CUT=gmm_midpoint`; it was
  `"gmm_midpoint"` while the line was also Autopilot's sampling position. The eval harness's
  Bad phase (`al_strategies._sort_threshold`) and the `@mid` schedule cut read the acquisition
  cut, so an opening's picks no longer move with the display rule.
  `vtscore.training.query_sort.text_sort_active(query_vec, snap=None)` returns `(results, cuts)`
  for the text route; `cosine_sort_active` is unchanged in signature and returns the display
  line for `role="text"`.

- **A test's walk below the line runs to its budget when there is a class model** (issue #4542).
  With `posteriors` given, `LineTest.misses_walk()` no longer stops at a dry band and
  `line_phase` no longer ends the misses phase on `LineBudgets.misses_width`: the walk goes
  one band deeper a round until `misses_picks` is spent or the bands run out. #4523 priced it:
  the recall range held the truth in 13-38% of sessions at the old stops and 75-94% walking
  to the budget, for about 30 more picks. `dry_run_share` and `misses_width` now govern only
  a test with no class model (`posteriors=None`), whose walk keeps its dry-run stop.
  `LineBudgets`' defaults are unchanged and are now the priced values. `LineTest.as_dict()`
  gains `class_model`.

- **A test's draws are read at any count** (issue #4524). `LineTest.estimate_at(count,
  beta=None)` returns the `EdgeEstimate` the line would ship if it kept the top *count*,
  from the same joint draws as `estimates()`: exact at a band edge, a band's positives
  split in proportion inside one. The draws are cached until the next label. The app's
  Test verdict reads it for the line each balance preset would draw.

- **The CPU Stage 1 keeps a float32 tile matrix** (issue #4514). `_float32_matrix` converts the
  fp16 matrix once per page set (torch's vectorised conversion), `_cpu_page_max` multiplies it
  directly, and `exact_page_scores` reads it when present. numpy's per-call conversion was 95%
  of a CPU click at 50,000 pages. The copy doubles the matrix's memory, on the CPU path only.

- **Tiled Stage 1 orders on an exact score** (issue #4481). The page scorers return each
  page's best (query, tile) pair (`PageMax`, `page_max_from_tiles`, `_gpu_page_max`,
  `_cpu_page_max`), and `tiled_stage1` orders on that pair recomputed in float64
  (`exact_page_scores`), then snapshot order. `_gpu_page_scores` is gone. With OpenBLAS
  pinned, V100 and L40S nodes give the same Stage-1 and verified-head order in 24 of 24
  diagnostic steps (12 of 24 before).

- **A spot check is due when the labels separate weakly** (issue #4496).
  `LabelsLine.separation` is the labels' d' in the spread the line was cut
  with; `weak_check_due(separation, n_votes, votes_at_last_check)` is the rule
  the app and the eval harness share (`WEAK_SEPARATION_D` 1.5,
  `WEAK_CHECK_MIN_VOTES` 10, `WEAK_CHECK_COOLDOWN` 25).
  `detector_balance_state` adds `separation` and `check_due`, counted from the
  new `DetectorContext.check_ended_votes`. The harness's default arm is now
  `spot_check="weak"` (`weak_phase="learned"`: only past Autopilot's
  opening): a prompted check's picks are clicks inside the voting budget, and
  frames record on them. Runs that never prompt are unchanged.

- **The document stop** (issue #4488). `labeling_progress.dry_run_status`
  counts the standing non-Good votes cast since the last Good (green at
  `DRY_RUN_TARGET = 16`), and `document_labeling_status` is a tiled
  dataset's labeling status: `stop_rule: "dry_run"`, the readout, and Smart /
  Stable / Span `off`. The Autopilot port follows the app:
  `next_phase(dry_run_stop=, ran_dry=)` and `AutopilotFlow(dry_run_stop=)` walk
  with no Good target, in retrain mode too, and running dry is `done`.

- **The labels line's spread floor follows the corpus** (issue #4492).
  `class_score_model` keeps the raw pooled spread (`ClassScoreModel.sigma_raw`,
  `floored()`); once a corpus is known, the class model and the corpus's
  negative bulk are floored at `RELATIVE_SIGMA_FLOOR` (0.5) × that corpus's
  robust logit spread (`corpus_sigma_floor`) rather than an absolute 0.25.
  `fit_corpus` and `corpus_posteriors` take the floor as `floor=`. The
  parametric fallback, with no corpus, keeps `MIN_LOGIT_SIGMA`.
- **When the labels' Bads are a random sample, the labels line models the negatives with
  their own scores** (issue #4490). `class_score_model` keeps the Bads' sorted held-out
  logit scores on the model (`ClassScoreModel.neg_logits`, compared and summarised by
  neither `==` nor `as_dict`) when there are at least `RANDOM_BADS_MIN` (100), never from
  the in-sample fallback. `_line_on` reads them: when they are at most
  `RANDOM_BADS_MAX_ENRICHMENT` (2) times over-represented in the corpus's top
  `RANDOM_BADS_TOP_SHARE` (5%), each item's chance comes from the labels' Good normal
  against a kernel density of the Bads, the positives' share fitted by EM, and the line
  is the same `corpus_cut` over them; `LabelsLine.bads_shape` says which. Otherwise the
  line is unchanged. A labelset from an exhaustively labelled dataset gains +0.155 /
  +0.085 / +0.039 F-beta at 1/4, 1, 4 on the review's full-label ceiling; no session
  within 150 clicks changes. `line_test_arm.row_from_snapshot` restores the Bads' scores
  from a snapshot's folds, so its replay still matches the run.
- **Withheld-half snapshots carry the calibration folds and the images' ids, and the
  ceiling leaves one** (issue #4490). Every `test_score_sink` entry gains `fold_scores`,
  `fold_labels` and `fold_index` (the step's held-out scores of its votes, from which
  `class_score_model` is rebuilt exactly) and `ids` (the withheld images, in score order).
  `_skyline_arm_rows(test_score_sink=...)` appends a `phase="ceiling"` entry for the
  full-label model: the withheld half's scores and labels, its Find line's class model and
  its folds. A line rule that changes the class model can be priced post hoc on a session
  or on the ceiling without re-training either.
- **The full-label ceiling's rank frame records Find's labels line** (issue
  #4486). `_skyline_arm_rows` draws the labels line from the skyline's own
  calibration folds (`_skyline_fit_and_score(details_sink=...)`), fits its
  corpus side on the withheld half, and records what it keeps at each preset
  (`test_line_k_b025/b1/b4`); it was -1. The skyline row itself is unchanged:
  still the oracle's cut on the test labels.
- **The rank frames record the app's line at the app's presets** (issue
  #4471). `RANK_FRAME_BETAS` is `(0.25, 1.0, 4.0)` (was `(0.5, 1.0, 2.0)`),
  with columns `test_line_k_b025` / `_b1` / `_b4`. Under the default arm the
  count is what the labels line (#4452) keeps on the test half, from the same
  fit the headline row cuts at the run's beta (so the two agree exactly), or
  what the retrain's fallback cut keeps when no class model exists; it can be
  0. A forced `walk_shape` arm still records the count line.
- **`BALANCE_PRESETS` is `(0.25, 1.0, 4.0)`** (issue #4448; was
  `(0.5, 1.0, 2.0)`): the presets' ends are `BETA_MIN` and `BETA_MAX`. The
  spot check's start (`balance_schedule`) is unchanged: 32 at beta <= 1, 128
  above.
- **The balance's line from the labels alone** (issue #4452). New
  `vtscore.training.thresholds.labels_line`: `ClassScoreModel` /
  `class_score_model` (the calibration folds' held-out Good and Bad scores as
  two normals of one spread on the logit scale; the head's in-sample scores
  stand in with one Good), `estimate_positives`, `corpus_fit` and
  `corpus_prevalence` (a 2-part fit of a corpus's unvoted scores, the labels'
  Good component fixed and the bulk of negatives fitted as `CorpusNegatives`,
  guarded by a counted bound), `corpus_posteriors` (each unvoted item's chance
  of being a positive, from a 3-part fit with the labels' Bad component),
  `corpus_cut` (the cut maximising expected F-beta with TP the running sum of
  those chances, the total from the 2-part fit and the returned size counted;
  between items), `labels_line_threshold` (the parametric cut at a prevalence,
  for a line with no corpus scores), `LabelsLine` (`threshold(beta)`,
  `on_corpus(...)` to re-fit the corpus side on another corpus) and
  `fit_labels_line`. Every retrain fits it
  and parks it on `DetectorContext.labels_line`; under a balance it is the
  line (no count, no cap), the re-cut moves it with beta, and a Find over a
  new dataset re-fits only the corpus side. `balance_state(...,
  threshold=)` counts what a threshold keeps of the ranking; `check_shape`
  is `advisory` at every beta. The eval harness's default arm draws the same
  line on the sim set and cuts the withheld half at Find's threshold; its base
  calibration rows gain `train_threshold`, `train_prevalence` and
  `find_prevalence`, and a forced `walk_shape` runs the count line as an arm.
  `simulate_voting_iterations` gains `sim_size` (train on a seeded subsample
  of the sim set) and `test_score_sink` (the withheld half's scores and
  labels, for Find scenarios drawn after the run).
- **A balance walk's effect on the line follows the preset** (issue #4427).
  `check_shape(beta)` is `advisory` at beta <= 1 and `trim` above:
  `balance_count` / `balance_line` ignore a finished walk under `advisory`
  (the line keeps the unchecked rule's count) and take its end under `trim`;
  `SpotCheck.start_balance` defaults `shallow_only` to the shape (the walk
  may only step shallower under `trim`); `BalanceState` gains `shape` and
  `audited`. The eval harness's `walk_shape` (`None` the app's, `"walk"` the
  full walk whose end moves the line, `"advisory"`, `"trim"`) replaces the
  day-old `walk_advisory` / `walk_shallow_only` knobs, and its rows gain
  `check_audited`.
- **Reverted the day after (issue #4427): `ACQUISITION_ARGMAX_FACTOR` is
  `None`**, so the balance keeps the line − 4 re-cut; `acquisition_count` /
  `acquisition_threshold` return `None` with no factor and the harness's
  default arm follows (`resolve_acquisition_factor(None, beta)` is `None`);
  a number still runs the rank-cut arm.
- **The acquisition cut under a balance is half the F-beta argmax's depth**
  (issue #4409; `docs/experiments/2026-10-01-acquisition-fbeta-4409/REPORT.md`).
  `acquisition_count` / `acquisition_threshold` give the rank and the score
  at `ACQUISITION_ARGMAX_FACTOR` (0.5) of the mixture's F-beta argmax over
  the unvoted ranking; `detector_acquisition_threshold` takes the detector's
  `beta` and returns it, falling through to the line − 4 re-cut with no
  mixture estimate. The eval harness's default arm follows
  (`resolve_acquisition_factor`, the `acquisition.balance_cut` mirror of the
  sync gate): `acq_p_crossing=None` under a balance is the shipped factor,
  `"off"` (`CALIB_ACQ_P_CROSSING=off`) the offset cut, a number the arm.
- **A collapsed mixture fit is no estimate, and a balance check always
  starts** (issue #4419). On a tiny ranking the vote-anchored mixture can
  land its high component on the top two scores alone (a standard deviation
  under 1% of the score range, `MIXTURE_MIN_STD_SHARE`); its posterior then
  puts no mass on anything else, and both the floor's and the balance's
  unchecked line kept one item. `mixture_posterior` now treats such a fit as
  none, so the unchecked line keeps the schedule's cap as #4389 intended. The
  balance walk's recall denominator comes from the new `walk_positives`: the
  mixture's count when it has one, else the balance's cap lowered to the
  unvoted count, so `POST /api/precision-check/start` no longer refuses with
  "No score model to read recall against" and the harness's end-of-run check
  runs in the same cases.
- **The line's default preference is the balance** (issue #4413).
  `DEFAULT_LINE_PREFERENCE` is `"balance"`: `vtscore.state.line_knobs()` hands
  every retrain and re-cut the detector's beta (`DEFAULT_BETA`, 1.0, until
  set) and the floor only under `line_preference="floor"`, which is
  deprecated with `min_precision` and goes next release. The eval harness's
  default arm follows: `simulate_voting_iterations(min_precision=None,
  beta=None)` now draws the line at the balance (the new
  `vtscore.training.thresholds.resolve_line_knobs`, the harness's counterpart
  of `line_knobs` and the `thresholds.line_preference_default` mirror of
  `scripts/gates/check-eval-app-sync.py`); `min_precision=<P>` is the floor arm and
  `"off"` the Inclusion arm as before, and a non-zero `inclusion` is refused
  under a balance as it was under a floor. `aim_words(state)` says which
  preference an unchecked set was exported at ("aiming at 25% right" / "at
  F1") for the CLI's and AutoRun's log lines, whose results now carry
  `balance` beside `floor`.
- **The unchecked line is the smaller of the schedule's count and the
  mixture's** (issue #4389, the owner's ruling on #4383). Before any spot
  check - AutoRun, the CLI, a cold Find and every session before its first
  check - `floor_count` / `floor_line` / `floor_state` take a `proposal`,
  the count the new `mixture_count(ranking, min_precision, labels,
  also_voted)` reads off a 2-component mixture fitted on the ranking's
  scores and anchored on the votes (`anchored_gmm_fit`): the deepest top
  *k* whose mean high-component posterior meets the floor. The count is
  `min(schedule candidate, proposal)`, never more than before. The fit is
  memoised on the `LineRanking` (`mixture`), one per ranking, on the first
  caller's anchors: the retrain's training labels (`train_and_score`,
  `train_and_threshold`, `_train_and_score_xy` and `_fused_threshold` take
  `labels=`), or the human votes for a ranking a cold Find built
  (`vtscore.state.core.detector_line_labels` / `detector_line_proposal`).
  The eval default arm does the same (`_safe_threshold_for_step(labels=)`).
  `labeled_media_labels` joins `labeled_media_ids` in `labelset_training`.

- **The precision floor's spot check walks the ranking in bands** (issue
  #4388, the owner's ruling on #4383). `SpotCheck.start` now takes the whole
  unvoted ranking (ids in rank order) rather than a fixed candidate, cuts it
  into bands (the top 8, the next 8, 16, 32, ...), audits each band with 5
  uniform picks, and walks: one band deeper while the band-weighted share of
  right picks meets the floor, one shallower while it does not, stopping on
  the first reversal. The line keeps the deepest set that met the floor
  (`confirmed`, a band edge) or the first band (`short`, 8 items) instead of a
  halving candidate that bottomed out at 32. New: `BAND_BASE`, `band_edges`,
  `bands_for`, `WALK_START` / `WALK_DEEPER` / `WALK_SHALLOWER`,
  `SpotCheck.estimate`, `SpotCheck.band_counts`, `SpotCheck.band_ids`, the
  `start_count=` keyword, and `bands`, `band`, `direction` and `estimate` in
  `SpotCheck.as_dict`. Changed: `check_schedule(P).rounds` is the bands the
  walk audits before its first verdict (5 at 10%, 4 at 25%, 3 at 50% and
  above) and `.picks` is 5 at every floor below 1; `rounds_for` counts bands;
  `range_tail` is the tail each band's interval gets over the set's bands;
  `SpotCheck.range` is the size-weighted mean of the bands' intervals;
  `SpotCheck.candidate_ids` is `ranking_ids`. The eval default arm runs the
  same walk (`spot_check="end"`), one row per band.

- **Python 3.11 or later is now required** (issue #4385). `requires-python`
  moves from `>=3.10` to `>=3.11`, since Python 3.10 reaches end of life in
  October 2026. No API changes.

- **The eval harness refuses a non-zero `inclusion` under a precision floor**
  (issue #4361). A set floor wins over the knob, so under one `inclusion`
  only re-weighted the `cost` column and never moved the line.
  `simulate_voting_iterations`, `run_voting_iterations_eval`,
  `run_voting_iterations_eval_from_pickles` and `run_al_benchmark` now raise
  `ValueError` for `inclusion != 0` unless `min_precision="off"` (the
  Inclusion arm); the grid drivers raise before their first cell. `inclusion=0`
  and the Inclusion arm are unchanged. `run_al_benchmark` gains
  `min_precision` (additive, default `None`: the app's own floor), and
  `python -m vtscore.eval.al_benchmark` gains `--min-precision` (a floor in
  `(0, 1]`, or `off`), without which `--inclusion` other than 0 is refused.

- **The precision floor's line is a set the spot check measures** (issue
  #4272). Under a floor, `train_and_threshold` / `train_and_score` /
  `labelset_train_and_score` / `run_learned_sort` and
  `recut_detector_threshold(ctx, min_precision=...)` now cut at the last of
  the top *count* unvoted items of the haystack - the set the detector's last
  spot check ended on, or the floor's starting candidate (128 / 64 / 32 at
  10% / 25% / 50% and above) - never at the Inclusion 0 fallback.
  `reporting_line` is unchanged as library API but the app no longer draws
  its line through it under a floor, and `precision_floor_cut` /
  `PrecisionFloorEstimate` stay as the estimator behind the Find Stats curve.
  - `vtscore.state.core.detector_floor_state` now returns
    `{min_precision, status, count, range, schedule}` with `status` in
    `unchecked` / `confirmed` / `short` (`FLOOR_STATES`), or `None` with no
    floor; the `promised` / `unreachable` / `insufficient_evidence` states and
    the `calibration_positives` / `min_calibration_positives` fields are gone.
  - `detector_line_inclusion` returns `None` under any floor: a set, not an
    inclusion, draws the line.
  - CLI autodetect's `detector_unpromised` event is now `detector_unchecked`,
    with `detector`, `min_precision`, `status` and `count`; every result's
    `floor` carries the new state.
  - `vtscore.datasets.vote_provenance.FLOWS` gains `check`, the flow a spot
    check's votes are recorded with (`CHECK_PROVENANCE`); it does not
    `calibrates_precision`.
  - Eval: `simulate_voting_iterations` gains `spot_check` (`"end"`, the
    default, runs the check once the voting steps are spent, its votes cast and
    trained on, one row per round with `phase == "check"` past `max_steps`;
    `"off"` never checks). The frame's `floor_status` values are the new
    states, `calibration_positives` is replaced by `floor_count`, `range_lo`,
    `range_hi`, `check_labelled`, `check_right` and `check_stale`, and
    `_safe_threshold_for_step` takes `check=`.

- **Autopilot's opening walks for more goods** (issue #4282, measured by #4222).
  After the 3-good / 4-bad quorum a new phase, `more`, goes back to the top of
  the seed sort until the labelset holds `MORE_TARGET` (20) positives or
  `MORE_DRY_RUN` (16) walk picks in a row held none, then hands over to `hard`.
  `vtscore.eval.startup_schedule.PRODUCTION_STARTUP` is now
  `"g3@top,b4@mid,g20+dry1/16@top"` (was `"g3@top,b4@mid"`), and the harness's
  default arm runs it natively: `vtscore.eval.autopilot_flow` gains the `more`
  phase, `MORE_TARGET` / `MORE_DRY_RUN`, `next_phase(..., more_target=,
  more_done=)` and `AutopilotFlow(more_target=, more_dry_run=)`, all keyword
  arguments with defaults. `vtscore.datasets.vote_provenance.PHASES` accepts
  `"more"`. A study's default arm now differs from runs before this change:
  on COCO Better at vote 150, +0.051 AP at the 0.44% pool and +0.030 at 0.1%,
  with −0.036 / −0.067 at vote 25 while the walk runs.

- **`vtscore.state.core`'s floor helpers drop their Inclusion argument** (issue
  #4269). `recompute_detector_thresholds(min_precision)` (was
  `(inclusion_value, min_precision)`) and
  `detector_line_inclusion(ctx, min_precision)` (was
  `(ctx, inclusion_value, min_precision)`), both unreleased since #4245. A
  detector with no floor is re-cut at Inclusion 0. `user_inclusion()` is gone,
  as are `DetectorContext.inclusion` and the private `_get_inclusion` /
  `_set_inclusion`: there is no per-detector Inclusion left to hold.
  `is_status_cache_fresh(label_history, inclusion_value=0)` gains a default, as
  its siblings have.

- **Smart no longer prices at the caller's inclusion** (issue #4243).
  `calculate_error_cost_over_time`, `compute_labeling_status`,
  `analyze_labeling_progress` and `cached_indicator_history` still take
  `inclusion_value`, which picks the progress cache to read, but every cost
  they report is FPR + FNR at each model's `smart_threshold`. Before, it was
  priced at `inclusion_value` at the served threshold. Identical at inclusion 0.

- **`generate_image_dataset` draws a small world of cartoon smiley faces**
  (issue #4240). The two ideas (a smiley, or shapes, on a plain background at
  256x256) become three kinds at 512x512: a `face` in one of seven colours
  with one of seven expressions, `shapes` (stars added), and a `scene` of
  several small faces and shapes; backgrounds gain polka dots, stripes, checks
  and gradients. File names are `face_` / `shapes_` / `scene_` plus the index
  (were `smiley_` / `shapes_`). Each picture is now seeded on `(seed, index)`
  rather than `seed + index`, which had made two seeds share nearly every
  picture - so a `(count, seed)` still always gives the same files, but not
  the files it gave before. The signature is unchanged.

- **The `synthetic` importer takes a `seed`** (issue #4240): a third,
  optional field (default `1`; the seed used to be a fixed `42`), recorded in
  the origin. Its cache folder is now `<media_type>_<size>_seed<seed>`, plus a
  `_v<n>` for a generator whose drawing has changed, so no cache written
  before this is reused.

- **Context-registry lookups no longer take `_state_lock`** (issue #3869).
  `get_context`, `get_detector_context` and `list_loaded_*_ids` now hold only
  `_context_registry_lock` - a plain `Lock` guarding the two registry dicts'
  membership, taken across a dict operation and nothing else. Membership is
  the only thing they read, and taking the lock that a vote, a training pass
  or a dataset load holds for seconds meant an app's per-request
  `X-Dataset-Id` / `X-Detector-Id` resolution blocked for the whole of a long
  operation - so the routes explicitly exempted from the state sync (the
  spinner poll, the SSE reconnect) queued behind it anyway. Writers are
  unchanged from the outside: they take `_state_lock` first and the registry
  lock inside it, an ordering that is one-way. New alongside them:
  `rekey_dataset_context(old_id, new_id)`, so a re-key goes through the
  registry lock rather than mutating `_contexts` directly, and
  `loaded_detector_contexts()`, a snapshot for callers that want to walk every
  loaded detector without iterating the live dict.

- **The threshold's mixture fit is `vtscore`'s own EM, not sklearn's** (issue
  #3585). `fit_score_gmm` fitted two Gaussians over one dimension with
  `GaussianMixture(n_components=2, random_state=42)` - full-covariance machinery
  and a k-means init on a problem whose covariance is a scalar. It is now a
  deterministic 2-means init (`_two_means_init`) plus the same EM loop the
  anchored refit uses with no anchors (`_plain_em`), stopped where sklearn
  stopped it: when an iteration improves the mean log-likelihood by less than
  `_EM_LOGLIK_TOL` = 1e-3.

  **This moves the fit**, so it is licensed by measurement rather than by
  argument: a different starting point lands EM elsewhere inside its tolerance
  and sometimes in a different basin, and that reaches the green/red line
  through the per-fold quantile and `snap_cut_to_sample`. Gated on 84 cells of
  captured production inputs, it changes the admitted set on 7.0% of 2,258 fold
  cases by a median of 2 medias - where keeping sklearn and changing only
  `init_params="k-means++"` changes 16.1% by a median of 11.5, so the
  replacement is *more* faithful to the incumbent than the smallest perturbation
  of the incumbent. 7.3x cheaper per fit, 12.3x at `_GMM_MAX_SAMPLES`, and 1.7x
  on a whole cosine/text sort.

  The pre-#3585 fit stays in the module as **`fit_score_gmm_sklearn`**, unused
  by production, so the equivalence can be re-measured rather than believed.
  What was measured is in
  `docs/experiments/2026-09-13-gmm-init-3585/REPORT.md`.

- **The anchored refit stops on its own log-likelihood, not on a parameter
  delta** (issue #3825). `fit_anchored_score_gmm` - the estimator behind the
  shipped decision threshold - ran `_anchored_em` until no parameter moved by
  more than 1e-8. On real fold haystacks that criterion is not slow but
  **unreachable**: measured over 4,493 production refits it ran a median of 113
  iterations, and **26.5% of them exited on `max_iter` rather than converging**
  (given twice the budget, 10.7% still do). After #3585 made the initialiser 5x
  cheaper, that loop was 92.9% of a fold's fit.

  It now stops on `_ANCHORED_EM_LOGLIK_TOL` = **1e-8**, and on the likelihood of
  *this* estimator - the weighted semi-supervised objective the anchored M-step
  ascends, anchors included - rather than the free sample's alone, which under
  that M-step is not monotone (it falls on 36.6% of iterations). The two are the
  same arithmetic when there are no anchors, so `fit_score_gmm` is unaffected
  bit for bit.

  **The tolerance is deliberately not sklearn's 1e-3.** That value is correct
  for `fit_score_gmm` and transferring it here is a regression worth +0.026 +/-
  0.006 of cost over 114 paired trajectory cells, because at 1e-3 the refit
  halts before the minority component has migrated to the high mode. At 1e-8 the
  refit is 1.9x cheaper, the admitted set moves by a median of zero (p90 one
  media in two thousand), and non-convergence falls to 7.4%. Measured in
  `docs/experiments/2026-09-13-anchored-em-stop-3825/REPORT.md`.

  `_anchored_em` and `fit_anchored_score_gmm` also take an optional `stats`
  dict, filled with `n_iter` / `converged` / `loglik`.

- **The voting simulation's app arm is now `trainer="app"`, not `trainer="mlp"`**
  (issue #3764). `vtscore.eval.voting_iterations.simulate_voting_iterations`
  takes two knobs that both read as "which model?", and they used to collide on
  the string `"mlp"`. `trainer` picks the **pipeline** — `"app"` is VTSearch's
  own (`train_model` plus production fold calibration), anything `svm_*` is a
  standalone estimator that thresholds itself — while `head` picks **what that
  pipeline fits**, defaulting to the shipped `linear_svm`. So the old
  `trainer="mlp"` trained no MLP, and meant something different again from
  `SWEEP_TRAINERS["mlp"]` in the label-curve sweep, which genuinely is one.

  The retired spelling is still accepted on input and normalised to `"app"`, so
  archived launch scripts keep running unchanged; the `trainer` **result column
  now records `app`**, which is the one visible break. Frames written before
  this change keep the old value, so read a mixed corpus through a normalising
  load (`scripts/experiments/mlp_vs_svm/summarize.py` does exactly that).

  The error raised for `head=` on a standalone estimator now says which knob
  the caller wanted.

- **`JOB_MANAGERS` is now the single registry of every module-level
  `JobManager`, with visibility carried by the manager** (issue #3404). It
  previously held only the managers surfaced by `/api/jobs/active`, which
  forced `reset_all_async_jobs_for_tests()` to re-list the hidden ones by
  hand — and that second list went stale, leaving `archive_thumbnail_jobs`
  unreset between tests. `JobManager.__init__` gained a keyword-only
  `user_visible: bool = True`, `list_active_pairs()` filters on it, and the
  reset helper walks the whole registry. Registering a new manager is now one
  edit in one place, and its visibility is declared at its own definition.

  **For library consumers:** the `JobManager(...)` change is purely additive —
  the default keeps existing constructions user-visible. `JOB_MANAGERS` itself
  now enumerates the internal managers too (`labeling-status`,
  `signpost-relabel`, `archive-thumbnail-warm`), so code that iterated it
  expecting only user-facing work should read `list_active_pairs()` or filter
  on `mgr.user_visible`. The keys of the visible entries are unchanged.

- **`register_setting_persister` rejects an unrecognised key** (issue #3385).
  It previously stored a persister under any key, but only `inclusion`,
  `calibrate_count` and `calibration_fraction` are ever fired, so any other key
  was a typo in the host's wiring that sat there silently never firing — the
  failure mode `achievements_hooks.KNOWN_EVENTS` already existed to catch. The
  key set is now public as `vtscore.state.KNOWN_SETTING_KEYS`, and an unknown
  key raises `ValueError`. This is an extension-facing behaviour change, but no
  working integration can be relying on it: a rejected key could never have
  persisted anything.

- **`vtscore.training.evt_mixture` moved to `vtscore.eval.evt_mixture`** (issue
  #3396). The Gumbel/Normal score mixture is a research arm from the #2836 /
  #2846 cut studies, not a shipped threshold rule: nothing in the app or the
  library's production path fits a Gumbel, and its only consumers are the eval
  harness's cut families and the calibration studies under
  `scripts/experiments/calibration/`. Sitting in `vtscore/training/` put it
  beside the `thresholds/` package that *is* offered to library consumers, with
  nothing to tell the two apart.

  **For library consumers:** this is a breaking move of a module path, taken
  deliberately rather than shimmed. `GumbelNormalFit1D`,
  `fit_gumbel_normal_mixture_state`, `gaussian_mixture_mean_loglik`,
  `CROSSING_REASONS` and the rest are unchanged and keep their names; only the
  module they live in changed, so an importer updates one line. There is no
  re-export at the old path on purpose: `vtscore.training` importing from
  `vtscore.eval` would invert the package layering and drag the eval package's
  matplotlib import into the training tier. The Gaussian threshold rules that
  production actually ships (`vtscore.training.thresholds`) are untouched.

- **A broken `vtscore.datasets` install now fails loudly instead of silently
  disabling origin resolution** (issue #3397).
  `vtscore.detectors.resolver` used to defer its imports of
  `vtscore.datasets.sources` / `vtscore.datasets.importers` into a first-use
  auto-wire step wrapped in `except ImportError: pass`. Because both packages
  ship in this same distribution, that `except` could only ever fire on a
  genuinely broken install - and when it did, the module carried on with *no*
  resolvers registered, so every label silently failed to resolve and the only
  symptom was an "N of M labels resolved" warning. Both imports are now
  module-level, and the defaults are bound at import time rather than on first
  use, so the underlying `ImportError` reaches the caller with its real
  traceback.

  **For library consumers:** `register_source_resolver`,
  `register_importer_resolver`, `SourceResolver` and `ImporterResolver` are
  unchanged, and a registered resolver still replaces the default. The only
  visible difference is *when* an already-fatal misconfiguration surfaces.

- **`vtscore.config` is now a package, not a single module** (issue #3375). The
  933-line file is split into `paths`, `runtime`, `models`, `device`,
  `processor_backend` and `core_config`, layered so each reads only from the ones
  before it. **Nothing about the import surface changes:** every public name is
  re-exported from `vtscore/config/__init__.py` and listed in its `__all__`, so
  `vtscore.config.X` and `from vtscore.config import X` resolve exactly as before,
  and the old file path was never a documented import path anyway.

  **For plugin authors:** the one behaviour that moved is *reloading*.
  `importlib.reload(vtscore.config)` now only re-runs the re-exports - the
  submodules are already in `sys.modules`, so the environment variables are not
  re-read. Call `vtscore.config._reload_all()` for the old whole-module reload.
  Likewise, stubbing a name on the package reaches callers outside the package
  but not the package's own functions, which resolve their module globals: patch
  `vtscore.config.device` / `vtscore.config.runtime` for those. Private names are
  deliberately not re-exported, so an attempt to stub one on the package raises
  instead of being silently ignored.

- **`MediaClipper.resolve_for_durations` is documented as reserved and inert**
  (issue #3395). The method is unchanged and still part of the ABC - removing
  it would turn a third-party clipper's silently-inert override into a hard
  error - but the docstring and all three clipper guides claimed it was "called
  once per dataset at load time", which stopped being true when auto-routing
  moved to the per-item `resolve_for_media`. Nothing invokes it. **If you
  override it, your override never runs**; move the logic to
  `resolve_for_media`.

- **`apply_converter_to_demo`'s `embedder_name` is documented as accepted and
  ignored** (issue #3395). Conversion changes the media type, so an embedder
  chosen for the source type does not apply to the outputs - the framework
  embed stage resolves the target type's embedder itself. The parameter is
  kept, since out-of-tree callers may still pass it.

- **`vtscore.timing.profile_covers` keeps its export; its docstring no longer
  claims callers it does not have** (issue #3395). It named the tuning script's
  coverage report and the dataset-load path, neither of which calls it. It is
  public API with no in-repo caller, and is documented as such.

- **`update_progress()` reports into the calling thread's tracker instead of a
  global one** (issue #3376). It stays public and stays the documented way for
  an importer to report progress without accepting an `on_progress` argument —
  it is now the free-function spelling of `resolve_progress_callback()`.

  This **fixes** out-of-tree importers that followed
  `docs/extending/dataset-importers.md`. Writing straight to the global meant
  their ticks landed on a channel the dashboard does not render, so the row for
  their import never moved, and the `"embedding"` status that swaps the
  download concurrency-gate for the embed gate never reached the pipeline.
  Both work now with no change to the calling code. Two in-tree importers
  (`recaller`, and `DatasetImporter`'s default record loop) had the same bug.

  Two narrower changes to its signature: the `staging_result=` parameter is
  gone (that field belongs to the staging task's own tracker, declared via
  `create_task(..., extra_fields={"staging_result": None})`), and the remaining
  extras (`error`, `step`, `total_steps`) are forwarded only when the bound
  sink's signature accepts them — the four-argument callbacks the load pipeline
  installs get the four positional arguments alone. Acceptance is decided by
  inspecting the signature, not by catching `TypeError` from the call, so a
  `TypeError` raised *inside* a sink still propagates.

- **`description_wrappers` is now a per-embedder, measured choice, and four
  built-in embedders return `[]`** (issue #3341, following #3127). Issue
  #3127 measured wrapper-averaged text embedding on/off across 22 eval
  datasets and 560 paired queries (paired Δ in text-sort average precision,
  SEs clustered on (corpus, category)). The result splits by *model*, not by
  media type: `clap_general` +0.014 ± 0.009 and `xclip` +0.008 ± 0.014, but
  `siglip` −0.001 ± 0.002, `clap` −0.010 ± 0.008, `e5` −0.057 ± 0.009 and
  `bge` −0.059 ± 0.009 (the two text embedders lost on 45 of 45 categories,
  and every individual template was negative on all four). Those four now
  override `description_wrappers` to return `[]`, so `embed_text_enriched`
  degrades to `embed_text` and the app's `enrich_descriptions` setting is a
  no-op for them. `clap_general`, `xclip` and the unmeasured cross-modal
  siblings are unchanged.

  **For plugin authors:** the base-class default is still `[]` and nothing in
  the ABC moved, so no out-of-tree embedder is affected. But the default is
  now documented as a *measured answer* rather than an unfilled slot — do not
  add wrappers to your own embedder without measuring that they beat the typed
  query on your checkpoint, because a sibling model's templates are not
  evidence (`clap` and `clap_general` disagree on the identical five).

- **Voted media are excluded from the calibrated threshold's haystacks**
  (issue #3308). The fold-anchored threshold estimator drops the voted
  items from every population sample it touches - each calibration fold
  model's corpus scores and the final model's realization sample - because
  those models were trained on the votes, so the votes' own scores under
  them are optimistically shifted (and the calibration votes previously sat
  in the haystack twice: once as free points, once as anchors). All the
  distributions in the quantile transfer now cover one identical
  population, the unlabeled remainder. New optional `voted_ids` parameter
  on `vtscore.detectors.training.train_and_threshold` (and the internal
  `_train_and_score_xy` / `_fused_threshold`); `train_and_score` and the
  labelset/model-loading pipelines pass it automatically, and omitting it
  keeps the historical include-everything behaviour. The exclusion switches
  off entirely when it would leave fewer than
  `vtscore.training.thresholds.EXCLUSION_MIN_REMAINDER` (60) scores - a
  drained remainder is too coarse and too selection-biased to be a
  population estimate. Thresholds move only where votes are a nontrivial
  share of the corpus (small datasets); on large corpora the change is
  bounded by the votes' share of the ≤50k haystack sample.

- **`calibration_fraction` defaults are now per-embedder, and `None` means
  "resolve it".** The shipped Train/Calibrate split of each calibration fold
  is keyed on the space the detector learns in (issue #3287):
  `PRODUCTION_SPLIT_BY_SPACE` in `vtscore.training.thresholds` maps
  `single_vector` → 0.3 and `patch` → 0.5, with `PRODUCTION_SPLIT = 0.5` as
  the unknown-space fallback, resolved by `production_split_for(patch_space=…)`
  (a three-state contract mirroring `production_schedule_for`) and, with the
  explicit-setting precedence, by
  `vtscore.detectors.training.resolve_calibration_fraction`. Accordingly the
  `calibration_fraction` parameters of `train_and_score`,
  `labelset_train_and_score`, `train_detector_from_origins`,
  `simulate_voting_iterations`, `run_voting_iterations_eval[_from_pickles]`,
  `eval_learned_sort`, and `run_eval` changed from `float = 0.5` to
  `float | None = None`, where `None` resolves to the per-space production
  default (the eval keys it on `patch_grid` presence, matching the app).
  `CoreConfig.calibration_fraction` is now `float | None` (`None` = no
  explicit user setting), and `vtscore.state.get_calibration_fraction()` /
  `set_calibration_fraction()` pass that tri-state through. Callers that
  passed an explicit fraction are unaffected; callers that *relied* on the
  implicit 0.5 default and want it back should pass `0.5` explicitly.

- **Train/Calibrate split sizes are dithered rather than rounded.**
  `calibration_folds` / `calibration_folds_cached` (and the grouped,
  bag-aware path behind them) now round a fractional split size up with
  probability equal to its fractional part, instead of calling `round`.
  The count is unbiased either way; what changes is that a *tie* no longer
  resolves the same way for every labelset of a given size. `round` is
  round-half-to-even, so at the default `calibration_fraction=0.5` the odd
  label's destination alternated with the label count - Train at
  `n % 4 == 1`, Calibrate at `n % 4 == 3` - and every threshold read off
  the fold models inherited that period-4 seesaw. Harmless for one
  detector, but any study that advances one label at a time saw it
  phase-locked across every run, where it survived averaging as a
  spurious 4-label ripple (issue #3286). Thresholds remain a pure,
  reproducible function of the labelset: the tie-break RNG is seeded from
  a digest of the labels and training vectors, so the same votes still
  give the same cut, and the calibration cache stays valid.

- **Results exporters declare which payload kinds they handle, instead of
  sniffing the dict shape.** `LabelsetExporter` is now `ResultsExporter`
  (the old name stays as a permanent module-level alias), and it exposes
  `export_find_results()` and `export_labelset()` alongside the existing
  `export_cli_detectors()`. `supported_payloads` is derived from which of
  those a subclass overrides, so each picker offers an exporter only for the
  kinds it can actually read and the export route answers 400 - rather than
  letting an exporter be handed a shape it doesn't understand and deliver an
  empty export while reporting success. `email_smtp` gained a labelset mode
  it never had.

  **Existing exporters keep working with no changes.** The default
  `export_find_results()` / `export_labelset()` both delegate to `export()`,
  so a plugin written against the single-method contract still runs and still
  does its own `if "labels" in results` check; it is credited with both
  payload kinds and logs one line at import pointing at the named methods.
  Migrating is a mechanical split of that `if` into two methods, and buys
  accurate picker filtering. See
  [`vtscore/docs/extending/results-exporters.md`](docs/extending/results-exporters.md).

- **`RemoteUnreachableError` now also covers a retryable HTTP status that
  outlives the retry budget.** `download_file_with_progress` and
  `fetch_text_with_retry` used to end a run of 500/502/503/504/429 responses by
  calling `raise_for_status()`, so the caller got a raw `requests.HTTPError`
  naming whichever CDN node the redirect landed on. Both now raise
  `RemoteUnreachableError` with a sentence naming the host and the status.
  Non-retryable statuses (404 and friends) still raise `HTTPError` unchanged,
  and gated 401/403 still raise `GatedResourceError`.
- **A multi-file demo download tolerates individual files the host refuses.**
  The per-file sets (Apollo 11, the Nixon tapes) set a failed file aside, retry
  it once after the rest of the set, then skip it with a `notify()` warning,
  failing the download only when more than a quarter of the set is missing.

- **`LINEAR_SVM_HEAD` is the production detector head**, replacing
  `LINEAR_HEAD`. Both sentinels build the same `Linear(D, 1)`; the new one is
  fitted by `vtscore.training.svm.fit_linear_svm_head` (squared hinge + L2 via
  liblinear, `class_weight="balanced"`) rather than by `train_model`'s balanced
  BCE loop. The fit delegates to `train_svm(kernel="linear")` — the very call
  the eval harness scores as its `svm_linear` arm — so the shipped head and the
  measured arm cannot drift apart, and `vtscore.eval.voting_iterations`'
  `PRODUCTION_HEAD` moves to `"linear_svm"` with it. `head="linear"` and
  `head="mlp"` remain as named eval arms. Callers that passed `LINEAR_HEAD` to
  match production must now pass `LINEAR_SVM_HEAD`; scores from a detector
  trained on the same labels will differ.
- **`train_svm` accepts `sample_weight`** (`decision_sigmoid` calibration
  only), mirroring `train_model`'s contract: per-row weights replace the
  `class_weight` balance rather than stacking on it. This is how region
  flooding weights a Bad image's many region rows down to one image's worth.

- **`clap_general` is the default audio embedder**, replacing `clap`.
  Measured on the full ESC-50 (2000 clips, all 50 categories),
  `laion/larger_clap_general` wins every comparison against
  `laion/clap-htsat-unfused`: text-sort mAP 0.869-0.895 vs 0.850-0.866,
  learned-sort mean F1 0.523-0.564 vs 0.457-0.529, and leave-one-out 1-NN
  accuracy 0.973 vs 0.958. `embedders_for_type("audio")[0]` and any caller
  that passes `embedder=""`/`None` now resolve to `clap_general`.
  `clap` is **not** removed - it stays a first-class explicit choice, ~2.1x
  faster and ~20% smaller, and existing pickles and detector JSONs recording
  `embedder: "clap"` keep resolving. Both are 512-d, so vectors from the two
  are dimension-compatible but not interchangeable.
- **The two general CLAP display names are now distinguishable.** `clap` reads
  "CLAP (general, faster)" (was "CLAP (general audio)") and `clap_general`
  reads "CLAP (general, larger)" (was "CLAP (general 2024)"); their progress
  labels are "CLAP Fast" and "CLAP General".
- **`fold_anchored_gmm_threshold` is the shipped decision threshold.** Per
  calibration fold, a semi-supervised 2-component mixture is fitted to that
  fold model's scores over the whole collection with the fold's *held-out*
  labels clamped to their component; each fold's cut is carried to the final
  model as a quantile and the folds are combined in quantile space. Anchor mass
  is 0.3 (each vote counts as three tenths of a haystack point) and the cut
  rule is `mid_tilt`: at Inclusion 0 the midpoint between the fitted component
  means — the interior optimum of a six-environment κ sweep — and away from 0
  that midpoint's combined quantile shifted by the rate-optimal cut's own
  displacement from its inclusion-0 position, so the fused threshold answers
  the Inclusion knob monotonically while reproducing the measured midpoint arm
  exactly where it was measured. The
  label-count-scheduled blend (`calculate_safe_threshold`) is now only the
  fallback for label sets too small to form calibration folds.
- **`gmm_cut_from_fit(rule="rate")` continues past the component means instead
  of falling back to the midpoint** when the density crossing has no root
  between them. The cut is read as the highest score at which the low component
  still out-densities the high one under the cost tilt, which makes it monotone
  in the Inclusion knob (and so keeps the included sets nested); it equals the
  old root wherever a crossing exists, including at every equal-weight cut.
  Once the crossing runs off the inter-mean interval the cut keeps moving,
  continuing past the edge by the log-cost excess times the mixture-weighted
  variance over the mean gap - the equal-variance crossing's own slope, so for
  equal-variance fits the continuation extends the interior crossing line
  seamlessly. Returning the bare edge there (the first form of this change)
  made the cut *constant* in the cost ratio, which flattened the composed
  `mid_tilt` quantile over whole bands of the Inclusion knob and silently
  collapsed the acquisition offset to a no-op inside them.
- **`vtscore.eval` defaults `safe_thresholds=True`**, matching the app; `False`
  is the no-fusion control arm. `eval_learned_sort` / `run_eval` lost the
  parameter entirely - they delegate to the production trainer, which has no
  such mode.
- **`gmm_cut_from_fit` returns `(cut, kind)` instead of `(cut, flag)`**, where
  *kind* is one of `CUT_KIND_INTERIOR` (`""`), `CUT_KIND_CONTINUED` or
  `CUT_KIND_DEGENERATE_MIDPOINT`. It is empty exactly when the old flag was 0,
  so `bool(kind)` is the previous "no interior stationary point" boolean; the
  non-empty values distinguish a cut *continued* past a component mean (still
  moving with the cost tilt, still the rate rule) from a fit too degenerate to
  express a boundary at all (a midpoint, constant in the tilt). Those two were
  indistinguishable before, which made a fallback countable but not
  attributable. **Breaking:** a caller comparing the second element to `0`/`1`
  should compare to `""` or wrap in `bool()`.

### Added

- **A detector's label vectors can be kept on disk, with age-off** (issue #5762). The new
  `vtscore.detectors.label_vector_cache` stores, per registered detector, per concrete embedder and per
  `stable_element_id`, the training vector with its `region_box`, a patch label's score-row stack and a structural
  label's local features, each exactly as computed (`write_vectors`, `write_score_rows`, `write_local_features`;
  `read_entries` / `read_entry` give a `CachedLabelEntry` back). It lives under `<detectors_dir>/vector_cache/`,
  keyed by registry id so a rename moves nothing, as `.npz` files read with `allow_pickle=False`. A read deletes an
  entry whose element id, embedder or vector width disagrees, and a whole cache that is of another width or past its
  `expires_at`, which is the first write's time plus the `max_age_days` the caller passes. `prune` deletes entries
  no longer in the labelset and `delete_expired` the aged-off caches. `registry.unregister_detector` now deletes the
  detector's cache, and the new `registry.record_vector_cache_summary` keeps a per-embedder summary
  (`expires_at`, entry count) on the entry under `registry.VECTOR_CACHE_KEY`.

- **A background embedder warm-up can be narrowed to named embedders** (issue #5747).
  `vtscore.embedding.smart_preload_in_background` takes an optional `embedder_names`; given, it warms only those
  (unregistered names are skipped), and omitted, it warms every predicted embedder as before. The new
  `predict_embedder_for_entry(entry)` is the per-entry rule `predict_embedders_to_preload` applies to each dataset and
  detector registry entry, and `predict_embedder_for_dataset` now delegates to it, so a convert-out `media_type`
  (`document`) resolves to its conversion target's default there too instead of `""`. `register_dataset` now warms
  only the new entry's embedder, not every registered entry's: the full sweep retried, after every import, each model
  that had failed to load, so an offline machine could go to the network for a model the import never used.

- **Blur overrides follow their items into a new dataset** (issue #5693). `export_dataset_to_file` takes
  `blur_overrides={media_id: blurred}` and folds each into its item's entry as `blur_override`; given, it alone
  decides, and omitted, an override an item already carries in that field is written. `load_dataset_from_pickle`
  (and the chunked loader) put the field back on each loaded media, so every id renumbering on the way to a new
  dataset carries it. In `vtscore.datasets.blur_state`: `BLUR_OVERRIDE_FIELD`; `stamp_blur_overrides(medias,
  overrides)` and `take_blur_overrides(medias)` put the field on and take it off; `carry_blur_overrides(ctx)` makes
  the overrides a context's items carry its own; `write_blur_sidecar(pkl_path, overrides)` writes a new file's
  sidecar now. The load pipeline's save writes the sidecar before registering a dataset and leaves no field on its
  medias; the combine importer, and the pickle importer given a server path, read the sidecar beside each source
  file, which wins over the file's own fields. `CliUploadedFile` gains a read-only `path`.

- **`vtscore.datasets.blur_state`**, the per-dataset blur state (issue #5692). An item's effective state is its
  Blur / Unblur override if one was set, else whether a blur rule matches its raw `custom_metadata`
  (`effective_blurred(override, rules, custom_metadata)`). `set_blur_override(ctx, media_id, blurred)` records an
  override on the `DatasetContext` and queues it to a `<stem>.blur.json` sidecar beside the dataset's container
  (`blur_sidecar_path`), written atomically and coalesced after `WRITE_DELAY_SECONDS`; `read_blur_overrides`,
  `blur_overrides(ctx)`, `flush_blur_writes` and `pending_blur_writes` read and land it, and
  `removing_blur_sidecar(pkl_path)` holds the writer off while a dataset's files are deleted (as
  `registry.unregister_dataset` now does). `blurred_ids(ctx, rules)` is the set of blurred ids, cached on the context
  until its medias, overrides or the rules change. `DatasetContext.reset_derived_caches` gains a `blur` family
  keyword, defaulting to `True` like the others.

- **`vtscore.datasets.blur_rules`**, the pure half of image blurring (issue #5691): which ingest metadata marks an
  image as worth blurring. A rule is `{"field", "op", "value"}` with `op` in `BLUR_RULE_OPS` (`truthy`, `==`, `!=`,
  `>`, `>=`, `<`, `<=`, `in`). `partition_blur_rules(entries)` returns `(rules, rejected)`, the rules normalized and
  each rejected entry paired with its problem (`blur_rule_problem(entry)`); `matches_blur_rules(rules,
  custom_metadata)` and `rule_matches(rule, custom_metadata)` say whether any rule, or one, matches a media's raw
  `custom_metadata`; `field_key(name)` is the case-, whitespace- and trailing-colon-blind form fields are matched in;
  `describe_blur_rule(rule)` is a one-line phrase for logs.

- **Media of a type nothing embeds are converted before the embed stage** (issue #5680). A *convert-out* half
  type (`document`) has files to ingest and no embedder, and an importer that handed such media over as they
  were (a `run()` override listing PDFs, a folder scan asked for `document`) had every one dropped for want of a
  vector. New `vtscore.converters.default_converter_for(source_type, preferred_target="")` names the converter
  such a type takes: into `preferred_target` when its `converts_to` lists it, else into `converts_to[0]`; `None`
  for a type that embeds. New `vtscore.datasets.stages.clipper.convert_unembeddable_medias(medias,
  preferred_target="", *, clipper_name="", clipper_params=None, chain_steps=None, on_progress=None)` runs it as
  the leading step of a chain over those media, in place, and returns the ids it produced; the load pipeline's
  clipper stage and the staging import call it. Outputs leave unembedded, with the recipe in
  `origin.params["clipper_chain"]`. An importer that converts its own media is unaffected.

- **`vtscore.detectors.resolver.resolve_unit_payload(file_path, origin)`** returns `(bytes, suffix)` of the unit
  an origin names, given the file it resolved to: the file's own bytes, or, for an origin a converter made (a flat
  `converter` recipe, or a `clipper_chain` with a converter step), the output the recipe rebuilds. `None` when
  the recipe no longer reproduces it.

- **`vtscore.datasets.importers.base.with_default_conversions(field_values, specs, output_type)`** adds, for a
  request that names no `source_specs`, a converter row for every half type whose default conversion is
  `output_type`.

- **`LabelImporter.describe_origin_param(key, value)`, `vtscore.plugins.origin_rows`, and
  `vtscore.detectors.import_record.import_rows`** (issue #5620). The row builder behind the dataset Stats window
  (#5617) now serves the detector Stats window's Import section too, so a detector made from imported labels lists
  the fields its label importer ran with under the importer's own field labels (`Server path`, not `filepath`), a
  checkbox as `Yes` / `No`. `vtscore.plugins.origin_rows` holds the half both families share: `OriginRow` (which
  `vtscore.datasets.importers.origin_rows` still exports), `describe_field_value` (the checkbox wording every hook's
  default starts from), `format_param_key`, and `param_rows(fields, params, describe=..., label_for=...)`, which
  builds the rows from a plugin's fields and a `describe(key, value)` callable. `origin_rows` wraps it with the dataset
  rules (`media_type`, `source_specs`, the importer hook); `import_rows(imported)` wraps it with a label importer's,
  and `label_importer_display_name(name)` reads the importer's display name, falling back to the name.
  `LabelImporter.describe_origin_param` is the hook `ImporterBase` has, with the same default minus the dataset keys.
  Additive: an importer that does not override the hook gets the default, and nothing changes what a record stores.

- **`vtscore.datasets.people`: a Face dataset's faces merged into people** (issue #5586). `fit_people` merges
  the face vectors at the face ball's beta 1 floor (`people_cutoff(compat)`; `None`, and so no partition, outside the
  space the floors were fitted in): a 20-nearest-neighbour graph, centroid linkage on the unit sphere within each
  component, and hard views (`HARD_VIEW_QUALITY`) attached last or left unplaced. Deterministic. A frozen
  `PeoplePartition` holds the people (largest first, each led by its best-quality face), the unplaced ids, and the
  `method` / `linkage` / `cutoff` / `compat` it was cut under. It is stored in the container as `people.json`
  (`append_people` / `read_people`, ids only) and cached on `DatasetContext._people` (reset group `people`);
  `people_for` serves it, the load pipeline's people stage fits it for a Face build, and `request_people` answers
  `ready` / `building` / `error` / `not_calibrated`, raising `NothingToPartition` for a dataset with no people to
  find. `vtscore.detectors.centroid_head` gains `FACE_BALL_COMPAT` (the space its floors were fitted in) and
  `face_uncalibrated_message(feature, compat)`, the one wording for a face feature in an uncalibrated space.
  `DatasetContext.reset_derived_caches` takes a `people` keyword. Additive.

- **`vtscore.datasets.co_occurrence`: which faces share a photo, and which people appear together** (issue #5587).
  `PhotoIndex(medias)` keys every converter output by the photo it was cut from, read off its own converter refs
  (`photo_keys`: `source_path`, else `source_file`), with the keys of a `dupe_set` face unioned so collapsed copies
  of one photo count once; no sibling dataset is needed. Photos are numbered in order of their lowest face id.
  `faces_by_photo` / `photo_of` / `faces_in` read the index; over people given as plain face-id lists,
  `photos_of(face_ids)`, `appears_with(groups, person) -> list[CoAppearance]` (the other groups sharing a photo,
  most shared first, ties in group order) and `shared_photos(group_a, group_b) -> list[SharedPhoto]` (each with
  every face cut from it). Every face of one photo resolves to one item of the Image sibling through
  `SourceResolver`. Additive; nothing is persisted.

- **The label-sync engine is role-aware: owners push to their container, received detectors never sync** (issue
  #5576). `vtscore.labels.sync` keeps one slot and one pace per detector, and now decides what a push and a pull do
  by the entry's role, read with the new `sync_role(entry, *, detector_id="")` (constants `SYNC_ROLE_NONE`,
  `SYNC_ROLE_PLAIN`, `SYNC_ROLE_OWNER`, `SYNC_ROLE_LINKED`, `SYNC_ROLE_UNAVAILABLE`, `SYNC_ROLES`). The owner of a
  shared container (a `local` or `forked` entry whose binding has a `remote_ref` at the active sharing source) pushes
  through `share_save`: the whole labelset with its manifest, as its creator, rewriting the container with no
  pull-first merge. Each push records `sync_error` (cleared on success) and `last_synced` (moved on success only)
  on the binding, through the new `vtscore.detectors.registry.update_sharing_binding(detector_id, remote_ref,
  **changes)`, which merges into the binding as it is on disk and only while it still names that container. A
  `linked` entry is never pushed or pulled, and a write inside `allow_linked_write()` schedules nothing; a sharing
  binding whose source is not the active one does nothing, logged once per detector. `reconcile_labelset_source`
  and `sync_from_labelset_source` return early (`0` / `None`) for every role but a plain binding. A plain binding
  behaves exactly as before. See `vtscore/docs/packages/labels.md` (Roles).

- **Received detectors are read-only, and can be received, refreshed and forked** (issue #5575). A registry entry
  now carries a `sync_mode` - `"local"` (the default, and an entry with no key), `"linked"` (a received, read-only
  mirror of someone else's container) or `"forked"` - read with `vtscore.detectors.registry.sync_mode_of` /
  `is_linked`; `register_detector` takes `sync_mode`, `labelset_source` and `forked_from`. The container's state
  lives in the entry's `labelset_source` binding (`remote_ref`, `remote_owner`, `last_synced`, `integrity`,
  `sync_error`), read with `vtscore.labels.binding.sharing_binding`; `binding_matches_active_source` and
  `sharing_note` say whether it belongs to the active sharing source and, when not, why. The store refuses a write
  that would change a linked detector's name or labelset with the new `vtscore.detectors.store.DetectorReadOnlyError`,
  except inside `allow_linked_write()`. `vtscore.labels.sharing` gains `receive_container`,
  `refresh_linked_detector` (returning a `RefreshResult`), `fork_detector`, `compute_integrity`, the `foreign`
  policies (`FOREIGN_ABORT`, `FOREIGN_IMPORT`, `FOREIGN_SKIP`) and two errors, `SharingUnavailable` and
  `ForeignModifications`. Also new: `registry.detector_name_taken` (the name-collision rule the app's create and
  rename routes use) and `registry.free_detector_name`. `labelset_source_status` reads a sharing binding as the
  push engine does, through the `detector_sharing_source` setting's fixed values, so a shared or received detector
  lists no missing field the setting fills (#5579). Additive: an entry without the new keys behaves as before.
  See `vtscore/docs/packages/labels.md` (Receive, refresh, fork).

- **Detector sharing, as an optional capability of `LabelsetSource`** (issue #5574). A source can now keep a
  detector's labels in a container on an external collaboration service, with an owner and recipients, by
  overriding the new `_do_share_*` hooks: `_do_share_create`, `_do_share_save`, `_do_share_refresh`,
  `_do_share_list_mine`, `_do_share_list_received`, `_do_share_add_recipients`, `_do_share_remove_recipients`,
  `_do_share_set_public`, `_do_share_archive`, and the optional `_do_share_search_recipients`, called through the
  framework wrappers `share_create` ... `share_search_recipients`. Every hook defaults to raising
  `SharingUnsupported`. Three flags derived from the overrides ride on `to_dict()` (and so on
  `GET /api/labelset-sources`): `supports_sync` (`_do_save` and a load hook: a plain sync target),
  `supports_sharing` and `supports_recipient_search`, so a sharing-only source is legal. New module
  `vtscore.labels.sharing` holds the value types (`ShareMeta`, `SharedRecord`, `SharedContainer`,
  `SharedContainerSummary`, `RecipientSuggestion`, `Manifest`), the errors (`SharingError`, `SharingUnsupported`,
  `RemoteNotFound`, `RemotePermissionDenied`), `build_manifest` / `labelset_digest`, `share_payload`, and
  `active_sharing_source()`, which reads the new `CoreConfig.detector_sharing_source` (default `None`: sharing
  off). A new built-in, `shared_folder`, implements the contract over a directory of JSON files for tests and local
  development. Additive: an existing source overrides none of the new hooks and keeps working unchanged, now
  reporting `supports_sync` true. The labelset digest the sync engine deduplicates pushes by no longer depends on
  label order. See "The sharing contract" in `vtscore/docs/extending/labelset-sources.md`.

- **The domain-shift report can run against a summary of the reference instead of its vectors** (issue #5567).
  `vtscore.coverage.summarize_reference(reference)` returns `(anchor_rows, calibration)`: up to 128 rows of the
  reference to anchor on (each a cluster's member nearest its centroid, so a caller can name it by origin) and the
  sorted calibration scores of the other half. `summary_shift_report(anchors, calibration, matrix)` returns the same
  dict as `domain_shift_report`, with the same null and less power; `summary_pvalues` is its per-row half. See
  `vtscore/docs/packages/coverage.md`. `vtscore.detectors.domain_summary` records one on a detector beside its
  training-dataset pointer, under `training_domain_summary`, and resolves its anchors where it is read.

- **The media a label import copies into a dataset no longer count as where its labels were cast** (issue #5572).
  `vtscore.detectors.training_domain` gains `INGESTED_LABELS_KEY` (`"labels_ingested"`), `record_ingested_labels`,
  `record_ingested_labels_on_file`, `recorded_ingests` and `ingested_label_entry`: per dataset, the entries whose
  media an import pulled in, named by origin and MD5. `count_labels_held` and `labels_held_by_dataset` take an
  `ingested` keyword and leave a label naming only those media uncounted. `adopt_domain_summary`,
  `adopt_domain_summary_on_file` and `apply_detector_meta` take a `labels_held` keyword: the imported Good / Bad
  labels (`count_imported_labels`), recorded beside the summary as the detector's training-dataset pointer when it
  has none, so the summary is weighed at the labels that came with it. Additive: every keyword defaults to the
  old behaviour.

- **An exported labelset carries the detector's training-domain summary** (issue #5571).
  `build_detector_meta` adds the detector's `training_domain_summary` to the `detector_meta` block, and
  `labelset_for_export` lets it through: it names the embedder that drew it and is refused under any other, and
  nothing trains on it. The training-dataset pointer stays behind. On the receiving side,
  `vtscore.detectors.domain_summary.adopt_domain_summary(detector_data, detector_meta)` (and
  `adopt_domain_summary_on_file`) stores it when the detector has no training dataset of its own, or its own is the
  same dataset, and never merges two; `apply_detector_meta` calls it, so a `LabelsetSource` pull keeps it. New
  `LabelImporter.run_labelset(field_values)` / `run_labelset_cli(field_values)` return the import as a serialised
  labelset, with `detector_meta` when the source carries one. Additive: the defaults wrap `run` / `run_cli`, so an
  importer that returns labels alone overrides nothing. The `server_json_file` importer reads `detector_meta`, and
  the `server_json_file` exporter writes it. See `vtscore/docs/extending/label-importers.md`.

- **A `find_results` payload from the app carries each detector's cut at every Threshold preset** (issue #5540).
  Beside `threshold` and `balance`, an app run's detector result has `beta` (the balance `threshold` was cut at) and
  `lines` (`[{"beta", "threshold"}]` at beta 4, 1 and 1/4). Both are informational. An export from the Find Results
  dialog at another notch than the run's sends that notch's cut as `threshold` and its preset as `beta`, and no
  `balance`. The CLI sends neither. See `vtscore/docs/extending/results-exporters.md`.

- **`DemoDataset.requires_download`** (issue #5546). A demo that generates its media locally at load time and
  fetches nothing sets it `False` (the two Synthetic World Map demos do); `all_demo_datasets()` carries it as
  `"requires_download"`. The app's demo list then reads such a demo as `needs_embedding` rather than
  `needs_download` before its first load. It defaults to `True`, so an existing `DemoDataset` is unchanged. See
  `packages/media.md`.

- **A scored run can say how unlike its training dataset the scored dataset is** (issue #5501). Each detector
  result of a `find_results` payload may now carry `training_domain`: the overlap check's report (the reference
  dataset, the label counts it rests on, and `domain_shift`, `vtscore.coverage.domain_shift_report`'s dict or
  `None`). The email exporter prints its figure and verdict under each detector and adds "(domain warning)" to its
  default subject on a likely shift, worded by the new `vtscore.coverage.domain_shift_line`. Additive: an exporter
  that ignores the key keeps working. See `extending/results-exporters.md`. To let the check run when that dataset is not loaded, a detector now records
  it: `vtscore.detectors.training_domain` gains `TRAINING_DATASET_KEY`, `training_dataset_record` and
  `recorded_training_dataset`, and `vtscore.detectors.evidence_baseline.record_baseline` takes a
  `training_dataset` keyword that writes it with the baseline (`PendingDraw` gains `labels_held`). A pointer and a
  count, never a vector. `vtscore.embedding.matrix.stored_primary_vectors(pkl_path)` reads a saved dataset's
  primary vectors without loading it: the embedding-matrix sidecar when there is one, else the container.

- **`LineTest.relabel(id, match)` corrects a pick already recorded** (issue #5502), from any round, the test
  running or done: every round stays dealt, the ranges re-read on the corrected labels and the phase is
  re-derived, so a correction can end a running test or reopen a finished one. It returns whether the label
  changed. `LineTest.as_dict()` also carries `votes`, every label in the order first recorded. See
  `packages/training.md`.

- **A scored run can carry the user's column choice** (issue #5464). The Find Results dialog's
  `find_results` payload now has an optional `selected_columns` list, as a `labelset` already did: a
  hit's own keys, keys of its `custom_metadata`, and the detector result's `detector` / `threshold`.
  The new `vtscore.exporters.base.hit_column_value(detector_result, hit, column)` resolves one cell.
  `server_csv_file` writes exactly those columns when they are given and `server_json_file` cuts each hit
  to them; both keep their fixed output when the key is absent (the CLI, AutoFind's auto-export).
  Additive: an exporter that ignores the key keeps working. See `extending/results-exporters.md`.

- **The 1-D similarity order comes with every dataset's Browse layout** (issue #5464).
  `vtscore.projection.service.fit_and_install_layout` now fits the order on the same matrix once a
  full-dataset layout is cached and saved (best-effort; a re-projection keeps an order already stored), so
  any browsed dataset can list its items look-alikes together, not only a Face one.
  `vtscore.projection.similarity_order` gains `ensure_similarity_order` (the stored order, else a fit of a
  matrix the caller holds) and `request_similarity_order` (what a list asks: the order, or the progress of
  the fit it started). `similarity_order_for` now answers any type's stored order and still fits on its own
  only for `ORDERED_MEDIA_TYPES`.

- **`DatasetImported` says how many items an import brought in and which it dropped** (issue #5449). Three new
  fields, all defaulted so a hook that ignores them is unchanged: `n_imported` (the items that reached the finalize
  stage: `n_media`, plus `n_dropped`, plus any merged away as duplicates), `n_dropped` (the items left out because
  an embedder could not read them) and `dropped` (those items as the `DroppedGroup`s the registry entry keeps, a
  copy). All three are empty on a failed import. A hook that emails the user can now list what to look into.

- **`vtscore.projection.similarity_order`: a 1-D similarity order over a dataset** (issue #5465).
  `fit_similarity_order(matrix, ids, *, n_neighbors, min_dist, random_state=None)` sorts the ids by a 1-D UMAP of
  their embeddings (PCA-1 below ten points, as given below three) and returns a `SimilarityOrder(ids, method)`;
  `ordered_ids(order, ids)` merges an order with the live ids, skipping removed ones and appending new ones.
  `similarity_order_for(ctx, *, fit=True)` serves a dataset's order from `DatasetContext._similarity_order`, else from
  the container's new `similarity_order.json` entry (`container.append_similarity_order` /
  `read_similarity_order`), else fits, caches and persists one, for the media types in `ORDERED_MEDIA_TYPES`
  (Face); it answers `None` for every other type. The load pipeline fits it for a freshly built Face dataset, in a new
  `similarity_order` finalize slot. `DatasetContext.reset_derived_caches` takes a matching `order=` family flag
  (default `True`, like the others).
- **Face crops carry a grid thumbnail** (issue #5465). `image2face` emits `thumbnail_bytes` for each crop (the
  converter runner now carries that key onto the media), `FaceMediaType.ensure_thumbnail_bytes` builds one for a face
  without it, and `export_dataset_to_file` backfills a missing face thumbnail as it already did for images.
- **Dropped items are recorded with the dataset** (issue #3798). `_drop_none_embeddings_stage` returns what it
  dropped, grouped by reason (`DroppedGroup`: `reason`, exact `count`, `items` names capped at
  `finalize.MAX_RECORDED_DROPS` across groups), and `register_dataset` takes it as `dropped_groups=`, storing it
  with its total as `num_dropped`. `merge_dropped_groups` adds to a recorded list under the same cap.
- **`drop_incomplete_medias(medias)` repairs a dataset saved with an incomplete item** (issue #3798). It removes
  every media missing a vector that more than half of them carry, returns them grouped by reason, and removes
  nothing when that would be half the dataset or more. `resave_registered_dataset(entry, medias, coverage_atlas)`
  rewrites a registered dataset's file atomically, with the writer the import uses.

- **`PluginRegistry.package`, `.sentinel` and `.entry_point_group`** (issue #5402): read-only properties echoing
  the constructor arguments, so tooling can say where a family's plugins come from without reaching into private
  attributes. The generated plugin-families table in the docs now reads each family's package, sentinel and
  entry-point group off them. Additive: no package moved, and every documented import path is unchanged.

- **`max_results=` on the four `vtscore.cli.autodetect_*_main` entry points** (issue #5279), the library form of the
  new `--max-results` flag: with `stream_results`, the exporter gets each detector's best `max_results` records,
  sorted by score, once the last chunk is scored, instead of every record in chunk order. The header
  `export_cli_streaming` and `export_labelset_streaming` receive then carries `"max_results"` (int), and
  `server_json_file` writes it into the NDJSON `_meta` line and the labels JSON. A new `top_results` CLI event
  reports each detector's `seen` and `kept` counts. Refused without `stream_results` and with `resume`. Additive: an
  exporter that ignores the key keeps working, and gets its records in the new order.

- **Conditional plugin fields** (issue #5343). `PluginField.visible_when` shows a field only while other fields
  hold given values, for example `visible_when={"enable_email": True}` or `{"source": ["s3", "gcs"]}` (all
  entries must match, and a list means any of its values). While the condition fails the field is inactive:
  no form renders it, it is not `required`, the request schema drops whatever was sent for it, and
  `normalize_field_values` resets it to its default. The new `vtscore.plugins.inactive_field_keys(fields,
  values)` is the shared evaluator, and `ConditionValue` is the type of one accepted value. `to_dict()` gains a
  `visible_when` key (`{key: [str, ...]}`). Additive: a field without a condition behaves as before.

- **`LabelImporter.default_detector_name(field_values)`** (issue #5342). The label-importer counterpart of
  `ImporterBase.default_display_name`: the name a detector created from the importer gets by default. The base
  returns the first `file` field's filename without its extension, else `"<display_name> detector"` (what the
  app already did), so existing importers are unaffected; override it to turn an opaque selection into a
  readable name. The app calls it live through `POST /api/label-importers/suggested-name/<name>`.

- **A detector remembers the label importer that created it** (issue #5334). `register_detector` takes an
  optional `imported=` record, kept on the entry as `imported` (`None` by default), and the new
  `vtscore.detectors.import_record.build_import_record(importer, field_values)` builds it: the importer's `name`,
  the field values it ran with, and `imported_at`. The fields kept follow a dataset origin's policy, so
  `PluginField.include_in_origin` and `origin_serializer` now govern a label importer's fields too (`"file"` and
  `"password"` fields stay out by default). `import_labels_into_detector(..., create_media_type=...)` records it on
  the detector it creates. Additive: existing callers and importers are unaffected.

- **A converter may hand over the vector it computed.** A `MediaConverter.convert` output may carry
  `"embeddings": {embedder_name: vector}` (and `"embedder"`, naming the primary) when the conversion itself
  embedded the media; `vtscore.converters.runner` files the vector on the media dict, so the embed stage finds
  nothing missing. Additive: outputs without the key behave as before. The first user is `image2face`, which
  detects and embeds each face from the full photo in one pass through the `imagekit` face-provider seam.
- **`vtscore.media.face.imagekit_bridge.face_models()`** says whether this server has face models, checked on
  disk without loading any: a `FaceModels(available, reason, config_path, provider)`. The pipeline config comes
  from `IMAGEKIT_FACE_CONFIG`, else `face.json` in the models folder's `imagekit` directory (`default_config_path()`); the
  provider from `IMAGEKIT_FACE_PROVIDER`, else the config's own `provider`, else `oss`. Nothing is downloaded.
  `Image2FaceMediaConverter.hidden_from_picker` follows it, and `get_face_pipeline()` raises
  `FaceProviderUnconfigured` naming what is missing. An install that cannot import `imagekit` at all (a slim one,
  without `cv2`) reads as off too, rather than raising.
- **Deferred chunks: `ImporterBase.run_chunked_cli_deferred` and `DeferredChunk`** (issue #5314). An optional,
  additive importer hook a resumed `--stream-results --resume` run reads its source through: it yields one
  `vtscore.datasets.importers.base.DeferredChunk` per `run_chunked_cli` chunk, carrying the chunk's `count`, a
  `build()` callable and an optional `key()` that says what it holds without reading any file, so the run passes
  the chunks it already wrote without building them. The default wraps `run_chunked_cli`'s chunks, built and
  keyless, so existing importers are unaffected (their completed chunks are re-read, as before). `server_folder`
  implements it, through the new `vtscore.datasets.loader.iter_folder_chunks_deferred` (keyed by each file's
  relative path, size and mtime) and `vtscore.datasets.archive.iter_archive_chunks_deferred`;
  `vtscore.cli_resume.key_digest` fingerprints a keyed chunk. See
  [`docs/extending/dataset-importers.md`](docs/extending/dataset-importers.md#chunked-loading-and-resumed-cli-runs).


- **Resumable streamed exports: `export_cli_streaming_resumable`, `StreamResume`, and `vtscore.io`'s
  `resumable_write_stream` / `commit_write_stream`** (issue #5280). An optional, additive exporter capability for
  `--stream-results --resume`: `ResultsExporter.export_cli_streaming_resumable(header, chunks, field_values,
  resume)` receives the streamed hits one list per chunk and a `vtscore.exporters.base.StreamResume` (`position`,
  `None` for a fresh run or what the exporter last committed; `commit(position)`, to call once each chunk is
  durable), and `resumable_stream_path(field_values)` names the file the CLI keeps its checkpoint beside;
  `supports_resumable_streaming` is derived from overriding the former. Existing exporters are unaffected: one
  that does not override it is refused by `--resume`. `server_json_file` and `server_csv_file` implement it.
  `resumable_write_stream(path, position)` writes a text file in place, cutting it back to `position` on resume,
  and `commit_write_stream(f)` `fsync`s it and returns its byte length. The new `vtscore.cli_resume` module holds
  the checkpoint (`StreamCheckpoint`, `ResumeRefusedError`); `autodetect_main_chunked` and
  `autodetect_importer_main_chunked` take `resume=`, and a pipeline file `resume:`. See
  [`docs/extending/results-exporters.md`](docs/extending/results-exporters.md#resumable-streams).
- **`AudioLoudnessNormalizeCleaner` (`audio_loudness_normalize`)** (issue #5286): an audio `MediaCleaner` that
  applies one gain per clip, bringing its gated RMS to `rms_db` (default -20 dBFS) without letting any sample pass
  `peak_db` (default -1 dBFS), or with `mode="peak"` bringing its loudest sample to `peak_db`. Off by default, and
  registered after `audio_silence_trim`; the two commute. It rewrites the payload (the runner keeps the Original)
  as PCM WAV in the source's channel count, rate and sample width, and leaves alone a clip within 1 dB of its
  target, one whose peak is below -60 dBFS, and any payload `open_wav` can't read. The measurement and the gain
  live in the new `vtscore.media.audio.loudness`: `PcmAudio` (`from_wav`, `to_wav`, `peak_dbfs`,
  `gated_rms_dbfs`, `with_gain`), `GATE_DB` and `WINDOW_SECONDS`. Additive.

- **`ResultsExporter.export_labelset_streaming(header, elements, field_values)`** (issue #5285): the labelset twin
  of `export_cli_streaming`, for the CLI's new `--stream-results --as-labelset` (pipeline YAML `as_labelset:`;
  `as_labelset=` on the four `autodetect_*_main` entry points). A run larger than RAM streams its hits as label
  entries, each naming its `detector`, with no score, threshold or balance (#5131), so the export reads back in
  through a label importer. `supports_labelset_streaming` is derived from overriding it; neither is a payload kind,
  so `supported_payloads` and the GUI pickers are unchanged. All five built-in streamers implement it:
  `server_json_file` writes a labels JSON file and `server_csv_file` a labels CSV, each re-importable by the label
  importer of the same name; `gui` prints, `webhook` POSTs `labels` batches, `email_smtp` emails them. Also new:
  `vtscore.exporters.base.iter_stream_batches(items, batch_size)`, the batching the delivery streamers share, and
  `vtscore.datasets.labelset.elements_for_media` / `label_entry_for_export`, the hit-to-entry conversion and the
  per-entry half of `labelset_for_export`. Additive: an exporter that overrides nothing is refused by
  `--as-labelset` with the list of those that can.

- **`override_clipper=` on the four `vtscore.cli.autodetect_*_main` entry points** (issue #5282), the library form
  of the new `--override-clipper` flag: an `input_spec`, `{"clipper": name, "clipper_params": {...}}`, that every
  detector is scored at in place of its own. The dataset is re-clipped to it unless already clipped to match (a
  `*_default` clipper scores each media as loaded), and a clipper for another media type than a detector scores
  raises. Its `detector_reclip` event adds `override_input_spec`, and the `dry_run_plan` event gains
  `override_clipper`. `vtscore.cli_pipeline` reads the same from a pipeline file's `override_clipper: {name,
  params}`. The new `vtscore.detectors.input_spec.resolve_clipper_spec(name, params=None)` validates such a choice
  (an unknown clipper, an undeclared parameter, a value `with_params` refuses) and returns the spec with every
  effective parameter as a string, the shape a clipped dataset reads back as. Additive: the keyword defaults to
  `None`.

- **`vtscore.media.near_dupes.follow_source_merges(media_dict, source_medias)`**: collapses converter outputs
  whose sources were merged in *source_medias*, so a Face dataset merges wherever the Image dataset beside it
  merged the photos its faces were cut from. Outputs of different copies fold when they are the same output of
  each (`source_box` overlap, else output index); the one cut from the kept copy leads its `dupe_set`. A
  multi-dataset load (`vtscore.datasets.load_multi`) now finalizes every output whose converter rows read another
  output after that output, and runs this on it. Additive.

- **`DatasetImported.notify`** (issue #5170): whether the user who started the import wants to be alerted about it,
  `True` by default. The app sets it from the user's `import_alerts_enabled` setting before calling the
  `--on-dataset-imported` hooks, and still calls every hook: one that alerts the user should skip the alert when it
  is `False`, and one that only records imports can ignore it. Additive; a hook that never reads it is unchanged.

- **The detector registry records the datasets a detector holds labels from** (issue #5142). New
  `vtscore.detectors.registry.record_detector_training(detector_id, num_training, *, dataset_id="",
  labeled_in_dataset=True)` stamps `num_training` and `last_trained_at` as `update_detector` did, and keeps the entry's
  `trained_on` list of dataset ids: a writer that composed its labels against one dataset adds it while the detector
  still holds labels there and drops it once the last one is gone; a writer that names no dataset leaves the list
  alone. The per-vote label sync calls it, and `VoteSnapshot` gains `dataset_id`, the dataset its `medias` belong to.
  Additive.
- **`LineTest.deal_ahead()` draws a test's next round before the vote that deals it** (issue #5116). Once a round has
  one pick pending, it draws the next round for each way that pick can be voted, each on a copy of the test with the
  generator copied at its current state, and returns a `RoundAhead` (`id`, `good`, `bad`; `()` where that vote ends
  the test), which `LineTest.ahead` reads back and `as_dict()` carries as `ahead` until a label changes. `draw()`
  installs the copy whose labels match the ones recorded instead of drawing again: the same picks from the same
  generator state, so a seeded test deals the same rounds, and reads the same numbers, whether or not anything was
  dealt ahead. `RoundAhead` is exported from `vtscore.training.thresholds`. Additive: a caller that never deals ahead
  sees no change but `as_dict()["ahead"]`, always `None`.

- **`vtscore.detectors.training.scoring_progress(callback)` reports a thread's scoring passes in media**
  (issue #5101). Inside the block, every `score_rows_with_model` call fires `callback(media_done, media_total)` with
  `(0, n)` as the pass starts and again after each `ROW_CHUNK` block, ending at `(n, n)`; `media_done` counts the
  media whose rows have all been scored. A detector's train scores its haystack with its final head and each
  calibration fold model before the detector's own pass, so this is how the app's Find bar counts all of them. The
  hook is per thread, `None` reports nothing, and the outer callback comes back when the block exits.
  `_forward_sigmoid_chunked` takes an optional `on_rows` (rows scored so far, per chunk). Additive.

- **The eval harness Finds on a second corpus at every click, with the app's two domain-shift flags beside it**
  (issue #4960). `simulate_voting_iterations(find_corpus=, find_corpus_scores=, find_mix=, find_flag_steps=)`:
  another dataset's medias in the run's embedder, whose cell of the same name is scored at every click by the
  detector the click's Test gives, its line's corpus side refitted there, into the new
  `voting_columns.FIND_CORPUS_COLUMNS` (`find_fbeta` and its presets, `find_precision`, `find_recall`,
  `find_n_flagged`, `find_average_precision`, `find_n_pos`, `find_n_neg`). `find_mix` (`"only"`, the default;
  `"equal"`, `0` or a share) mixes it into the withheld half as extra haystack. At `find_flag_steps` the row also
  carries `FIND_FLAG_COLUMNS`: `domain_shift_report` against the sim pool's coverage atlas (NaN on a patch
  embedder) and `evidence_coverage_report` from the votes' vectors and the Find cut. New module
  `vtscore.eval.find_corpus` (`build_find_corpus`, `parse_find_mix`, `find_cell`, the two flag readers). Both
  frames gain the columns, NaN without the knob; every other column is unchanged.

- **Video probing reports the sample aspect ratio, and a letterbox box its frame** (issue #5032).
  `vtscore.media.video.decode.VideoInfo` gains `sar` (a stored pixel's width over its height; 1.0 for square
  pixels and when unknown), parsed from the probe banner or OpenCV's `CAP_PROP_SAR_NUM` / `CAP_PROP_SAR_DEN`.
  `frame_at` still returns stored pixels. `VideoLetterboxCropCleaner` now writes `clip_box_frame: [width,
  height]`, the decoded frame size it measured `clip_box` on, beside the box, and
  `vtscore.media.provenance.CLIP_WINDOW_FIELDS` carries it, so a saved dataset keeps it. The video thumbnailers
  stretch the frame by the SAR, so an anamorphic video previews at its display aspect. Additive.

- **Readers updates return a typed outcome** (issue #5000). New `vtscore.security.readers.ReadersUpdate`
  (`UPDATED`, `NOT_FOUND`, `NOT_CREATOR`) is what the new `vtscore.datasets.registry.update_readers` and
  `vtscore.detectors.registry.update_detector_readers` return, so a caller can tell an unknown id from a user
  who did not create the entry without reading a message. `set_readers` and `set_detector_readers` keep their
  `(ok, err)` return and their messages, and now delegate to these; `ReadersUpdate.message(kind)` is the `err`.
  The app's readers routes pick 403 or 404 from the member, where they used to look for "creator" in the
  message. Additive.

- **`image2face` can find sideways faces** (issue #4788). A new `sideways` checkbox (default off)
  looks for each face MTCNN finds again in the photo turned a quarter each way
  (`SIDEWAYS_TURNS = (90, 270)`) and takes its landmarks from whichever turn MTCNN is most
  confident of, so `roll` alignment can turn a face lying on its side upright. The faces kept, their
  boxes, confidences and `source_box` are the plain pass's. `_resolve_params` now returns a
  `FaceParams` named tuple (`threshold`, `padding`, `min_size`, `align`, `sideways`);
  `to_stored_frame(points, turn, w, h)` maps a turned copy's points back. Off by default: on the FHIBE
  face bench it fixed both sideways failures but moved the session mean about +0.004, for about 2.8x
  MTCNN time (`docs/experiments/2026-10-11-face-sideways-4788`). Additive.

- **The eval harness can record every calibration fold model's scores beside the final model's** (issue #4936).
  `simulate_voting_iterations` takes `fold_scale_steps` (clicks; `None`, the default, is off): at the first
  ordinary step at or past each, the `test_score_sink` entry also carries each live fold model's scores of the
  withheld half (`fold_test_scores`, aligned with the snapshot's `ids`) and of the whole sim set
  (`fold_sim_scores`, beside the final model's `sim_scores`, the items' `sim_labels` and `sim_vote`), whether the
  step's haystacks dropped the voted items (`fold_sim_excluding`), and the vote behind each held-out score
  (`fold_ids`). Every remainder-fitted map's haystacks replay from these, so the fold models' scale can be read
  against the final model's on images no model has seen. Record only; the session is unchanged.

- **The eval harness can carry the folds' held-out scores onto the final model's scale before the labels line**
  (issue #4910). `simulate_voting_iterations` takes `labels_scale` (`None`, the default and the app: each fold
  model's scores as it scored them; `"quantile"`: fold *k*'s scores carried onto the final model's scale by their
  quantile in fold *k*'s haystack, as the fold-anchored cut carries its cut; `"quantile_tails"`: the same, keeping a
  score's logit distance past either end of the haystack) and `labels_scale_shadow`, which fits the line on another
  scale beside it on the same head and draws nothing. The calibration frame's base row gains `shadow_*` (the
  shadow's Train cut, its Find line's threshold, set size and F-beta on the withheld half, and its d') and `xfer_*`
  (how far the transfer moved the held-out logits and the class model, and the share of held-out Goods above their
  fold's haystack). `vtscore.training.thresholds` gains `FOLD_SCALES`, `transfer_fold_orderings`,
  `fold_transfer_shift` and `fold_transfer_clipped`. An experiment arm; the app is unchanged.

- **Detector-to-labelset-source bindings and a deployment default** (issue #4913). New
  `vtscore.labels.binding`: `resolve_labelset_source(entry)` resolves a detector's registry-entry
  `labelset_source` binding, then a `DetectorContext.labelset_source`, then the new
  `CoreConfig.default_labelset_source`, whose non-empty field values are fixed and overlay the detector's
  own; the result reports `missing_fields`. Also `labelset_source_status`, `unfixed_fields`,
  `fixed_field_values`, `deployment_default_labelset_source`, `stored_labelset_source` and `OPT_OUT`. In
  `vtscore.labels.sync`: `schedule_labelset_push(name)`, `note_detector_written(data)` and
  `reconcile_labelset_source(name)` (pull with the file winning, then push - run when a detector loads or
  is linked). In `vtscore.detectors.labelset_ops`: `follow_rename_with_labelset_file(detector_id,
  old_name=, new_name=)` moves a `{detector_name}`-templated server file to follow a rename.

- **The eval harness can check every session at a fixed vote count** (issue #4664). `simulate_voting_iterations`
  takes `early_check` (`None`, the default and the app; or N: every session is checked once at N votes, on top of
  the app's own checks: at the first step from N votes past the opening, a prompted check already running, or one
  whose rounds reached vote N, counts, and otherwise Autopilot prompts one, with no cooldown). Its picks are clicks
  with phase `"prompt"`. The pick log (`PICK_COLUMNS`) gains `check_kind`: `weak`, `done` or `early` on a prompted
  check's picks, `end` on the end-of-run check's, blank on every other. `AutopilotFlow.begin_spot_check` takes
  `"early"`, which latches nothing. An experiment arm; the app is unchanged.

- **`served_quota` says when the typed query's hold, not the quota, is why** (issue #4889). Its dict gains
  `hold_labels` (`label_quota.QUERY_HOLD_LABELS`, 30) and `hold_owed`: on a typed query's head whose labels
  meet the quota, the labels of either kind still owed before the hold (#4736) gives the trained head, and
  `0` otherwise. `LabelQuota.as_dict()` is unchanged. The CLI's `detector_query` event carries both, and its
  text names the hold rather than calling a held detector "under the quota".

- **The typed query as a second prior for the head** (issue #4384). `centroid_prior_direction(query=(direction,
  scale))` adds the typed query's unit direction, at its own scale, as a second cheap feature beside the
  Goods' centroid, folded back into the one `Linear(D, 1)`; a centroid scale of 0 prices the query alone.
  `simulate_voting_iterations(query_prior_sink=[...], query_vector=...)` records, at every click a trained
  head is drawn on a single-vector typed-query run, one `vtscore.eval.arms_query_prior.QUERY_PRIOR_COLUMNS`
  row: where the withheld positives sit under candidate heads refitted on the same votes. Recorded only;
  the session is unchanged. (#4859 made the prior the app's; see Changed.)

- **EmbeddingGemma 2 embedders** (issue #4837). `embeddinggemma2` (media type `image`, `eval_only`: too slow
  for the app) and `embeddinggemma2_audio` (`audio`, selectable), both `google/embeddinggemma-2`, 768-d, with a
  text side; registered once per media type and loading only that type's encoder.
  - **Recipe:** each input runs through the model's text backbone (images as soft tokens, audio at 25 tokens a
    second), and the vector is the masked mean of its last hidden state, L2-normalised. That is the checkpoint's
    sentence-transformers recipe, on plain `transformers`.
  - **Queries** carry `EMBEDDINGGEMMA2_QUERY_PREFIX` (`"task: search result | query: "`); media take none.
  - **Precision:** the model never runs in fp16, which overflows; it runs in bf16 when `VTSEARCH_EMBED_PRECISION`
    asks.
  - **Batch:** the image embedder's default batch is 8.
  - **Audio** is 16 kHz mono, its first 30 s (`EMBEDDINGGEMMA2_MAX_SAMPLES`), padded to 1 s
    (`EMBEDDINGGEMMA2_MIN_SAMPLES`).
  - **Needs transformers >= 5.18;** loading on an older one raises `ImportError` naming the version.
  - **New config constants:** `EMBEDDINGGEMMA2_MODEL_ID`, `EMBEDDINGGEMMA2_QUERY_PREFIX`,
    `EMBEDDINGGEMMA2_SAMPLE_RATE`, `EMBEDDINGGEMMA2_MAX_SAMPLES`, `EMBEDDINGGEMMA2_MIN_SAMPLES`.

- **Set overlap for the harness** (issue #4816). On a typed-query run,
  `simulate_voting_iterations(set_overlap_sink=[...])` records, at every click a trained head scored the
  pool, one `vtscore.eval.arms_set_overlap.OVERLAP_COLUMNS` row: how the head's set and the typed query's
  split the unvoted media (both, head only, query only, neither), the positives in each part, the head's
  class model's expected positives there, and the voted Goods and Bads in each part. The pick log gains
  `picked_in_head`, `picked_in_query`, `picked_head_rank`, `picked_part_rank` and `picked_head_posterior`
  (where each pick sat at the click before it; NaN without the sink). Recorded only; the session is unchanged.

- **Line counts for the harness** (issue #4786). `simulate_voting_iterations(line_count_sink=[...])`
  records, at every click Test gives the trained head under a balance, one
  `vtscore.eval.arms_line_counts.LINE_COUNT_COLUMNS` row: where the withheld half's positives sit in
  the head's ranking, and what the labels line (each preset), the Goods' centroid's count line and the
  count rule on the head's scores keep there. Recorded only; the session is unchanged.

- **An eval head started from the Goods' centroid, and a hand-over shadow for the harness** (issue #4776).
  `vtscore.training.svm_prior` (`centroid_prior_direction`, `fit_linear_svm_prior_head`) fits the
  shipped linear SVM's objective with one extra feature, `CENTROID_PRIOR_SCALE` (10) times the dot
  with the unit Goods' centroid, and folds it back into a `Linear(D, 1)`; `train_model` reaches it by
  the new `LINEAR_SVM_PRIOR_HEAD` sentinel (`-3`), the harness by `head="linear_svm_prior"`. Eval
  only: no production fit passes the sentinel. `simulate_voting_iterations(handover_shadow=True,
  handover_sink=[...])` adds, past the label quota, the Goods' centroid's Test as rows tagged
  `gmm_variant="handover:centroid"` and one `vtscore.eval.arms_handover.HANDOVER_COLUMNS` row per
  click (held-out Goods' ranks in the unvoted pool under the centroid and under the head, and the
  centroid-prior heads' AP). Additive; off by default.
- **`image2face` aligns each crop by its landmarks** (issue #4777). A new `align` field
  (`"none"`, `"roll"`, `"similarity"`; **default `"roll"`**) fits MTCNN's five landmarks to
  `FACE_TEMPLATE` with `fit_similarity(src, dst) -> (a, b, tx, ty)` and crops through
  `crop_face(img, detection, align, padding)`: `roll` turns the padded box upright about its
  centre at the box's size, `similarity` also re-centres and re-scales it to the template on a
  square. Detection, the kept faces and each crop's `source_box` do not depend on `align`; a
  detection without landmarks is cropped plain. `FaceDetection` (`box`, `conf`, `raw`,
  `landmarks`) is what `_detect_faces` / `_kept_faces` now return, and the stubbed MTCNN must
  answer `detect(img, landmarks=True)` with `(boxes, probs, points)`. **Behaviour change:** a
  conversion at the defaults now emits turned-upright crops, so its face vectors differ from a
  conversion before this change; pass `align="none"` for the old crops. Priced on the FHIBE face
  bench (`docs/experiments/2026-10-10-face-align-4777`): the face review's session mean rose in
  every session set, and failed one-photo sessions fell from 12 to 7.
- **`vtscore.datasets.source_groups`: group a ranking of converter outputs by source item** (issue #4751).
  `group_by_source(results, medias, locate) -> list[SourceGroup]` turns a descending ranking of
  outputs into one of their sources: each output whose source resolves (`locate` is
  `SourceLocator.locate`) joins its source item's group, a group scores as its best member and keeps
  that member's place, and an output whose source cannot be named is a group of its own, so every
  output is in exactly one group. `SourceGroup` carries `source_dataset_id`, `source_media_id`,
  `score` and `members` (`SourceGroupMember`: `media_id`, `score`, `box`). It raises
  `SourceNotLoadedError` (with `dataset_id`) when any output's source dataset is registered but not
  loaded. `SortResultsCache.derived(token, key, build, *, dataset_id=None) -> (found, view)` keeps a
  view built once over a stored ranking, evicted with it, and `forget_derived(token, key)` drops one.
  Additive.
- **`vtscore.datasets.source_item`: find a converter output's source item in its sibling dataset**
  (issue #4749). `resolve_source_item(media, sibling_medias, *, name_lookup=None) -> int | None`
  joins the output's `origin.params.source_file` to the sibling's `origin_name`, settles a shared
  name by `source_path` against `media_path` (else `None`, never a guess), and follows `dupe_set`
  members on either side; `SourceResolver` is the same, built once for many outputs.
  `find_source_sibling(dataset_id, source_type, *, readable_by=None, entries=None)` picks the other
  registry entry of the dataset's `import_group` whose `output_category` is the converter's
  `source_type` (the Image output for faces, not the Document output beside it).
  `SourceLocator(dataset_id, *, user=None)` / `locate_source(media, dataset_id, *, user=None)`
  do both against the live contexts and return a `SourceLocation` (`status`, `dataset_id`,
  `media_id`, `box`). Additive.
- **A text or example sort keeps its display line, to redraw it at another balance** (issue #4760).
  `vtscore.training.query_sort.SortLine` holds the rule that drew a cosine sort's line (`"text"`,
  `"centroid"` or `"structural"`) and the scores it was drawn on; `threshold_at(beta)` draws the
  sort's own number at that balance. `TextSortCuts` gains an optional `line` field (default `None`,
  left out of equality and `repr`), which `text_sort_active`, `cosine_sort_cuts` and
  `example_sort_cuts_from_paths` fill. `SortResultsCache.store` takes `line=`, and
  `SortResultsCache.redraw(token, beta, *, dataset_id=None)` returns
  `{"threshold", "above_threshold", "total"}` for a stored sort with a line, else `None`.
  Additive.
- **The dataset registry links the datasets of one multi-dataset import** (issue #4747).
  `vtscore.datasets.registry.register_dataset` takes `import_group: str | None = None` and
  `output_category: str = ""` and stores both on the entry; the multi-dataset load
  (`vtscore.datasets.load_multi`) mints one group id per run and stamps every output's entry with
  it and with the output's `OutputSpec.category`. Entries saved earlier lack the keys; read them
  as `None` / `""`. Additive.
- **`vtscore.concurrency.stalls`: a startup bar for the watchdog.** `StallWatchdog.relaxed(threshold_ms)`
  raises the heartbeat-miss bar for a block (never lowers it, re-arms the opt-in live dump at it, and a stall
  reported under it carries `bar …ms`); `startup_threshold_ms()` reads `VTSEARCH_STALL_STARTUP_MS` (default
  5000; `0` keeps the normal bar); `startup_grace()` applies it to the active watchdog for the app's ML imports
  and embedder preload, where a cold page cache holds the GIL across a second-long `dlopen` with exactly a
  stall's signature. Additive.
- **The CLI entry points take an `outputs` list** (issue #4707). `vtscore.cli.autodetect_importer_main`
  and `autodetect_importer_main_chunked` accept `outputs=` (a list of `OutputSpec`, as
  `parse_output_specs` returns) and then run the importer once through `run_outputs` /
  `run_outputs_chunked`, saving, scoring and exporting one dataset per entry; a pipeline file's
  `importer.outputs` and the `--outputs` flag resolve to it. The streaming-exporter `header`
  (`ResultsExporter.export_cli_streaming`) gains an optional `dataset` block naming the dataset
  the records belong to; the bundled NDJSON exporter writes it into its `_meta` line. Additive.
- **Multi-dataset imports: one importer run, several datasets** (issue #4703).
  `vtscore.datasets.importers.base` gains `OutputSpec` (one dataset of a multi-dataset import: its
  `media_type`, `source_specs`, `category`, and the per-dataset embedder / clipper / cleaners the
  pipeline applies), `parse_output_specs(raw)` and `output_dataset_name(base, output)`.
  `ImporterBase` gains the hooks `run_outputs(field_values, outputs, thin)` and
  `run_outputs_chunked(field_values, outputs, chunk_size, thin)`, yielding `(output, medias)`
  pairs; their defaults run `run()` / `run_chunked()` once per output on `output.narrow(field_values)`,
  so every existing importer produces every dataset with no change, and an importer whose acquire
  is expensive overrides them to acquire once (the URL-archive importer does). The class attribute
  `multi_output` (default `True`) opts an importer out, reported by `to_dict()` as
  `supports_multi_output`. The new `vtscore.datasets.load_multi` runs the fan-out: one loading task,
  context, registry entry, `DatasetImported` event and post-load hook per output, under the same
  download / embed gates as a single load. Additive: no existing member changes.
- **A converter output can say where it sat in its source** (issue #4748). A dict `convert()`
  returns may carry `source_box`, a normalised `[x0, y0, x1, y1]` box in `[0, 1]` of the upright
  source image (`vtscore.media.provenance.SOURCE_BOX_FIELD`). It reaches the media on every ingest
  path, survives the dataset pickle, and renders as one **Source Box** row
  (`provenance.describe_source_box`). `image2face` sets it on every face crop. The folder and demo
  conversion path (`vtscore.converters.runner`) also now keeps a converter's `custom_metadata`,
  as the importer-hook and clipper-chain paths already did. Additive.

- **A subset layout can be started ahead of the click, on an idle server** (issue #4683).
  `vtscore.projection.service.prep_subset_layout(ctx, ids)` starts the same fit
  `build_layout(ctx, ids=ids)` would, so a later build of those ids finds it ready or joins it,
  but answers `{"status": "busy", "reason": ...}` and starts nothing while
  `vtscore.concurrency.async_jobs.busy_reason()` names work in flight: a loading-tasks or
  detector-loading row, a job on a user-visible `JobManager`, or the shared sort / eval / find bar
  mid-run. Additive: no existing signature changed.

- **A saving CLI run can delete what it imported once AutoFind has run** (issue #4674).
  `CoreConfig` gains `autofind_cli_delete_dataset` (`bool`, default `False`; the app fills
  it from the per-user setting of the same name). With it on, a `save_dataset=True` run of
  the `vtscore.cli.autodetect_*_main` entry points (and a pipeline file without
  `tempimport: true`) unregisters the dataset it imported, pickle and sidecars included,
  after its detectors have scored it and the exporter has run, and emits a new
  `cli_progress` event, `dataset_deleted` (`dataset_id`, `name`). A run that detected
  nothing, failed, or scored a pickle that already was a registered dataset deletes nothing.
  The dry-run plan's `source` carries `delete_after_detection: true` when it would. Additive:
  a `CoreConfig(...)` built without the field keeps every dataset it saves.

- **The calibration frame carries the objective's oracle** (issue #4654).
  `vtscore.eval.calibration_metrics.oracle_fbeta_cut(scores, labels, beta)`
  returns `(threshold, fbeta, fpr, fnr)` for the cut with the best F-beta at
  `beta` (`oracle_cut`'s sweep and tie rule; NaN with no positives or no
  beta), and `oracle_fbeta_metrics` the row's columns from one sort.
  `CALIBRATION_COLUMNS` gains `ORACLE_FBETA_COLUMNS` (`oracle_fbeta`,
  `oracle_fbeta_b025` / `_b1` / `_b4`: the best F-beta any cut reaches, at
  the row's beta and each preset) and `FBETA_ORACLE_CUT_COLUMNS`
  (`fbeta_oracle_threshold` / `_fpr` / `_fnr`: the cut that reaches
  `oracle_fbeta`). The existing `oracle_*` columns are the cost objective's
  cut and are unchanged; on a rare class that cut runs deep and is no ceiling
  on F-beta. Additive: no existing column or signature changed.

- **`DETECTION_METRICS` names the two outer presets** (issue #4636).
  `vtscore.eval.calibration_metrics.DETECTION_METRICS` gains `fbeta_b025`
  ("F1/4") and `fbeta_b4` ("F4"), the returned set scored at the precision- and
  recall-leaning presets, which every row already carried (`FBETA_COLUMNS`), so
  a metric picker built on the table offers them beside F1. Ordered by beta
  around `f1`; `fbeta_b1` stays off the table, since it is `f1` exactly.
  Additive: no existing entry changed.

- **`DatasetImported`, how a dataset import ended** (issue #4616).
  `vtscore.datasets.import_event` adds a frozen `DatasetImported(outcome,
  dataset_id, name, user, media_type, n_media, origin, error)` with the
  `SUCCEEDED` / `FAILED` outcome constants and their `ImportOutcome` type. The load pipeline hands one to its
  new `on_finished` callback after a load that succeeded or failed (never after
  a cancel); the app passes it to the admin's `--on-dataset-imported` hooks.
  Additive: no existing signature changed meaning.

- **Every eval row carries the objective** (issue #4584). The voting-iterations
  and calibration frames (`VOTING_COLUMNS`, `CALIBRATION_COLUMNS`) gain
  `FBETA_COLUMNS`: `fbeta`, F-beta of the withheld half above the row's
  threshold at the row's own `beta` (NaN where no balance drew the line), and
  `fbeta_b025` / `fbeta_b1` / `fbeta_b4` at each preset. One definition,
  `vtscore.eval.calibration_metrics.fbeta_metrics`, computed from the counts
  through the app's `fbeta_score`; `fbeta_from_rates` is the same number read
  back off a frame's `precision` and `recall`, for frames written before the
  columns. `DETECTION_METRICS` gains `fbeta`. `row_metrics.operating_metrics`
  takes an optional `beta` (default `None`, so existing callers keep working
  and emit a NaN `fbeta`); `cost` stays on every row as a diagnostic.
  `RANK_FRAME_BETAS` and `beta_tag` moved up `voting_columns.py`, unchanged.

- **A finished test's verdict is kept on the detector** (issue #4526).
  `vtscore.detectors.line_verdicts`: `LineTestVerdict.from_test` is what a
  finished `LineTest` leaves (the dataset's id and name, the date, the balance,
  the line's count and the corpus's size, each pick's id, label and band, and
  the precision, recall and F-beta ranges; ids, labels and numbers only), kept
  in the detector JSON under `TEST_VERDICTS_KEY` (`test_verdicts`), one per
  tested dataset (`put_verdict`, `read_verdicts`, `verdict_for`,
  `drop_verdict`). `labels_digest(labelset)` is a digest of
  `labelset_signature`, and a verdict is `stale(current)` once the detector's
  labels no longer match it; `ranking_digest(ids, line_count)` frames the
  ranking its picks came from, and `kept_labels(ids, line_count)` gives them
  back only on that ranking and line. `keep_verdict(det_ctx, test, ...)` /
  `kept_verdict(det_ctx, dataset_id)` / `forget_verdict(det_ctx, dataset_id)`
  read and write the active detector's file under `label_sync_write_lock`
  (`forget_verdict` is a reset; nothing in the app's flow needs it);
  `verdict_summaries(data)` is the readers' shape, with the stale mark.
  `LineTest` gains `kept_at`, when a resumed test's picks were taken
  (`None` for a fresh test), in `as_dict()` too.

- **The test sample** (issue #4527; the first slice of Test mode, #4520,
  documented in `vtscore/docs/packages/training.md`). `vtscore.training.thresholds.line_test`: `LineTest`
  freezes a ranking and its line, cuts both sides into the spot check's doubling
  bands, deals uniform rounds (`draw` / `record` / `unrecord`) and records each
  pick's band; `estimates()` is the line's precision, recall and F-beta as
  joint Monte Carlo ranges from per-band Beta posteriors under the Jeffreys
  prior, re-estimated at every band edge (`at_edges`), with the positives below
  the line model-assisted by the labels line's posteriors and the unreached
  tail taken from the model and flagged; `next_band()` is the allocation rule
  (every band above the line once from the line upward, then the greatest
  expected shrink of the F-beta range; below the line a walk with a dry-run
  stop); `line_phase` the phase machine and stop rule (width, budget,
  exhaustion, dry run; `nothing` under one round), parameterised by
  `LineBudgets`, whose defaults are the plan's proposals. `found_words` is the
  spot check's recall phrase. `vote_provenance.FLOWS` gains `test`
  (`TEST_PROVENANCE`): a test vote never trains.

- **The balance's `gate` state** (issue #4505), additive: `BALANCE_GATE`
  (`"gate"`) joins `BALANCE_STATES`, and `gate_balance_state(beta, passed,
  also_voted=())` builds it - a structural detector's line, the verification
  gate's boundary, whose `count` is the *passed* items not in *also_voted*,
  with no ranges and `checkable` `False`. `maybe_structural_rerank` records
  the passed set on the detector context (`DetectorContext.gate_passed`,
  ids only, cleared wherever `line_ranking` is written or dropped), and
  `vtscore.state.core.detector_balance_state` reports `gate` when the
  context has that set and no ranking. A consumer that switches on a
  balance's `status` should expect the third value.
- **`BalanceState.checkable`** (issue #4489), additive (default `True`):
  whether a spot check has anything to walk, an unvoted item in the ranking.
  `balance_state` sets it `False` with no ranking (a structural detector,
  whose line is the verification gate's boundary, or one not trained on the
  corpus yet) or with every item voted, and `as_dict()` carries it.
- **Per-media shipped timing defaults** (issue #4105), additive:
  `vtscore.timing.TaskSpec.media_default_terms` (a `{media_type: terms}`
  override of `default_terms`, default empty) and `TaskSpec.defaults_for(media_type)`,
  which `step_terms` / `step_weights` now read their no-profile fallback
  through. `dataset_open` is the one task that uses it: with no timing profile,
  an audio open now paces `(0.40, 0.60)` (measured rebuild share 0.52-0.63)
  instead of the task-wide `(0.15, 0.85)`, which every other media type keeps.
  `TaskSpec` stays hashable (the new field is excluded from its hash), and the
  profile JSON format is unchanged.

- **A seed for the Browse projection** (issue #4296), all additive:
  `vtscore.config.PROJECTION_SEED` (from `VTSEARCH_PROJECTION_SEED`, default
  `None`), `ProjectionParams.random_state`, and a `Projection.random_state`
  stamp that the dataset container persists. With no seed set nothing changes:
  the fit stays unseeded and any persisted layout still serves. With one set,
  every fit runs under it and a layout persisted under another seed is refit;
  the signposts' clustering UMAP is fit under the layout's stamped seed.

- **A seed for the spot check's picks** (issue #4330), additive:
  `vtscore.config.SPOT_CHECK_SEED` (from `VTSEARCH_SPOT_CHECK_SEED`, default
  `None`), which the app passes to `SpotCheck.start(seed=...)`. With no seed
  set nothing changes: every check draws fresh picks. With one set, a check
  over the same candidate deals the same picks every time.

- **`vtscore.training.thresholds.spot_check`** (issue #4272): the precision
  floor's spot check. `check_schedule` / `CheckSchedule` / `rounds_for`
  (the candidate, rounds and picks a floor costs, at `CHECK_ALPHA`,
  `CHECK_BASE_CANDIDATE`, `CHECK_MIN_PICKS`), `clopper_pearson_lower` /
  `clopper_pearson_upper` / `likely_range` / `LikelyRange` / `range_tail`,
  `LineRanking` (the ranking the line keeps a set of; `line_under` places the
  line on the four-decimal response grid), `SpotCheck` (the check's state
  machine; `CHECK_RUNNING` / `CHECK_CANCELLED`, `CHECK_PROVENANCE`),
  `applicable_result` / `floor_count` / `floor_line` / `floor_state` /
  `FloorState` and `FLOOR_UNCHECKED` / `FLOOR_CONFIRMED` / `FLOOR_SHORT` /
  `FLOOR_STATES`; all re-exported from `vtscore.training.thresholds`.
  `DetectorContext` gains `line_ranking`, `precision_check` and
  `precision_check_run`; `vtscore.state.core.human_voted_ids` names the votes
  a candidate excludes; `vtscore.state.votes.record_vote_provenance` records
  a vote's provenance whatever its history.

- **`resolve_or_train_detector(..., on_progress=, use_loaded_context=)`**
  (issue #4252). Both keyword-only and optional, so every existing call
  behaves as before. `on_progress` receives the cold train's progress (the
  `update_find_progress` signature) instead of the shared Find tracker, for a
  caller scoring off to the side of Find; `use_loaded_context=False` trains on
  a throwaway context even when the detector is loaded, leaving the live
  context's head and caches alone.

- **`post_load` on the background dataset load** (issue #4252).
  `vtscore.datasets.load_pipeline`'s load workers take an optional
  `post_load(ctx)` hook, called once after a load that succeeded - with the new
  dataset pinned as the thread's dataset context, after the load's own task has
  parked and its timing recorders have finished - and never after a failure or
  cancel. A hook that raises is logged; the dataset stays saved. The app uses it
  to start AutoRun on an imported dataset.

- **A precision floor for detectors** (issue #4245), all additive:
  - `PrecisionFloorCurve` / `fit_precision_floor_curve`: the lower-bound curve
    fitted once and cut at any floor. `precision_floor_cut` is now that fit
    plus one cut, with unchanged results.
  - `PrecisionFloorEstimate`: one detector's inputs, with the curve fitted the
    first time a floor is asked for, and `n_returned` counted on the whole
    corpus above the 50k sample. `curve_for(corpus)` applies the same evidence
    and reference pool to another corpus (the Find Stats chart, #4242). The
    reference pool is the whole haystack with the voted items included, while
    the corpus is the unvoted remainder: the configuration #4220 measured,
    which #4221 found the promise's safety rests on.
  - `eligible_fold_orderings`: the held-out votes that may serve as evidence.
  - `reporting_line` / `ReportingLine` / `line_inclusion` / `unpromised`: which
    line an operating point draws (the floor's when promised, the Inclusion 0
    cut when not, Inclusion's when no floor is set) and where acquisition's
    offset starts from.
  - `resolve_min_precision`, `NO_PRECISION_FLOOR`, `DEFAULT_MIN_PRECISION`
    (0.5, also in `vtscore.config`) and `PRECISION_FLOOR_FALLBACK_INCLUSION`.
  - `vtscore.datasets.vote_provenance.calibrates_precision`: whether a vote's
    surfacing provenance lets it calibrate a promise (drawn off the learned
    sort's own ranking: flow `autopilot` / `list_review`, sort `learned`,
    select mode `top` / `hard`).
  - A `holdout_sink` on `compute_fold_orderings`,
    `compute_grouped_fold_node_scores`, `calibration_folds` and
    `calibration_folds_cached`: per fold, the training row behind each held-out
    score. It is read-only and moves no split. `CalibrationFolds` keeps its
    three fields.
  - `vtscore.state.get_min_precision` / `set_min_precision`, the
    `"min_precision"` setting-persister key, `CoreConfig.min_precision`
    (defaulted), and `DetectorContext.min_precision` / `precision_floor_cache`.
  - `recut_detector_threshold(ctx, inclusion_value=None, *, min_precision=None)`
    takes a floor as its operating point. The positional inclusion call is
    unchanged.
  - `recompute_detector_thresholds`, `detector_precision_floor` and
    `detector_line_inclusion` in `vtscore.state.core`.
  - A `min_precision` keyword on `train_and_score`, `labelset_train_and_score`
    and `run_learned_sort` (default `None`: no floor, the pre-#4245 behaviour).
    `train_and_threshold` reads the active detector's floor itself, as it
    reads its inclusion.

- **Whether a line is a promise travels with it** (issue #4247), all additive:
  - `vtscore.state.core.detector_floor_state(ctx, min_precision)`: the
    floor's verdict on a detector's current line, as
    `{min_precision, status, calibration_positives, min_calibration_positives}`. `status` is `promised`,
    `unreachable` or `insufficient_evidence` (the last two: the line is the
    unpromised Inclusion 0 cut), or `None` when no floor is set.
  - `resolve_or_train_detector(..., ctx_sink=None)`: a list that receives the
    detector context whose head and threshold are returned, so a caller can
    ask that context for its verdict.
  - CLI autodetect: each detector's result, and each entry of the streaming
    header's `detectors`, carries a `floor` beside `threshold`. A detector
    whose floor promises nothing is still scored at its Inclusion 0 cut, and a
    new `detector_unpromised` progress event says so. `threshold` is unchanged:
    one float, the cut the hits were taken at. Exporters that write the
    payload verbatim (`server_json_file`, `webhook`) carry `floor` along.

- **Eval: the default arm draws the app's line** (issue #4245).
  `simulate_voting_iterations` and both `run_voting_iterations_eval` drivers
  take `min_precision` (`None` = the app's default floor, `"off"` = the
  Inclusion arm every earlier study ran). The frame gains `min_precision`,
  `floor_status` and `calibration_positives` columns. **A study that sweeps
  `inclusion` must now pass `min_precision="off"`**, because a set floor wins
  over the knob.

- **`vtscore.detectors.cost_trend.SMART_INCLUSION` and `smart_cut`, and
  `inject_live_model(..., smart_threshold=None)`** (issue #4243). The Smart
  indicator prices every model's error at `SMART_INCLUSION` (0, so FPR + FNR),
  at the model's own cut for that inclusion rather than at the line it was
  served with. `smart_cut(served_threshold, served_inclusion, recut)` picks
  that cut: the served line when the model was served at `SMART_INCLUSION`,
  else `recut(SMART_INCLUSION)`, else the served line again when there is
  nothing inclusion-aware to re-cut. `inject_live_model` takes the chosen cut
  as an optional keyword and falls back to `threshold` without it, so existing
  callers keep working. The eval harness's Smart window reads the same two
  names.

- **A dry stop in the Autopilot opening grammar: `+dry<m>/<w>`** (issue
  #4222). `vtscore.eval.startup_schedule` rounds can now end early when the
  round's last `w` picks held fewer than `m` goods, so `g20+dry1/8@top,b4@mid`
  walks the text sort until 20 goods or until 8 picks in a row come back empty.
  Allowed on `g` and `n` rounds, refused on `b`. `StartupRound` gains
  `dry_goods` / `dry_window` (both `0` when there is no dry stop, so existing
  rounds compare equal), `StartupState` gains `ran_dry()`, and
  `StartupState.on_click` / `AutopilotFlow.update` take the vote's outcome
  (`good` / keyword `last_vote_good`), which a dry round requires.

- **`FoldAnchoredCut.fold_orderings`** (issue #4242). Each kept fold's
  held-out `(scores, labels)`, index-aligned with `fits` and `fold_haystacks`,
  with unscored items dropped. `fit_fold_anchored_cut` drops a fold that fails
  both fits, so the calibration cache's orderings don't line up with a cut's
  haystacks; these do. That is the evidence
  `precision_lower_bound_curve` / `precision_floor_cut` need from a live
  detector: `precision_lower_bound_curve(corpus, cut.final_haystack,
  cut.fold_orderings, cut.fold_haystacks)`. Additive, defaulting to `()` for a
  cut built by hand.

- **`vtscore.utils.synthetic.describe_image_dataset()` and
  `SMILING_EXPRESSIONS`** (issue #4240). What `generate_image_dataset(count,
  seed)` draws, without drawing it: one dict per picture with its `filename`,
  `kind`, `background` and `objects` (each a shape, a colour name and a box; a
  face also its `expression` and whether it is `smiling`). The ground truth of
  a generated set - which pictures are the yellow smileys, and where.

- **`vtscore.training.thresholds.precision_floor`** (preparation for #4224).
  `precision_floor_cut` returns the largest top-*k* of a corpus whose
  lower-bound estimated precision clears a floor, in one of three
  `PrecisionFloorStatus` states (`promised`, `unreachable`,
  `insufficient_evidence`), as a `PrecisionFloorCut`.
  `precision_lower_bound_curve` exposes the whole curve; `fold_rank_evidence`,
  `fit_posterior`, `em_prior_shift` and `percentile_in` are its pieces. This is
  the estimator #4220 measured (fold-rank, logistic, 10th-percentile bootstrap
  bound, EM prior re-estimate, gated on `MIN_CALIBRATION_POSITIVES = 10`) and it
  reproduces that study's cuts exactly; the coordinate, bound level and refit
  count are parameters for #4221. Not yet read by any detector.

- **`FoldAnchoredCut.inclusion_for_threshold`, `INCLUSION_SEARCH_SPAN`, and
  `vtscore.state.core.recut_detector_threshold`** (preparation for #4224). The
  inverse of `threshold_at` recovers the inclusion a cut sits at when the cut was
  set by another rule - a precision floor - so the acquisition cut can still sit
  `ACQUISITION_INCLUSION_OFFSET` steps stricter than it. It returns the strictest
  such inclusion, round-trips any realized threshold exactly, and searches
  `[-INCLUSION_SEARCH_SPAN, INCLUSION_SEARCH_SPAN]` (32 steps). `recut_detector_threshold`
  is the one place a loaded detector's cut is re-derived without a retrain
  (the Inclusion slide, the Find Stats sweep, and the acquisition cut read it).
  `detector_acquisition_threshold`'s `inclusion_value` is now optional: `None`
  reads the offset's origin off `ctx.threshold` through the inverse. Additive:
  every existing call passes an inclusion and behaves as before.

- **`create_media_type=` on `vtscore.cli.import_labels_into_detector`, and
  `vtscore.cli.DetectorNotFoundError`** (issue #4238). With a registered media
  type, a missing detector is created from the imported labels - the JSON the
  Dashboard's New Detector writes, plus a `vtscore.detectors.registry` entry
  owned by `get_current_user()` - instead of failing; nothing is written when
  the import yields no `good`/`bad` label. A missing detector without it raises
  `DetectorNotFoundError`, a `ValueError` subclass carrying `det_name`, so
  existing `except ValueError` callers are unaffected. Additive: the keyword
  defaults to `""`, which keeps the old behaviour.

- **`override_detectors=` on the four `vtscore.cli.autodetect_*_main` entry
  points** (issue #4235). A list of detector names to train and score in
  place of the settings file's `autofind_detectors`, which the run then does
  not consult (the file is never modified) - the same override the pipeline
  YAML's `detectors:` already drove through the private `_run_source`. The
  `dry_run_plan` event gains a `detectors_source` field (`"autofind"` or
  `"override"`), and its `autofind_detectors` lists the override when one is
  given. Additive: the keyword defaults to `None`, which reads the settings
  list as before.

- **ETA-less progress trackers and `CoreConfig.hide_ingest_eta`** (issue
  #4233). `ProgressTracker(..., publish_eta=False)` and
  `LoadingTasksTracker.create_task(..., publish_eta=False)` build a tracker
  whose `eta_seconds` stays `None` while the bar itself updates as usual.
  The new `CoreConfig.hide_ingest_eta` field (default `False`) and
  `vtscore.concurrency.progress.ingest_eta_hidden()` let a deployment turn
  the estimate off for dataset imports, staging imports and labelset
  missing-media fetches. Both keywords default to `True`, so existing
  callers and hand-built `CoreConfig(...)` instances are unaffected.

- **`items=` on `notify()` and `PluginBase.notify()`** (issue #4232). A
  notification can carry the list of specific things it is about - every
  skipped file, every dropped row - as `items`, one entry each. The app shows
  them behind the toast's *Details* toggle with a *Copy list* button, where a
  comma-joined `detail` was cut off at 2000 characters; the CLI prints one per
  line (text mode) or an `items` array (JSON mode), and the log records them.
  Capped at `MAX_ITEMS` (1000) entries of `MAX_ITEM_CHARS` (300) characters,
  the last slot saying how many were cut. `Notification` gains an `items`
  field (a tuple, `None` when absent) and `to_dict()` an `"items"` key.
  `embed_missing()` also takes an optional `failures=` dict, which it fills
  with a user-facing reason per item it left without a vector. Additive: both
  keywords default to `None`.

- **`save_dataset=` on the four `vtscore.cli.autodetect_*_main` entry points**
  (issue #4226). With `save_dataset=True` the source is imported through the
  GUI load pipeline (`_run_importer_in_background`) and registered in the
  dataset registry before detection, which then scores the saved pickle; no
  applicable detector ends the run with a `detection_skipped` event instead of
  an error, and combining it with `stream_results=True` is refused. The
  keyword defaults to `False`, so existing callers keep the temporary
  behaviour. New `cli_progress` events: `dataset_saved`, `detection_skipped`.
  Pipeline files gain a `tempimport` key; a file without it now saves its
  dataset, and `stream_results: true` requires `tempimport: true`.

- **`vtscore.cli.import_labels_into_detector(det_name, importer_name,
  field_values)`** (issue #4174). Runs a label importer with an arbitrary
  field mapping and merges its labels into a detector, so importers that read
  no file work from the CLI and pipeline files. Required fields are now
  checked and normalized (`validate_cli_field_values`) as for the dataset
  importer and exporter CLI paths. `import_labels_into_detector_from_file`
  is kept and delegates with `{"filepath": filepath}`. Pipeline
  `import_labels:` results now carry `fields` in place of `file`. Additive.

- **`maybe_structural_rerank_example` takes a sequence of templates** (issue
  #4161). The example-sort Stage-2 re-rank in
  `vtscore.training.structural_similarity` accepts either one
  `StructuralFeatures` or a sequence of them (`None` and empty entries are
  dropped) and scores each candidate as the max over templates, the rule
  `maybe_structural_rerank` already applies to a detector's RegionYes
  templates. `query_sort.example_sort_from_paths` now passes every example
  through it instead of skipping Stage 2 when given more than one. Additive:
  a single `StructuralFeatures` argument behaves exactly as before.
- **`PluginField.opened_in_browser`, for a `url` field only the browser opens**
  (issue #4078). Every `field_type="url"` value went through the SSRF guard
  `validate_url`, which refuses `localhost` and private addresses - right for a
  URL the server fetches, wrong for an `open_url` exporter's template, which
  the user's browser opens and which legitimately points at a local mock server
  or LAN viewer. A field declaring `opened_in_browser=True` is checked with
  `validate_browser_url` instead (http/https only; `javascript:`, `data:` and
  `file:` still refused). Additive and defaulted to `False`, so every existing
  `url` field keeps the SSRF guard.
- **`PluginField.hidden`, for a field the plugin author fills rather than the
  user** (issue #4078). A field declared `hidden=True` gets no widget in any
  GUI form; its value comes from the field's `default` and is normalized,
  template-substituted and validated exactly as before, so the plugin body
  cannot tell the difference. A plugin whose fields are *all* hidden presents
  as a bare action button - the case this was added for is an `open_url`
  subclass pointed at one in-house site, which should offer a button rather
  than a URL box inviting the user to retype it. Additive and defaulted to
  `False`, so no existing plugin changes. Hiding is a GUI affordance only
  (the field-level sibling of `PluginBase.hidden_from_picker`): the CLI flag
  survives, so a scripted or Auto-Find run can still override the fixed value,
  and the field stays on the wire - it is not access control, and a secret
  still belongs behind `field_type="password"`.
- **Batched, GPU-able descriptor matching for structural search** (issue #3900).
  `vtscore.media.structural.ratio_test_matches` runs the brute-force L2 kNN +
  Lowe ratio test of one template against a whole candidate list as a single
  batched `torch` distance computation, on the GPU when one is available;
  `SiftMatcher.verify_many` and
  `vtscore.training.structural_similarity.best_match_stats_many` are the batched
  counterparts of `verify` / `best_match_stats` that use it. All three are
  additive: `StructuralMatcher` still requires only `verify`, and a matcher
  without `verify_many` falls back to the per-pair loop unchanged. Measured 2.9x
  on a 50-item, 5-template re-rank on CPU, with identical ranking.
- **`cap_detect_resolution`, and a resolution budget for local-feature
  detection** (issue #3900). Detection cost scales with pixel count while the
  keypoint set is capped at `DEFAULT_MAX_FEATURES` regardless, so
  `SiftMatcher` now detects at no more than
  `vtscore.config.MAX_STRUCTURAL_DETECT_PIXELS` (default 2 MP, `0` opts out).
  Measured 2.8x faster ingest on a 4.5 MP corpus, and it *raises* the verified-
  pair rate rather than costing quality (see the issue for the sweep).

- **The stopping indicators' margins, not just their lights** (issue #3560).
  `stable_status_from_entries` now returns `max_confident_flip_rate` and the
  two halves of the raw-flip window (`flip_rate_early` / `flip_rate_late`)
  beside the averages it already reported - the two gates green depends on
  that nothing was reporting, so a caller could see *that* Stable was yellow
  but not *which* of its three conditions was binding. Purely additive to the
  status dict; all five rates now round to six places rather than four, since
  on a large haystack a single flip is finer than 1e-4 and no rule reads them
  back. `vtscore.eval.autopilot_flow` gains `smart_detail` / `stable_detail`
  (the whole status dict, where `smart_status` / `stable_status` keep only the
  light) and `span_target` (the bar `span_level` is measured against, split
  out of `span_status` so the two cannot disagree); `AutopilotFlow` records all
  of it per step, and the voting-iterations frames carry it as eight new
  identifying columns.

- **`vtscore.concurrency.stalls`** (issue #3853): in-process stall
  diagnostics. `StallWatchdog` is a heartbeat thread that, when it wakes late
  by more than a threshold, logs which threads consumed CPU across the gap
  (from `/proc`), the process CPU-to-wall ratio, page faults, RSS, cgroup
  memory counters and GC pauses, and re-arms
  `faulthandler.dump_traceback_later` on every beat so a miss dumps every
  thread's frames from *inside* the stall. `install_gc_pause_logging` logs
  long collections; `PhaseClock` and `timed_lock` are the slow-path breakdown
  and lock-wait timers now on the learned-sort retrain
  (`run_learned_sort`, `_train_and_score_xy`), the per-vote labelset rewrite,
  the labeling-status replay and `ensure_votes_match_active_dataset`. All
  silent below their `VTSEARCH_*_MS` thresholds; `start_stall_diagnostics_from_env`
  is the one call an app makes.

- **`FoldAnchoredCut.n_unconverged`, and a provenance that names it** (issue
  #3825). A fold whose anchored refit exhausted `max_iter` is not the estimator
  anyone specified, and until #3825 nothing reported it. The cut now carries
  `fold_iterations` / `fold_converged` per fold (0 iterations marks a fold that
  fell back and never ran an anchored refit), `n_unconverged` counts them, and
  `provenance` reads `"fold_anchored_maxiter{u}[a/k]"` when *u* folds ran out.
  The `[a/k]` group stays last and keeps its shape, because
  `vtscore.eval.row_metrics.folds_used` parses it with an end-anchored regex.
  `vtscore.detectors.training._fused_threshold` logs a warning when it happens.

- **`vtscore.detectors.cost_trend`** (issue #3832) - the Smart indicator's
  arithmetic as a pure module: `cost_trend()` (the fitted `relative_slope` and
  its `t_stat`) and `smart_status_from_costs()`, plus its constants
  (`SMART_WINDOW`, `SMART_MIN_POINTS`, `SMART_FLAT_THRESHOLD`,
  `SMART_SLOPE_T`). Both `labeling_progress._compute_smart_status` and the eval
  harness's `autopilot_flow.smart_status` delegate to it, so the two can no
  longer drift. The rule changed with the move: a decline must now also be
  larger than the window's own step-to-step scatter - the regression slope at
  or below `-SMART_SLOPE_T` standard errors - before it counts as "still
  falling". The status dict gained `slope_t` beside `slope`. The harness's
  `SMART_*` constants are re-exports of this module's and keep their names.

- **`vtscore.detectors.stability`** (issue #3831) - the Stable indicator's
  arithmetic as a pure module: `ScoredSnapshot`, `count_flips`,
  `stability_entry` and `stable_status_from_entries`, plus its constants.
  Both `labeling_progress._compute_stable_status` and the eval harness's
  `autopilot_flow.stable_status` delegate to it, so the two can no longer
  drift. The rule changed with the move: only *confident* flips (items clear
  of the cut, by `STABLE_BAND_STD_FRACTION` of the score spread, under both
  detectors) count against stability, every rate is over the whole pool
  rather than the unlabeled remainder, and green additionally requires the
  raw flip rate to have stopped falling. The status dict gained
  `avg_confident_flip_rate` and `plateau`. Per-step stability records - the
  `stability_over_time` entries and `AutopilotFlow.stability` - carry
  `num_confident_flips` and `num_pool` beside `num_flips` / `num_unlabeled`,
  and `AutopilotFlow.record_step` now takes the pool's scores and threshold
  instead of a predicted-class map.

- **`vtscore.utils.import_metadata`** (issue #3715) - `seed_packages_distributions()`
  installs a stat-free stand-in for `importlib.metadata.packages_distributions`,
  which `transformers` calls at module import. The stdlib version stats every
  file recorded by every installed distribution (~85k on a torch + RAPIDS venv);
  on an NFS install with a cold cache that was 16 minutes of silent startup.
  `initialize_models()` now seeds it before anything can import transformers.
  Purely additive: the seed is idempotent and best-effort, and the replacement
  reports every entry the stdlib does.

- **A timing profile can price a forked step per branch** (issue #3594).
  `vtscore.timing.step_weights` and `step_terms` take an optional `branch=` -
  a branch name from `CHEAP_BRANCHES` / `DEAR_BRANCHES`, or a `{step: branch}`
  mapping - and price any step the profile measured on that branch from its own
  coefficients. `vtscore.timing.fit.fit_branches` produces them, stored under
  the step's new `branches` key, and `TimingProfile` gained a parallel
  `branches` table to hold them.

  Purely additive in both directions. The step's top-level coefficients still
  describe the dear branch, so a caller that passes no `branch` (every existing
  call site), a profile written before this existed, and a build that has never
  heard of `branches` all behave exactly as they did - which is also why the
  profile schema version did not move. A step whose runs all took one branch
  gets no split at all.

  The problem it solves is that a profile cell is keyed
  `(device, media_type, embedder)`, so a step that forks on a cache had one set
  of coefficients for two code paths measured 110-700x apart: an admin picking a
  profile was picking which branch to be wrong about, at up to 0.94 of a
  progress bar.

  The sibling of `skip_steps` below, and the half of the problem it does not
  cover: a step that does not run costs nothing and needs no measurement, while
  a step that runs either way and costs two different things needs one
  measurement per path.

- **`skip_steps` on `vtscore.timing.step_weights()` / `step_terms()`, and
  `MediaEmbedder.models_loaded()`** (issue #3596). A timing profile prices how
  long a step takes; it has no way to say a step will not run at all. That gap
  is what left `text_sort` unpaced by anything: its `load_model` step is
  seconds on a process's first sort and exactly zero on the next 47, so every
  profile fitted for it - and the shipped defaults - put 0.80-0.85 of the bar
  in the wrong step. `skip_steps` names the steps this particular run will
  skip and prices them at zero, which needs no measurement; the remaining
  steps share the whole bar. Purely additive - an omitted `skip_steps` paces
  exactly as before.

  `models_loaded()` is the accompanying public read on `MediaEmbedder`: "would
  `load_models()` do any work?", answered without doing it. The default reads
  the same private model attribute `load_models()` and `loaded_backbone()`
  already rely on, so an embedder built the usual way needs no change; one
  that holds its backbone elsewhere should override both together.

- **`slot_embedders_for_snap(snap)` and `keying_embedder_for_type(type, snap)`
  on `vtscore.embedding.binding`** (issue #3386). Purely additive companions to
  the two existing snapshot resolvers, added so the near-synonymous private
  wrappers scattered across `vtscore/detectors/` could collapse onto them.
  `slot_embedders_for_snap` is `derive_binding_from_names` applied to a
  snapshot's first media, returning the raw `(text, patch, structural)` triple
  without `score_marker_embedder_for_snap`'s collapse-and-fall-back-to-primary
  step. `keying_embedder_for_type` is `keying_embedder_for_snap`'s body taking
  the detector's embedder *type* as a plain string, for callers holding a
  serialised detector rather than a live context - four of them were conjuring
  a throwaway `SimpleNamespace(embedder_type=...)` carrier to satisfy the
  `det_ctx` parameter. `keying_embedder_for_snap` now delegates to it, so the
  two cannot disagree. No resolved embedder name changes.

  `vtscore.detectors.training.detector_score_embedder` keeps its name, its
  signature and its `None`-for-empty-snap normalisation; only its docstring
  moved. The four underscore-prefixed wrappers around it are private and were
  inlined or collapsed.

- **`vtscore.host_seams` snapshots the host seams** (issue #3385). The eight
  callbacks a host application installs into the library
  (`register_core_config_builder`, the context resolvers, the setting
  persisters, the achievement recorders, …) are each a process global declared
  beside the code that calls them, so nothing knew the complete list — and a
  test that installed one leaked it into every test that followed.
  `capture_host_seams()` / `restore_host_seams()` snapshot and put back the
  whole set. Deliberately snapshot-and-restore rather than reset-to-default, so
  an integration whose tests run against its real wiring keeps the seams under
  test. See `docs/integration.md`.

  `register_plugin_family` is deliberately **not** covered: the library
  registers its own families at import time, so it is a plugin extension point
  rather than a host seam, and restoring it would drop the built-ins.

- **The Toponymy signpost fit counts the library warnings it suppresses**
  (issue #3512). `signpost_build` keeps Toponymy's per-topic naming warnings
  off the CLI (issue #2558), but it used to `filterwarnings("ignore")` them,
  which discarded the count along with the output — nothing anywhere could
  tell zero warnings from a flood, so a library bump that re-broke the
  `KeyphraseNamer` prompt parse (fixed in issue #2567) would have surfaced
  only as an unexplained slow build. The fit now tallies them and logs one
  line when it returns (`warning` level when the count is non-zero or a topic
  fell back to the literal name `"unnamed"`, `debug` otherwise), with the
  per-message breakdown and the disambiguation-pass count. Other modules'
  warnings still reach `showwarning` untouched, exactly as before.

  `make_keyphrase_namer(on_name=None, counts=None)` gained the optional
  second parameter — a `Counter` the namer tallies its `"named"` /
  `"unnamed"` / `"disambiguation"` calls into. Purely additive; existing
  callers are unaffected.

- **All four `autodetect_*_main` entry points accept `stream_results` and
  `keep_negatives`** (issue #3432). The two keyword-only flags used to exist
  only on the chunked pair, so a whole-dataset run had no way to hand a
  streaming-capable exporter a lazy record iterator even though the pipeline
  underneath supported it. Purely additive: the four names, their positional
  parameters and their defaults are unchanged, and the flags default to
  `False` (the previous behaviour). Internally the four are now thin shims
  over one private `_autodetect(spec, ...)` driven by a `_SourceSpec`, which
  is what let the matrix drift in the first place.

- **`AsyncJob` is backed by a `ProgressTracker`** (issue #3380). Every job now
  owns one (`job.progress`) instead of carrying its own copy of the tracker's
  field set, so background jobs get the parts a hand-rolled copy never had: a
  smoothed, coarsened `eta_seconds`, the whole-job `overall` /
  `overall_step_end` fractions with optional per-phase weights
  (`job.progress.set_step_weights(...)`), and `subscribe()` for pushing
  snapshots rather than polling them. `job.progress.get()` returns the whole
  set at once.

  Cancellation collapses to one flag in the same motion: `AsyncJob.cancel_event`
  **is** the tracker's event, so `job.cancel()`, `job.progress.cancel()`,
  `job.is_cancelled`, `check_job_cancelled()` and
  `job.progress.check_cancelled()` all act on a single
  `threading.Event` and raise a single `CancelledError`.

  **For library consumers:** additive at every documented surface.
  `current` / `total` / `message` / `step` / `total_steps` and `cancel_event`
  remain readable and writable under their old names — they are now properties
  over the tracker rather than dataclass fields, which changes only two things:
  they can no longer be passed to the `AsyncJob(...)` constructor (nothing in
  the tree did), and a write publishes a snapshot to subscribers instead of
  mutating an attribute in place.

- **`ProgressTracker.cancel_event`** — the tracker's cancellation flag, exposed
  so a holder that must publish exactly one cancel signal can hand out the
  tracker's event rather than keeping a second one in sync. Prefer `cancel()` /
  `check_cancelled()` / `is_cancelled` for ordinary use.

- **`PROGRESS_COMMON_EXTRAS`** — the extras every long-running operation
  declares (`step`, `total_steps`, `error`, `eta_seconds`, `overall`,
  `overall_step_end`), promoted from the private `_PROGRESS_COMMON_EXTRAS` so a
  caller constructing its own `ProgressTracker` can opt into the same payload
  shape the frontend already renders. The private name is gone; it was never
  contract.

- **`MediaEmbedder.loaded_backbone()` - a supported way to reach an embedder's
  raw model** (issue #3395). Returns `(model, processor)`, loading the model
  first if needed; the second element is `None` for backbones that need no
  separate processor. The default implementation reads the `_model` /
  `_processor` attribute convention that `load_models()` itself relies on, so
  every embedder built the usual way gets it for free, and an embedder that
  holds its backbone elsewhere overrides this one documented method. It raises
  `RuntimeError` rather than returning `None` when no backbone is resident
  after loading.

  **For plugin authors:** purely additive - nothing is required of an existing
  embedder. The change worth knowing about is on the *consumer* side: the
  `vtscore.embedding.loader` getters `get_clap_model`, `get_xclip_model` and
  `get_e5_model` keep their names, signatures and return shapes, but now go
  through `loaded_backbone()` instead of reaching into each subclass's private
  `_get_model_and_processor()` / `_get_model()` via `cast(Any, emb)`. Those six
  private helpers are gone; nothing outside the getters called them, and a
  private name was never contract. If you were calling one anyway, call
  `loaded_backbone()` instead.

- **`ProgressCallback`, `noop_progress()` and `resolve_progress_callback()` are
  exported from `vtscore.concurrency.progress`** (issue #3392). The
  `(status, message, current, total)` type alias had been redeclared in ten
  modules and the "use the thread's callback, else a default" resolution copied
  byte-identically into eight; both now have one definition.
  `resolve_progress_callback()` returns the calling thread's progress callback,
  or `noop_progress` when none is bound. `vtscore.media.base` re-exports the
  alias and the no-op, so existing imports from there keep working.

- **The detector-JSON write lock and the cross-dataset labelset merge are now
  public, and re-exported from the `labelset_ops` façade** (issue #3398).
  `vtscore.detectors.label_sync._label_sync_write_lock` and
  `_merge_labelsets_across_datasets` are now
  `label_sync_write_lock` and `merge_labelsets_across_datasets`, exported from
  `vtscore.detectors.labelset_ops` alongside the rest of the detector-labelset
  surface. Neither is new behaviour — the lock's contract has always bound
  out-of-module writers (any caller doing its own read-modify-write of a
  detector JSON file must hold it for the whole pass, acquired *before*
  `_state_lock`), and `sync_labels_to_loaded_detector` and the app's four route
  writers all merge with the same function. The private names simply said
  otherwise, which made the seam unenforceable and the symbols un-renameable.
  Both old names are gone rather than aliased, per this repo's rule that
  `_`-prefixed symbols carry no compatibility promise; an out-of-tree writer
  that was reaching for them should import from `labelset_ops`.

- **`vtscore.utils.hits.hit_custom_metadata(media)`** — the `custom_metadata`
  sanitiser `build_media_hit` already applied is now a public export (issue
  #3368). It returns a fresh copy of a media's importer metadata with the
  `embedding` key stripped, and exists as a public name because every surface
  that hands that dict to an outside caller — hits, the app's detector and
  processor scoring routes, `POST /api/medias/batch`, the label-export blob —
  has to agree on what it strips. A top-level key filter cannot: a
  pre-computed vector shipped via `custom_metadata_map` rides *inside*
  `custom_metadata`, where it would balloon the payload or fail JSON encoding
  outright. Behaviour of `build_media_hit` is unchanged.

- **`PluginBase.get_field_options(field_key, current_values)`** — the
  dynamic-select hook now lives on the shared plugin base instead of on the
  importer families alone, so every plugin family inherits it and a results
  exporter can compute its options at runtime (issue #3360). The default
  raises `NotImplementedError` naming the field, matching what the importer
  bases already did; existing overrides are unaffected. A dynamic select's
  declared `options` are also no longer used as the `choices` of its
  auto-generated CLI flag — they are a seed for the first render, not the
  allowed set, so pinning argparse to them rejected every value the plugin
  resolved at runtime.

- `vtscore.eval.seed_scores.build_seed_scores` accepts an `enrich` keyword
  (default `False`, matching the app's shipped `enrich_descriptions`
  default), so a simulated-user study can open on the same sort a real user
  sees instead of silently always embedding the query plainly (issue #3341).

- **`vtscore.concurrency.notifications`** - `notify()`, `Notification` and
  `NotificationBroker`: a fan-out channel for one-off user-facing messages.
  The progress trackers publish *state* and an exception ends the operation;
  neither fits "we skipped 3 unreadable files but the other 900 imported
  fine". `notify()` is the third option — keep going, and say so. Consumers
  subscribe to the process-wide `notifications` broker (the app's SSE stream
  and the CLI printer both do); with no subscriber the message is still
  logged at a severity matching its level. `PluginBase.notify()` wraps it
  with the plugin's `display_name` as the source. The call never raises: bad
  levels degrade, long messages truncate, broken subscribers are swallowed.

- **`vtscore.security.login`** - the `LoginProvider` ABC,
  `DefaultLoginProvider`, the process-wide `set_login_provider` /
  `get_login_provider` registry, `get_user_data_dir()` and
  `is_safe_username()`, moved down from the `vtsearch` app tier. Path
  confinement (`vtscore.security.path_validation`) asks the active provider
  where the current user's data lives, so the abstraction had to be reachable
  in a process with no Flask in it — previously `get_file_access_base_dir()`
  raised `ImportError` there. An embedder can now opt into per-user
  confinement by registering a provider whose `get_user_data_dir()` returns a
  per-user subtree; the default stays single-user and unconfined.

- **`beats` audio embedder** - Microsoft's BEATs iter3+ AudioSet-2M
  self-supervised encoder, exposed as a 768-d audio-only embedder
  (`supports_text=False`). There is no `transformers` implementation, so the
  architecture is vendored in `vtscore.media.audio._beats_model` (DeepNorm
  residuals, a shared gated relative position bias, a weight-normalised
  convolutional position embedding) and the released MIT-licensed checkpoint
  is loaded onto it. Its Kaldi `compute-fbank-feats` front-end is ported from
  torchaudio's pure-PyTorch implementation rather than taken as a dependency,
  since torchaudio's wheels are built against a pinned torch.

- **`vtscore.state.current_user`** - Flask-free resolution of "who is this
  work for": a pluggable request-user resolver
  (`register_request_user_resolver`), the `thread_user` thread-local scope
  background jobs use to inherit a requester's identity, and the `"default"`
  fallback. Library code that needs a username now calls
  `vtscore.state.current_user.get_current_user()` instead of importing
  `vtsearch.auth`, which made `JobManager.start()` (and label sync, dataset
  loading, exporters, plugin templating) hard-require Flask at call time.
  `vtsearch.auth` re-exports every name, so there is still exactly one
  thread-local behind the app.
- **`FoldAnchoredCut`** / **`fit_fold_anchored_cut`** - the fitted estimator,
  split from the cut so a new Inclusion value can be re-cut arithmetically
  without refitting or re-scoring.
- **`inclusion_cost_weights`** - the single definition of what an Inclusion
  value costs in `(fpr_weight, fnr_weight)`, read by both the shipped threshold
  rule and the eval harness.

- **`LabelsetExporter.opens_url`** and the `"open_url"` response key - an
  exporter can return an `http(s)` URL for the frontend to open in a new
  browser tab, which is how a third-party site with no ingest API receives a
  labelset. Setting `opens_url = True` advertises it on `to_dict()` so the UI
  can label the button before the export runs.
- **`vtscore.security.url_validation.validate_browser_url`** - scheme
  allowlist for URLs the *user's browser* opens. Deliberately not the
  `validate_url` SSRF guard: no server-side request is made, so private hosts
  are legitimate targets and only the scheme is dangerous.
- **`open_url` exporter** - formats the labelset into a user-supplied URL
  template (`{ids}`, `{count}`), URL-encoding the joined identifiers,
  truncating to `max_items`, and refusing a URL past the ~2000-character
  practical limit.

- **`ImporterBase.describe_origin_param(key, value)`, and `vtscore.datasets.importers.origin_rows`** (issue #5617). The
  dataset Stats window now lists a dataset's origin params worded for a person, not as the re-import recipe they are
  stored as. `origin_rows(origin, media_type=...)` returns one frozen `OriginRow(key, label, value, description)` per
  param, in recorded order: labelled with the importer's own field `label` (`"Include subfolders"`, not `recursive`),
  `INCLUDE_MEDIA_LABEL` for `source_specs`, and the key spelled out for one that names no field. Each value is worded
  by the importer's new `describe_origin_param` hook, whose default (`describe_origin_value`) reads a checkbox as
  `Yes` / `No`, `media_type` as the type's name and `source_specs` as the converters it ran (`describe_source_specs`:
  `"Images → Faces"`, with any parameter moved off its default). A hook returning `""` leaves the row out, as do an
  empty value, a `media_type` that is the dataset's own and `source_specs` that only include the dataset's own type.
  The demo importer overrides it to name its demo and converter. `importer_display_name(name)` reads an importer's
  display name, falling back to the name. Additive: an importer that does not override the hook gets the default, and
  nothing changes what an origin stores or how a reload reads it.

### Deprecated

- **`vtscore.utils.hits`, `vtscore.utils.scores`, `vtscore.utils.import_metadata` and
  `vtscore.state.clicks`** (issue #5399). Each was a small module whose callers sat in one other module,
  and each was folded into that module:

  - `vtscore.utils.hits` (`build_media_hit`, `hit_custom_metadata`) → **`vtscore.datasets.labelset`**,
    beside the labelset elements that are the other shape a scored media is exported as.
  - `vtscore.utils.scores` (`NON_FINITE_SCORE_SENTINEL`, `sigmoid_to_finite_scores`,
    `sigmoid_to_finite_array`, `finite_or`, `scored_mask`, `scored_only`) →
    **`vtscore.training.thresholds.knobs`**, beside the other threshold sentinels.
  - `vtscore.utils.import_metadata` (`seed_packages_distributions`, `fast_packages_distributions`,
    `original_packages_distributions`) → **`vtscore.media.torch_utils.torch_setup`**, beside
    `ensure_torch_configured`.
  - `vtscore.state.clicks` (`assign_click_time`, `remove_click_time`, `get_vote_click_times`) →
    **`vtscore.state.votes`**, its only caller.

  Each old name still imports, and is the new module itself rather than a copy, so a stub patched through
  either name is the one the library reads. Importing it emits a `DeprecationWarning`, and it will be
  removed in a future release. The `vtscore.state` / `vtsearch.state` re-exports of the click-time
  functions are unchanged. `vtscore.utils` keeps `hashing`, `optional_deps` and `synthetic`.

- **`vtscore.cli_progress`, `vtscore.cli_resume` and `vtscore.cli_pipeline`** (issue #5397), now
  `vtscore.cli.progress`, `vtscore.cli.resume` and `vtscore.cli.pipeline`. Each old name still imports, and
  is the new module itself rather than a copy, so a format set or a stub patched through either name is
  the one the CLI uses. Importing it emits a `DeprecationWarning`.

- **The per-environment timing profile and the ingest-ETA switch are no-ops** (issue #4667).
  Dataset imports, staging imports and labelset missing-media fetches now build their trackers
  with `publish_eta=False` unconditionally, so `vtscore.concurrency.progress.ingest_eta_hidden()`
  always returns `True` and `CoreConfig.hide_ingest_eta` is accepted and ignored. In
  `vtscore.timing`, the profile layer is gone and its names answer "no profile":
  `active_profile()`, `reload_profile()` and `parse_profile()` return `EMPTY_PROFILE`,
  `profile_covers()` is `False`, `slot_shares()` is `None`, and `VTSEARCH_TIMING_PROFILE` is not
  read. The recorder is a no-op: `record_task()` returns a `TaskTimingRecorder` whose methods do
  nothing, `recording_enabled()` is `False`, `note_branch()` / `note_no_encoder_load()` do
  nothing, and `VTSEARCH_TIMING_RECORD` is not read. `step_weights()` / `step_terms()` keep their
  signatures but price from the shipped defaults only, so `device`, `embedder`, `n`, `size_mb` and
  `branch` are ignored; `media_type` and `skip_steps` work as before. `TimingProfile`,
  `StepCoeffs`, `CHEAP_BRANCHES`, `DEAR_BRANCHES` and the `PROFILE_ENV_VAR` / `SCHEMA_*` /
  `RECORD_ENV_VAR` constants are kept unchanged. See `packages/timing.md`.

- **A retrain no longer builds the #4220 precision estimate, and its
  calibration filter is retired** (issue #4362). `train_and_threshold`,
  `train_and_score`, `labelset_train_and_score` and `run_learned_sort` stopped
  building a `PrecisionFloorEstimate` on every run and parking it on the
  detector context. Its last reader, the Find Stats curve, went in #4360. The
  public names stay importable, and those that still answer do so by the same
  rule as before. Each emits a `DeprecationWarning`:
  - `DetectorContext.precision_floor_cache` stays on the context and is always
    `None`.
  - `vtscore.state.core.detector_precision_floor(ctx, min_precision)` always
    returns `insufficient_evidence` with zero calibration positives, since
    nothing parks an estimate for it to read.
  - The #4245 evidence filter answers as it did, but nothing reads the answer:
    `vtscore.datasets.vote_provenance.calibrates_precision`,
    `vtscore.training.thresholds.eligible_fold_orderings`,
    `vtscore.detectors.training.vote_calibrating_groups` and
    `calibration_rows_for`,
    `vtscore.detectors.labelset_training.labelset_calibrating_groups`, and
    `vtscore.eval.autopilot_flow.pick_provenance`.
    `PRECISION_CALIBRATION_FLOWS` and `PRECISION_CALIBRATION_SELECT_MODES` are
    unchanged.
  - `train_and_threshold(calibrating_groups=...)` is ignored.

  The estimator itself is unchanged library API: `precision_floor_cut`,
  `precision_lower_bound_curve`, `fit_precision_floor_curve`,
  `PrecisionFloorEstimate` and `reporting_line`. The `holdout_sink=` parameter
  of `compute_fold_orderings`, `calibration_folds` and
  `calibration_folds_cached` is unchanged too. Eval: `simulate_voting_iterations`
  no longer builds the estimate or records each click's provenance, and the
  step trainers' `details` drop `row_votes`. `fold_holdout_rows` stays, since
  the precision frames read it. **What changes for a caller that never read
  the estimate:** nothing. The line, the spot check and every threshold are
  unchanged. The names above will be removed in a future release.

- **The labeling-progress functions' `inclusion_value` is ignored** (issue
  #4361). `recreate_model_at_time`, `calculate_error_cost_over_time`,
  `calculate_prediction_stability_over_time`, `calculate_diversity_level_over_time`,
  `compute_labeling_status`, `cached_indicator_history`, `is_status_cache_fresh`
  and `analyze_labeling_progress` still accept it, but it no longer keys the
  progress cache. Since #4243 that key changed no number: every Smart cost is
  priced at `SMART_INCLUSION`, and the models, lines and Stable entries are the
  ones the app served. Any value now gives the same answer and emits a
  `DeprecationWarning`; the default is `None` (was `0`). Passing a new value no
  longer rebuilds the cache, a rebuild that had also dropped its live models.

- **Inclusion is retired as a user preference, and pinned to 0** (issue
  #4269). The precision floor (`min_precision`, #4245) is the operating point,
  and the app no longer sets or stores an Inclusion. Inclusion stays the unit
  the threshold machinery measures cuts in: the floor's fallback, Autopilot's
  acquisition cut and Smart's pricing are all Inclusion arithmetic, and the
  functions that take `inclusion_value` as a cut position
  (`conformal_threshold`, `threshold_from_folds`, `FoldAnchoredCut.threshold_at`,
  `recut_detector_threshold`, `reporting_line`, `train_svm`,
  `train_detector_from_origins`, the labeling-progress functions) are
  unchanged.

  The names that set the *preference* keep importing, but only `0` still means
  what it did, so only `0` is accepted - with a `DeprecationWarning`. Any other
  value raises `ValueError` naming the precision floor, rather than being
  silently ignored:
  - `vtscore.state.get_inclusion()` always returns `0`.
  - `vtscore.state.set_inclusion(value)` and
    `vtscore.state.core.recompute_detector_thresholds_for_inclusion(value)`.
  - `CoreConfig.inclusion` moves to the end of the field list and defaults to
    `None` ("not given"); `CoreConfig(inclusion=0)` warns. A positional
    `CoreConfig(...)` call that reached `inclusion` must switch to keywords.
  - The `inclusion_value=` parameter of `train_and_score`,
    `labelset_train_and_score`, `run_learned_sort` and
    `build_learned_sort_signature` now defaults to `None`. Leave it unset; pass
    `min_precision=` to choose where the line goes.
  - `register_setting_persister("inclusion", fn)` warns and never fires;
    `"inclusion"` leaves `KNOWN_SETTING_KEYS`.

  **What changes for a caller that never touched Inclusion:** nothing. With no
  floor (`min_precision=None`) the line is the Inclusion 0 cut, as it was at the
  default Inclusion. `train_and_threshold` and `evaluate_proposed_changes` read
  no stored Inclusion. The names above will be removed in a future release.

- **`vtscore.eval.trainers` has moved to `vtscore.eval.sweep_trainers`**
  (issue #3764). The package had two registries called "trainers": the
  standalone estimators the label-curve and timing sweeps compare, and the
  per-step pipelines the voting simulation runs (`vtscore.eval.step_trainers`).
  The first is now named for its sweep, and its registry constant `TRAINERS` is
  `SWEEP_TRAINERS`.

  `vtscore.eval.trainers` remains as a thin re-export — including `TRAINERS` as
  an alias — so existing imports keep working unchanged. New code should import
  `vtscore.eval.sweep_trainers` directly.

- **`vtscore.state.coverage_atlas` and `vtscore.state.near_dupes` have moved**
  (issue #3391). Both were pure algorithms filed under `state/`: neither
  references `DatasetContext` or `_state_lock`, and the Coverage Atlas sat
  beside its own wiring module (`state/coverage.py`) as a near-homograph pair
  in which only one of the two was actually state.

  - `vtscore.state.coverage_atlas` → **`vtscore.coverage`** (a new package;
    the module itself is `vtscore.coverage.atlas`). Exports `CoverageAtlas`,
    `auto_max_depth`, `domain_shift_report` and the `COVERAGE_ATLAS_*`
    partition defaults.
  - `vtscore.state.near_dupes` → **`vtscore.media.near_dupes`**, beside the
    media types whose bytes it hashes.

  **Nothing breaks yet.** Both old module paths remain as aliases that
  re-export the new location and raise a `DeprecationWarning` on import;
  attribute access falls through to the new module, so even private names
  keep resolving. They will be removed in a future release — update imports
  to the new paths.

  The `vtscore.state` re-exports are **unchanged**: `build_coverage_atlas*`,
  `coverage_atlas_*`, `collapse_near_duplicates`, `phash_image` and
  `simhash_text` all still import from `vtscore.state` exactly as before, as
  do their `vtsearch.state` counterparts. `vtscore.state.sort_results_cache`
  has **not** moved: it exports a process-global mutable singleton with its
  own lock, which is state by any reading.

### Removed

- **FaceNet and MTCNN** (issue #5320). `vtscore.media.face.embedder_facenet` (`FaceEmbedder`) is deleted, and
  from `vtscore.converters.image2face` so are `FACE_TEMPLATE`, `SIDEWAYS_TURNS`, `SIDEWAYS_IOU`, `PROVIDERS`,
  `to_stored_frame` and the MTCNN helpers (`_make_detector`, `_detect_faces`, `_kept_faces`,
  `_sideways_landmarks`). `facenet-pytorch` is no longer installed.

- **The processor ABCs and the four processors built on them** (issues #5259, #3452). `vtscore.media.processors`
  (`Processor`, `Detector`, `Localizer`, `Extractor`) is deleted, and `vtscore.media` no longer re-exports those
  four names. So are `vtscore.media.image.extractor` (`ImageClassExtractor`, YOLO),
  `vtscore.media.image.ocr_extractor` (`OCRExtractor`, PaddleOCR), `vtscore.media.audio.speech_extractor`
  (`SpeechExtractor`, Whisper) and `vtscore.media.image.face_localizer` (`FaceLocalizer`, MTCNN). **Breaking**, and
  without a deprecation window although the ABCs shipped in 0.1.0: no code outside the repo subclasses them,
  `Detector` was never wired to anything, and `Localizer` / `Extractor` had a single driver, the app's autorun
  routes, which are removed with them. Importing any of these names now raises `ImportError`. The YOLO object
  clipper (`ImageObjectClipper`), the `image2face` converter (MTCNN) and the `image2text` converter (PaddleOCR)
  are unaffected.

- **`vtscore.timing.fit`** (issue #4667). The module that fitted recorded timing rows into a
  profile document (`load_rows`, `normalize_row`, `affine_fit`, `fit_step`, `fit_branches`,
  `fit_profile`, `coverage_report`, …) is deleted, along with the recorder it read and the
  profile it wrote (see the Deprecated entry above). It had no caller outside the repo's
  tuning script, which went with it.

- **The precision floor** (issue #4421). The balance (#4413) is the only
  preference a detector's line is drawn at. None of these was in a release
  (all arrived after 0.1.0), so they go without a deprecation window:
  - `vtscore.state`: `get_min_precision`, `set_min_precision`,
    `get_line_preference`, `set_line_preference`; `line_knobs()` returns
    `{"beta": b}`, and `min_precision` / `line_preference` are no longer
    `KNOWN_SETTING_KEYS` (registering a persister for either raises
    `ValueError`). `CoreConfig.beta` may be `None` - no balance, the
    Inclusion 0 cut - for a library caller, as `min_precision=None` was;
    `get_beta()` returns `float | None` accordingly.
  - `vtscore.state.core`: `detector_floor_state`, `detector_line_proposal`,
    `user_min_precision` (`user_beta()` replaces it) and
    `DetectorContext.min_precision`; `recut_detector_threshold`,
    `recompute_detector_thresholds` and `detector_line_inclusion` take the
    beta alone. `detector_balance_state(ctx, None)` is `None`.
  - `vtscore.config`: `CoreConfig.min_precision`, `CoreConfig.line_preference`,
    `DEFAULT_MIN_PRECISION`, `DEFAULT_LINE_PREFERENCE`, `LINE_PREFERENCES`.
  - `vtscore.training.thresholds`: the floor walk (`SpotCheck.start`; a walk
    starts with `start_balance`, and `SpotCheck.min_precision` and the
    check's `min_precision` key are gone), `FLOOR_CONFIRMED`, `FLOOR_SHORT`,
    `FLOOR_STATES`, `FLOOR_UNCHECKED` (`BALANCE_UNCHECKED`), `FloorState`,
    `applicable_result`, `floor_count`, `floor_line`, `floor_state`,
    `mixture_count`, `check_schedule`, `DEFAULT_MIN_PRECISION`,
    `resolve_min_precision` and `NO_PRECISION_FLOOR`. The band schedule
    survives as `balance_schedule(beta)`: the top 32 at beta <= 1, 128 above
    (`CHECK_BASE_CANDIDATE`, the new `CHECK_RECALL_CANDIDATE`). The #4220
    estimator (`precision_floor_cut`, `PrecisionFloorEstimate`,
    `reporting_line`) stays.
  - The trainers (`train_and_score`, `labelset_train_and_score`,
    `run_learned_sort`, `build_learned_sort_signature`) lose their
    `min_precision` keyword; pass `beta`. The CLI's results and the exporters'
    results dicts carry `balance` and no `floor`, and the `detector_unchecked`
    event no `min_precision`.
  - The eval harness's floor arm: `simulate_voting_iterations` and the
    `run_voting_iterations_eval*` wrappers lose `min_precision`.
    `resolve_line_knobs(beta)` takes the beta alone - `None` the app's
    default, `"off"` (`NO_BALANCE`) the Inclusion arm, a number the balance
    arm - so the Inclusion arm is `beta="off"`, and a non-zero `inclusion`
    needs it. `python -m vtscore.eval.al_benchmark --min-precision` is
    `--beta`. The rows lose the `min_precision` column (the `floor_*`
    columns keep their names and report the balance's line) and the rank
    frame its `test_line_k_p10/p50/p90` columns.

- **The global dataset-progress system: `dataset_progress`, `get_progress()`
  and `check_dataset_cancelled()`** (issue #3376). Dataset and import progress
  now lives entirely in the per-task `loading_tasks` registry, one
  `ProgressTracker` per operation. The SSE `dataset` channel these fed is gone
  with them; per-task progress rides `loading-tasks`, which the dashboard has
  read for some time.

  A process-wide progress sink has no owner, and that turned out to be the
  whole bug class: nothing could say when the work it was narrating had ended,
  so a finished import and a wedged one produced identical output (#3167). The
  workarounds it needed were the tell — a `_park_global_progress_if_orphaned()`
  sweep on the last load out of the door, a synthetic terminal tick appended to
  every unscoped `load_models()`, and a `LEGACY_PROGRESS_TARGET` special case
  threaded through cancellation. All are deleted rather than fixed. Removed
  alongside them: `MediaEmbedder._orphan_progress` (the terminal-tick wrapper),
  `LoadingTasksTracker.any_worker_alive()`, and `LEGACY_PROGRESS_TARGET`.

  `cancel_dataset_progress()` keeps its name and contract and now cancels
  exactly the active loading tasks. Its `targets` list no longer contains the
  string `"dataset_progress"` — every entry is a real task id — so a client
  that special-cased that value can drop the branch. Cancellation also stopped
  needing a `reset_cancel()` guard on each new load: a per-task flag starts
  clear, and a cancel aimed at an earlier load stays with it.

  **For plugin authors:** if you read `dataset_progress` directly or called
  `get_progress()`, switch to `loading_tasks` — `list_tasks()` for a snapshot
  of every operation, `get_tracker(task_id)` for one. If you polled
  `check_dataset_cancelled()`, call `check_cancelled()` on the tracker your
  operation owns; reporting progress through the thread's sink usually does it
  for you, since the callbacks the load pipeline binds check cancellation
  before recording each tick.

- **The four never-implemented integration plugins** (issue #3451): the
  `holder` results exporter (`vtscore.exporters.holder`), the `holder` label
  importer (`vtscore.labels.importers.holder`), the `recaller` dataset
  importer (`vtscore.datasets.importers.recaller`), and the `pullwrest` media
  source (`vtscore.datasets.sources.pullwrest`). Every I/O entry point in all
  four raised `NotImplementedError("TODO: implement ...")`, so no code path
  through them had ever executed; they were registered but
  `hidden_from_picker`. **Breaking:** `get_exporter("holder")`,
  `get_label_importer("holder")` and `get_importer("recaller")` now return
  `None`, `get_source_for_origin({"importer": "recaller", ...})` returns
  `None`, and the modules no longer import. Their API routes
  (`/api/dataset/import/recaller`, `/api/dataset/stage-import/recaller`,
  `/api/label-importers/import/holder`,
  `/api/detectors/{name}/import-labels/holder`,
  `/api/detectors/registry/from-labelset/holder`) are gone with them. If you
  copied one as a starting point, the shapes they demonstrated are now
  documented directly: service-style dataset importers and the bulk-fetch
  hook in `docs/EXTENDING-plugins.md` and
  [`extending/dataset-importers.md`](docs/extending/dataset-importers.md),
  labelset-only exporters in
  [`extending/results-exporters.md`](docs/extending/results-exporters.md).

- **`CoreConfig.safe_thresholds`**, `vtscore.state.get_safe_thresholds` /
  `set_safe_thresholds`, and the `safe_thresholds` parameter of
  `train_and_score`, `labelset_train_and_score`, and `run_learned_sort`. The
  fused threshold measured better than the alternative at every label count, so
  the switch was deleted rather than kept as a way to opt into a worse cut.
  **Breaking:** construct `CoreConfig` without the field, and drop the keyword
  from any `train_and_score` call.
- **`vtscore.training.thresholds.xcal_is_discarded`** - it existed to skip the
  fold training where the blend schedule zeroed the cross-cal cut, and the
  fold-anchored estimator needs those fold models at every label count.
- **`cross_calibration_threshold_cached`** - superseded by
  `calibration_folds_cached`, which returns the fold models alongside the
  orderings (plus `threshold_from_folds` for the cross-calibration cut).

### Fixed

- **A late learned-sort model reaches its step** (issue #5773). `labeling_progress.inject_live_model` now rewinds the
  active pair's progress cache to the step its label set names when that step was already built without a model, so
  the next advance gives it the model. Before, a step looked its model up once, when it was built, and a sort that
  outlived the status poll left it modelless for good, so Smart and Stable had no points. Only the modelless steps
  after the last model-bearing one are rewound, so the Stable baseline, and with it every stability entry, comes out
  as if the model had landed in time.

- **The `server_files` importer judges each text-manifest line on its own** (issue #5561). A line that names no
  existing file or folder is skipped instead of failing the import: before, a line too long to be a filename raised
  `OSError` and a non-UTF-8 byte raised `UnicodeDecodeError` out of `run` / `run_chunked`. Skipped lines go out in
  one warning notification (`PluginBase.notify`, source `"Manifest"`), one item per line with its number and reason,
  and when no line names a file the `ValueError` lists the first ones. A CSV row is read for its path column (a
  header row's `path` / `filepath` / `image` …, else the first). Directory entries are walked with each real
  folder entered once, so a symlink cycle no longer makes the walk exponential. `.npz` manifests read as before.

- **Rank frames on the Goods' centroid's clicks** (issue #5527). `simulate_voting_iterations` records a `step`
  rank frame on a listed click whose Test is the Goods' centroid, as it does on the trained head's; before, such a
  click left none, so a face-ball session (#5478, on the centroid for the whole session from beta 1 up) had only
  its `last` and ceiling frames. A pure read: the rows are unchanged.

- **A chain-clipped dataset matches the detector trained at its granularity** (issue #5282).
  `vtscore.detectors.input_spec.extract_input_spec_from_medias` read every `clipper_<key>` origin param as a clipper
  parameter, including the `clipper_chain` trail, so every spec it returned for a dataset clipped through the chain
  runner (every load today) carried a `chain` parameter holding its first clip's bounds and content hash. No two
  such specs were ever equal, so `clipper_matches` never matched a dataset to the detector trained on it, and a CLI
  run re-clipped a dataset already at the detector's granularity. The trail is no longer read as a parameter.
  A detector saved before this keeps the stray `chain` in its stored `input_spec`, and still re-clips (as it
  always did) until its labels are next saved, which captures the spec again.

- **A `dupe_set` representative replays its own lazy recipe.** `vtscore.media.clipping.lazy_clip` read the recipe of a
  reference-mode clip or converter output from `origin.params`, which a duplicate collapse replaces with the
  group's, so a merged item had no recipe and the resolvers served its whole source file instead (the photo a face
  was cut from). It now reads the representative's own origin, the group's first member.

- **A merged archive-member item keeps its archive pointer across a reload** (issue #5238).
  `vtscore.datasets.archive_stream.archive_member_ref` found a `local_archive_member` item's shard and member in
  the top-level `archive_member` field, which the dataset pickle does not save, or in `origin.params`, which a
  duplicate collapse replaces with a `dupe_set` origin. A merged item reopened from disk had neither, so it
  served no bytes and a full-mode reload dropped it. A `dupe_set` representative now reads through to its own
  origin, which every collapse records as the group's first member. The importer keys `md5` on
  `archive::member`, so the merge happens when a manifest lists one member (or one window) twice.

- **A Good's `region_box` survives the CSV labelset round trip** (issue #5130). The `server_csv_file`
  label importer ignored a `region_box` column, so a boxed Good came back image-level. The exporter now writes
  `region_box` as a JSON list, includes it in its default label columns, and leaves the column out when no label
  has a box (every label off a patch dataset). The importer reads it back on Good rows. New
  `vtscore.datasets.labelset.imported_region_box(label, raw)` is the shared check for an imported entry's box: a
  float 4-tuple for a `"good"` label whose value is four numbers, else `None`. Additive.

- **Label training and label ingest replay a converter output no clipper touched** (issue #5058).
  `labelset_training._embed_one` replayed a label's unit only when its origin carried a `clipper` key, and
  label ingest only for `clipper` / `clipper_chain`. So a `run_converters_on_folder` output with neither (an
  import that converted and did not clip) embedded its source file whole: the PDF read as text, or decoded as
  an image. A chain whose only step is a converter stamps no `clipper` key either, so training missed that too.
  All three callers, `_embed_resolved_label` included, now ask one predicate (`resolver._needs_clip_replay`),
  which accepts a clipper, chain or converter origin. A `region_box` on such a unit is on the converter's
  output, not on the source, so training takes the replayed output's image-level vector with a warning, as it
  does for a clipped unit. Label ingest also never reached a converter origin: `_media_type_from_origin`
  found no media type on it, every ingest path declined, and the label was silently left out. It now takes
  the converter's `target_type`, stores the replayed output's bytes and MD5, and skips an output it cannot
  rebuild rather than storing the source file as the item. No plugin contract changes.

- **A video label re-embeds its own window and crop** (issue #4994). `replay_chain_on_file` copied a
  video unit to a tempfile and embedded the path alone, so the frame sampler never saw the unit's
  `clip_start` / `clip_end` / `clip_box` and sampled the whole video, uncropped. A video unit whose
  steps were all metadata-only is now embedded from the source file with those fields, the values the
  dataset's embed used. `embed_file` gains a keyword-only `extra_fields` merged into the embedder's
  media dict (additive). The replay also probes a video source's `duration`, which the tiling
  clipper reads: without it no tiled trail replayed, and the resolver fell back to the whole file.
  That fallback (`_apply_clip_and_embed`) now passes a video origin's legacy `clip_start` /
  `clip_end` / `clip_box` too.

- **The simulated session sorts its voting half, not the whole dataset** (issue #5004).
  `simulate_voting_iterations` handed the selector the caller's full `seed_scores` map (or the example
  opening's sort of every media), so the Bad phase's text-sort cut was fitted over the withheld half's
  cosines too, and over media the cell drops before the split (a scale-banded cell's wrong-band images,
  a prevalence arm's thinned positives, a haystack arm's thinned negatives), and the rank-space pick
  measured distances through items it could never pick; a startup
  schedule's cuts and the pick log's `picked_seed_rank`, `picked_seed_percentile` and
  `startup_cut_percentile` were read over the same list. They now read a copy restricted to the sim
  half, which is what the app has loaded, and which `ALContext.embeddings` (so the centroid fallback)
  already was. The typed query's Test keeps the full map: it reads the withheld half's cosines. No label
  leaked (the cosines are the query's), but which Bads a default-arm session voted could depend on the
  size and make-up of its withheld half, so vote orders from earlier runs can differ.

- **`build_coverage_atlas` no longer holds `_state_lock` across the k-means fit** (issue #4977). It
  snapshotted, fitted and installed the atlas inside one `with _state_lock:`, so a call blocked every
  vote, media read and request state sync for the length of the fit (minutes at scale). It now
  snapshots the medias and `media_revision` under the lock, fits without it, and re-takes it to install
  the atlas and replay the active detector's votes. When the medias changed during the fit, the atlas
  is discarded and the build retried once (*on_progress* counts from zero again); a second lost race
  keeps the dataset's current atlas. `build_coverage_atlas_for_context` installs under the lock with the
  same check, where it used to install a fit over since-changed medias. Signatures are unchanged.

- **A re-parameterised cleaner replays at its own values** (issue #4963). The chain records a step's
  params from `to_dict()`, and `AudioSilenceTrimCleaner`, `ImageEdgeTrimCleaner`,
  `VideoBlankTrimCleaner` and `VideoLetterboxCropCleaner` did not override it, so their `cleaner` steps
  recorded `params: {}` and `replay_chain_on_file` ran them at their defaults. Each now adds its current
  parameter values to `to_dict()`, as the parameterised clippers do, so `all_cleaners_dict()` carries
  them too. A third-party cleaner with `parameters` needs the same override
  (`vtscore/docs/extending/clippers.md`).

- **`ratio_test_matches(..., cache=True)` caches nothing on a CPU** (issue #4941). The #4469 cache
  checks each entry by a weak reference to its numpy array, but on a CPU the stored tensor is a view
  that holds that array, so the reference never expired and the cache pinned up to
  `DEVICE_DESCRIPTOR_LIMIT_BYTES` (4 GiB) of dropped descriptor arrays. A CPU has no upload to save,
  so `_stored_descriptors` returns the plain view there; the values are the same. A rebuilt
  `structural_stage1` tile matrix now calls `release_device_descriptors()` on every device, where only
  the CUDA scorer did, so an MPS session drops the old page set's descriptors too.

- **Stable no longer counts a balance change as flips** (issue #4745).
  `vtscore.detectors.labeling_progress.inject_live_model` takes `beta=`, the
  balance its `threshold` was drawn at (default `None`, for a caller with
  none). The Stable chain compared each detector with the last one, each read
  at its own line, so after a balance change every item between the two
  balances' lines counted as a flip although no detector changed its mind.
  A detector served at another balance now becomes the baseline instead, as
  after a gap. The line moving with the labels under one balance still
  counts. Additive: a caller that never passes `beta=` behaves as before.
- **A balance walk on a small ranking no longer keeps all of it whatever
  its audits say** (issue #4424). `SpotCheck` started a balance walk on the
  band holding the cap and stepped shallower only after a deeper step fell,
  so a walk that started on the ranking's last band (every walk on a
  ranking no larger than the cap) finished there at its first verdict. It
  now steps shallower at once, as its reference `rule_fb_walk` does; a tie
  still keeps the smaller set. `walk_positives` also falls back to the cap
  when the mixture counts fewer than one positive, not only none: a sound
  fit whose positives were all voted Good counts a few hundredths, and the
  walk's recall over that count read as everything found.
- **`vtscore.concurrency.stalls`: the stall watchdog no longer arms a dump
  that can segfault the process it watches** (issue #4345).
  `start_stall_diagnostics_from_env` used to re-arm
  `faulthandler.dump_traceback_later` on every beat. That dump walks every
  thread's frame stack without the GIL while the threads run, and it crashed
  the app during a CPU import. The watchdog now takes every thread's stack
  holding the GIL, the moment a late beat wakes and before it samples
  `/proc`. It writes the stacks in `faulthandler`'s layout just before the
  report line, the thread that burned the most CPU across the gap first.
  The live dump is armed only when `VTSEARCH_STALL_LIVE_DUMP` is truthy
  (`live_dump_enabled()`). All additive:
  - `StallWatchdog` gains `snapshot=` (called on a late beat, before
    anything else) and `dump_file=` (where the stacks go; `None` is
    stderr). `arm=` is unchanged, but the app now passes it only for the
    live dump.
  - New `capture_thread_stacks()` and `format_thread_stacks()`, plus the
    `FrameLine` alias and the `LIVE_DUMP_ENV` constant.
  - The report line's tail now reads `thread stacks at wake -> <path>`, and
    `live thread dump armed …` when the live dump is on. It read `thread
    dump armed …` before, and a watchdog with neither now says `no thread
    stacks`.

- **An Inclusion slide no longer overwrites a cut the knob cannot move.** Below
  the calibration-fold floor (too few votes, or one class) training stores the
  schedule blend, but `recompute_detector_thresholds_for_inclusion` wrote the
  folds' bare fallback sentinel over it, moving the line on the first touch of
  the stepper, sometimes toward fewer items on a lenient step. It now leaves
  such a detector's threshold alone.
- **`recompute_detector_thresholds_for_inclusion` re-cuts each detector at its
  own inclusion.** It re-cut every loaded detector at the new value while
  `set_inclusion` updated only the active detector's `DetectorContext.inclusion`,
  so another detector's line and its reported inclusion disagreed. A detector
  already holding a value keeps its cut; an unseeded one takes the new value.
- **A structural re-rank drops the retrieval MLP's cached estimators**
  (`anchored_cut_cache`, `calibration_cache`). The threshold it returns is the
  verification classifier's boundary, and a later re-cut replaced it with an
  MLP-scale cut applied to verification scores.

- **`resolve_or_train_detector` no longer returns a head trained on stale
  labels** (issue #4204). It returned `DetectorContext.model` whenever that was
  set, but nothing that changes a detector's labels (a vote, `clear_votes`, a
  dataset-switch rehydrate, a labelset edit) drops it, so Find, Auto-Find and
  the portable export scored with an outdated head. Every writer of
  `DetectorContext.model` (`train_from_labelset`,
  `learned_sort.update_det_ctx_with_trained_model`,
  `workflow.apply_and_retrain`) now stamps the new
  `DetectorContext.model_labels_sig` slot with
  `model_loading.labelset_signature(labelset)`, and the cached head is reused
  only while `model_loading.cached_head_is_current(det_ctx, labelset)` holds
  for the labelset in `det_data`. When it doesn't, the head is retrained from
  that labelset. The signature is the sorted `(label, stable_element_id,
  region_box)` triples, so a redrawn region counts as a label change; the
  labelset branch of `build_learned_sort_signature` now uses it too. One
  consequence: with `det_data=None` the function returns `(None, 0.5, None)`
  even when a cached head exists, because there are no labels to check it
  against. A caller that sets `DetectorContext.model` itself must also set
  `model_labels_sig`, or `resolve_or_train_detector` will retrain instead of
  reusing it. `labelset_signature` and `cached_head_is_current` are additive.

- **`LoadingTasksTracker.create_task` publishes a new task as running** (issue
  #4187). The task's tracker started at `ProgressTracker`'s default
  `status="idle"`, and `create_task` notifies subscribers before the caller's
  first `update`. So the first frame every loading-tasks subscriber saw said
  the task was already finished: a client that caught it took a detector
  load that had not begun for one that was done, and the app's Find route
  guard opened an unloaded detector to a stream of 409s. The returned tracker
  now starts at `status="loading"`, via a new keyword-only
  `ProgressTracker(..., initial_status=...)` (default `"idle"`, so a
  standalone tracker is unchanged). Every shipped caller already set
  `"loading"` right after `create_task`, so the only observable difference is
  that the create-time frame no longer says the work is over.

- **A declared `PluginField.default` now reaches the plugin body** (issue
  #3874). `default` was documented as a pre-filled value but only `argparse`
  ever applied it: marshmallow's `load_default` fires on a *missing* key, and a
  web form posts every input it rendered - an untouched one as `""`. So a
  required field with a default was rejected (`"Field may not be empty."`) and
  an optional one arrived as `""`. Three changes, all additive:
  `normalize_field_values` fills any field arriving missing, empty, or
  whitespace-only from its `default` before the strip / template / security
  passes, so a declared default now satisfies `required` instead of raising
  `"<Label> is required."`; the schemas from
  `make_plugin_arg_schema` / `make_plugin_route_schema` drop a blank for a
  defaulted field in a `pre_load` hook, so a blank loads identically to an
  omitted key (a blank `number` takes its default rather than failing to
  parse); and `PluginBase.validate_cli_field_values` defers its presence check
  to the default, so an explicitly blank flag behaves like an omitted one.
  A defaulted value still goes through the `url` / `server_path` validators,
  so a default cannot carry an unchecked destination past the guard.

- **`embed_missing()` leaves a partially pre-embedded import keyed under one
  embedder name** (issue #3798). Nameless pre-computed vectors (an importer's
  `content_vectors` / `custom_metadata_map` entries, or an `.npz` manifest
  without `embedder_name`) sit under the blank `UNKNOWN_EMBEDDER_KEY` sentinel,
  and the stage re-keyed them to the load's embedder only when the caller
  *named* one. A no-pick load - `vtscore.cli` always, `load_pipeline` when the
  request carried no `embedder` - resolved the media-type default, embedded the
  vector-less items under it, and left the shipped vectors nameless: two names
  for one space, and `get_embedding_matrix(ctx, ctx.routed_embedder(...))`
  raised `has no embedding for embedder` on every shipped media once #3650
  stopped collapsing that request to the primary path on the first media's
  say-so. The resolved embedder is now stamped whenever leaving the sentinel
  would split the dataset - at least one nameless vector alongside at least one
  media that is about to be, or already is, keyed under that embedder - with
  the same width check the named path applies (`MismatchedVectorError` naming
  both widths). A dataset that is nameless throughout with nothing to embed is
  left exactly as it arrived, so a manifest of vectors from an unregistered
  model still loads slot-less. Named-pick loads are unchanged.

  Two silences in the same stage are now log `WARNING`s: an
  `embed_media_bulk` that returns `None` for some inputs (naming the embedder
  and the count), or a list of the wrong length (nothing is attached, since
  `zip` would have paired vectors with the wrong media), and a media type with
  no registered embedder at all. `_drop_none_embeddings_stage` additionally
  publishes a warning `notify()` so the shrink reaches the user.

- **A matrix built for one embedding space can no longer be filled with
  another space's vectors** (issue #3650). `scoreable_snapshot()`,
  `get_embedding_matrix()` and `get_embedding_matrix_for_snap()` decide whether
  an explicitly named embedder *is* the snapshot's primary - and so may reuse
  the cached primary path, which reads whatever vector each media happens to
  carry. That test sampled **one** media. On a homogeneous snapshot that is
  right and is the single-embedder optimisation it was written for; on a
  mixed-type snapshot it was a sampling error, because media #1's primary
  picked the path for all N.

  Ask for space `A` on a snapshot whose first media is an `A` media and whose
  rest are `B` media, and every media contributed its own vector: `B`-space
  rows stacked into an `A`-space matrix and scored through an `A`-space head.
  Nothing raised - the only guard was the width check, so this was reachable
  whenever the two spaces share a dimension, which 512-d and 768-d encoders
  routinely do. Reordering the same snapshot flipped the answer between "all N
  rows, some of them wrong" and "only the `A` rows".

  The collapse now requires **every** media to share that primary (a
  short-circuiting scan, memoised per `media_revision` on `DatasetContext` so
  the cached hot path stays O(1)). A snapshot whose medias disagree keeps the
  name and takes the named path, which reads each media's vector *in the
  requested space* - so `scoreable_snapshot()` drops the media that have none
  and `get_embedding_matrix*()` raises on them, per their existing contracts.
  Homogeneous snapshots are byte-for-byte unchanged.

  `scoreable_snapshot()` additionally logs one `WARNING` per call naming the
  requested embedder, the spaces the dropped media live in, and how many were
  dropped. Dropping stays the policy - a mixed dataset scored for one space
  *should* leave out the media that live in another - but a silently short
  haystack is what hid this.

- **A pre-computed vector nested in `custom_metadata` no longer reaches a
  labelset** (issue #3368). `LabelSet.from_clips_and_votes` copied a media's
  `custom_metadata` onto every `LabeledElement` verbatim, so a dataset
  imported through `custom_metadata_map`'s vector channel wrote a numpy array
  into the detector JSON - a hard `json.dump` failure, and the vector
  persistence the no-persisted-vectors rule forbids. The dict now goes through
  `hit_custom_metadata` (see Added above); `LabeledElement.metadata` is `None` when
  the vector was its only key. No other importer metadata is affected.

## [0.1.0] - Initial release

The library was carved out of the `vtsearch` monolith and shipped as a
separate package. The 0.1.0 release captures that work as the first
publishable snapshot. See [`docs/architecture.md`](docs/architecture.md)
for the seven seams the refactor cut between vtscore and vtsearch.

### Added

- **`vtscore.config.CoreConfig`** - dataclass for the knobs library code reads
  (`safe_thresholds`, `calibrate_count`, `calibration_fraction`,
  `enrich_descriptions`, `data_dir`, `saved_datasets_dir`, `detectors_dir`,
  `autopilot_goal_diversity`, `max_concurrent_dataset_downloads`,
  `max_concurrent_dataset_embeddings`, `inclusion`). `CoreConfig.from_settings()`
  is the app-side bridge; library-only consumers construct `CoreConfig`
  directly.
- **`vtscore.datasets`** - `Origin`, `LabeledElement`, `LabelSet`,
  `DatasetImporter`, folder / pickle / demo dataset loaders, the
  `MediaSource` abstraction (local_folder, http_archive, pullwrest), the
  `IMPORTER`-sentinel auto-discovery scanner, and bidirectional split / dedup
  helpers.
- **`vtscore.media`** - `MediaType`, `MediaEmbedder`, `MediaClipper`,
  `Processor` / `Detector` / `Localizer` / `Extractor` ABCs, the audio /
  image / text / video / document plugins, and `MediaResponse` (framework-
  agnostic HTTP response wrapper).
- **`vtscore.embedding`** - Lazy embedder loader (LAION-CLAP, SigLIP, X-CLIP,
  E5, DINOv2/v3, BGE, EUPE, LanguageBind), torch device selector, smart
  preload scheduler, cached `(N, D)` embedding matrix.
- **`vtscore.training`** - Generic learned-sort primitives: MLP build / train /
  weight-serialise, GMM and cross-calibration threshold solvers, safe-
  threshold blending, region-similarity scoring, SVM prototype.
- **`vtscore.detectors`** - Detector registry, JSON-backed store, vote-aware
  online training (`train_and_score`), origin resolver, label-sync,
  cross-dataset label restoration, labelset materialisation, and the
  labeling-session analyzer (`analyze_labeling_progress` + helpers).
- **`vtscore.eval`** - Offline text-sort / learned-sort evaluation, voting-
  iteration simulator, metric dataclasses (`QueryMetrics`,
  `LearnedSortMetrics`, `DatasetResult`), and `format_results_json`.
- **`vtscore.converters`** - `MediaConverter` ABC and the seven built-in
  converters: audio↔image / text, video→audio / image, document→image / text,
  image→text.
- **`vtscore.exporters`** - `LabelsetExporter` ABC and built-ins
  (`server_json_file`, `server_csv_file`, `webhook`, `email_smtp`, `gui`,
  `holder`).
- **`vtscore.labels`** - `LabelImporter` + `LabelsetSource` ABCs, registries,
  and bidirectional sync helpers.
- **`vtscore.plugins`** - `PluginRegistry` with sentinel-based discovery,
  eager construction by default, and `importlib.metadata` entry-point
  support so third-party packages can register plugins without
  monkey-patching.
- **`vtscore.concurrency`** - `AsyncJob` / `JobManager`,
  `cap_workers_by_memory`, the long-running-operation progress trackers
  (`ProgressTracker`, `LoadingTasksTracker`, dataset / sort / eval / find
  variants), and the per-thread progress hook (`set_thread_progress`).
- **`vtscore.state`** - Per-dataset `DatasetContext` and per-detector
  `DetectorContext`, context registries, pluggable
  `register_*_context_resolver()` hooks for app integration,
  `with_dataset_context` / `with_detector_context` thread-local bindings.
- **`vtscore.sync`** - `SyncSource[L,S]` ABC shared by labelset sources
  (library) and settings sources (app-side).
- **`vtscore.security`** - Path validation (`validate_server_filepath`,
  symlink-aware globbing), SSRF guard (`validate_url`), allowlist-based
  `safe_pickle_load` + `peek_pickle_dataset_summary`.
- **`vtscore.utils`** - `build_media_hit` (the canonical scored-media hit
  dict) and offline synthetic-media generators
  (`generate_audio_dataset` / `generate_image_dataset` /
  `generate_video_dataset`).
- **`vtscore.cli`** - Flask-free CLI entry points: `autodetect_main`,
  `autodetect_importer_main`, plus chunked variants. Reads `CoreConfig`,
  not `vtsearch.settings`.

### Architecture invariants

- **No Flask imports** anywhere under `vtscore/`. Verified by the
  `./run-tests.sh vtscore-clean` mode (installs a meta-path import hook that
  refuses `flask` / `werkzeug` / `flask_smorest` before collection).
- **No `vtsearch.settings` imports** in library-candidate modules.
  Configuration arrives via `CoreConfig` or a context object.
- **No hardcoded `data/` paths.** Every reference routes through
  `vtscore.config.DATA_DIR` (honouring `$VTSEARCH_DATA_DIR`), which is
  snapshotted into `CoreConfig.data_dir`.
- **No persisted embeddings or MLP weights.** Origins are the canonical
  persisted form; the library re-derives `origin → file → embedding → MLP`
  on demand. Detector JSON files store only `LabeledElement`s; dataset
  pickles are the one sanctioned vector store.

[Unreleased]: https://github.com/samggreenberg/vtsearch/compare/vtscore-0.1.0...HEAD
[0.1.0]: https://github.com/samggreenberg/vtsearch/releases/tag/vtscore-0.1.0
