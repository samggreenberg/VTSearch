# Changelog: `vtsearch`

User-facing changes to the `vtsearch` Flask + Angular application. The
companion `vtscore` library has its own CHANGELOG at
[`vtscore/CHANGELOG.md`](vtscore/CHANGELOG.md).

`vtsearch` is **not** versioned with traditional semver. The `__version__`
attribute is the UTC timestamp of `HEAD`'s commit (ISO 8601, Z-terminated),
computed from git at import time in `vtsearch/__init__.py`. Every commit on
`dev` gets a new version string; there is no tracked version constant to
bump and no per-release tag.

This CHANGELOG is therefore a **curated** record of notable changes and does
not list every commit. Use `git log` for the full history.

Entries are grouped by the `dev` → `main` release that first shipped them,
under that release's date. New entries go under `## Unreleased`, which holds
what is on `dev` but not yet on `main`; each release dates that section
([`docs/RELEASE.md`](docs/RELEASE.md#4c-date-the-changelog)).

## Unreleased

### Changed

- **Find no longer sends its results to the AutoFind exporter** (issue #5848). The Dashboard's **Find** button used
  to email, save or post its results through the exporter set up in Settings › **AutoFind**, as an AutoFind does.
  Now only an AutoFind (on import, or from a dataset's ⋯ **Run AutoFind**) sends them on its own. To send a Find's
  results the same way, open the **AutoFind** tab in Find Results and press **Export**.

## 2026-12-20

### Added

- **Browse map regions can be named by a language model** (issue #5797). Four new server settings in `data/settings.json`:
  `"browse_labeler": "llm"` with `"browse_llm_provider"` (`"openai"` for any OpenAI-compatible endpoint, `"ollama"`
  or `"huggingface"`), `"browse_llm_model"` and `"browse_llm_base_url"` have a model name each region in a few words
  of English; the API key goes in the `VTSEARCH_LLM_API_KEY` environment variable. When the model is not set up, is
  unreachable or keeps failing, the map is named with keyphrases as before, and the log says why. The Settings
  dialog's Server tab shows which namer is configured, and a map already named is relabelled once in the background
  when the namer changes. The default stays `"keyphrase"`.

- **Browse maps can be compressed onto a grid.** A new server setting, `"projection_compress"` in
  `data/settings.json`, snaps each Browse map onto a grid after it is laid out, with one item per cell. Items land in
  the free cell nearest where the layout put them, using [ShuffleSnap](https://arxiv.org/abs/2612.06808), so the map
  keeps its large-scale arrangement. `"fully"` packs a solid rectangle: the map fills its frame instead of leaving
  empty space between clusters, an image map zoomed all the way in is a wall of thumbnails, and clusters that were
  apart end up touching. `"mostly"` leaves some cells empty, so thin seams stay between clusters and items move
  less. It is `"off"` by default. Settings → Server shows the level, and a dataset's saved map is refit under a new
  level the next time the dataset loads. See
  [`docs/SETTINGS.md`](docs/SETTINGS.md).

- **A plugin can give its form a folder browser over its own tree** (issue #5834). A new `plugin_path` field
  renders a text box with a Browse button, and the browser lists whatever the plugin returns, one folder at a time:
  an API that serves folder-structured datasets, a bucket, an archive's index. Until now the only browser walked the
  server's own disk, so an importer reading datasets from a remote catalog had to make the user type the path. The
  field picks a file, or a folder with `pick="folder"`, and the plugin's credentials never reach the browser. Every
  form that renders plugin fields shows it: Add Dataset, the example and seed pickers, Import Labels, New Detector's
  Trained tab, Export, AutoFind's results exporter, autodetect results and Import / Export Settings. Each family
  gains a listing route beside its options route (for a dataset importer,
  `POST /api/dataset/import/<name>/listing`); see
  [Plugin-served path browsers](docs/EXTENDING-plugins.md#plugin-served-path-browsers).

- **Auto-export forms fill in a source's live dropdowns and folder browser** (issue #5840). A labelset source's
  `dynamic_options` select offered only its declared options, and its `plugin_path` field was a bare text box,
  because nothing served those hooks for the family. Now `POST /api/labelset-sources/field-options/<name>` and
  `.../field-listing/<name>` do, and both the New Detector modal's auto-export section and the Dashboard's
  Auto-export dialog call them. The values an admin fixed in `default_labelset_source` are laid over the form's
  values on the server, so a field can depend on a fixed token that never reaches the browser. Media converters
  honour neither feature, now stated in
  [Writing a `MediaConverter`](vtscore/docs/extending/converters.md#parameters).

### Fixed

- **The Settings window no longer undoes what the app saved while it was open** (issue #5823). It saved by sending
  back every setting as it was when the window opened, so a change made meanwhile was reverted by the window's next
  save: on Train, picking a left icon size pops the panel tight a moment later, and changing any other setting then
  sprang the panel back to its old width. The window now sends only the setting you changed, and shows what the rest
  of the app saves while it is open. Closing it straight after a change no longer cancels the save on its way: the
  open view used to keep the old value until a reload, and on a slow link the change could be lost. Answering No to
  **Turn off achievements?** also ticks the box again; it stayed unticked although achievements stayed on.
- **A detector's labels check who may read or change them** (issue #5820). The label routes, which take a detector's
  name (`/api/detectors/<name>/labels…`), let any signed-in user list any detector's labels, open their media, vote on
  them, save their own votes over them, or import into them. They now apply the rule the registry's routes do: the
  detector's creator or one of its readers, so a reader can still train a detector shared with them, and anyone else
  gets 403. A name with no registry entry is now a 404.
- **Exporting a detector's portable bundle checks who may read it** (issue #5831). The export route
  (`POST /api/detectors/<id>/portable-bundle`) let any signed-in user who had a detector's id retrain it and download
  its trained head and threshold. It now applies the registry's rule: the detector's creator or one of its readers, and
  anyone else gets 403 before anything is trained.

## 2026-12-14

### Added

- **A label from another dataset opens in the centre** (issue #5769). Clicking a label in the Labels panel whose
  item is not in the open dataset (its tile outlined in blue, "not in the current dataset") did nothing. The centre
  now shows that label's thumbnail, with a note saying the item isn't in the current dataset, and its Good and Bad
  buttons work: the other button flips the label at once, and the label's own button, which removes it, asks for a
  second press first, since an item outside the dataset can't be labeled again from there. Picking an item, `↓`,
  or `↑` (back to the item you were on) leaves it.
- **The detector table shows when a detector's kept label vectors age off** (issue #5764). On a server with a dataset
  age-off, the Dashboard's detector table gains an **Age-Off** column like the dataset table's: the date the label
  vectors a detector keeps on disk are deleted, **Never** for vectors kept before the server set an age-off, and
  **—** while none are kept. Listing the detectors now deletes vectors past their date, as listing the datasets
  deletes an expired dataset; the detector and its labels stay, and its next Load embeds the labels again.

### Changed

- **A vote no longer rewrites your settings file** (issue #5792). Each vote's achievement credit used to rewrite the
  per-user settings file and push it to the settings source before the vote returned; a bulk label apply did that
  once per item. Vote credits now collect in memory and are written once, at most 5 seconds after the first vote
  (and at shutdown), so fast labelling no longer queues behind settings writes. The Achievements panel and its
  unlock toasts still update at once; a crash can lose up to 5 seconds of vote credit.
- **Import Labels and New Detector › Trained share one form, and check required fields** (issue #5793). The two
  forms, and the small importer form on New Detector's example and seed tabs, now render a plugin's fields from one
  shared form, so they behave alike: **Import** and **Create & Import** stay disabled, naming the field still owed,
  until every required field has a value, where a missing value used to fail only once the server saw it. A server
  path on Import Labels or the Trained tab now has a **Browse** button beside the path box, as Add Dataset's does,
  and Enter in a one-line field runs the import once the button would.
- **Autopilot stops at Done** (issue #5774). Reaching **Done!** used to change a step on the left panel and raise a
  hint from Toasty that the next vote sent away, while Autopilot went on serving items, so a fast run of clicks
  carried straight past it. Now the middle of the Train view says **Your detector is trained** in place of the next
  item, the **Good** / **Bad** buttons and keys stop, and the way on is **Go to Dashboard**, or **Keep labeling in
  Manual** to label more by hand (Dashboard only under `autopilot_only`). Every run that reaches Done stops, so
  opening Train in Autopilot on a detector that is already trained lands on the stop too. A label can still be
  changed by picking its item from the **Labels** panel.

- **Train shows the dataset's and the labelset's counts under the dataset name** (issue #5772). On both the Manual
  and Autopilot tabs, the left panel now says how many items the dataset holds, how many labels the detector's
  labelset holds across every dataset, and how many of those are from this dataset. That last count was
  Autopilot's vote counter, which moves here from the top of the open Autopilot panel; the folded strip still
  shows it.

- **No domain-shift warning on Train** (issue #5770). Training a detector on a dataset unlike the one it learned
  from raised a warning there, `Tune it to check its calls on "Caltech-256 (S)".`, with a **Tune it** button, as
  though training on it were the wrong move. Labelling that dataset is the fix the warning asks for, so Train now
  shows none, and opening Train takes down one already up for the same detector and dataset (from the Dashboard,
  say). Everywhere else it warns as before.

- **A detector embeds its labels once, not on every Load** (issue #5763). Loading a detector fetched and
  re-embedded every label the active dataset does not hold, and did it again after every Unload or restart; Find,
  AutoFind, export and the command-line autodetect did it on every run. The vectors are now kept on disk beside the
  detector, per embedder, and read back the next time, so a detector's second Load and a repeated Find skip the
  "Embedding labels…" work for labels already embedded. The kept vectors age off on the server's dataset age-off
  (`dataset_max_age_days`) and are deleted with the detector; the detector itself never ages off. The Find
  pre-check counts a label whose vector is kept as resolved.

- **A detector reuses its labels' vectors from any loaded dataset** (issue #5761). Loading a detector, a learned
  sort, Find and AutoFind fetched and re-embedded every label the dataset being scored does not hold, even while
  the dataset those labels came from was loaded too. They now take that dataset's stored vectors when it uses the
  same embedder, so a detector scored on a new dataset skips most of its "Embedding labels…" step as long as the
  dataset it was trained on stays loaded. A dataset bound to a different embedder, even one of the same kind,
  still re-embeds.

- **Tune sizes its side panels the way Train does** (issue #5795). The two views share their saved panel widths,
  but only Train fitted a panel to its grid when it opened and after an icon-size change. Tune left a gap after the
  last column of thumbnails until you touched the divider. Tune now fits both panels when it opens, again a moment
  after you change an icon size, and when a panel that had no grid shows one (the **Labels** panel on **Review**).
  Releasing a divider and folding a side now animate there too, as they do on Train.

### Fixed

- **Signpost texts made on a dataset's first Browse survive a restart** (issue #5806). A dataset that was not
  prepared for Browse when it was imported gets its per-item signpost texts (the tag lists or captions that name
  the map's regions) when it is first browsed. They were kept only until the server restarted, so after a restart
  every Find→Browse ran the tag or caption models over its items again (minutes per thousand items with a
  captioner on), and the item's "AI Tags" / "AI Caption" row was gone. They are now saved with the dataset.
- **Views that waited for a click to repaint** (issue #5794). A few screens changed state from a background reply
  without telling the page to redraw, so the change showed only at the next click or keypress: the audio crop overlay
  kept saying "Decoding audio…" after the waveform had loaded, and choosing **Export first…** when resetting settings
  to defaults opened nothing until the next click. Five more spots that redrew only because something else redrew
  at the same moment now redraw on their own: the Highlight toggle (once the embedder list loads), the
  Recent-sessions menu and settings gear, the Browse bin popup after verifying its items, and the re-sort prompt's
  counts. A new test gate keeps the pattern from coming back.
- **Creating, renaming, combining and deleting a detector check who may** (issue #5791). A second, name-keyed set
  of detector routes (`/api/detectors`) let any signed-in user list every detector on the server, read one's file,
  rename or delete it, or combine it into their own, whoever owned it; a detector it created or deleted also fell out
  of step with the Dashboard. Those routes are gone: creating, reading, renaming, combining, re-sorting and deleting a
  detector all go through the registry's id-keyed routes, which check the caller's access. A rename now also drops a
  label write still queued for the old file, which could otherwise land after the rename and bring the old file back.
  The New Detector form's usage event (`detectorCreated`) is now counted; it had been watching the old route.
- **The LabBench image compose file has its own data volume** (issue #5785). `docker-compose.labbench.yml` mounted
  `vtsearch-data`, the same volume as the full-image compose files, and Docker seeds only a fresh volume, so a
  LabBench image started on a volume the full image had already created never got its embedder lock or its hidden
  plugins. It now mounts `vtsearch-labbench-data`, as `docker-compose.labbench-audio.yml` already mounts its own.
  An existing LabBench image deployment starts on the new, empty volume at its next `up`: datasets and detectors it
  made stay behind in `vtsearch-data`. See [SETUP.md](docs/SETUP.md#labbench-slim-image-or-audio).
- **A voted Good or Bad button is filled again** (issue #5769). Since the read-only detector work (#5578), the
  centre's button for the answer already given lost its fill but kept a filled button's text colour, white on white
  in the light theme, so an item you had voted on looked unvoted and its button looked blank.
- **Smart and Stable count a retrain that finishes after the indicators refresh** (issue #5773). The indicators
  refresh every 2 seconds and each refresh records the vote just cast, with the detector its retrain produced. A
  retrain that took longer than that (a big labelset, or a detector carried over from another dataset, which
  trains on every dataset's labels) finished after the vote had been recorded without it, and was never counted.
  Retraining such a detector in Autopilot left both lights stuck short of green for hundreds of votes, with no
  Smart dot for any of them. A retrain that finishes late is now counted against its own vote.

- **TIFF images show in the viewer** (issue #5771). An image in a format the browser cannot decode, such as TIFF,
  imported and thumbnailed normally but showed in the main viewer as a tiny broken-image icon in the top-left
  corner with the file's name beside it. The server now sends such an image to the browser as a lossless PNG of the
  same pixels, so it fills the viewer like any other; the same goes for the Browse map's large cells, the bin
  preview and the face views. 16-bit images are scaled to the display's range instead of showing up white, in the
  viewer and in their thumbnails. An image that still cannot be shown now says so in the viewer rather than
  printing its file name there. Folder and file imports now take `.tif` and `.tiff` files as images too, where
  before they skipped them, and a TIFF can be a detector's example picture.
- **Folder imports take files whose extension is in capitals** (issue #5782). A folder import skipped
  `PHOTO.JPG`, `SCAN.TIF`, `CLIP.MP4`, `SONG.WAV` and any other media file whose extension was not in lower case,
  without saying so, so a folder straight off a camera, phone or scanner imported partly or not at all ("No image
  files found"). Those files now import like any other. The same goes for converters run over a folder, PDFs
  expanded into pages, and archives (`PHOTOS.ZIP`) found inside an imported folder.

## 2026-12-08

### Fixed

- **Document → Images and Video → Images work in the LabBench image** (issue #5753). A LabBench image built for
  `image`, or for every type, offered the **Document → Images** converter without installing PyMuPDF, which renders
  the pages. Every conversion produced no images, including the page images an image import makes from the PDFs in
  its folder. The image-only build had the same gap for **Video → Images**, which had no ffmpeg.
  `requirements/labbench-image.txt` now installs PyMuPDF and `imageio-ffmpeg`, so rebuild the image to pick them up.
  PyMuPDF is AGPL-3.0-or-later, so the LabBench image now carries one copyleft package, as the full images already
  do; see [NOTICE](NOTICE).

- **The Find Results window fills in an exporter's runtime option lists** (issue #5754). A results exporter's
  `dynamic_options` select (one whose choices the plugin's `get_field_options()` works out when asked) stayed empty
  on that exporter's tab in the Find Results window, which offered only the options written into the plugin. It is
  now fetched when the tab opens, as the Export dialog and Settings › **AutoFind** already did: a required field
  starts on the first choice, a field that names another in `depends_on` is fetched again when that one changes, a
  failed fetch is shown under the field, and a free-text select is a combobox.

## 2026-12-03

### Changed

- **Image maps open faster and carry no signposts** (issue #5741). Opening Browse on an image dataset used to sit on
  "Step 3 of 3 · Preparing signpost vocabulary…" while it named the map's regions, and the names it found read poorly
  (often there were none to show). Image maps now skip that step, so the build is two steps, and they are never
  lettered, including from category paths or by the image captioner. The **Synthetic World Map (signposts demo)**
  image demo is gone with them; its audio twin stays. Settings › **Browse Map** shows no signpost controls on its
  Image tab, and on any map without signposts the toolbar no longer shows a greyed-out signpost button.

- **A dataset that dropped items says so more quietly on the Dashboard** (issue #5732). Its row's Items count used
  to carry an amber **N dropped** pill, which widened the column and stayed for the life of the dataset. The count
  now turns red instead, and pointing at it says "782 items. Some dropped. Check Stats for more detail." The Stats
  window's **Dropped items** row still lists each one.

### Fixed

- **Enrico and AG News load where GitHub's file server is blocked.** Both demos download a file from
  raw.githubusercontent.com: Enrico's screen labels and AG News's articles. On a network that blocks or cannot reach
  that host, they failed with "Couldn't reach raw.githubusercontent.com". They now switch to a copy on the jsDelivr
  CDN, and Enrico's labels can also come from Statically. Each copy was checked against the original, byte for byte.

- **Browse opens at your saved thumbnail size** (issue #5742). The size picked with Bigger/Smaller thumbnails, or in
  Settings › **Browse Map**, was saved but often never reached the map when Browse opened, which then opened at the
  default M. It now opens at the saved size.

- **An image import that turns videos into frames no longer makes a video dataset too** (issue #5747). With
  **Multi-Dataset** on, the folder scan ticked **Video** whenever it found videos, even when the Image row's *Include
  media* already turned them into frames, so the import also built a video dataset of the same files, and with it
  reached for a video model (over the network, if it was not cached). A kind another ticked row takes in is now left
  unticked, and is ticked again if that row stops taking it in; a row you tick or untick yourself is left alone.
  Separately, finishing an import now warms only the new dataset's model in the background, rather than every model
  any dataset or detector uses, which on an offline server retried each missing download after every import.

- **People's top bar leads back to the Dashboard and keeps to its dataset** (issue #5739). On the People view the
  top bar's **Dashboard** button was greyed out as "Already at the Dashboard", and its dataset pulldown still switched
  datasets: a pick changed the active dataset in place while People went on listing the one it opened on, so its face
  pictures were asked of the wrong dataset. The button now works, and the pulldowns are fixed for as long as People
  is open, as they are on Browse.

- **A long name no longer pushes the Dashboard's actions off the grid** (issue #5731). A dataset or detector whose
  name (or readers list, or AutoFind verdict) was wider than the room left could stretch its table past the panel,
  hiding the trash and ⋯ buttons with no scrollbar to reach them, until a column was resized by hand. That text now
  gives way and ends in "…", while every other column keeps its width. A name narrowed by hand now ends in "…" too,
  where it was cut off mid-letter.

- **Tune no longer stops at "Nothing to test yet: score the dataset first"** (issue #5730). A detector's Tune scores
  live in its memory, keyed to the dataset they were drawn on, and a request that named the detector with another
  dataset (the one it was trained on, say) re-derived it there and dropped them; the test of the line then answered
  a 409 with nothing to do about it. A request landing while Tune scores no longer costs the pass: it is filed under
  the dataset it scored. One landing after it still drops it, and Tune now scores again on its own, saying which
  dataset the detector was used on; if that happens twice running, the centre pane says so and offers **Score
  again**. The server logs a warning naming the request that dropped a live pass. See "Tune says the scores are
  gone" in `docs/TROUBLESHOOTING.md`.

- **Leaving Browse for Tune no longer costs Tune its scores** (issue #5737). The thumbnails a Browse map is still
  loading keep arriving after you leave it, for seconds on a slow link, and each one named the active detector along
  with the dataset you had been browsing. Going from Browse on one dataset straight to Tune on another (the
  training-domain warning's **Tune it** button does it in one click) therefore re-derived the detector on the first
  dataset after Tune had scored the second, and Tune had to score again, or twice running stopped at "The scores
  are gone". Pictures, thumbnails, audio and video are now asked for by dataset alone, so they never touch a
  detector.

## 2026-12-01

### Changed

- **Face models nested in a protobuf wrapper load as they are** (issue #5683). Some model stores ship an ONNX model
  inside a message of their own, beside its name and version, and gzip the lot: the `.model` files that fail with
  `No graph was found in the protobuf`, even once gunzipped. A detector or embedder shipped that way now loads with
  no unpacking first: the ONNX model nested in the wrapper is found and run, and nothing is written to disk. A
  wrapper that holds no ONNX model, or more than one, is refused with a message saying so. See "Models in other
  formats" in `imagekit/README.md`.

### Fixed

- **Text cut off with "…" shows the rest on hover** (issue #5725). Anywhere in the app, pointing at a label
  ellipsized for lack of room now shows its full text as a tooltip, and a label that fits shows none, instead of a
  tooltip that repeated it. A dataset or detector loading row's tooltip now holds the whole job: what is running,
  what that step does, the full count and the time left. The import's cleanup passes (silence, edge and whitespace
  trims) now name themselves there as "Cleaning media", with a (?) explaining them, where the row said only "Loading
  dataset" over a count cut down to "1,234/5,678 me…"; and the count no longer ends in a "…" of its own, which read
  as text cut off.
- **Train is off for a received detector** (issue #5721). With a detector someone shared with you selected, Train
  opened a view where nothing could be done, since its labels are its owner's. It is now disabled on the Dashboard,
  with "Read-only: fork to edit" under it; Fork in the detector's ⋯ menu makes a copy you can train. Tune stays on,
  for testing its line on your data, but its Add Corrections buttons are off, since they would change its labels.
- **Labels from documents rendered to images make an image detector** (issue #5718). A dataset importer that reads
  PDFs as `document` and renders them through a `document2image` step in its clipper chain records the source type
  beside that step. A new detector made from its exported labels took the source type and was created as a Document
  detector, so its Browse Positives did not work. The detector now takes the type the chain ends in, `image`, as it
  already did when the converter was recorded on its own. A CLI `--create-detector` or pipeline `import_labels:` run
  whose importer converts through its chain picks the converted type too. Detectors made before this fix keep their
  `document` type; delete one and import its labels again to retype it.

- **A face detector named as the embedder is refused when the face models load** (issue #5683). A face pipeline
  config whose embedder is a copy of the detector used to load without complaint. Every image then failed with
  `too many values to unpack (expected 1)`, and the run ended with `Total Faces: 0`. An embedder must have one
  output, the embedding, and a model with several outputs is now refused before any image is read. The message
  names the model's outputs and, when they are a face detector's score, box and keypoint maps, says so.

## 2026-11-17

### Added

- **Blurred images** (issue #5689). A server can blur the images its ingest service marks as sensitive (nudity,
  gore, …): the new `blur_rules` server setting names the metadata fields that mean "blur this", as a score over a
  threshold, a flag or a category. A blurred image is drawn blurred everywhere it appears (the media list, the vote
  piles, the centre viewer, the Browse map, a video while it plays), and resting the pointer on it for a second
  fades the blur away until the pointer leaves. The **Blur** / **Unblur** button at the end of the viewer's toolbar
  (for a video, under the player), or `b`, changes one image for good, for everyone using the dataset, in either
  direction, and outlasts later changes to the rules. It shields what users see; it does not stop anyone fetching
  the image. See "Blurred images" in the user guide and "Blurring sensitive images" in `docs/DEPLOYMENT.md`. For
  API users: `GET /api/medias/blurred` and `PUT /api/medias/<id>/blur`.

### Changed

- **Face models may be called `.model`** (issue #5683). A folder of face models now finds a detector or embedder
  named `.model` as well as `.onnx`; a model file named outright in `face.json` already loaded under any name,
  since what counts is that it holds an ONNX model. A model saved in another format (a PyTorch file, a Keras
  model, a TensorFlow SavedModel) is refused with a message naming the format and how to convert it, where it
  used to fail on a protobuf parse error. See "Models in other formats" in `imagekit/README.md`.

- **Gzip-compressed face models load as they are** (issue #5683). A detector or embedder shipped gzipped, as
  some groups ship their `.model` files, is decompressed in memory as it loads, with no unpacking first. A gzip
  file that holds something other than an ONNX model, or that is damaged, is refused with a message saying what
  is inside it.

### Fixed

- **Importing a folder of PDFs gives each page once** (issue #5680). Adding a dataset from a folder of PDFs made
  every page twice. Pages now come from one place, the Document → Images converter, and each one remembers which
  page of which file it is. Page names change with it: `report.pdf→report_page_1.png`, where they were
  `report.pdf-1`. An Image import you set up by hand with only the image row no longer pulls the folder's PDFs
  in; tick Document as well to get them.

- **Documents handed to the app unconverted are turned into pages before embedding** (issue #5680). A dataset
  importer plugin that lists PDFs, or an import asked for the Document type with no conversion named, used to end
  with nothing loaded, because no embedder reads a document. The load now converts them first (each page an
  image, or the text when the dataset is a text one).

- **Labels on converted pages show their thumbnails** (issue #5680). Browse Positives, and a label's thumbnail and
  preview when its dataset is not loaded, showed nothing for a page rendered from a PDF: the app was handing the
  whole PDF over as the picture. They now render the page the label is on.

- **The UCSF Documents demo says why it could not load** (issue #5680). When the library's PDFs could not be
  downloaded the import ended with "Import produced no medias". It now reports what failed, for example the
  HTTP status the download was refused with. For API users: `POST /api/dataset/load-demo` with no `converter`
  loads this demo as page images, where it loaded nothing.

- **The UCSF Documents demo downloads again** (issue #5681). The Industry Documents Library now serves its PDFs
  from a new address, and the old one refused the demo's downloads, so it could not fetch a single document. It
  now downloads from the address the library's own document viewer uses.

## 2026-11-13

### Changed

- **Face datasets keep where each face's eyes, nose and mouth are** (issue #5644). Turning photos into faces now
  saves five points on every face crop (the two eyes, the nose tip and the two corners of the mouth), which the
  compare view uses to show a reference face at the same size and position as the face you are voting on.
  Face datasets made before this keep working; re-import one to give its faces the points. For API users: `POST
  /api/medias/batch` returns them as `face_landmarks`.
- **The Browse map shows up before its thumbnails, and says how many are still coming** (issue #5636). Opening
  Browse used to hold a blank "Loading thumbnails…" screen until every thumbnail on screen had arrived, up to 12
  seconds, and could then show a map with half its pictures still missing. The map now appears as soon as its tiles
  are laid out, each tile grey until its picture lands, with a bar at the bottom counting them in. The pictures come
  sooner too: the opening view no longer queues a few hundred background fetches (the next zoom level, the
  minimap, the off-screen ring) ahead of the ones on screen. On an 8,000-image map over a link with 100 ms of
  latency, the map now shows after 2.7 s instead of 8.8 s, and every picture on screen is in after 5.1 s instead of
  8.8 s.
- **Browse fetches its map tiles a batch at a time** (issue #5637). The map's tiles used to arrive one request each,
  and a browser talking plain HTTP to a remote server runs only about six requests at a time, so opening a map cost
  a round trip for every five or six of its 160–260 tiles. They now come in a handful of requests (six, on an
  8,000-image map), and since the same view asks for the same batches, revisits still come from the browser cache.
  With 100 ms of latency the map appeared 0.7 s sooner (2.1 s instead of 2.8 s).
- **Browse fetches its thumbnails a batch at a time too** (issue #5637). With the tiles batched, the map's
  thumbnails were the wait: one request each, a few hundred on screen. They now come 32 to a request, and the
  Browse map keeps the ones it has decoded when you leave it, so going back to the same dataset's map paints them at
  once. On an 8,000-image map with 347 thumbnails on screen, every thumbnail was in 3.1 s after opening Browse
  instead of 9.4 s with 100 ms of latency, and 1.6 s instead of 4.2 s with 40 ms.
- **Browse sends fewer requests, side by side, before the map appears** (issue #5649). Before drawing anything,
  Browse asked for the dataset's status, then waited for it before asking for the map's layout, and asked for your
  settings up to four times. It now asks for the layout and the settings together, skips the status (the layout
  names the media type), and asks for the settings once when you open it from the Dashboard (twice on a full page
  load, counting the app's own). Opening an 8,000-image map from the Dashboard with 100 ms of latency, the map
  appeared in 0.64 s instead of 0.73 s; on a fresh page load it appeared in 1.87 s instead of 1.96 s.
- **Every page starts sooner when you open it in a new tab** (issue #5657). The app's startup code used to arrive
  as 32 files, and a browser talking plain HTTP to the server fetches only about six at a time, so a fresh page
  load spent four extra round trips on them before showing anything. It is now one file. A page that checks
  something with the server before it opens (Train, Tune, Browse and People) also fetches its own code during that
  check now, not after it. Opening an 8,000-image Browse map in a new tab with 100 ms of latency, the map appeared
  in 1.22 s instead of 1.87 s.
- **Opening a page from the Dashboard no longer waits for its code** (issue #5663). The code for Train, Tune,
  Browse and People used to be downloaded when you first opened each, as some 15–20 small files that a browser
  talking plain HTTP fetches about six at a time. The app now downloads it in the background once the page you are
  on has finished loading, one page at a time, and only while nothing else is being fetched. Opening an 8,000-image
  Browse map from the Dashboard with 100 ms of latency, the map appeared in 0.31 s instead of 0.63 s. A page opened
  in a new tab is unchanged; [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md#reverse-proxy) now recommends HTTP/2 at the
  reverse proxy, which removes that wait.
- **Full-size pictures come from the browser cache on a revisit** (issue #5648). A full-size picture used to be
  downloaded again every time it was shown. That hit the Browse map hardest at its largest cells, which paint
  originals, often megabytes each, rather than thumbnails. The browser now keeps each full-size picture for a day,
  as it already did thumbnails. The review flows still fetch the next two pictures while you look at the current
  one, but they now do it by filling the browser's cache, so a picture you come back to is not fetched again.
  For API users: `GET /api/medias/{media_id}/image` now sends an `ETag` and `Cache-Control: private,
  max-age=86400`, and answers `304` to a matching `If-None-Match`.

### Added

- **The two faces in the Face compare layout are evened out before you compare them** (issues #5674, #5675). Two
  photos of one person taken in different light look less alike than the person is, so each face is now shown
  through one adjustment over its whole picture, measured on the face's skin alone: small patches on the forehead,
  the bridge of the nose and the cheeks, placed from the eye, nose and mouth points, so the wall behind a person,
  white or black, and their hair, eyes and lips never count. **Exposure** and **Contrast** bring both faces' skin
  to the same brightness and contrast, and **White balance** moves each face's skin toward a typical skin colour,
  which takes a lamp's orange or shade's blue out; read from the skin, it also narrows the difference between two
  people's skin colour. A face without the points (an example picture, or one from an older dataset) is measured
  where a face crop's face usually sits. Every change is capped, so neither face is pushed far from how it was
  taken. When either face is a black-and-white photo, both
  are shown in greyscale, since a colour face beside a grey one looks more alike than it is. Each is a checkbox
  under **Even out the photos** at the foot of the What to compare strip, all ticked but **Both in greyscale**,
  which greys any pair; **Reference turned the same way** there turns off #5670's choice of reference. Hold `O` to
  see both faces as taken. The stored pictures are never changed, and nothing changes what the detector sees. The
  choices are saved in a new per-user `face_even_out` setting.
- **The reference face is one turned the same way as the face you are voting on** (issue #5670). In the Face
  compare layout, the reference was always the clearest face of your Good pile, so a face turned to show its left
  ear could be shown beside one turned to show its right. The app now reads which way each head is turned from its
  eye, nose and mouth points, and starts each face on a Good face turned like it, the clearest of those first;
  **Next** steps on to faces turned further away. A pinned reference still comes first. Faces from an older dataset
  without the points, and your example pictures, keep the order they had.
- **A checklist of what to compare between two faces** (issue #5643). Beside the Face compare layout, a narrow
  strip lists five things to compare, most telling first: marks (moles, scars, freckles), ears, nose, eyes and
  brows, then mouth, chin and face outline, the weakest evidence. Under them, a reminder not to weigh hair, beard,
  makeup or skin tone. The order follows the research on how face examiners compare: ears and marks tell the
  most, face shape and mouth the least. It is a prompt, not a form: nothing is ticked off or recorded. When the
  face you are voting on, or the reference beside it, is a hard view (turned, covered or small), the strip says
  so, so you know to expect a weaker comparison. For API users: `POST /api/medias/batch` now carries a face's
  `face_hard_view` verdict, and the new `GET /api/server-media-files/{filename}/face-hard-view` gives one for an
  example picture.
- **The reference face is shown the same size and in the same place as the face you are voting on, and the two
  zoom together** (issue #5647). In the Face compare layout, one face could fill its crop while the other sat small
  in a corner. The reference is now enlarged or shrunk, and moved, so its eyes sit where the candidate's do and
  its eyes-to-mouth distance is the same; it is not stretched or bent. Zooming or dragging either face moves both,
  so zooming in on one face's ear shows the other's; each still turns on its own, and **Next** keeps the zoom. It
  needs the eye and mouth points Face datasets now keep (#5644): a face from an older dataset, or a reference that
  is your example picture, is shown at its own size and zooms on its own, as before. Under **Wider** the photos
  are not levelled like the crops, so they are not matched either.
- **Click a part in the What to compare list to zoom both faces to it** (issue #5647). With the two faces matched,
  each row of the list is a button: **Nose** fills both panes with the two noses, **Ears** shows one ear and then
  the other, and a second click on a part zooms back out. The app finds each part from the face's eye, nose and
  mouth points. A part that either picture does not hold (an ear the crop cut off, or the far ear of a turned
  head) is greyed. Where the faces are not matched (an older dataset, an example picture as the reference, or
  **Wider**) the list is plain text, as before.
- **See the ears and hairline of both faces while comparing them** (issue #5645). In the Face compare layout,
  **Wider** shows the reference and the face you are voting on from the photos they were cut from, with twice as
  much around each as its crop has, so the ears and hairline, which a crop often cuts off, are in view. It is
  offered when the Image dataset with the photos is loaded. The photos are shown as taken, not levelled like the
  crops. A face whose photo can't be found, or a reference that is your example picture, stays as it is. Wider
  stays on until you turn it off or leave the page. Everywhere an image is shown, the zoom and rotate buttons and
  keys now keep what is in the middle of the view in the middle, so a part you have moved to look at stays on
  screen as you zoom or turn it.
- **Compare a face with a reference while you vote** (issue #5642). On a Face dataset with a detector selected,
  the panel you vote in now shows two faces: a **reference** face of the person on the left and the
  face you are voting on on the right, so you compare the two on screen instead of from memory. The reference is
  the example you made the detector from until you have voted, then your Good pile, clearest face first and hard
  views last. **Next** (or the new `R` key) steps to another reference without moving the face you are on, and
  **Pin** keeps one as the starting reference until you unpin it or leave the page. Each face has its own rotate
  and zoom controls. **Compare**, under the face, turns the layout off; the choice is saved in a new per-user
  `face_compare` setting, on by default. The faces are never overlaid on each other. For API users: `GET
  /api/server-media-files/{filename}/image` serves an example picture at full size.

### Fixed

- **The app keeps working when your saved settings fail to load** (issue #5658). When the app could not fetch your
  settings, every screen that reads them hit an error: Browse could stay on "Loading map…" for good, and thumbnail
  sizes, panel widths and the other per-media-type preferences stopped working. They now show their defaults until
  your settings load. If settings that had loaded fail to load again, the app keeps using the ones it has. A
  per-media-type preference you change while no settings have loaded is not saved: saving it then would have erased
  that preference for every other media type.
- **More screens keep working when a request fails** (issue #5661). The fault behind #5658 was in six more places.
  If the media list could not be fetched, every view that shows it hit an error; they now show an empty grid. The
  Export dialog worked only while all three of its requests succeeded. Now a failed exporter list still leaves the
  Clipboard tab, failed labels show an empty preview, and a missing dataset name is left out of the default
  filename. The Import Settings, Export Settings and Import Labels dialogs now show their "Failed to load …" message
  when their list cannot be fetched. Before, that message never appeared.

## 2026-11-10

### Changed

- **The detector Stats window's Import section reads as words too** (issue #5620). A detector made from imported
  labels (**New Detector › Trained**) listed its importer and fields as recorded: `Importer: server_json_file`,
  `Filepath: /data/labels/cats.json`. It now uses the import form's own names and labels, as the dataset window does
  (#5617): `Importer: Server JSON File`, `Server path: /data/labels/cats.json`, and a checkbox as `Yes` / `No`.
  Hovering a row shows the field's description.

- **The face ball's floors are read beside the face pipeline config in use** (issue #5621). `face_ball.json`
  used to be read from the models folder's `imagekit` directory whatever config `IMAGEKIT_FACE_CONFIG` named, so
  a server pointed at a pack elsewhere had no calibrated face search line and no people. It is now read beside
  that config (the same file in the models folder's `imagekit` directory when the variable is unset), and
  `scripts/data/fit_face_ball.py` writes there by default: a pack directory carries its floors with it. A
  deployment that names a config outside its `imagekit` directory moves (or links) its `face_ball.json` beside
  that config. The user-docs screenshot harness, which runs its app on a pinned buffalo_s pack of its own, now
  writes the shipped buffalo_s entry beside that pack, so its face shots show the deployed cut.

- **Rebuild Map only when there is something to rebuild** (issue #5615). The Browse map's top-left **Rebuild Map**
  button used to be there on every map, including one freshly built from exactly the items it shows, where a
  rebuild could only reshuffle it. It now appears once items have been verified away on a map opened from Tune,
  which takes them off the map but leaves the rest in the slots they had among them, and goes away again when the
  rebuilt map lands. A whole dataset's map never shows it: its layout is re-fit on its own whenever the dataset's
  items change.

## 2026-11-06

### Changed

- **The face search line is calibrated per face embedder** (issue #5497). The face crops' line from two photos
  at a balance of 1 or more (the cosine floor around a person's photos) used one embedder's numbers whatever
  embedder made the faces. Each face embedder now has its own, fitted from a labelled face set by
  `scripts/data/fit_face_ball.py` and kept in `face_ball.json` beside the face models. A Face dataset from an
  embedder without them keeps the line from before the floor, and a warning says the face search line is not
  calibrated for that embedder. Nothing changes on the GRID's default face models (buffalo_s), whose numbers
  are the ones that shipped.

- **Find Results lists its hits in a grid like the Dashboard's** (issue #5584). Click a column heading to sort by it
  (Score, highest first, to start), click it again to turn the order round, drag a heading onto another to reorder
  the columns, and drag the line between two to resize them; the order is kept across sessions. The **Columns**
  checkboxes still decide which columns there are, and the export follows the order on screen, so a run can be sent
  sorted by name, score, filename or any metadata column. **Sort by** is gone: **Similarity** is now a column, each
  item's place in the dataset's one-dimensional map, ticked on when wanted and sorted like any other. The thumbnail
  size buttons sit at the end of the Columns row. The summary names the detectors that ran rather than counting them
  (past three, the count, with every name on hover), its labels read as the form labels do (`Media type:`,
  `Detectors:`), and the note under a moved Threshold says plainly what the list shows.

- **The domain-shift warning is shorter and says what to click** (issue #5545). Under its line, the warning used
  to read `Mammal detector learned from Caltech-256 (S) (45 of its 45 labelled examples are there). Check its calls
  on Caltech-101 (M) by hand before relying on them.` It now quotes every name, gives the count as one word (none
  when every example is there, else `mostly` or `partly`), and points at a button you can see: `"Mammal detector"
  learned from "Caltech-256 (S)". Tune it to check its calls on "Caltech-101 (M)".` On Tune it points at the
  Autopilot tab, and in Find Results at **Browse** or Tune.

- **Toasty has a hint at every Autopilot step, and speaks as Autopilot** (issue #5538). The Spot Check step used
  to show no hint, so a user following Toasty through a training run lost him just before Done. It now has one:
  "I'm double-checking your detector now. Keep clicking." Every Autopilot hint is in the first person too, "I'm
  looking for Goods now" rather than "Autopilot is looking for Goods now", and "I picked this for you" rather
  than "Autopilot picked this for you".

- **A disabled button says on hover what would enable it** (issue #5533). Add Dataset's Import button used to
  sit greyed out with no hint of what was missing, which was hard to spot with Advanced open. Hovering it now
  names the first step still owed: `Select a demo dataset from the list`, `Folder to import is required`, `Tick at
  least one kind of media to import`. The same holds across the app: Combine, Copy, Export, Search, the thumbnail
  size buttons, the Dashboard's toolbar while a dataset or detector loads, and the rest. A button whose own label
  already reads `Importing…` or `Loading…` keeps saying that.

- **The Save as Default offer says what would change** (issue #5535). The notification that follows an import used to
  say only which kinds of setting it would save ("your embedder and clipper picks"). It now lists each setting that
  differs from the default saved now, with its new value: `Embedder: DINOv3, Merge near-duplicates: on`. Settings that
  match are left out, and a list longer than four ends in "…" with a count of the rest. See
  [Save as default](docs/user/USER_GUIDE.md#save-as-default).

- **The dataset Stats window reads as words, not as the import's recipe** (issue #5617). The Creation section used
  to print each import setting as stored: `Source specs` as JSON, `Dig archives: false`, the importer as
  `server_folder`. It now uses the import form's own labels and values: `Include media: Images → Faces`,
  `Include archives' contents: No`, `Importer: Folder`, and the embedder by its picker name (`SigLIP 2 (general
  images)`, not `Siglip2`). A Media type row that repeated the Type row is gone, and so is an Include media row
  for a dataset of its own type alone. In both Stats windows, dataset and detector, a stat with no value says `None`
  instead of `-` (an untrained detector's Last trained says `Never`), and the detector's embedder is named the same
  way.

### Added

- **People: a Face dataset's people, and who appears with whom** (issue #5590). A new view, opened from a Face
  dataset's **⋯** menu (**People**) or its Browse toolbar, shows the dataset's faces merged into people at the cut Find
  uses. The left pane lists everyone, the most faces first, with a minimum-face filter and an **Unplaced** row for the
  faces that matched no one; the middle shows a person's faces, one large with its details; the right lists who shares
  a photo with them and, for the one picked, the photos the two share, every face outlined by whose it is (the person,
  the one they appear with, anyone else). A photo opens large in Show in photo with the same outlines. The first
  opening finds the people with progress on the dataset's row; **Rebuild people** finds them again. The photos need
  the Image dataset the import made, which the view offers to load; a face embedder with no calibrated cut shows a
  message instead of people.

- **Detector sharing, behind the `detector_sharing_source` setting** (issue #5577). A server whose admin names a
  sharing source in `detector_sharing_source` can share detectors through it: share one of yours with people or
  groups, or publicly, and every change to its labels reaches them; receive a detector shared with you as a
  read-only copy, and check it for updates; fork any detector you can see into an editable copy of your own. A
  received detector warns, and changes nothing, when someone other than its owner has written to it, until you
  choose to take those changes or skip them. This release adds the API (`GET /api/detectors/sharing`,
  `/api/detectors/sharing/received`, `/receive`, `/search-recipients`, and `/share`, `/refresh`, `/fork` and
  `/sharing` under `/api/detectors/registry/{detector_id}`; see `docs/api/detectors.md`, "Detector sharing"); the
  Dashboard's sharing controls follow. With the setting at its default, `null`, nothing changes.

- **The Dashboard and Train show detector sharing** (issue #5578). A received detector carries a **Received** badge
  in its tab (who it came from, when it was last checked, and whether anyone but its owner has written to it), and
  is read-only: no rename, no Import Labels, and in Train its Good and Bad buttons are off with **Read-only: fork
  to edit** and a **Fork** beside them. Its ⋯ menu offers **Check for updates**, which asks before taking votes
  someone other than the owner wrote (**Import anyway**, **Skip foreign records** or **Cancel**), and **Fork**, which
  makes an editable copy in Drafts. A detector you share carries a **Shared** badge, and a **Remote sync failed**
  link when its last save did not reach the shared copy. With sharing on, every detector of yours offers **Share…**
  and **Fork**. A detector whose sharing source is no longer in use here says so, and its sharing actions are off.

- **Share a detector, and add the ones shared with you** (issue #5579). **Share…** on a detector of yours opens a
  dialog of who it is shared with: add a person or group (picked from the sharing service's suggestions as you type,
  where the service can search, or typed as the service names them), remove one, or make it **Public**. Each change
  lands at once, and the first one shares the detector, replacing any auto-export it had (the dialog says so first).
  **Stop Sharing** archives the shared copy; your detector keeps its labels. With sharing on, the Detectors card's
  header has a **Received…** button listing the detectors other people share with you (owner, type, labels, last
  update, and whether it came to you directly, by group or publicly); **Add** makes one a read-only detector of
  yours, selected in Drafts, after asking first if anyone but its owner has written to it.

- **A how-to for detector sharing** (issue #5580). [Share a detector, receive one, fork
  one](docs/user/howto/share-a-detector.md) walks through sharing a detector and managing who has it, adding one
  shared with you, what the warning about changes not made by the owner means and what each of its choices does,
  forking, a failed save to the shared copy, and the note a detector carries when its sharing service is no longer in
  use here.

- **Find Results has an AutoFind tab** (issue #5584). Beside the Clipboard and exporter tabs, **AutoFind** sends the
  run through the results exporter set up on the Settings **AutoFind** tab, exactly as a finished run does, so that
  setup can be tried without importing another dataset. The tab shows, read-only, which exporter will run, with what
  settings, and how many results it sends; a paused auto-export (**Export results when AutoFind finishes** off) still
  sends from here. `POST /api/autofind/runs/{run_id}/export` is the call behind it.

- **The training-domain warning holds on the dataset an imported detector's labels were pulled into** (issue
  #5572). Creating a detector from a shared labels file while a dataset is open copies the labelled items into
  that dataset, and the warning used to take that dataset for the one the detector was trained on and stay quiet.
  It now compares that dataset against the summary that came with the labels, until your own votes there outnumber
  the imported ones. Training or tuning on a dataset that holds only a few of a detector's labels also no longer
  makes it the detector's training dataset, which silenced the warning everywhere afterwards.

- **A detector shared as a labels file keeps its training-domain warning** (issue #5571). Exporting a detector's
  labels to a Server JSON File now writes the summary of the dataset it was trained on beside them, and a detector
  created from that file (New detector › Trained), or a detector the labels are imported into, keeps it. So the
  receiving VTSearch warns when its data looks unlike the training data, as a handed-over detector file already
  did. Only on the same embedder: on another, the warning is skipped and says why. A detector that already learned
  from a dataset of its own keeps its own summary.

- **The training-domain warning travels with a shared detector** (issue #5567). A detector now carries a summary of
  the dataset it was trained on: 128 of that dataset's items, named by where they came from, plus scores to compare
  against. Given to someone whose VTSearch never had that dataset, it can still warn when their data looks unlike
  what it was trained on, in Tune, in Find Results and in AutoFind runs. The summary is recorded the next time the
  detector is trained or tuned on its own dataset. The first check on the new machine fetches the 128 items, and
  skips the warning, saying why, if any of them cannot be fetched.

- **Autopilot counts your votes** (issue #5539). The top of the Autopilot panel, folded or open, now reads how many
  votes you have cast on this dataset. No step can say how many are left, since nobody knows how many a detector
  will need, so the count's tooltip, and Toasty while Autopilot sharpens the detector, say how many it tends to
  take: most detectors are trained within 50 votes, and Autopilot never asks for more than 200.

- **Find Results shows what the other notches of the Threshold would have returned** (issue #5540). The dialog's
  controls now run left to right in the order each acts on the list: the **Threshold**, then **Good** / **Bad** /
  **Both**, then **Sort by**. The Threshold's three radios start on the notch the run was cut at; pick another and
  the list, its Good and Bad counts, **Browse** and **Export** all split the run's scores where that notch draws the
  line. Nothing is retrained, and no detector's own Threshold changes. An export from another notch sends that
  notch's cut as the detector's `threshold`. The radios are frozen when no notch would list anything different,
  for example a detector with too few labels for its line to move.

### Fixed

- **A malformed manifest imports what it can and says what it couldn't** (issue #5561). In a **Manifest** text file
  (one path per line), a single line too long to be a filename, or a single byte that isn't UTF-8, used to fail the
  whole import, while a stray CSV header row or the tail of a quoted value that held a line break was dropped without
  a word. Now every line is judged on its own: the import goes ahead on the lines that name media, and a warning toast
  lists each skipped line with its number and reason. A CSV row is read for its path column (the one a header row
  names `path`, `filepath`, `image`, …, else the first); its other columns are ignored, and the toast says so. When no
  line names a file, the error lists the first lines that were skipped. A listed folder that holds symlinks back up its
  own tree is now walked once, where two such links used to hang the import.
- **The Synthetic World Map demos no longer read "Needs Download"** (issue #5546). Both demos make their media on
  your machine and download nothing, yet Add Dataset › Demo's Readiness column called them **Needs Download** until
  they had been loaded once, beside a description saying "no download". They now read **Needs setup**, which is all
  that is left. The Ready and Needs setup hover text no longer says "already downloaded", which was never true of
  these two.
- **A failed AutoFind export is reported once per run** (issue #5543). Coming back from Browse to the Find
  Results dialog showed the run's failed export again ("Sending the results via Webhook (HTTP POST) failed: Webhook
  URL is required."), as if the export had been tried again. It hadn't: the line repeats what happened when the run
  finished, and reopening the dialog sends nothing. The dialog now shows the failure the first time it opens a run
  and leaves it out after that. Each new run still reports its own failure. A successful export still shows every
  time, with its **Open** button.
- **The demo catalogue's Readiness column is no longer hidden off the right edge** (issue #5534). In Add Dataset ›
  Demo, one long description could widen the table past the dialog, which clipped the whole Readiness column
  with no scrollbar to show it was there. All that was left on screen was a green tint on ready demos' names,
  which nothing explained. Description now takes the room the other columns leave and ends in "…" (hover for
  the full text), so Readiness always shows. Each badge also explains itself on hover. The green tint is
  gone, and the dialog is wider (900px, the width already used for the same table in New Detector). The first
  drag of a column divider in any resizable table also no longer clips the longest cell of a column sized
  exactly to its content.
- **The words beside a (?) have a tooltip of their own** (issue #5536). Threshold, five Settings headings
  (Results Exporter, Import Defaults, Browse Map, HuggingFace, Server) and Add Dataset's list-file line showed an explanation only on their (?):
  pointing at the word itself showed nothing. Each now shows a short tooltip on the word, with the long version
  still on the (?). Hovering a (?) inside a label that already had a tooltip no longer shows both at once.
- **The Synthetic World Map demos load all 1,296 items, not 108** (issue #5515). Each demo makes 12 items per city,
  but every item in a city got the same tile or tone, byte for byte, so the import merged them as duplicates and
  kept one item per city. That left nothing for the finest signpost tier, the cities, to cluster. Each item's tile
  or tone now differs from its neighbours by one level in a few pixels or samples, which no one can see or hear,
  so every item survives the import. A copy of either demo cached before this fix still holds the old media and
  still loads 108 items; delete `data/embeddings/synthetic_world_image.pkl` or `synthetic_world_audio.pkl` to
  rebuild it.
- **A Toasty hint dragged off the Dashboard's centre column stays in view** (issue #5531). The Dashboard is a
  centred column with blank space on either side, and the column cut off anything that crossed its edge, so a
  hint dragged into that space was clipped and then vanished. The hint now shows wherever you drag it in the
  window.

## 2026-11-03

### Changed

- **Tune's verdict reads as a form, and every likely range as centre ± spread** (issue #5503). At Done the verdict
  put its numbers inside a sentence ("the line keeps the top 76: likely 91–100% of them are right, with nearly all
  of them found (82–94% of all the matches)"), which was hard to read. It now lays them out one to a row:
  **Line Keeps** 76, **Fraction Correct** 96 ± 5%, **Fraction Found** 88 ± 6%. Every likely range in the app (the
  Tune result pane, the balance control's check line, the Dashboard's kept verdicts, and F-beta) now reads the same
  way, as its centre ± how far it reaches either way, in whole percents, rather than as its two ends.

- **Autopilot's last step is Done** (issue #5499). Labeling on after **Done!** used to move the panel to a seventh
  step, **Keep Improving.**, whose light showed the lowest of the Smart, Stable and Span lights. After a Done that the
  expected F-beta or the 200-vote cap said, with a light short of green, it could stay red for the rest of the
  session, as if something were still owed. Now **Done!** stays the current step, with its green check, however long
  you label on; when a later vote moves a light off green, its line reads **Detector trained**. Toasty's hand-off no
  longer says to "keep clicking to sharpen it", which never said when to stop: it says you can keep voting, but you
  don't need to.

- **Autopilot can say Done for a target with fewer than 5 Goods** (issue #5477). The Smart and Stable lights
  stayed red until a detector held 5 Goods, so a target with only 3 or 4 to find, as most single people on a Face
  dataset are, was never told Done: 81-87% of FHIBE sessions ran to the end without it. Now, once 16 picks in a row
  past the opening (Refine Boundary, Explore Diversity or a spot check) were not Good, the two lights judge the
  detector on the Goods it has. Measured on FHIBE faces, 13-19% of sessions told Done becomes ~100%, at about vote
  42-54 instead of ~130, with the same F-beta at Done (within 0.003); on COCO photos Done comes about 3 votes
  sooner at 0.001-0.004 lower F-beta
  ([report](docs/experiments/2026-10-30-min-goods-5477/REPORT.md)).

- **Find Results is laid out by what each control does** (issue #5464). What changes the list sits above it:
  Good / Bad / Both, a new **Sort by** Score or **Similarity** (look-alikes side by side, by a 1-D UMAP of the whole
  dataset that is now fit and saved with its Browse map), and the same **Columns** checkboxes the Export dialog has,
  which decide what the list shows, what is copied and what is exported. The list can show a **Thumbnail** of each
  item, sized by its own smaller / bigger buttons and loaded as you scroll. **Browse** sits under the list; the
  destinations are tabs, **Clipboard** first and opening by default, in place of the unlabelled exporter pulldown;
  and the footer is **Close**, **Export** and **Export and Close**. The Media Type in its summary carries its
  icon, as on the Dashboard.

- **Autopilot skips its Explore Diversity step by default** (issue #5473). The **Goal diversity** setting
  (`autopilot_goal_diversity`) now defaults to 0, which skips the step: Done waits on the Smart and Stable lights
  (or the expected F-beta level) alone, and the Autopilot panel leaves the step out. Measured on FHIBE faces and COCO
  Better, sessions are told to stop about 20 votes sooner, with the same F-beta at the stop on faces and 0.004 to
  0.012 less on COCO ([report](docs/experiments/2026-10-30-skip-diversity-5473/REPORT.md)). How much the step is
  worth depends on the embedder and the data, so any positive goal turns it back on (40 was the old default).

- **Server log lines carry the new module names** (issue #5398). The loose top-level modules of `vtsearch/` moved
  into `runtime/`, `cli/`, `openapi/` and `settings/`, and each logs under its module's name, so a filter or alert
  keyed on a logger name needs the new one: the slow-request and request-phase lines that came from `vtsearch.hooks`
  now come from `vtsearch.runtime.request_hooks`, and `vtsearch.autofind`, `vtsearch.import_hooks`,
  `vtsearch.diagnose` and `vtsearch.settings_store` are `vtsearch.runtime.autofind`, `vtsearch.runtime.import_hooks`,
  `vtsearch.runtime.diagnose` and `vtsearch.settings.store`. The cuML fallback warning moved from
  `vtscore.gpu_backends` to `vtscore.config.gpu_backends`. Nothing else an operator sees changes.
- **Toasty's hints are bigger, and you can drag them out of the way** (issue #5462). Toasty stands a little larger
  beside every hint. Drag him or his speech bubble to move the hint; the next hint appears in its usual spot. Point at
  Toasty and he changes his face. On the dataset a detector was trained on he now looks surprised rather than happy,
  and the Browse map's first hint reads "Drag to pan or wheel to zoom."
- **The helper scripts moved into folders by purpose** (issue #5408). `scripts/install.sh` stays where it was; the
  other scripts that were loose in `scripts/` now live in `scripts/gates/` (the `run-tests.sh` checks),
  `scripts/release/` (release and publishing), `scripts/install/` (model downloads and Docker image setup) and
  `scripts/data/` (dataset builders and the face CLIs). A deployment that calls one by its old path needs the new
  one: `scripts/install/download_models.sh`, `scripts/install/cache_gated_models.sh` and
  `scripts/data/link-demo-cache.sh`. The old paths were not kept.
- **A multi-dataset import's names no longer carry a badge** (issue #5461). Each dataset one import produced showed
  a badge with its kind of media after its name, so a face dataset read "Photos – Face", then **Face**, then
  **Face** again in the Type column. The badge is gone; hover the name to see the datasets it was imported with.

### Added

- **The domain warning reaches Find and AutoFind** (issue #5501). Tune's warning that a dataset looks unlike the one a
  detector was trained on ("68% of this dataset looks atypical vs photos: likely domain shift") now runs for every
  detector of a Find or AutoFind: the Find Results dialog shows it under its summary, an AutoFind's finished notice
  turns to a warning naming the detector, and the exported results carry the figure, which the email exporter prints
  under each detector and flags in its subject. The training dataset no longer has to be loaded: a detector remembers
  the dataset it was trained or tuned on, and the check reads that dataset from disk, so a run after a restart or an
  AutoFind on a fresh import still warns. See [Trust a detector](docs/user/howto/trust-a-detector.md).

- **Tune's test looks like every other Autopilot, and a slip can be put right** (issue #5502). The test's picks
  come one at a time in the ordinary centre panel, as in Train: the line saying which band the picks are drawn
  from, the round's dots and the arrow-key line are gone, and the image tools and the Metadata tray are there. The
  phase lights on the left still say how far the test has got. `↓` now walks back through every pick voted, from
  any round and from the verdict at Done, with its vote lit, and voting it again corrects it; before, a round's
  last vote sealed the round, so a slip on it could not be undone. The verdict follows the correction.

- **Usage metrics** (issue #5475). The app now records which features people use, so whoever runs a server can see
  whether anyone opens Browse, which exporters and importers they pick, and which display options and settings they ever
  change. Each event (a view opened, a dataset imported, results exported, a setting changed, a tagged control clicked)
  becomes one line in `data/metrics/events-YYYY-MM.jsonl`, under the user who did it; nothing leaves the server. Set
  `"enable_metrics": false` in `data/settings.json` to stop recording. A deployment that builds its own frontend can
  send the events elsewhere by supplying its own `METRICS_PROVIDER`. The line format and every event are listed in
  [DEPLOYMENT.md](docs/DEPLOYMENT.md#usage-metrics).

- **An import alert can say what the import left out** (issue #5449). The event a server's
  `--on-dataset-imported` functions receive now carries how many items the import brought in (`n_imported`) and the
  items it dropped because they could not be read (`n_dropped`, and `dropped`: each item's name, grouped by
  reason), so an alert email can tell you which files to look into. The
  [extension guide](docs/EXTENDING.md#dataset-import-hooks) shows a mailer that lists them.

- **New Detector's Pick from Dataset grid is usable on a large Face dataset** (issue #5465). The faces come in
  similarity order, so one person's crops sit together: a 1-D UMAP of the face vectors, fit when a Face dataset is
  built and kept beside it (a Face dataset built earlier is ordered the first time its grid opens). A search box keeps
  the items whose name holds every word typed, so a photo's name finds all the faces cropped from it. The grid has the
  same smaller/bigger thumbnail buttons as every other grid, remembered per media type. Its scrollbar is sized for the
  whole dataset from the start, and a jump down the list loads only the thumbnails where it lands rather than every
  row it passed. Face crops now carry a small precomputed thumbnail, so a tile no longer decodes and resizes its crop
  on request; a Face dataset built before this gets its thumbnails on its next save.

- **`--max-results N` writes a streamed run's best hits, sorted** (issue #5279). A `--stream-results` run writes each
  chunk's hits as it scores them, so its output is ordered by chunk and had to be sorted afterwards. With
  `--max-results N` the run keeps each detector's N highest-scoring hits as it goes and writes them sorted by score,
  highest first, once the last chunk is scored. Memory stays at N hits per detector however large the source. The
  NDJSON `_meta` line records `max_results`, `--keep-negatives` lets the below-threshold items fill the places the
  hits leave, and it works with `--as-labelset` and every streaming exporter. A pipeline file sets it as
  `max_results:`. It cannot be combined with `--resume`. See
  [`docs/CLI.md`](docs/CLI.md#large-datasets-chunking-and-streaming).

### Fixed

- **The Synthetic World Map demos import under any embedder** (issue #5508). Both demos (image and audio) ship
  synthetic vectors at a fixed width: 768 for image, SigLIP's, and 512 for audio, CLAP's. Picking any embedder of
  another width, such as `sift_vlad` or `clip` for image or `ast` for audio, made the import fail once it was
  running, with a "vector is 768-dimensional but 8192 was expected" error. The vectors are now made at the picked
  embedder's width. They are still synthetic, so a text query against them means nothing, whichever embedder is picked.

- **Importing a demo dataset shows that it started, and works from the Label view** (issue #5498). Add Dataset's
  Demo picker used to close at the click and leave the import request to the Dashboard. Nothing appeared until the
  server answered, so a slow answer looked like an import that had not started and invited a second, duplicate one.
  Opened from the top bar on the Label view, where the Dashboard isn't open, the import was lost outright. Like
  every other picker, the Demo picker now sends the request itself: Import reads "Importing…" and is disabled until
  the server accepts it, a refusal is shown in the dialog, and the dialog closes once the import's row is on its way.

- **Find Results' selected buttons are readable** (issue #5500). The selected Good / Bad / Both and Sort
  by buttons drew grey text on their blue (or, in High Visibility, yellow) fill, too faint to read in any theme; the
  selected click / hover focus button in the view toolbar had the same grey icon. They now use the same dark or light
  text as every other selected toggle.

- **Export labels from a Dashboard row fills in that row's detector** (issue #5494). An exporter field that uses
  `{detector_name}` or `{detector_id}` (a file path, a URL, an email subject) took the detector the top bar had
  active, not the row whose ⋯ menu you opened: it came out blank for a detector you had just imported and not yet
  loaded, and with several detectors loaded it named whichever was loaded last. It now names the row's detector,
  loaded or not.

- **An import's progress counts its items, not out of 1000** (issue #5492). While an import ran more than one
  embedder (Step 3 of 4, Analyzing files), and through the whole of Step 4, the count beside the progress bar was out
  of a fixed 1000 that meant nothing: twenty images into a 50-image dataset it read `133/1000 SigLIP...`. It now
  counts what that pass is working through, the images embedded so far out of the images being embedded
  (`20/50 SigLIP...`), starting again for each embedder, and in Step 4 whatever each step there counts. The bar still
  fills once across the whole import.

- **Find Results lists its hits on a laptop screen again.** The dialog's list took whatever height the rest of the
  dialog left over, and on a laptop screen a crowded dialog (a note about the run, an auto-export line, an exporter
  with several fields) left none: the summary said there were hundreds of Good results while the list under it was
  zero pixels tall, and so was the progress bar Browse shows in its place while it builds the map. The list now keeps
  room for a few rows and the dialog scrolls for the rest.

- **A dataset with an item one embedder could not read can be browsed again** (issue #3798). An import that runs
  two embedders, or one embedder over vectors the importer shipped, kept an item one of them could not read as
  long as the other gave it a vector, so the dataset was saved with a hole in one of its spaces, and Browse, sort
  and Train failed on it with `has no embedding for embedder`, on every load. Such an item is now dropped at import
  like any unreadable one, and a dataset already saved with one is repaired the next time it loads: the item is
  removed, the dataset is saved without it, and a warning names it.
- **Dropped items stay listed after the toast is gone** (issue #3798). The items an import drops (and any a load
  repairs away) are kept with the dataset: its Dashboard row shows **N dropped**, which opens the Stats window, and
  its new **Dropped items** row lists each one with its reason, with **Copy** to take the list elsewhere.

- **A failed AutoFind export names its exporter and says where to fix it** (issue #5463). The toast and the Find
  Results dialog said an export "via webhook" (or `email_smtp`, `server_json_file`) failed, by the exporter's
  internal name. They now name it as the exporter picker does, **Webhook (HTTP POST)** say, and end with "Check the
  exporter in Settings › AutoFind.", the tab where it is set up or paused. A successful export names it the same way.
  `auto_export` in the API carries the new `exporter_display_name`.

- **Send by Email shows which hits are Good and which are Bad** (issue #5382). A Find Results export of **Both**
  emailed the Good and Bad rows as one list with nothing to tell them apart, and so did a `--stream-results
  --keep-negatives` run. Each row now carries its label: a `[good]` / `[bad]` tag in the plain text and a Label
  column in the HTML table. An export of one side looks as it did, except that a detector with nothing to send now
  says "No hits." where it said "No positive hits found.", which was wrong for a **Bad** export.

## 2026-10-28

### Changed

- **The GPU Docker image runs the face models on the GPU** (issue #5363). `docker/Dockerfile.gpu` now installs
  `onnxruntime-gpu` 1.26.0 in place of the CPU `onnxruntime`, as a CUDA `scripts/install.sh` already did, so
  Face's detector and embedder use the GPU there, with the same vectors as on the CPU (cosine at least 0.999999
  per face in #5332's comparison), so face datasets built before need no re-import. 1.26.0 is the newest
  `onnxruntime-gpu` built for CUDA 12; later releases need CUDA 13, which this image does not have. See
  [Face models](docs/DEPLOYMENT.md#face-models).

- **Save as Default remembers Multi-Dataset and the two ingest toggles, after a demo import too** (issue #5355).
  The **Save as Default** offer that follows an import now also saves **Build Browse map now**, **Merge
  near-duplicates** and, after a Multi-Dataset import, **Multi-Dataset** with the kinds it made, so the next import
  of that kind of media (an Image demo and its Faces, say) opens the same way. It is now offered after a demo import
  and after a Multi-Dataset import, where it used to be skipped, and the demo catalogue starts from a saved embedder
  and clipper as the other importers do. Settings › Import has both toggles for each media type, and shows a saved
  Multi-Dataset default with a **Clear** button. See
  [Save as default](docs/user/USER_GUIDE.md#save-as-default).

- **The LabBench image carries every LabBench media type unless told otherwise** (issue #5339). `docker build -f
  docker/Dockerfile.labbench .` with no `MEDIA_TYPE` used to build the image-only (SigLIP) image. It now builds one
  image for image and audio together: both types' slim dependencies installed, and both default embedders' weights
  (SigLIP, CLAP General) baked in. That image is not locked to a media type, so Add Dataset and New Detector offer
  image and audio, and the types it does not install (video, text, document) are hidden. Each type's embedder
  stays locked to its baked one. `--build-arg MEDIA_TYPE=image` or `=audio` still builds the one-type, locked
  image, and both LabBench compose files pass it, so they build what they did before. Give the all-types image its
  own data volume, as each LabBench variant needs. See [SETUP.md](docs/SETUP.md#labbench-slim-image-or-audio).

- **A resumed `--resume` run over a folder no longer re-reads the files it already did** (issue #5314). To reach
  where it stopped, a resumed `server_folder` run now checks each chunk it already wrote by its files' paths, sizes
  and modification times, without opening them, where it used to hash and thumbnail every one again, which on a
  run interrupted near its end could cost most of the original runtime. An archive's members are checked by the
  archive's own size and time. A checkpoint left by an earlier version cannot be resumed; delete it to start over.
  See [`docs/CLI.md`](docs/CLI.md#large-datasets-chunking-and-streaming).

- **Dialogs are the browser's own** (issue #5297). Every dialog is now a native modal dialog. What a keyboard or
  screen-reader user notices: a notification that pops up while a dialog is open can be reached with Tab, where
  before only the mouse could get at it; the page behind a dialog is hidden from screen readers; and Tab past a
  dialog's last control moves to the browser's toolbar, then back to the dialog's first control, instead of
  wrapping straight round. The ☰ menu button no longer shows through a dialog's dimmed backdrop.

- **The server-file importers ask for a Server path** (issue #5254). **Server JSON File** and **Server CSV File**
  under Import Labels (and New Detector › Trained), and **Server JSON File** under Import Settings, labelled their
  field **Path or URL**, but they only ever read a file on the server; a web address was never fetched. The field
  now reads **Server path**.

### Added

- **New Detector warns about a hard starting face** (issue #5372). When every face you picked on the **Face**
  tab is a hard view (turned, covered or small), a note under the faces says that a search from it may miss the
  person and that a clearer photo will help. It never blocks **Create**, and one clear face clears it. The verdict
  is the face's Face Quality under 14. That cut was read on the GRID's default face models (buffalo_s), so a
  server with other face models shows no warning. The study is in
  [`docs/experiments/2026-10-28-face-quality-5372/`](docs/experiments/2026-10-28-face-quality-5372/REPORT.md).

- **Toasty shows you round the Browse map** (issue #5360). Every Browse map, however you opened it, now has a
  hint, one at a time. It starts with how to move around (drag to pan, double-click to zoom), then the
  thumbnail-size buttons, right-clicking a tile to see everything in it, clicking a tile to select its items, and,
  on a map opened from Tune, **Verified Bad**. Each one stays up until the first time you use what it shows, on any
  visit, and then the next takes over. A new per-user setting, `used_features`, remembers what you have tried.
  Settings' **Show All** clears it along with the hints you hid, so the walk-through starts again.

- **A label importer names the detector it creates** (issue #5342). On New Detector › Trained, the **Detector
  name** box now fills in as the importer's form is filled, with the name the importer suggests (numbered past
  any detector that already has it), until you type your own. The built-in importers suggest what a blank box
  already resolved to: the uploaded file's name, else "*Importer* detector". A plugin can suggest something better
  through `default_detector_name()`, e.g. a saved query's title instead of its id; see
  [`docs/EXTENDING-plugins.md`](docs/EXTENDING-plugins.md#naming-the-created-detector).

- **A first AutoFind detector asks where its results go** (issue #5344). Moving your first detector to AutoFind,
  from the Dashboard's ⋯ menu or the Tune verdict, now asks how to handle its results when no AutoFind exporter is
  set. **Set up AutoFind…** opens Settings on the AutoFind tab. **Import settings…** opens it with the settings
  importer up, for a new server you haven't brought your settings to; the detector you just moved stays on AutoFind
  whatever the imported file lists. **Not now** keeps the results in the app. Picking None on purpose means the
  question comes back only after you empty the AutoFind tab.

- **A detector made from imported labels says how it was imported** (issue #5334). A detector created by New
  Detector › Trained, or by the CLI's `--import-labels-into … --create-detector`, keeps the label importer that
  created it, the fields that importer ran with (never a password or an uploaded file) and when. Its **Stats**
  window shows them in a new **Import** section, and `GET /api/detectors/registry/<id>/stats` returns them as
  `imported`. Detectors created before this change, or any other way, have none.

- **`--resume` continues an interrupted `--stream-results` run** (issue #5280). A streamed run over a very large
  source can take hours; with `--resume` it writes its output in place and records a checkpoint beside it after
  every chunk, and running the same command again after a preemption, an OOM kill or Ctrl-C continues after the
  last chunk written, appending without repeating or dropping one. A checkpoint from a different run (source, chunk
  size, detector labels, settings, exporter fields), or a source that changed in the part already done, is
  refused with a message naming what changed. Works with `server_json_file` and `server_csv_file`; a pipeline file
  sets it as `resume:`. See [`docs/CLI.md`](docs/CLI.md#large-datasets-chunking-and-streaming).

- **Faces come from a pluggable face backend, and Face is on only where its models are** (issues #5318, #5320).
  The new `imagekit` package (see [`imagekit/README.md`](imagekit/README.md)) detects, aligns and embeds faces
  through one `FacePipeline` interface with swappable providers: `oss` runs open SCRFD and ArcFace/MagFace ONNX
  weights on ONNX Runtime, and `ext` wraps an external backend module behind the same interface. The `image2face`
  converter hands each photo to the server's provider, which detects and embeds every face in one pass; each crop
  arrives with its vector already filed under the `face` embedder, plus its quality and embedding-space tag in its
  metadata, and the embedder refuses to mix two providers' spaces in one dataset. **The app downloads no face
  models**: put a pipeline config at `data/models/imagekit/face.json` (under the models folder), or point `IMAGEKIT_FACE_CONFIG` at
  one, and Face turns on, with no restart. Without one, Face is left out of every picker, an import that asks for
  faces anyway fails naming what is missing, and the startup log says which
  ([`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md#face-models)). `IMAGEKIT_FACE_PROVIDER` picks the backend. Two CLIs,
  `scripts/data/detect_faces.py` and `scripts/data/process_faces.py`, run the same pipeline over a folder. `onnxruntime` is
  now a runtime dependency.

- **`--override-clipper` scores every detector at a granularity you choose** (issue #5282). A detector re-clips the
  dataset to the clipper it was trained on; `--override-clipper NAME`, with `--override-clipper-param KEY=VALUE` for
  its parameters, scores at another one instead, say 5-second tiles for a detector trained on 2-second ones. An
  unknown clipper or parameter, or a clipper for another media type than a detector scores, stops the run with a
  message naming the problem. A pipeline file sets it as `override_clipper:`. See
  [`docs/CLI.md`](docs/CLI.md#how-the-run-scores).

- **`--stream-results --as-labelset` streams a headless run's hits as a labelset** (issue #5285). A run over a
  source larger than RAM can now write its predictions as label entries rather than hits: each carries the item's
  md5, label, origin and name plus the detector that labelled it, and no score. The file reads back in through
  Import Labels or `--import-labels-into`: `server_json_file` writes a labels JSON file and `server_csv_file` a
  labels CSV. `gui`, `webhook` and `email_smtp` stream it too. Every detector the run scores goes into the one
  export; `--keep-negatives` adds the below-threshold items as `bad` labels. The pipeline-YAML key is
  `as_labelset:`. A dry run with `--stream-results` now also fails when the exporter cannot stream that way.

- **Audio imports can even out loudness** (issue #5286). Add Dataset › Advanced › Cleanup lists **Loudness
  Normalize** for audio, off by default. Ticked, it scales each clip so the loudness of its audible part sits at
  -20 dBFS RMS, never pushing a sample past -1 dBFS, so a quietly recorded sound is analysed like the same sound
  recorded loud. Set its mode to `peak` to bring each clip's loudest sample to the peak level instead. A
  normalized clip keeps its Original, like any other cleanup.

### Removed

- **The MTCNN detector and the FaceNet embedder** (issue #5320). The face path above replaces them, and
  `facenet-pytorch` leaves every install. With them go `image2face`'s **Face provider**, **Find sideways faces**
  and `similarity` alignment options (`roll`, the default, and `none` remain). The embedder name `face` now
  belongs to the provider's embedder, so a face dataset or detector saved before this change holds FaceNet's
  vectors under that name: re-import its photos to search it in the new space.

- **The autorun extractor / localizer API** (issues #3452, #5259). The routes under `/api/autorun-extractors`,
  `/api/autorun-localizers` and `/api/pregen-processors`, plus `/api/extract`, `/api/localize`,
  `/api/auto-extract` and `/api/auto-localize`, are removed. No screen ever called them, and nothing outside the
  repo did either. They ran OCR, speech, YOLO-class and face processors over a loaded dataset; the
  `image2text` and `image2face` converters still do the OCR and the face finding at import. AutoFind and
  `/api/auto-detect` are unaffected.

### Fixed

- **Smart and Stable work on a new Face detector, so Autopilot gets past Refine Boundary** (issue #5358). Creating a
  detector from a picked face made that face its first Good, and then loaded the detector before naming the
  dataset. The face came back when Train opened on the Face dataset, but outside the session's history, and Smart
  and Stable only counted a sort whose labels matched that history. None ever did: both stayed on "No history yet",
  and Refine Boundary ran until the line reached Done's level or the votes reached 200. A detector now loads for the
  dataset you are switching to, and the face goes in the history. Sorts also count now on a detector whose
  labels come back after a restart or a switch to another dataset and back, or that holds a label this dataset
  does not contain, which left those sessions without Smart and Stable the same way.

- **Toasty's "Your detector is trained!" no longer follows you out of the Train view** (issue #5354). The hint
  Autopilot raises when it finishes training stayed up until the next vote, so after going to the Dashboard,
  running Find on another dataset and clicking **Browse**, Toasty told the map to "Click **Dashboard** to put it to
  work". It now ends when you leave the Train view.

- **Add Dataset's media-type choice leaves out the types the server hides** (issue #5339). The folder and form
  importers offered every registered media type for a single dataset, whatever the server hid: a media type an
  admin hides (`hidden_plugins`, `--hide-plugin`), or Face on a server without face models, which got a bare
  "face" entry. They now offer only the media types the server lists.

- **A clipper picked for a server folder import keeps the options you set** (issue #5300). In Add Dataset ›
  Files › Folder, picking a clipper under Advanced (the **Details** button) and setting its options sent only the
  clipper's name whenever the media type's default clipper takes no options, as Image's **None** does, so the
  import ran the picked clipper on its own defaults. The options you set now go with it.
- **A CLI run no longer re-clips a dataset already clipped the way its detector was trained** (issue #5282). The
  comparison read a per-clip record of each clip's place in the import as one of the clipper's settings, so a
  dataset never matched its detector's clipper and every run re-cut and re-embedded clips that were already right.
  A detector saved before this matches again once you next label with it in the app.

- **A plugin dropdown you can also type into shows names, not ids** (issue #5265). A plugin field that offers
  options as `(id, name)` pairs and accepts typed values (`allow_free_text`) used the browser's own suggestion
  list, which put each option's id (a dataset's UUID, say) in large type with its name in small print beneath, and
  wrote the id into the box on a pick. The list now leads each row with the name, with the id beneath; the box
  shows the picked name, with its id under the box; and the form still sends the id. Two options that share a
  name stay distinct, so picking the second "my-cool-dataset" imports that one. Typing a name exactly one option
  has picks that option; anything else typed is sent as typed. This applies to every form that renders plugin
  fields: Add Dataset, Export, Import Labels, New Detector, AutoFind, and the settings importers and exporters.

## 2026-10-26

### Changed

- **Settings is grouped by what you're doing** (issue #5246). The tabs ran alphabetically, and **Appearance**, the
  one Settings opens on, held a dozen unrelated controls whose Scroll Style ran off the bottom of the window. The
  rail now reads **General** (theme, animations, RAM / Disk bars, achievements, Toasty's hints), **Panels** (the
  metadata panel, the Train and Tune side panels, Scroll Style), **Import** (was Import Defaults), **Browse Map**
  (was Browser), **Training** (Autopilot's numbers, **Enrich descriptions**, and the two that place the line, which
  were on Sorting) and **AutoFind**, with **HuggingFace** and the read-only **Server** below a divider. Each pane's
  heading now matches its tab. **Tuning count** is now **Rounds**: it was described as a number of items to check,
  but it is how many times training holds out part of your votes to place the line (default 2), and it no longer
  offers 0, which the server never accepted. **Tuning fraction** is now **Held-out fraction**.

- **Multi-Dataset sits under Advanced, with its list** (issue #5230). Add Dataset's **Multi-Dataset** box used to
  sit above the *Dataset media type* dropdown while the **Datasets to make** list it opened landed at the foot of
  the form, and the **Advanced ▾** toggle disappeared. The box now heads the Advanced section, and ticking it swaps
  the single dataset's settings there for the list, each row with its own **Details ▾**; *Build Browse map now*
  and *Merge near-duplicates* follow below, once for the whole import. With Advanced closed, a **Datasets to make**
  line in the dropdown's place names the kinds ticked, or says none is (the reason **Import** is greyed out).

- **Autopilot says Done on a detector made from an example** (issue #5229). A media example is a Good label from
  the moment the detector exists, and Autopilot read any label at the start of a run as "this detector is already
  trained", so a run that started from one never got Toasty's **Your detector is trained!** under **Dashboard**,
  nor the hints along the way: the panel went from **Spot Check** to **Keep Improving** without a word. Every
  Face detector starts this way, since a Face dataset can't search by text. A detector now counts as trained once
  it holds a Good and a Bad, and the hints count the user's own votes, not the example.

- **New Detector takes its example from the dataset's own items** (issue #5205). The media tab (**Face**,
  **Image**, …) gains **Pick from Dataset…** beside **Browse …**: it shows the selected dataset's items as a grid,
  and a click adds one as the example (**+ Pick from Dataset…** under the stack adds another). On a Face dataset,
  which can't search by text, this was missing: the only way in was a picture of the face brought from outside
  the app and cropped by hand, since a whole photo is not searched for its faces first.

- **A demo loads as linked photo and face datasets.** Add Dataset › Demo › **Downloaded Media** gains the
  **Multi-Dataset** box: tick it, then **Face** beside **Image**, and a demo such as Celebrities in Context loads as
  two datasets of one import, the photos and the faces cut out of them, so a face's **Show in photo** and the
  **Show: Faces | Photos** switch work as they do for a folder import. Its rows are the kinds a demo can be
  loaded as (an Image demo: Image, Face, Text). **Face** leaves the single *Dataset media type* dropdown of the
  other importers, where a Face dataset read no files and failed with *Import produced no medias*: it is
  offered only under Multi-Dataset now. The user guide has a [Faces](docs/user/USER_GUIDE.md#faces-find-a-person-in-a-set-of-photos)
  walkthrough.

### Added

- **Show in photo in Browse.** On a Face dataset whose import also made an Image dataset, Browse's bin details
  header gains **Show in photo** for the face shown large, and the Selection panel gains it for a selection of one
  face. Either opens the same window as in Train: the photo the face was cut from, with the face outlined, over the
  map. A floating bin details window steps aside while it is open and comes back on **← Back** or Esc. The bin
  details' large preview now rests on the face last clicked once the pointer leaves the grid, rather than snapping
  back to the tile's representative, so the button names the face you picked.

### Fixed

- **A Face dataset no longer keeps a face from each copy of a merged photo.** In a Multi-Dataset import with
  **Image** and **Face** ticked, *Merge near-duplicates* merged two copies of a photo (a resize, a re-save) into
  one in the Image dataset, but the Face dataset kept the face cut from each copy, so the same face appeared twice.
  The Face dataset now merges wherever the Image dataset did: the face from the photo the Image dataset kept
  stays, and exporting it exports the face from every copy, as for the photo. With *Reference files in place* on,
  a merged item that is cut from a file (a face, a video frame, a tile) also lost the recipe its picture is re-made
  from, and showed the whole file in its place (the whole photo for a face); it shows its own picture again.

- **A merged archive-member item still plays after its dataset is reopened** (issue #5238). When an
  **Archive members (no extract)** manifest lists one member twice, the import merges the two items into one.
  After the dataset was saved and reopened, that item had no bytes to serve, and reopening the dataset in full
  could drop it. It now still finds the member it came from.

- **A (?) hint's text is no longer cut off at a dialog's edge** (issue #5226). A **(?)** beside a field opens
  its explanation in a box centred over the icon. Near a dialog's edge (Add Dataset › Demo › Downloaded Media's
  **Multi-Dataset** box, the file-list hint under Files › Manifest, a Settings section heading) the box ran past
  the dialog, which hid the part outside it, so much of the text was unreadable. The box now floats above the
  dialog, slides back inside the window when it would run off an edge, and opens below the icon when there is no
  room above.

## 2026-10-23

### Changed

- **Exported labels no longer carry this server's scores or threshold** (issue #5131). An exported labelset says
  which items are Good and Bad and where each came from, so the labels can rebuild the detector under another
  embedder. A labelset-source push and Export labels (Webhook included) used to send the trained head's threshold
  and, per label, the rank and score it had when you voted: numbers from this server's embedder that mean nothing
  at the other end. Both now leave them behind. The detector keeps them, and how each label was drawn (flow, phase,
  select mode, sort) still travels.

- **A green Smart light no longer says you can stop** (issue #5137). Smart goes green about as soon as it can read
  anything (a median click 13 on Binary Photo), with over a quarter of the session's F-beta still to come. Its
  reason in `/api/labeling-status` now says only what it measures ("F-beta has stopped rising."); Done is still what
  tells you the session has ended. And until a detector ranks what you see (the learned sort), a green Smart shows
  yellow, its tooltip saying why: it used to green while you were still labeling your search's matches. On Binary
  Photo that moves its first green from about click 13 to about click 32, where what is still to come drops from
  0.26 to 0.11 of F-beta at β 1. Autopilot behaves exactly as before: it reads no light until its learned sort.

- **Demos load from a mirror when their home server is down.** On 2026-10-22 Stanford's cs.stanford.edu and
  ai.stanford.edu stopped answering, and the Visual Genome and IMDB demos failed with "Couldn't reach
  cs.stanford.edu". A demo whose file has a known mirror still tries its original host first, then, after three
  failed connections (or at once, if the host says the file is gone or serves a web page instead), downloads the
  same file from the mirror. The progress line says when it switches. Visual Genome, IMDB, Caltech-101,
  Caltech-256, Food-101, Oxford Flowers and Reuters-21578 have a copy on Hugging Face (no sign-in needed);
  Places365, Oxford Buildings' labels, Enrico, BBC News and KTH Actions, and some of the first group as a last
  resort, have the Internet Archive's Wayback Machine. Each copy was checked to be the same file, byte for byte.
  Oxford Buildings' image archive has no copy anywhere, so that demo still needs its home server.

- **A converted import keeps its progress bar moving** (issue #5176). Importing a demo with a Convert to choice
  (images to faces, say) first embedded every source item with the target's embedder, work the conversion then threw
  away: an image→face demo ran FaceNet over every whole photo before looking for a single face. That pass filled most
  of the bar, so the conversion and the real embedding crawled along its last few percent and the import looked
  stalled. The sources are no longer embedded, and a conversion has its own stretch of the bar after the load, for
  folder imports with a converter too.

- **Toasty's hints are shorter, and bold every button they name** (issue #5175). Hints no longer repeat what
  their step already says or explain what the next sentence makes plain. **Add Dataset**'s now says "Pick where your
  images or other media come from, then click **Import**.", since picking the source *is* filling in the form, and
  **New Detector**'s just "Describe what you're looking for or give an example." Most hints on the path are
  shorter, "images, sounds or other media" is now "images or other media", and **Use This Example?** names the
  example's kind ("**OK** uses the whole image."). A button or tab a hint names is in bold, under the label it
  carries: the Tune view's verdict hint says **Move to AutoFind**, and **Tune** and the Review tab's **Good** /
  **Bad** are bold now too. A detector's name no longer is.

- **A normal start no longer logs a `diagnostics config` warning** (issue #5174). Every start used to print the
  stall-diagnostics thresholds as a WARNING-level JSON line, shipped defaults and all. It now goes out at WARNING
  only when a threshold is off its default (`VTSEARCH_DIAGNOSE=1`, or a bar set by hand), and at INFO otherwise, so
  `-v` or `VTSEARCH_LOG_LEVEL=INFO` still shows it.

- **A Find results Browse link opens on its own** (issue #5129). A link copied from Browse after clicking
  Browse in the Find Results dialog used to work only in the tab that made it: reloaded, opened in a new tab or
  sent to someone, it said the map had expired. Browse now fetches the run the link names and lays out the same
  rows (Good, Bad or both, which the link now records), as long as the server still keeps the run: its most recent
  runs, none from before a restart, each for the user who ran it. Past that it says the results are gone. Old
  `/find/<dataset>/<detector>` and `/test/<dataset>/<detector>` links now open that pair in Tune instead of the
  Dashboard.

### Added

- **A face demo of whole scenes: Celebrities in Context.** Add Dataset › Demo gains **Celebrities in Context (S)**
  and **(M)**: 60 well-known people, 20 or 60 photos each (1,200 / 3,600 photos, ~86 / ~259 MB), taken from the
  Celebrity Together dataset's red-carpet, event and press photos. Unlike the VGGFace2 Faces demo, whose photos are
  framed on one face, each photo shows the scene around the person, usually with other people in it, so the face
  path has to find the faces first: load it with the **Images → Faces** converter. A photo is labelled with the
  person it was picked for; anyone else in it is unlabelled. Each variant downloads only its own photos, and (M)
  reuses the ones (S) already fetched.

- **Turn off the server's alerts for yourself** (issue #5170). A server can be set up to email you (or alert you
  some other way) when an import you started finishes; Settings › **Import Defaults** now has **Alert me when an
  import finishes**, shown only on a server that sends such alerts. Untick it and the server's alert code is told
  you said no. That code is your administrator's, so it has to honour the setting: the
  [extension guide](docs/EXTENDING.md#dataset-import-hooks) shows how. Settings › **AutoFind** gains **Export
  results when AutoFind finishes**, which pauses your AutoFind exporter (an emailing one, say) without losing its
  settings; a command-line AutoFind still exports.

### Fixed

- **Every media type gets its icon in the Dashboard's Type column** (issue #5178). The Datasets and
  Detectors tables drew icons for five built-in types only, so Face rows (and any plugin type) showed
  none. Both now draw the icon the server's media-type registry names, the same one the importer and
  Settings show, so audio rows also switch from a music note to the app's usual speaker. Face's own icon,
  everywhere it appears, is now a head-and-shoulders portrait in a photo frame instead of a smiley.

- **A moved patch detector keeps the boxes drawn on its Goods** (issue #5130). On a patch dataset, a
  Good's drawn box decides which patch the label teaches. **Export labels** left the box out of the
  file, so a detector moved with **Server JSON File** or **Server CSV File** and rebuilt with
  **Trained → Create & Import** taught its Goods whole-image: a different detector from the one
  exported. The file now carries each Good's box, and both **Create & Import** and **Import labels**
  read it back.

- **A map of a detector's positives no longer goes quietly blank after a server restart** (issue #5159).
  That map lives only in the server's memory, so a restart loses it for good, and an open tab on it
  went on painting the tiles the browser had cached while every new one stayed blank, with nothing
  saying why. The tab now goes back to the Dashboard and says to browse the detector's positives again
  from there. Reloading the page on such a map now does the same, instead of a *Dataset is empty*
  error, and reloading one the server still has shows it.

## 2026-10-21

### Changed

- **The Smart light reads F-beta going up, not mistakes going down** (issue #5134). Smart asks whether the detector
  is still getting better. It used to answer by watching each recent detector's mistakes (FPR + FNR) stop falling,
  the last place the app scored a detector in anything but F-beta. It now watches each one's best F-beta on your
  votes, at your balance, stop rising, and its progress chart plots that F-beta. Measured on 2,160 sessions, the two
  lights go green at the same clicks, and sessions end with the same F-beta; the change is so that every light speaks
  the score you set with the balance. `POST /api/labeling-progress` returns `fbeta_over_time`, and the Smart points of
  the indicator history and train-and-score results carry `fbeta` in place of `error_cost`, `fpr` and `fnr`.

- **Toasty points at Retry when the server goes away** (issue #5149). While the offline banner is
  up, a sad Toasty stands over its **Retry** button and says to check that the server is running,
  over any open dialog. Every other hint steps aside until the server answers again, so Toasty no
  longer tells you to click **Train** or vote while nothing can reach the server.

- **Back from Train, Toasty no longer suggests Tune or Find on the dataset you trained on** (issue #5142). Tune
  checks a detector on items it never trained on, so the Dashboard's "Click **Tune** to check it on this dataset"
  sent a user straight back to the items they had just voted on. With a detector and the dataset it holds labels
  from selected, Toasty now says "You trained this detector on this dataset. Select a different dataset to **Tune**
  or **Find** on, or a different detector." The server records which datasets each detector holds labels from (its
  Train votes, and Tune's **Add Corrections**), so the hint holds after a reload too. A detector trained before this
  change is recorded at its next vote.

- **Autopilot's hints say what to do, not the numbers behind it** (issue #5143). Toasty's hints
  while Autopilot trains a detector used to count Goods and Bads against Autopilot's targets, name
  the arrow keys, and finish on an F-beta, a vote count or a dry-run length. Now each says in plain
  words what Autopilot is doing and the next step ("Autopilot is looking for Bads now. Keep
  clicking."), and a finished run says just that the detector is trained and to click
  **Dashboard** to put it to work, whatever ended the run. The counts and scores are still in the
  Autopilot panel and the **Update Sort Example?** dialog.

- **Autopilot's Spot Check is just its next items** (issue #5136). The check used to take over the
  Train view's centre pane with its own heading, a **Stop check** button, notes on how its walk was
  going and a screen of numbers at the end, and it cut in on the item you were looking at. Now its
  picks come up as your next items, in the usual centre panel with the usual keys, and nothing on
  screen changes for them: the check starts after you vote on the item already in front of you, as
  Autopilot's other steps do, and when it ends Autopilot carries on. Its result is in the note under
  the Threshold on the **Manual** tab, and stopping Autopilot ends a check early.

- **A detector trained in the Train view carries its Evidence yardstick without a Tune** (issue #5120). The Evidence
  coverage verdict ranks a dataset against how far the training data sat from the detector's examples, which the
  detector recorded only when Tune ran on the dataset it was trained on. A detector trained in the Train view and
  taken straight to another dataset showed the vacuum share and "no verdict until you run Tune…". The Train view's
  re-sort now leaves the yardstick to be recorded once the answers pause, and at once when the chip is read on
  another dataset or the detector is unloaded. Under the label quota, where Tune scores the Goods' centroid rather
  than the Train view's head, a Tune is still what records it.

- **Tune no longer pauses between rounds** (issue #5116). The autopilot deals its picks in rounds of
  five, and the next round used to be chosen only once the last pick of a round was voted, so every
  fifth pick waited for the server and then for its image. Now, while you look at a round's last
  pick, the next round is already chosen for either answer and its first images are loading, so the
  vote that finishes a round shows the next pick as quickly as any other. Which picks you get, and
  what the test reports, are exactly as before.

- **The Dashboard's Test button is now Tune, and a bar fills under it while it opens** (issue
  #5098). What people get from it is a better detector, not only a verdict on the one they have:
  the view tests the line on a dataset the detector never trained on, then lets you correct its
  calls, lean its Threshold, or move it to AutoFind. The button, its view (now at `/tune/…`; an old
  `/test/…` link lands on the Dashboard), Settings, Toasty's hints and the guide all say Tune; the
  test of the line inside it keeps its name. From the click until the view opens, a bar under the
  button follows the dataset and detector loads the view waits for, where only the icon used to
  waggle.

- **A server locked to one media type stops naming it everywhere** (issue #5106). With
  `--solo-media-type` set, Find Results still said "Media Type: image", and so did the metadata panes,
  the Dashboard's Type columns, the stats windows, the combine dialogs and the top-bar pulldowns, on
  every item. Those fields now drop out, as do Settings' per-type tab bars under Scroll Style and
  Browser. A dataset or detector of another type, kept from before the lock, still shows its type, and
  brings its table's Type column back.

- **A Find or AutoFind run's bar moves while its detectors work, and counts items, not detectors**
  (issue #5101). The bar on a dataset's row counted finished detectors, so a run with one detector
  read `0/1 detectors done` and sat at zero until it ended. It now fills through each detector's
  train, its calibration passes and its scoring pass, averaged over the run's detectors, and the
  line beside it counts what the first unfinished detector is doing: `12/40 labels` while its labels
  resolve, then `3,000/5,000 images` (or clips, documents, …) for each pass over the dataset.

- **A finished test puts its verdict in the middle of the screen** (issue #5100). At Done, the
  Tune view's centre pane, which used to say only *Test done*, now holds the verdict: the sentence
  reading the ranges, **Move to AutoFind** and **Add Corrections and retrain**, and the **Lean the
  Threshold** table, with a note over them when the result is out of date or the line has moved.
  They used to sit part-way down the narrow result pane on the right, which now keeps the numbers
  behind the verdict and can be folded away without hiding it.

### Fixed

- **A server restart no longer leaves an open Train or Tune tab dead** (issue #5155). A restarted server
  has nothing loaded, so every request from a tab already open on a dataset and detector failed under a
  red *Detector is not loaded* toast, and the cure, back to the Dashboard to open the queue again, was
  nowhere on screen. The tab now loads them again on its own, says so in a toast, and starts the view
  over once they are in. If they can't be loaded, it goes back to the Dashboard and says to reopen them
  from there.

- **A server restart no longer leaves an open Browse map half dead** (issue #5158). Tiles the browser
  had already cached went on painting, so the map looked alive, but every new tile a pan or zoom asked
  for failed without a word and stayed blank. The tab now loads the dataset again on its own, as Train
  and Tune do, and redraws the map from the layout saved with the dataset, without fitting it again. A
  map of a Find run's results is fitted again from its items.

- **Autopilot no longer tells you to keep voting when nothing is left to vote on** (issue #5151).
  When the vote that labeled a dataset's last item also finished training, Toasty said the detector
  was trained and to keep clicking to sharpen it. Now it says you've labeled everything and to click
  **Dashboard** to put the detector to work.

- **Tune's Review tab stops re-downloading every item's label while you vote** (issue #5115). The
  piles it refreshes every two seconds carried the detector's call on every item: over a megabyte on
  a 50,000-item dataset, most of a remote link's bandwidth for as long as you kept voting. They now
  carry only the items you checked, a few KB, and the *Unverified Good* / *Unverified Bad* counts
  come from the ranking already on screen.

- **Voting in Tune keeps up with you, as it does in Train** (issue #5099). The Tune autopilot now loads
  the next two picks' images while you look at the current one, so a vote shows the next pick at once
  rather than waiting for its download. No vote on either Tune tab re-downloads the full vote list any
  more: on a large dataset that list ran to megabytes and held up the next image. The Review tab
  refreshes its piles when you open it, and keeps them current while it is open. A preloaded image
  that fails to load is no longer requested again and again.

## 2026-10-18

### Changed

- **A server that trusts session cookies no longer signs them with the key printed in the source**
  (issue #5002). With `VTSEARCH_SECRET_KEY` unset, the session cookie was signed with a constant
  anyone could read, so anyone could forge a `--login trivial` username or a HuggingFace sign-in's
  OAuth state. When `--login trivial` or `HF_OAUTH_CLIENT_ID` is in force and the variable is unset,
  startup now uses a random key for that process and logs a warning: sessions end at a restart, and
  a deployment with more than one gunicorn worker must set the variable. Single-user mode without
  HuggingFace sign-in is unchanged.

- **A detector with too few labels for a trained head reports the set it actually keeps** (issue
  #5048). Under the label quota a detector scores as its Goods' centroid or, if it was made from a
  typed query, as that query's set. Its balance used to report a count of 32 (128 above a balance of
  1) whatever its line kept, and a headless `--autodetect` run said it "exports its top 32" while it
  exported everything over the line. Both now count what the line keeps.

- **A "reference files in place" import of PDFs shows the right part of each converted item, and stores
  less** (issue #5041). When an import converted files (a PDF's text, a PDF's pages as images) and then cut
  them with a clipper, a reference import showed every sentence as the PDF's whole text and every tile as
  the whole page. An item a cleanup gate changed also kept both its cleaned copy and its Original inside the
  dataset. Such items now keep only how they were made, are rebuilt from the source file on demand, and
  match what a copying import of the same folder shows. If the PDF is edited after import, they show nothing
  (and the server log names the file) rather than other content. When a detector is trained from labels on
  such items by re-reading their source files, each label now embeds the item's own text or tile; it used
  to embed the raw PDF file read as text.

- **A failed import stays on the dashboard until you dismiss it** (issue #4973). A dataset import
  that failed showed a "Failed" row in the datasets table, but the row went the next time the page
  reloaded or another dataset started loading, leaving no trace of the dataset that never arrived.
  It now stays until you click **Dismiss**, through reloads, other loads and other tabs (a server
  restart clears it). The row also says what the import was reading and when it failed, and a copy
  button puts the error, source, task id and times on the clipboard for a bug report. On a shared
  server only the user who started the import sees its failure. Reloading the page no longer
  re-announces failures from before the reload in a toast: their rows already say so. Other
  failures (loading an existing dataset, say) clear after 30 seconds: their dataset row is still
  there.

- **Loading a SIFT/VLAD collection is ~2.5x faster** (issue #4996). Each image used to be decoded
  and run through SIFT twice: once for its search vector, then again for the points the geometric
  check matches. One detection now gives both. On 300 synthetic 1280×960 images on a 4-core CPU, the
  embedding step takes 27 s with `sift_vlad` (was 73–80 s) and 48 s with `sift_vlad_doc` (was
  109–118 s). Rankings are unchanged: the vectors, points and page tiles are identical.

- **A "reference files in place" import no longer stores a second copy of the items its cleanup gates
  changed** (issue #4992). A trimmed recording, an edge-trimmed photo or a whitespace-cleaned document used to
  keep both its cleaned copy and its original inside the dataset, so a reference import of a folder where the
  gates fire often stored about twice what it would without them. Such an item now keeps only how it was made:
  its cleaned version and its Original are rebuilt from the source file on demand, and match what a copying
  import of the same folder would show. If the source file is edited after import, the item shows nothing
  (and the server log names the file) rather than the edited file. Text in reference imports is now clipped
  and cleaned at all: until now the sentence clippers and cleanup gates silently skipped it.

- **Transcribing audio and reading text from images load their model once, not once per file** (issue
  #4979). The Audio → Text (Whisper) and Image → Text (OCR) converters loaded their model for every file
  they converted, so a folder of 500 clips read the Whisper checkpoint (about 145 MB for `base`, 3 GB for
  `large`) 500 times, and OCR rebuilt its detection and recognition models for every image. Each converter
  now keeps the model it last loaded and reuses it until a conversion asks for a different model size,
  language or device. Two dataset loads converting at the same time take turns on the one model.

- **Headless runs and the web server start up the same way where it matters** (issue #4970). A saving
  `--autodetect` or `--pipeline` run now switches to its `--settings` file before it imports, so the
  saved dataset follows that file's saved-datasets directory and retention; it used to follow
  `data/settings.json`. The `VTSEARCH_*` admin-override variables reach a headless run as well as the
  server, so `VTSEARCH_DATASET_MAX_AGE_DAYS` stamps the datasets a run saves. A run that loads media
  also gets the server's runtime preparation before its first worker thread starts. `python app.py
  --settings FILE` now points the web server at `FILE`; before, it ignored the flag. In a Docker image,
  `python app.py --autodetect` no longer goes through the whole server startup because the image sets
  `VTSEARCH_SERVER_INIT=1`; that startup used to print its banners ahead of the `--progress-format
  json` stream. `docs/CLI.md` now has a table of every remaining difference between the two paths.

- **On photos, a typed description's matches really do stay on screen until 30 votes** (issue #4962). Since
  #4736 a session started from a typed description was meant to keep the description's text ranking behind
  the item until the 30th vote, but the learned-sort payload never carried the `query_hold` mark that keeps
  it there, so the detector's ranking took the screen from the 8th vote as before. The payload now carries
  it. Test, Find, AutoFind and export were unaffected: they apply the hold on the server.

- **A spot check's range is tighter, and about the items the line keeps** (issue #4483). The range after a
  check was honest but about 0.6 wide: it bounded each band of 5 picks as if they came from an endless list,
  and split its error allowance over the bands. A band has a known size, and the top bands hold 8 items: 4
  right of 5 in a band of 8 means 4 to 7 of them are right, which read "34–99%" and now reads "50–88%". The
  range is now exact for each band's size, with no split, and it describes the items the line kept when the
  check started instead of the set the check's walk ended on, so the note reads "Checked the 36 kept you
  hadn't voted on · likely 55–80% right, about half of them found (checked 12) · 30 more kept". Priced on
  3,568 real checks and simulated checks at clicks 25–100, it held the truth in at least 98.9% of them at
  every preset, at 0.55–0.76 of the old width (`docs/experiments/2026-10-15-check-range-4483/REPORT.md`).

- **A Good on a document collection is up to twice as fast without a GPU** (issue #4515). After a
  Good, the server matches the new mark's SIFT points against every point on each shortlisted page,
  1,000 pages without a GPU, and keeps the pairs whose nearest point is clearly nearer than the
  next. It now ranks the two nearest points without working out every distance in full, and on a
  CPU it works through a page at a time so the numbers stay in the processor's cache. On 8 cores of
  an AMD EPYC 7713 a Good takes ~4.5 s at 5,000 pages (was 9.2 s) and ~5.7 s at 50,000 (was
  9.7 s). On a V100 it takes ~1.25 s at 5,000 pages (was 1.6 s) and ~1.5 s at 50,000 (was
  1.75 s). Rankings are unchanged.

- **Autopilot checks for overlapping labels once a session** (issue #4909). When your Good and Bad answers
  score close together, Autopilot still opens the spot check once it has started learning, but it no longer
  asks again 25 votes later while they still overlap, and it does not ask after any other check has run. The
  repeat had cost a quarter of a session's clicks: 50 to 57 of 200 went to checks, against 25 to 33 now.
  Priced on today's app, asking once did as well or better over 200 clicks (mean F-beta +0.0006 at beta 1,
  +0.0013 at beta 4), was level after the closing check, and reached Done at the same click with the same
  result (`docs/experiments/2026-10-15-weak-repeat-4909/REPORT.md`). The check before Done is unchanged.

### Added

- **Build a large dataset's coverage atlas from its Stats window** (issue #4995). A dataset of more than
  50,000 items loads without its coverage atlas, the map that **Select: New** picks from and the
  Training-domain overlap check reads, and nothing in the app could build one afterwards. Its **Stats**
  window now shows **Coverage atlas: Not built** with a **Build** button; the build's progress shows on the
  dataset's dashboard row, and the line goes once the atlas is built. Clicking **Build** while a build is
  already running no longer starts a second one, and a finished build's row now clears at once instead of
  sitting at its last progress for a few seconds.

- **Cleanup choices can be saved as an import default** (issue #4991). The Add Dataset dialog already
  remembered a media type's embedder, clipper and converters. If you untick a cleanup gate that is on by
  default, tick one that is off, or change a gate's settings, the **Save as default** offer after the import
  now appears and includes the cleanup choices. The next import of that media type starts from them. A gate
  installed after you saved starts as its own default, and **Reset** under Settings → Import Defaults clears
  the saved choices.

- **A warning before you use a detector on data unlike its training data** (issue #4961). The
  Training-domain overlap check used to appear only under a finished test. It now also runs the moment a
  detector meets a dataset, and a *likely domain shift* verdict raises a warning ("31% of this dataset
  looks atypical vs photos: likely domain shift") with a **Test it** button. It warns once per detector
  and dataset, never blocks anything, and is silent when the check cannot run (training dataset not
  loaded or without an atlas, another embedder, a patch embedder). VTSearch now works out which dataset a
  detector was trained on from where its labelled examples live, so the test pane's **Compare against**
  picker starts on that dataset instead of the first one in the list. `GET /api/find/training-domain`
  serves both.

- **An audio LabBench image** (issue #4958). `docker/Dockerfile.labbench` takes a `MEDIA_TYPE` build arg,
  as `docker/Dockerfile.solo` does, so its slim build (only that type's dependencies, the media type and
  the embedder locked, datasets aged off after 14 days, the demo importer hidden) is no longer images
  only. `MEDIA_TYPE=audio` builds an audio image searched with CLAP General, whose weights are baked in so
  it serves on first run with no network; `docker/compose/docker-compose.labbench-audio.yml` builds and
  runs it. `image` stays the default, so existing build commands make the same SigLIP image as before.
  Other media types fail the build with the list of supported ones. The requirements are split to
  match: `requirements/labbench.txt` is now the core every LabBench image shares, and
  `labbench-image.txt` / `labbench-audio.txt` add each type. The media-type lock is now the
  `VTSEARCH_SOLO_MEDIA_TYPE` environment variable rather than a seeded setting, so it also holds when the
  image is redeployed onto an existing volume. The image's embedder lock also works now: the LabBench
  image seeded it into `data/default/user_settings.json`, which a single-user container never reads, so
  the importer showed its embedder dropdown all along. It is now seeded where that user's settings live.
  See [SETUP.md](docs/SETUP.md#labbench-slim-image-or-audio).

### Fixed

- **Labels on a PDF's converted text or pages train and import from the right content** (issue #5058).
  When an import converted PDFs (their text, or their pages as images) and did not clip the result, a
  detector trained from those labels by re-reading the source files embedded the raw PDF, read as text or
  as an image. Pulling such labelled items into another dataset skipped them without a word. Training now
  uses each item's own text or page, and pulling the items in brings in that text or page. If a PDF has
  changed since the import and the page can no longer be found, the item is left out rather than brought
  in as the whole PDF.

- **An anamorphic video plays its letterbox crop whole, and previews at its true shape** (issue #5032). A
  video with non-square pixels, such as a 720×480 DVD rip shown at 16:9, lost about 15% of its picture
  off the right edge once Letterbox Crop cropped its bars, and its grid thumbnail was squeezed to 3:2. The
  player now crops only the bars, and the thumbnail has the shape the video plays at. A dataset needs
  importing again to pick this up: one imported before keeps its old crop and thumbnail.

- **A letterbox-cropped video plays cropped** (issue #4993). Letterbox Crop records the picture it keeps
  rather than re-encoding the file, and the embedder and grid thumbnail were cropped to it, but the
  player showed the full padded frame, so an item previewed without its black bars and played with them.
  The player now shows the same picture, with its controls along the cropped picture's bottom edge. This
  needs a Chromium-based browser (Chrome, Edge); other browsers play the full frame, as before.

- **Deleting several datasets or detectors from the Dashboard reports failures in one toast** (issue
  #4984). A bulk delete used to leave each failed row to the generic per-request error toast, so a batch
  of 20 with 3 failures never said "3 of 20". Now it waits for every delete to answer, then refreshes the
  lists once and raises one toast, "Could not delete 3 of 20 datasets", naming each failed row and the
  server's reason. The rows that failed stay selected, so trying again is one click.

- **The pulldown's busy spinners no longer blink off while the server is slow to answer** (issue #4986).
  The top-bar pulldown asks the server every 5 seconds which dataset and detector pairs have work
  running. A single failed or timed-out answer cleared every spinner until the next one, and a server
  too busy to answer in time is usually one with jobs running. The spinners now hold through a failed
  answer and clear only after three in a row, about 15 seconds.

- **A Good/Bad click on a label set's item no longer snaps back for up to 10 seconds** (issue #4985). The
  label set's Good and Bad piles are read from the server by a background poll and again after every
  click. When a poll that read the server before the click came back after the read the click triggered,
  the clicked item jumped back to its old pile until the next poll, which could be 10 seconds away once
  the poll had slowed. A read now applies only when no newer read has already been applied.

- **An MP3, FLAC, OGG or M4A sound is served as what it is** (issue #4981). An imported sound keeps its
  original file, but the server labelled every one `audio/wav` and offered it for download as
  `media_N.wav`. Browsers play it anyway, so nothing looked wrong, but a download of an MP3 saved as a
  `.wav` and a strict client could refuse it. The type and file extension now come from the file itself;
  clips cut from a sound are WAV and still say so.

- **Cleanup settings chosen at import are kept when a label is rebuilt** (issue #4963). Silence Trim,
  Edge Trim, Blank Frame Trim and Letterbox Crop, in Add Dataset's Advanced block, take settings, but the
  import did not record them. Whenever a label was rebuilt from its source file (training from a saved
  label set, or bringing labels into another dataset), the gate ran at its default settings rather than
  the chosen ones, so the label's vector could differ from the one the dataset embedded. The settings
  are now recorded and reused, and an item's Derived Via line lists them.

- **A user can no longer change server-wide settings by importing or syncing a settings file** (issue #4965).
  `PUT /api/settings` ignores the operator's settings, but a settings import, or a settings source the user
  chose, applied every key in the file. In a multi-user deployment that let any user repoint the dataset and
  detector directories for everyone, lift an operator lock (`solo_media_type`, `semantic_only`,
  `autopilot_only`, `hidden_plugins`), or change the deployment's default sources. Imports and syncs now apply
  only the user's own settings, through the same checks as `PUT`, so an unknown exporter or embedder is
  skipped too. The import reports what it skipped. An imported `beta`, `calibrate_count` or
  `calibration_fraction` now updates loaded detectors as a `PUT` does; before, they kept stale thresholds
  until the next retrain. **`PUT /api/settings` no longer writes `saved_datasets_dir` or `detectors_dir`.**
  Like every other server-wide setting, they are set in `data/settings.json`; the Settings dialog only ever
  showed them read-only.

- **A server without a GPU no longer holds up to 4 GB of a document collection's old pages** (issue #4941).
  To make a Good fast on a GPU, each shortlisted page's keypoint descriptors stay on the GPU between
  retrains (issue #4469). Without a GPU there was nothing to copy, but the cache still kept each page's
  descriptors alive after the page's features were dropped. A long session, or a switch to another
  collection, could leave up to 4 GB of memory held. Without a GPU nothing is cached now, at no cost in
  speed. With one, the cache is emptied whenever the collection's pages change, on an Apple GPU as well
  as on CUDA.

- **The server no longer crashes on newer AMD CPUs with numpy 2.5.2 or later** (issue #4938). The server
  pins OpenBLAS to its Haswell kernels on every x86 machine (issue #4481). The OpenBLAS bundled with numpy
  2.5.2 and later re-tunes that pin on an AMD Zen 4 or Zen 5 CPU (EPYC 9004/9005, Ryzen 7000/9000). A
  double-precision matrix product, or any SVD, then overruns the kernel's stack, so the server crashed the
  first time it fitted a document collection's Stage-1 projection. Single-precision products also came out
  slightly different from every other CPU's. The server now sets `OPENBLAS_L2_SIZE=2048` with the Haswell
  pin, which keeps OpenBLAS's Haswell blocking on those CPUs. On any other CPU, or with an older numpy, it
  changes nothing (`docs/experiments/2026-10-15-openblas-zen4-4938/REPORT.md`).

## 2026-10-15

### Changed

- **The Threshold's note says it leaves out your votes** (issue #4914). A spot check samples only the items
  you haven't voted on, and its "found" share is of the matches left among them, so the Goods you already
  voted on count in neither range, and the count kept is of unvoted items too. The note said none of this:
  "Checked · likely 55–100% right, about half of them found (checked 5) · 32 kept" read as half of all the
  matches, and put the range of the set the check ended on beside a count it did not describe. It now reads
  "Checked the top 64 you hadn't voted on · likely 55–100% right, about half of them found (checked 5) · 32
  more kept", or "32 more kept, unchecked" before a check, and its tooltip and the check's result screen say
  the same. Late in a session, once the matches near the top are voted, the check before Done can read low
  after a session that went well; the note now says why. What the check measures is unchanged.

- **Autopilot stops every session by 200 votes** (issue #4903). Done came only when the quality lights went
  green or the detector expected an F-beta of 0.5, and 1–2% of sessions reach neither by 400 votes; the app has
  no horizon, so they went on as long as the user did. Done now also comes at 200 votes, after the same check
  before Done, and the panel and Toasty say "You have cast 200 votes, as many as Autopilot asks for" when that
  is what said Done. A session still looking for its first Goods at 200 votes is told **Autopilot has stopped**,
  with the Goods it found, and offered the **Update Sort Example?** prompt once more; voting on keeps looking.
  Priced on 2,160 simulated sessions run to 400 votes: the cap ends 6–7% of sessions early, all but a few on
  small objects, at a median F-beta of 0.00–0.04, which 200 more votes would have taken to 0.07–0.14.

- **A detector's labelset-source link is persisted, and pushes the whole labelset** (issue #4913). The link
  set with `PUT /api/detectors/<id>/labelset-source` lived only on the loaded detector and was lost on
  unload or restart; it is now stored on the registry entry, works for an unloaded detector, takes the id
  or the name, and is creator-only. A push now sends the detector file's labels from every dataset (it
  sent only the active dataset's votes, which overwrote the rest), and a sync merges into the detector
  instead of only voting what the active dataset holds. Renaming a detector moves a
  `{detector_name}`-templated labelset file itself: the *Move existing labelset file?* prompt,
  `pending_labelset_move`, and `POST /api/detectors/registry/<id>/labelset-source/move-file` are gone.

- **Autopilot also says Done once the detector expects a good result** (issue #4878). Done came only
  when the Smart, Stable and Span lights were all green. It now also comes once the detector's labels
  line expects an F-beta of at least 0.5 at your balance, its own estimate of how good the set it keeps
  is, after the same check before Done. A session that is already good no longer waits on the last
  light: priced on 2,160 simulated sessions and A/B'd on 6,480 more, it ends a session 5 to 16 clicks
  sooner for the same F-beta. When that is what said Done, the panel and Toasty quote the F-beta it
  expects instead of saying every light is green. `GET /api/labeling-status` carries it as `level`
  (`expected_fbeta`, `level`, `met`).

- **A detector held on its typed query no longer reads "Too few labels"** (issue #4889). A detector made
  from a typed query keeps its query's set past the label quota until it has 30 labels (#4736). The Test
  view's note used to blame the quota for that, naming counts the labels already met ("it takes 3 Goods
  and 4 Bads") and owing nothing. It now says the detector keeps its query's set until 30 labels, how many
  it has, and how many more labels, Good or Bad, give a trained one. AutoFind's results list held detectors
  on their own line, and the CLI's message says the same. The `label_quota` payload gains `hold_labels` and
  `hold_owed`.

- **Faces work in every Docker image** (issue #4886). No image installed `facenet-pytorch`, so in a container
  the Images → Faces converter found no faces (with only a log warning), and the face localizer and the
  FaceNet embedder failed to load. Every `docker/Dockerfile*` now installs it, `--no-deps` as
  `scripts/install.sh` does. FaceNet's weights also now always download into the model cache
  (`VTSEARCH_MODELS_DIR`, else `data/models`) rather than under `$HOME`; a host that already holds
  them in `~/.cache/torch` fetches them once more (~107 MB).

### Added

- **Auto-export: keep every detector's labels current outside the server** (issue #4913). An admin sets
  `default_labelset_source` in `data/settings.json` (see `docs/DEPLOYMENT.md`), and every detector then has
  its whole labelset pushed to that labelset source as it is labelled - not only when someone remembers to
  export. Pushes for one detector never overlap and start at least `labelset_source_push_interval_seconds`
  apart (default 60), so a burst of votes is one write; pending pushes are flushed on shutdown. Loading a
  detector merges back what its source holds, so a detector whose server lost its data is restored by
  re-creating it under the same name. Values the admin sets are fixed; the **New Detector** form asks for
  the source's other fields, and a detector's Dashboard ⋯ menu gains **Auto-export…** to fill them in later
  (its row warns when one is missing). `GET /api/labelset-sources/default` serves the form, and the
  registry listing carries each detector's `labelset_source_status`.

- **Audio-only and video-only Docker images** (issue #4868). `docker/Dockerfile.solo` builds the full CPU
  image locked to one media type, named by its required `MEDIA_TYPE` build arg, and bakes that type's
  default embedder weights in at build time (CLAP General for `audio`, X-CLIP for `video`), so a fresh
  container serves on first run without a Hugging Face download. `docker/compose/docker-compose.audio.yml`
  and `docker-compose.video.yml` build and run the two; any other media type builds with
  `--build-arg MEDIA_TYPE=<type>`. The half types bake what their media embed as: `document` means
  document input converted to page images, so it bakes SigLIP; `face` means image input with the faces
  cropped out, so it bakes FaceNet (and the image installs `facenet-pytorch`). A server locked to
  `document` now also warms SigLIP at startup, where it used to warm nothing. See
  [SETUP.md](docs/SETUP.md#single-media-type-audio-only-video-only).

### Fixed

- **Labels that do not separate start Autopilot's weak-separation check** (issue #4899). When a retrain's
  calibration folds scored the held-out Goods no higher than the held-out Bads, the line fell back to the
  head's own scores of the labels it trained on, and the separation was read from those, so labels that
  did not separate at all read as separating strongly (2.69 on five yellow smileys Good against five
  Bad) and the check never came due. The separation now comes from the folds (0 or below), so the check
  runs. The line itself is unchanged.

- **A dataset reloaded after a restart trains the same line as the process that imported it** (issue
  #4892). Reloading a dataset moved the last bit of about a third of its stored vectors, and that was
  enough to change which votes the calibration folds held out. The same labels could then get another
  line, and another separation for Autopilot's weak-separation check: 2.69 in the process that imported
  `drawings` against 0.13 after a restart. A reload now holds the vectors the import made, bit for bit.

## 2026-10-14

### Changed

- **A V100 install gets torch `cu126`, and torch is floored at 2.7** (issue #4838). transformers 5.18
  and later call `torch.accelerator.current_accelerator()` while importing any model class, and torch
  2.6 raises there when no GPU is visible: on a CPU-only host, or a GPU host with
  `CUDA_VISIBLE_DEVICES=` set, every Hugging Face embedder failed to load. The `cu124` tag a V100
  used to get stops at torch 2.6.0, so `scripts/install.sh` now picks `cu126` for Volta (a torch past
  2.7 that still ships `sm_70` kernels) and falls back to it when it cannot detect the GPU.
  `pyproject.toml` requires `torch>=2.7`. `install.sh` refuses `cu121` and `cu124` with a message:
  their indexes stop below that floor, so the requirements pass would have swapped in PyPI's newest
  torch, which has no kernels for older GPUs. `cu118` (torch 2.7.1) remains for drivers older than
  CUDA 12.6. With that pair ruled out, `transformers` is floored at 5.18, which the EmbeddingGemma 2
  embedders need (#4837).
- **Spot Check is an Autopilot step, not a dialog.** Autopilot now checks the line itself, the first
  time every quality light goes green, before it says Done: a few picks drawn at random from bands of
  the list, voted Good or Bad in the centre pane, where the item usually is. It is the **Spot Check**
  step in Autopilot's list, between Explore Diversity and Done, and the check Autopilot already ran
  while your Good and Bad labels still overlap is the same step. **Stop check** ends it early and
  Autopilot carries on. The Threshold's **Check 5 picks** button is gone: only Autopilot starts a
  check. Autopilot skips the check before Done when one ended in the last 25 votes, and when a session
  opens with every light already green, so coming back to a detector you finished does not check it
  again. The balance payload's new `done_check_due` says whether it would run.
- **On photos, Autopilot keeps showing a typed description's matches until 30 votes** (issue #4736).
  From the 8th vote Autopilot asks about the items a trained detector is unsure of, but a detector
  trained on so few examples finds worse matches than the description does. So in a session started
  from a typed description, the ranking behind the item stays the description's text ranking until
  the 30th vote, while Autopilot keeps asking the detector's questions; from the 30th vote the
  detector's ranking takes over. Test, Find, AutoFind and an export of such a detector give the
  description's matches until then too. On COCO Better's photos that raised the F-beta of what is on
  screen by 0.025 / 0.037 / 0.050 over the first 25 votes and 0.004 / 0.006 / 0.009 over 150, at the three balances. Region
  search (DINOv3) is unchanged: its detector beats the description by about the 10th vote. The
  learned-sort payload's new `query_hold` says when the description still holds.

### Added

- **EmbeddingGemma 2 (audio) embedder** (issue #4837). A new choice for sound collections, built on Google's
  `embeddinggemma-2`. It finds spoken words from a typed description (`someone saying "yes"`), which CLAP cannot,
  but is weaker than CLAP on other sounds and music, so CLAP-general stays the default. It needs transformers
  5.18 or newer, and selecting it in an older environment says so (#4838). The same model's image half beat SigLIP
  on every photo set measured (+0.08 to +0.09 session F-beta on COCO Better), but embeds 11–22× slower on a GPU
  and about 10 s a photo on a CPU, so it is not offered.

- **Toasty says how to fix a misclicked vote** (issue #4824). After the first vote of the run that trains
  a detector, Toasty stands beside the **Labels** panel until the next one: your votes go there, and
  you can click one to vote it again. On any Autopilot run, clicking an item you already labeled
  brings a hint over **Good** / **Bad** naming its label and the button that changes it, and saying
  that Autopilot's current step on the left (or `↑`) goes back to Autopilot's pick.

## 2026-10-12

### Changed

- **Toasty's hints say where you are, and cover the whole path from an empty Dashboard to results**
  (issue #4807). Each hint now opens with the state that raised it and ends with the one step to
  take, in a sentence or two ("You have detectors, but none is selected. Click one to select it, or
  click **+** to make a new one."), rather than an instruction out of the blue. The Dashboard gained
  hints for the detours on the way to Train, Test or Find: the only dataset still importing, the open
  detector tab empty while the other has detectors, a new detector ticked under several datasets, and
  a detector with no labels ticked among others. While a hint is up, what it says steps aside: the
  reason under a disabled **Train** / **Test** / **Find** button, an empty table's "Click **+** to add
  one", and **Add Dataset**'s "Select what type of dataset to add." line. The Test view's **Test
  done** note is now just its heading, with Toasty saying what to do next. In the Train view Toasty stays
  over **Good** / **Bad** through the run that trains a detector, saying what each Autopilot phase
  needs, and the **Update Sort Example?** hint counts the clicks and positives so far. The Test view
  has hints for its first pick, its verdict, and the **Review** tab. The dialogs on the path have
  hints too (**Add Dataset**, **New Detector**, **Use This Example?**, **Find Results**, **Export
  Results**), standing below the box or beside its top corner when the box fills the window; dialogs
  off the path have none. Only one hint shows at a time: a dialog's only while it is the topmost
  dialog, and a view's only while no dialog is open. New ids in `hidden_hints`: `empty-detector-tab`,
  `wait-for-import`, `train-one-dataset`, `untrained-detector`, `find-goods`, `find-bads`,
  `find-more`, `keep-voting`, `test-vote`, `test-done`, `review`, `import-dataset`, `new-detector`,
  `use-example`, `find-results` and `export-results` (the chart is `docs/hints.md`).
- **A detector made from a typed description is tested as that description until it has enough labels**
  (issue #4758). Below 3 Goods and 4 Bads (or a Good and 16 Bads), Test, Find and AutoFind ranked by
  the average of the detector's Goods, and before its first Good gave nothing: Test refused it and
  AutoFind left it out. Autopilot meanwhile showed the typed description's own matches, which were
  better. Now a detector made from a typed description gives those same matches, its text sort at its
  Threshold, from before its first vote until a trained detector takes over. On COCO photos (720
  sessions), on those first votes, what it returns scores 0.56 / 0.44 / 0.54 F-beta at beta 1/4, 1 and
  4, against the average's 0.43 / 0.28 / 0.35; over votes 1-10 that is +0.08 / +0.09 / +0.14. A
  detector made from media examples or a labels file still gives the average of its Goods. The Test
  view and the Find Results dialog say which one ran, and the Dashboard's Test and Find buttons now
  take a detector with no labels when it was made from a typed description. `label_quota.tier` has a
  new value, `query`, and the command line a new `detector_query` event, beside the
  `detector_centroid` event it already emitted.
- **A new sort example in Autopilot's "Update Sort Example?" prompt now changes the detector, not
  just the screen** (issue #4801). When you supplied a different sort there, only the Train view
  sorted by it: the detector kept its old description, so Test, Find, AutoFind and the next Train
  session still used that one. A new description is now saved to the detector. A media example
  picked there is saved too, as an example that steers the sort without counting as a Good, and the
  detector stops using its old description. Typing in the Manual tab's sort bar still only sorts
  the view.
- **A detector no longer gets worse the moment it starts learning** (issue #4785). Until you have 3 Goods and 4 Bads, Test ranks by the average of your Goods; after
  that a trained detector takes over. On faces that first detector used to rank the person you are
  looking for noticeably worse than the average it replaced, and Find dipped for the next few votes.
  The trained detector now starts from that average and moves away from it only as your votes give
  it reason to. On FHIBE's faces what Find returns over the first 50 votes improves at every
  Threshold preset (mean F-beta +0.04 to +0.07), and on COCO photos slightly (+0.004 to +0.007).
  Region detectors (DINOv3 patches) rank slightly better and return about the same.

- **Moving the Threshold redraws a text or example sort's line on the spot** (issue #4760).
  A typed query's line has followed the balance since #4603, and an example sort's since #4732,
  but both were drawn only when the sort ran: moving the Threshold afterwards left the old line,
  and the count above it, on screen until you sorted again. The line and its count now move as
  soon as the server has the new balance, over the same ranking, without re-scoring. The
  selection, the loaded rows and Autopilot's picks stay as they were. New route
  `GET /api/sort/line`; the three `example-sort-{by-id,server,origin}` routes now return a
  `sort_token` (still with the whole ranking).

- **An example sort and a detector with too few labels no longer count your own examples as what stands out**
  (issue #4779). Their line keeps about as many images as stand out from the rest, and it counted the
  whole collection: your starting photos and every image you had voted on, which sit at the top of
  their own ranking. With one example of a face toward the false-negative end of the Threshold, the
  example sort kept your photo and nothing new in 63% of sessions; it now leaves your examples and
  votes out of its count and keeps something new in all but 14%. Autopilot's picks are unchanged.
- **A detector with too few labels no longer stops at one standout image** (issue #4783). Below 3 Goods
  and 4 Bads, the line keeps everything above the clearest break at the top of the ranking (#4759). When
  one image stands far above the rest of the match, the clearest break is right after it, and the line
  kept only that image. From the middle of the Threshold toward the false-positive end, the line now
  looks past a standout to the next clear break. On the collection you labelled that standout is
  usually your own example, so this is where it shows most: with one example of a face, sessions where
  the line keeps nothing new fall from 45% to 22%. Toward the false-negative end the
  line still keeps the standout alone.
- **A detector with too few labels keeps all of a clear match, not just its top image** (issue #4759).
  Below 3 Goods and 4 Bads, Test, Find and AutoFind keep about as many images as stand out from the
  rest (#4732). On faces that kept one of a person's three or four other photos, because their photos
  stand out from the crowd by little more than the crowd's own closest faces do. The line now also
  looks for the clearest break at the top of the ranking and never cuts above it, so the same Find
  keeps about three. A Find over another collection gets this now. On the collection you labelled, your
  own Goods top the ranking and the break usually falls just below them, so there the line mostly keeps
  what it kept before (#4779).
- **A detector with too few labels returns the images that stand out, not half the collection**
  (issue #4732). Below 3 Goods and 4 Bads, Test, Find and AutoFind rank everything by the Goods'
  centroid. Its line used to sit where the scores split into two groups, which on a rare target
  splits the non-matches: with one photo of a person in a 5,400-face collection, the person's other
  photos ranked first and the line still kept about 2,300 faces. It now keeps about as many images as
  stand out from the rest, the rule a typed query's line uses, so the same Test keeps one to three
  faces. The Threshold moves it: more toward false positives, fewer toward false negatives. An
  example sort draws the same line. Autopilot's picks on an example sort are unchanged.

### Added

- **Collapse to photos** (issue #4751). In Train and Test, a Face dataset whose import also made an
  Image dataset has a **Show: Faces | Photos** switch under the list's header. **Photos** shows the
  ranking as the photos the faces were cut from: each photo once, in the place of its best face,
  with every ranked face of it outlined (faces under the line drawn faint) and a small chip of each
  face below it. A face on a photo works like its card in the list, so clicking it selects it (or,
  with hover focus, votes it), and votes stay on faces. So do the counts and Test's **Browse**,
  **To Dataset** and **Export**: the list says so while it shows photos. If the Image dataset isn't
  loaded, the list offers to load it. The server groups the whole ranking before paging it
  (`GET /api/sort/collapsed`), so a photo is never split across pages, and `/api/find-label` now
  hands back a `sort_token` for its ranking too.

- **Show in photo** (issue #4750). In Train and Test, a face from a multi-dataset import that
  also made an Image dataset has a **Show in photo** button under it, and in Train its
  right-click menu has the same entry. Either one opens the photo the face was cut from over the
  ranking, with the face outlined. **← Back** or Esc returns to the face, with the ranking and
  selection as they were: the window reads the photo out of the Image dataset without switching
  the active dataset. If the Image dataset isn't loaded, the window offers to load it.

- **The server can find a face's photo** (issue #4749). For a face crop imported in the same
  multi-dataset import as its photos, `GET /api/medias/<id>/source` returns the photo as an item
  of the "– Image" dataset beside it, with the face's box in it; `POST /api/medias/source-batch`
  does a whole page in one request. It works the same for any converter output whose source
  dataset came in with it (a video frame and its video). The photos' dataset has to be loaded; if
  it is not, the reply names it so it can be loaded first. Only a dataset you can read is
  searched. Nothing in the app calls these yet: they are the server half of opening a face's photo
  and of grouping faces by photo.
- **A face crop knows where it sat in its photo** (issue #4748). Every face the **Images → Faces**
  converter cuts out now records its box in the source photo, kept with the dataset, and the
  face's details show it as **Source Box** (fractions of the photo's width and height). Faces from
  a folder or demo import also show their **Detection Confidence** now; that row was being dropped
  on the way in. This is the groundwork for opening a face's photo with the face outlined.
- **The Dashboard keeps a multi-dataset import's datasets together** (issue #4747). The datasets
  one import produced (say "Photos – Image" and "Photos – Face") now sit next to each other in the
  dataset table and the top bar's dataset menu, whichever column you sort by, placed where the
  first of them would sort. Each shows a small badge with the kind of media it holds (Image, Face,
  Document…); hover it to see the datasets it was imported with. Behind it, every dataset's entry
  in the registry records which import it came from (`import_group`) and its category
  (`output_category`), and `GET /api/datasets/registry` returns both. Datasets imported before
  this change show no grouping.

### Fixed

- **A face in Train or Test fills the pane and can be zoomed** (issue #4771). A face crop was
  shown through the document viewer, which clipped it to a 300×150 box and offered no image
  toolbar. It now opens in the image viewer, with zoom and rotate, as does any media type that
  has a thumbnail and no viewer of its own. The Marquee is not offered on a face: its embedder
  reads the whole crop, so a drawn box would train nothing.

- **`--pipeline` honours `--user`, `--progress-format`, `-v` and the admin overrides**
  (issue #4753). A pipeline run started before those flags were applied, so
  `--pipeline p.yaml --user bob` ran as the `default` user without asking for
  `--api-key`, and `--progress-format json` still printed prose. The flags now
  apply exactly as they do to `--autodetect`. `--stream-results`,
  `--keep-negatives` and `--label-importer`, which the YAML file declares, are
  refused beside `--pipeline` rather than ignored. The `⏳ Initializing
  VTSearch…` banner now goes to stderr, so a `--progress-format json` run's
  stdout (`--autodetect` or `--pipeline`) is NDJSON from its first line, and
  piping it into `jq` no longer fails on that banner.
- **Changing the balance during Autopilot no longer knocks Stable off green**
  (issue #4745). Stable counts the items that cross the line between one
  detector and the next. A balance change moves the line without any detector
  changing its mind, but the next vote's detector was compared, at the new
  line, with one read at the old line, so every item between them counted as
  a change of mind. That could hold Stable yellow and send Autopilot back to
  Refine Boundary. The first detector after a balance change is now the one
  the next is compared with.

## 2026-10-09

### Changed

- **A Good on a document collection is ~0.5 s faster on a GPU server** (issue #4516). After a
  Good, the server checks the geometry of ~2,500 (mark, page) pairs. Those fits ran one after
  another on one CPU core, and most of each fit's time went to statistics over a few dozen
  points. The fits now run on 4 threads and the statistics take less time. On a V100 a Good
  takes ~1.4 s at 5,000 pages (was 1.9 s) and ~1.6 s at 50,000 (was 2.1 s). Rankings are unchanged.

- **A plainer Update Sort Example? prompt** (issue #4721). Autopilot's resort prompt no longer
  opens with a focus ring on its big Keep button (it took focus when you were voting with the
  arrow keys, so it read as the recommended answer, and the next Space or Enter chose it); focus
  goes to the dialog itself, and Tab still reaches every control. The paragraph at the top is now
  one line of read-only fields, **Clicked**, **Positives** and **Sort**, and Toasty, below the
  dialog, explains: how many positives Autopilot needs before it can move on, and that you can
  keep going or try a different sort. The left side has a **Keep clicking:** heading over a
  **Continue** button, which no longer names the sort or the number of labels before the next
  prompt; the right side's heading is **Supply a different sort:**, and **Browse Media…** and
  **Upload File…** share a line. The hint is `resort-prompt` in the `hidden_hints` setting.
- **Tabs look like tabs, and form labels read alike** (issues #4718, #4726). Every horizontal tab
  strip (New Detector, Add Dataset, the Dashboard's Drafts / AutoFind, Export, Choose MediaClipper,
  Keyboard Shortcuts, and the left panel's **Manual** / **Autopilot** in Train and **Autopilot** /
  **Review** in Test) now draws folder tabs: each tab an outlined box, the inactive ones shaded,
  the active one open into the content below with an accent edge on top. New Detector's
  **Text** / **Image** tabs sit in smaller type than the **Example:** label above them. Field
  labels across the app end in a colon (**Media type:**, **Dataset name:**), and New Detector's
  **Threshold:** label matches them. The text boxes now carry their instructions (**Describe what
  this detector should find**) in place of a faint example and a line under the box, and
  **Detector name** can be left blank: the detector is named after its example (or, on the
  Trained tab, the imported file), numbered past any detector that already has that name.
- **No stall report for a slow import at startup.** On a cold page cache the scikit-learn import
  (through pandas, pyarrow's shared library) held the GIL for just over a second, and the stall watchdog
  wrote every thread's stack to the terminal of a routine `python app.py`. The watchdog's bar is now
  `VTSEARCH_STALL_STARTUP_MS` (5 s) from the ML imports until **VTSearch is ready**, so a startup that
  takes minutes is still reported and a routine import is not; the `diagnostics config` line reports it
  as `watchdog_startup=`, and a `stall:` line from that window says `bar 5000ms`.
- **New Detector keeps a preset media type and the Threshold under Advanced** (issue #4717).
  When a selected dataset has already set and locked the detector's **Media type**, the field
  moves from the top of the Blank form to **Advanced ▾**, unlock button and all, and stays there
  if you unlock it. The **Threshold** moves under **Advanced ▾** on both tabs; it still starts on
  your last pick. A media type nothing has set stays at the top of the form.
- **Toasty's hints, and Toasty is now searching** (issue #4680). The logo, favicons and every
  King Toasty are now Toasty with a magnifying glass. He also stands beside the next thing to
  click, with a speech bubble saying what to do and why, in place of the Dashboard's long dotted
  arrows. On the Dashboard, one step at a time: **+** to add a dataset, select a dataset, a warning
  when the selected datasets mix kinds of media, **+** to make a detector, select a detector, a
  warning when the dataset and detector are for different media, **Train** for a new detector,
  and **Test** or **Find** for a trained one. In the Train view he asks for your first vote while
  Autopilot runs on a detector with no labels (replacing the faint "Use ← / →" line), and the
  **Detector Trained** and **Nothing Left to Label** dialogs are now his hints under the top bar's
  **Dashboard** button; any further vote sends him away. Each hint goes when its step is taken,
  and has **Hide this hint** and **Hide all hints** boxes kept in your settings (`hidden_hints`,
  `hide_all_hints`); **Settings → Appearance → Toasty's hints** has **Hide All** and **Show All**.
  Notifications show his face too: happy, surprised on warnings, sad on errors. The
  `label_hint_dismissed` setting is gone, and `/favicon-smile.ico` (the plain favicon smiles
  already) now 404s.
- **Train and Test fold either side panel to a strip, and open with both folded** (issue #4673).
  The left panel's fold (Autopilot's collapse, Train only until now) comes to Test's Autopilot tab,
  and the right panel gains one in both views. Each side folds to a thin strip on its own: click
  the strip, or drag its divider out, to open it, and the ◀ / ▶ at its top folds it again. The
  left folds on the Autopilot tab only, since Manual and Review are driven from its list. Both
  start folded, leaving the item in the middle the room, and each remembers your choice; the
  Settings modal's Appearance tab has **Hide left panel in Train and Test** and **Hide right panel
  in Train and Test** in place of Autopilot's **Hide autopilot panel**. A test that reaches
  **Done!** opens its result on its own. The `hide_autopilot` setting is now `hide_left_panel`,
  beside a new `hide_right_panel`, both `true` by default; a saved `hide_autopilot` is not
  carried over.
- **Choose a detector's Threshold when you create it, and Autopilot follows it** (issue #4665).
  The New Detector form (Blank and Trained) now has the Threshold control, the same three radios
  from False Positives to False Negatives as the Manual tab. The choice is saved with the detector,
  and Autopilot, which has no Threshold control of its own, draws the line, picks and checks at it.
  Moving the Threshold in Manual or Test saves the new choice on the detector too, so each detector
  keeps its own instead of all of them sharing your last one. The form starts on your last pick. A
  detector made before this change, or by AutoFind or the CLI, uses your last pick until you set
  one. Combine keeps the sources' Threshold when they all agree. Find, AutoFind and
  `--autodetect` draw each detector's line at the Threshold it keeps.
- **Add Dataset hides its tab bar when there is only one tab** (issue #4669). A deployment that
  hides all but one importer category (with `hidden_plugins` and a solo media type, say) used to
  show a one-tab bar above the form. The modal now opens on that category with no bar. Its importer
  sub-tabs still show if it holds several, and when it holds one the dialog opens on that importer's
  form, which is no longer indented.
- **A detector on a dataset that can't search by text needs an example item** (issue #4666). The
  New Detector dialog used to let a text-only detector through with a warning that Autopilot
  could not start until it was trained. **Create** now stays disabled until you add an example
  item, so Autopilot always has a first sort.

### Added

- **The command line makes several datasets from one importer run** (issue #4707). The
  Multi-Dataset import has a headless form: `--autodetect --importer <name> --outputs '<json>'` (a
  list with one object per dataset, in the shape the web API's `outputs` entries take) and an
  `outputs:` list under a pipeline file's `importer:` block. The importer runs once and every
  entry becomes its own dataset, named `"<name> – <Category>"` unless the entry names it: saved to
  the dashboard (unless `--tempimport`), scored by the AutoFind detectors that reach its media
  type, and exported on its own, each results set carrying a `dataset` block; `{dataset_name}` in
  an exporter field is the dataset's name, and a `--filepath` without it gains the name before the
  extension so the files stay apart. A dataset no detector applies to is skipped with a note and a
  dataset whose import failed is reported while the others still run (the run then exits
  non-zero). The dry-run plan lists the datasets; `--progress-format json` gains `dataset_start`
  and `dataset_failed` events. See [`docs/CLI.md`](docs/CLI.md).
- **Multi-Dataset import: several datasets from one folder** (issue #4703). A **Multi-Dataset** box
  above the *Dataset media type* dropdown on the Folder, Manifest, Local Folder and Local Files
  importers (and on any importer with a media-type field) replaces the dropdown with a
  **Datasets to make** list, one row per kind of media (Image, Audio, Video, Text, Document, Face),
  pre-ticked from what the folder scan finds. The folder is read once and every ticked row becomes
  its own dataset, named `"<name> – <Kind>"`, with its own Dashboard row, Cancel and AutoFind run;
  each row's **Details ▾** holds that dataset's own Advanced settings. **Document** makes an image
  dataset of the rendered pages (or extracted text), **Face** a dataset of the faces cropped from
  the images. The API takes the same list as `outputs` on `POST /api/dataset/import/{importer}`,
  `import-local-folder` and `import-local-files`, and answers with `task_ids`, one per dataset;
  importers report `supports_multi_output`. The URL-archive importer downloads and extracts its
  archive once for every dataset it makes.

- **Find Results get their Browse map ready while you read them** (issue #4683). While the Find
  Results dialog is open, the server lays out the map its **Browse** button opens for the Good
  results, but only when nothing else is running: no dataset or detector load, no other Find, map
  build, sort or evaluation. Pressing Browse then opens the map at once, or picks up the build
  where it has got to, instead of starting it. If the server is busy when the dialog opens, the
  map is started once the other work is done, as long as the dialog is still open. A map of
  selected items from the same dataset that you are already looking at is left alone.
- **The command line can delete what it imports once AutoFind has run** (issue #4674).
  Settings › **AutoFind** gains **Delete the dataset after AutoFind**, under **Command Line**,
  off by default. With it on, `python app.py --autodetect` (or `--pipeline`) deletes the dataset it
  imported once its detectors have run and the results are exported, so a nightly run no longer
  fills the dashboard. A run with no AutoFind detector to run, one that fails, and one pointed at a
  dataset already on the dashboard keep it, and AutoFind started inside the app never deletes. The
  setting is per user (`autofind_cli_delete_dataset`; a `--settings` file can set it for a run
  without `--user`), and a deleting run reports a `dataset_deleted` progress event.
- **Autopilot-only servers** (issue #4666). An operator can set `--autopilot-only`,
  `VTSEARCH_AUTOPILOT_ONLY=1` or `"autopilot_only": true` in the server settings file to keep
  Train and Test on their Autopilot tabs. Train's Manual tab and Test's Review tab are removed,
  and neither view shows a tab bar. Settings ▸ Server reports the switch, and the startup banner
  names it when on.

### Removed

- **Imports no longer show a time-left estimate, and the switches around it are gone**
  (issue #4667). The estimate on dataset imports, staging imports and labelset
  missing-media fetches swung too wildly to trust, so it is gone for everyone; those bars
  still fill, count and name their step, and every other progress bar keeps its estimate.
  With it go the operator switch that hid it (`--hide-ingest-eta`,
  `VTSEARCH_HIDE_INGEST_ETA`, `"hide_ingest_eta"` and its Settings ▸ Server row) and the
  per-deployment timing profile that tuned the progress bars' pacing
  (`VTSEARCH_TIMING_PROFILE`, `VTSEARCH_TIMING_RECORD`,
  `scripts/profiling/tune_timing_profile.py`). A server started with `--hide-ingest-eta`
  must drop the flag, which is no longer accepted; the two environment variables and the
  settings key are ignored. Every bar now paces from the weights the app ships with.

## 2026-10-08

### Changed

- **Too few labels give the Goods' centroid, not a half-trained detector** (issue #4643). Test,
  AutoFind, Find and the CLI used to train a detector from the first Good and Bad, so a detector
  with 3 Goods and 1 Bad could be tested or exported. Below 3 Goods and 4 Bads (Autopilot's own
  opening quorum), they now give the Goods' centroid: everything ranked by how close it is to the
  average of the Goods, cut where the scores split, with no Bad needed. One Good is enough to test
  a detector, and the Test view and AutoFind results say when the centroid was used and how many
  more Goods and Bads a trained detector needs. The Threshold control does not move the centroid's
  line. Labels still save on every vote, and Export labels is not gated: whatever imports the labels
  gets the same rule. The Train view's own sort is unchanged.
- **Autopilot's Hard and New picks go where the detector is least sure** (issue #3546). They now
  sample where the detector's own model puts even odds on an image being a match, instead of a fixed
  depth below the line that had stopped following the detector. In simulation that finds about 3 more
  matches per 150 votes at every balance setting; 38% of Hard picks are matches (was 19-24%), and the
  final detector is as good or better. The `hard` phase's help text now says what it does.
- **Autopilot stays Done once it gets there** (issue #4621). Labeling on after **Done!** used to
  drop the phase panel back to **Refine Boundary** whenever a vote knocked an indicator off green,
  then jump it forward to Done again when the indicator recovered. Done now stays checked, and a
  seventh step, **Keep Improving.**, takes over: its light shows the lowest of Smart, Stable and
  Span, and its line says whether Autopilot is offering boundary items or diverse ones, or that all
  indicators are green. What Autopilot picks is unchanged.

- **A text sort's green region follows the balance** (issue #4603). At a
  balance of beta 1 or below, a typed query's line now keeps about as many
  images as the sort has matches, times 3/8 at the 1/4 preset and 1 at the
  balanced one. The count is estimated from the scores alone: what stands
  above the bulk's median + 4 robust sigmas beyond a Gaussian bulk's share.
  The guarded line kept about the same set at every balance, about four times
  the matches at COCO Better's prevalence. Priced on 144 classes at 0.1%,
  0.44% and 2% prevalence, the typed query's set gains +0.13 to +0.30 F-beta
  at beta 1/4 and +0.01 to +0.13 at beta 1. At beta 4 and above 1 the guarded
  line stays. That set is what a user sees through Autopilot's whole opening,
  a median ~40 clicks (#4605). Autopilot's sampling cut (`acq_threshold`) does
  not move, so a session's picks are the same at any balance.

- **A text sort's green region ends at the guarded line, and Autopilot still
  samples at the midpoint** (issue #4136; the rule is #3826's). A typed query's
  cosine sort is usually one broad mode with the matches as a thin shoulder, so
  the two-Gaussian midpoint every text sort used to draw split the mode and
  painted a median 43% of the list green, 12–54× the true matches. The line is
  now the guarded rule: the mixture's midpoint only when its two components are
  separated, otherwise the bulk's median + 3 robust sigmas, which paints about
  the matches (F1 0.17 → 0.39 on 1,120 labelled sorts; better at the 1/4 and 1
  balances and a tie at 4). On a query that matches most of a collection and
  that the embedder does not separate ("a person" on a photo set), the line
  admits only the top of the matches; that trade is documented, not fixed. The
  sort response now carries `acq_threshold`, the midpoint, beside `threshold`,
  and Autopilot's Bad phase reads it, so the opening's picks are exactly what
  they were before this change (the guarded line as the *sampling* position
  made the first detectors worse in an A/B). `VTSEARCH_TEXT_SORT_CUT=gmm_midpoint`
  restores the plain midpoint for display.

- **Test takes exactly one dataset and one detector** (the Dashboard's action bar).
  With two datasets or two detectors ticked, Test used to stay enabled and quietly open on
  the first ticked pair; it is now greyed out with *Select exactly 1 dataset* (or
  *detector*), as Train is. Find still takes any number. The reasons shown under the
  Train / Test / Find buttons were also reworded to fit under them: two had been cut off
  with an ellipsis (*Detector has no training labels*, and Train's *Frozen: move to Drafts
  to retrain* for an AutoRun detector), and the tooltips now name the Train and Test views.

- **Testing a detector checks deeper below the line** (issue #4542). When the detector
  has a class model, the Test autopilot's *Check the misses* step now keeps drawing picks
  from deeper bands until it has spent its 40, instead of stopping at the first band that
  turns up nothing: the share of all the matches found was usually overstated before, and
  is now right three times in four or better, for about 30 more picks. A detector with no
  class model (a structural or document one) still stops at the first empty band, and its
  result now gives the share found in words only and says it is unmeasured below the
  bands checked.

- **Find is now Test, and the AutoRun button is now Find** (issue #4525, the
  last slice of #4520). The Dashboard's big button that scores a dataset and
  tests a detector's line on it reads **Test**, and its view lives at
  `/test/<dataset>/<detector>`; an old `/find/...` link lands on the
  Dashboard. The third big button, which runs every ticked detector on every
  ticked dataset as AutoRun does, reads **Find**. Test carries a new flask
  icon, and Find the magnifier Test used to carry. The keyboard help's *Train /
  Find* tab is *Train / Test*, and the Browser's way back is **← Back to
  Test**. In the user guide, *Find: testing and reviewing* is now *Testing a
  detector*, and the step-by-step's Step 4 tests the detector. The API keeps
  its names (`/api/find-label`, `find_mode`, the `find` SSE channel).

- **Document search without a GPU is ~9x faster per click at 50,000 pages** (issue #4514).
  A vote on a document collection served from a CPU took about 2 minutes at 50,000 pages:
  each click converted the whole tile matrix to float32. The conversion now happens once
  when the collection's pages are first scored, so a Good takes ~14 s and a Bad ~3 s
  (8 cores; ~10 s and 0.1 s at 5,000 pages). That first search is ~30 s slower at 50,000
  pages, and the CPU server holds twice the tile matrix in memory. Rankings are unchanged.

- **A document ranking no longer depends on the machine the server runs on** (issue #4481).
  The same detector used to order near-equal pages differently on the GRID's AMD and Intel
  nodes, because their math libraries rounded the page vectors differently. The server now
  uses one set of OpenBLAS kernels on every x86 machine (`OPENBLAS_CORETYPE`, see
  DEPLOYMENT.md), and orders Stage 1 on an exactly recomputed score. Which pages are returned
  did not change; only the order among near-ties did.

- **Autopilot checks the line when your labels still overlap** (issue #4496).
  When the detector scores your Good and Bad answers close together (the
  labels line's separation below 1.5, from 10 votes on), Autopilot opens the
  spot check itself, once it has started learning, with a line saying why, and
  asks again 25 votes after the last check if they still overlap. In Manual,
  the **Check 5 picks** button turns primary with a note. Priced at equal
  clicks, prompted sessions returned far fewer wrong images and found more
  right ones (`docs/experiments/2026-10-05-weak-check-4496/REPORT.md`). The
  balance payload carries `separation` and `check_due`.

- **Document collections stop on a dry run** (issue #4488). On a collection
  of document pages (`sift_vlad_doc`), Autopilot runs four phases: after the
  initial goods and bads it offers the detector's own best matches, re-ranked
  after every vote and with no 20-good target, until 16 in a row are not good;
  then it is **Done!** and says **Detector Trained**. There is no Refine Boundary
  or Explore Diversity phase there. On the Manual tab the Smart, Stable and
  Diverse indicators give way to one readout, **Dry run n/16**. Those
  indicators scored a page-vector model the document ranking does not use, at
  the structural detector's threshold. `GET /api/labeling-status` gains
  `stop_rule` and `dry_run`.

- **Find returns a real set from the first clicks** (issue #4492). Early in a
  session the Threshold's line used to keep a single image for about 15 clicks,
  because the model of your labels was held to a fixed minimum width that an
  early detector's scores are narrower than. The minimum now follows the
  collection's own spread, so after a handful of votes the line keeps a set of
  sensible size: at balanced, around 30 to 45 images where it kept 1.
- **The Threshold's outer radios lean further** (issue #4448). The False
  Positives radio is now F-beta at 4 (was 2) and the False Negatives radio
  F-beta at 1/4 (was 1/2); the middle stays balanced. On the same detector the
  three now keep about 81, 47 and 26 images where they kept 58, 47 and 38, so
  the choice makes a visible difference. A detector saved on an old outer
  radio shows on the new one on the same side.
- **The Threshold's line comes from your labels alone, in Train and in Find**
  (issue #4452). The line under a balance is no longer a count of the top of
  the ranking: VTSearch learns from your votes' held-out scores how high a
  match and a non-match tend to score, estimates how common matches are in the
  collection being searched, and draws the line where the balance your radio
  asks for is best for a collection like that. It keeps every item above the
  line, possibly none - Find on 200 images with nothing like the target used
  to return the top 26-128 of them, all wrong, and now returns next to nothing.
  Nothing is stored but the labels, so an exported labelset draws the same
  line on another collection or with another embedder. The spot check never
  moves the line any more (it is advisory at every radio): it measures, and
  its picks train the detector like any vote. The balance state's `count` is
  what the line keeps of the ranking scored last, and `shape` is always
  `advisory`.
- **The spot check's effect on the line follows the balance** (issue #4427).
  At the precision-leaning and balanced presets (beta 1 and below) the check
  is advisory: the walk runs as an audit and reports its ranges, its votes
  stay ordinary votes, and the line keeps the balance's own count instead of
  moving to the walk's end. At the recall-leaning preset (beta 2) the walk
  may only trim the line - it audits the bands holding it and steps shallower,
  never deeper - and the line keeps the set it ends on. Priced on the withheld
  images above the threshold the app holds: the old walk lost 0.06 / 0.03 of
  F-beta at beta 0.5 / 1 by buying recall with bands that were mostly wrong;
  advisory gains 0.09 / 0.04 over it there, and trimming is never worse and the
  best at beta 2. The balance state and `GET /api/balance` carry `shape`
  (`advisory` or `trim`) and `audited` (the set the walk ended on); the check
  modal and the balance control say which set the ranges describe.

- **Reverted the day after: Autopilot's picks sample at the line − 4 re-cut
  again under the balance** (issue #4427). The half-argmax cut below was priced
  on the rank-count reading of the line; on the objective (the withheld images
  above the threshold the app holds) it was worse at every preset, because its
  harvest thins the unvoted top and the kept set's edge score climbs.
- **Autopilot's picks sample higher under the balance** (issue #4409, the
  pricing in `docs/experiments/2026-10-01-acquisition-fbeta-4409/REPORT.md`).
  The acquisition cut the Hard / New picks sample around is now the score at
  half the depth of the mixture's F-beta argmax over the unvoted ranking
  (`ACQUISITION_ARGMAX_FACTOR`), carried on the learned sort's
  `acq_threshold` as before; it can sit below the line. On the bench that
  finds about nine more positives per 150 clicks than the old cut four
  inclusion steps above the line, with the returned set's F-beta up and AP up
  0.02–0.03 at every preset. With no mixture estimate, and under the
  deprecated floor, the old cut stands.
- **The Threshold control is a balance, not a precision floor** (issue #4413,
  the owner's ruling of 2026-10-01 after #4411 priced it). The three radios
  under the False Positives … False Negatives spectrum now pick how to weigh
  precision against recall - F-beta's beta 2 (lean to recall), 1 (balanced,
  the default) or 0.5 (lean to precision) - and the line keeps the set with
  the best estimated F-beta: before any spot check the vote-anchored
  mixture's F-beta argmax, capped at the top 128 (beta 2) or 32 (beta 1 and
  0.5); after one, the band where the check's F-beta estimate peaked. The
  check walks the ranking in bands as before but ends at the peak instead of
  at a floor, and reports the kept set's likely precision *and* recall
  ("Checked · likely 55–80% right, about half of them found (checked 15) ·
  48 kept"); nothing is "confirmed" or "short" any more. The Find Stats chart
  no longer draws a floor line. Wire: `GET|POST /api/balance` (`beta`,
  `status` unchecked | checked, `count`, `precision`, `recall`, `fbeta`,
  `schedule`, `threshold`, `n_returned`, `line_preference`); every response
  that carries a detector's line carries `balance` beside `floor`; a
  `/api/precision-check` under the balance finishes `checked` and carries
  `beta`, `fbeta` and `recall`. Settings: `beta` (0.25–4, default 1) and
  `line_preference` (`balance`, the default, or `floor`). **Deprecated:** the
  `min_precision` setting, `GET|POST /api/min-precision` and the floor's
  `confirmed` / `short` states draw the line only under
  `line_preference: "floor"`; they stay for one release and then go. Headless
  runs (the CLI and AutoRun) export the balance's unchecked set and say so
  ("exports its top 32 unchecked (at F1)"), with `beta` on the
  `detector_unchecked` event and `balance` beside `floor` in their results.
- **The GPU stack moves to CUDA 12.9, RAPIDS 26.8 and pandas 3** (issue
  #4390). `pyproject.toml` now pins `pandas>=3` (it was `<3`, #4381), and the
  GPU install moves with it, because cudf, which cuML depends on, only takes
  pandas 3 from RAPIDS 26.8, and RAPIDS 26.x needs the CUDA 12.9 libraries
  that only torch's `cu129` wheel pins. `scripts/install.sh` now picks `cu129`
  on Turing-or-newer cards with a driver at CUDA 12.9 or later, and installs
  `cuml-cu12>=26.8` on that tag only; on `cu118`..`cu128` the cuML step skips
  itself with a message and the app runs UMAP / k-means on the CPU. A Volta
  card (V100) keeps `cu124` torch and loses GPU UMAP / k-means; a venv built
  before this change keeps working as it is, but its next `install.sh` run
  needs a driver at CUDA 12.9 to keep cuML. The two CUDA Docker images move to
  `nvidia/cuda:12.9.1-runtime-ubuntu24.04` with `cu129` torch, which raises
  their host-driver floor to CUDA 12.9 (575+) or the R535..R570 branches and
  drops Volta hosts (see [Choosing an image](docs/DEPLOYMENT.md#choosing-an-image)).
  pandas 3 turns on copy-on-write and the string dtype by default.
- **Python 3.11 or later is now required** (issue #4385). Python 3.10 reaches
  end of life in October 2026, so `scripts/install.sh` now refuses it, and pip
  will not install VTSearch on it. A 3.10 venv needs rebuilding on 3.11+
  before its next install. The Docker images move with it: the CPU images run
  on `python:3.12-slim`, and the two CUDA images on
  `nvidia/cuda:12.5.1-runtime-ubuntu24.04` with Python 3.12, which starts only on
  a host driver new enough for CUDA 12.5 (555+) or from the R535 or R550
  branches (see [Choosing an image](docs/DEPLOYMENT.md#choosing-an-image)).
- **The Find Stats chart no longer claims an "at least"** (issue #4360). Its
  **Estimated (at least)** curve is gone, with its legend entry, its dot and
  the *No estimate yet* notes: the estimate behind it could not back the bound
  it was labelled with. The chart now draws only what you checked by hand, the
  Threshold, the line, and the spot check's likely range for the set the line
  keeps. `GET /api/find/stats` drops `estimated_precision` from each curve
  point and `estimate_status`, `calibration_positives` and
  `min_calibration_positives` from the response.

### Added

- **AutoRun is now AutoFind; its ⋯ run opens no dialog, and Find Results
  gains Browse** (issue #4615). The Dashboard's **AutoRun** tab, the detector
  ⋯ menu's **Move to AutoRun**, the dataset ⋯ menu's **Run AutoRun** and the
  Add Dataset dialog's checkbox all say **AutoFind**, as the Settings tab
  (formerly *Auto-Find*) and its exporter do. AutoFind is the unattended path,
  the app's twin of the command line's run: a dataset's ⋯ **Run AutoFind** now
  ends with the same notice an import's run gives (*AutoFind finished on
  "Birds": 12 hits*, with **View results**) instead of opening the results
  dialog. The big **Find** button still opens its results as they land, and
  its runs are called Find on the dataset row and in their notices. The
  dialog, now **Find Results**, gains a **Browse** button that lays the listed
  items (Good, Bad or Both) out in Browse as a map of their own; **← Back to
  Find Results** returns to the Dashboard with them open again. The API
  follows the name: `POST /api/datasets/registry/<id>/autofind`,
  `GET /api/autofind/runs/<run_id>`, the import form's `autofind` flag, the
  `autofind` block on a run's `loading-tasks` row (whose `trigger` is now
  also `find` for the Find button's runs) and the `autofind_on_import`
  setting, which starts back at its default (on) for anyone who had turned
  `autorun_on_import` off. The autorun *processors* (`/api/autorun-extractors`,
  `/api/autorun-localizers`) are a different thing and keep their names.

- **Run your own function when an import finishes** (issue #4616). A server
  admin can name functions with `--on-dataset-imported module:function` (or
  `VTSEARCH_ON_DATASET_IMPORTED`, comma-separated), and each is called with a
  `DatasetImported` event whenever a user's import from the web app succeeds or
  fails, for example to email them. The code lives outside this repository; the
  module only has to be importable on the server. A bad spec stops the server at
  startup (the env form warns instead), and there is no settings-file key for it.
  See [EXTENDING.md § Dataset-Import Hooks](docs/EXTENDING.md#dataset-import-hooks).

- **A finished test's verdict is kept on the detector** (issue #4526). Reaching
  Done in Find's Test autopilot saves the verdict with the detector, one per
  collection it was tested on: the share right and the share found as ranges,
  the balance, the date and the picks, never a score. The detector's **Stats**
  gain a *Tested on* section listing them, and the Dashboard's **AutoRun** tab
  shows each detector's latest under its name (or *Untested*). A retrain marks
  a verdict *out of date*; it stays. Opening Find again on a tested collection,
  with the detector and its ranking unchanged, resumes the test from the kept
  picks (back in the Review tab's piles). New route `POST /api/line-test/forget`
  resets a kept verdict, for the screenshot harness.

- **Find opens on a Test autopilot** (issue #4524). The Find view's left panel
  now carries two tabs, the Train view's Autopilot / Manual split applied to
  testing. **Autopilot** measures the detector's line on the collection in
  front of you with random picks from rank bands on either side of it, five a
  round, through the phases Score, Check the matches, Check the misses and
  Done, each with a light; the right pane shows the result as it forms (the
  balance's F-beta, the likely share right as a number, the share of all the
  matches found in words, a precision-by-count chart at band resolution, the
  picks by band) and at Done a verdict with three exits: **Move to AutoRun**,
  **Lean the Threshold** (what each balance would ship, from the same picks)
  and **Add Corrections and retrain**. **Review** is Find as it was: the ranked
  list under the line, the boundary walk, the Verified Good / Verified Bad
  piles, To Dataset, Export and Browse, with the test's picks already in the
  piles. The Threshold is frozen while a test phase runs, and its note reads
  this collection's result (or *untested*), never the check Train ran. Test
  votes never train the detector; **Add Corrections** marks the result out of
  date. New routes under `/api/line-test`.

- **An AutoRun button on the Dashboard runs the selected detectors on the selected datasets**
  (issue #4529). A third big button beside **Train** and **Find**, enabled on Find's rule (a
  dataset and a detector ticked, one media type, every detector trained), starts a background
  AutoRun on every ticked dataset with every ticked detector, loading a dataset first if
  needed. Drafts run as they are, without moving to the AutoRun tab. The first run to finish
  opens the AutoRun Results dialog and later ones offer **View results**. The API route behind
  it, `POST /api/datasets/registry/<id>/autorun`, takes an optional `detector_ids` list; without
  it, the dataset ⋯ **Run AutoRun** still runs the AutoRun tab.

### Removed

- **The Find view's Stats modal** (issue #4524). Its Training-domain overlap
  and Evidence coverage chips, its 2×2 of your checks and its precision chart
  now live in the Autopilot tab's result pane; the chart draws the test's
  ranges at every band edge instead of the *Checked by you* curve, which
  counted only what the boundary walk happened to serve.

- **The precision floor** (issue #4421). The precision/recall balance
  (#4413) is the only preference the line is drawn at, so the floor it
  replaced goes now rather than a release later. Removed: the `min_precision`
  and `line_preference` settings (a saved settings file that still holds them
  loads as before and the keys are ignored), `GET|POST /api/min-precision`,
  and the `floor` object every response that carries a detector's line sent
  beside `balance` - the learned sort's result, `/api/find-label`,
  `/api/find/stats`, the auto-detect, AutoRun and command-line results, and
  every `/api/precision-check` verb. Those carry `balance` alone, and the spot
  check runs only the balance's walk (its `check` object has no
  `min_precision`, and its status is `running`, `checked` or `cancelled`).
  `GET|POST /api/balance` no longer reports `line_preference`, and the
  OpenAPI spec now types `POST /api/balance`'s `beta` as a number.

### Fixed

- **A structural detector's Threshold line says how many pass its gate**
  (issue #4505). On a `sift_vlad` / `sift_vlad_doc` collection the line is
  the verification gate's boundary, but the state under the Threshold control
  read "Top 32 kept, unchecked" with a yellow dot however many items the gate
  kept. It now reads "N pass the verification gate", with no dot, since no
  spot check applies there; Find's stats chart says the same. The balance
  state every response carries reports `status: "gate"` with that count.
- **A structural detector no longer offers a spot check it cannot run**
  (issue #4489). On a `sift_vlad` / `sift_vlad_doc` collection the line is
  the verification gate's boundary, not a cut on a ranking, so there is
  nothing for a check to walk: **Check 5 picks** used to show in Train and
  fail every time ("No ranking to check"). The Threshold control now leaves
  it out wherever a check cannot start, and the balance state every response
  carries gains `checkable`.
- **On a small dataset, a spot check under the precision/recall balance no
  longer keeps every unvoted item whatever your picks said** (issue #4424).
  When the unvoted items numbered no more than the check's starting count
  (32, or 128 when leaning toward recall), the check ended on all of them at
  its first verdict. It now compares that set with the smaller one it has
  already audited and keeps whichever scores better. The smaller set wins
  a tie. Its recall is also no longer reported as everything found when
  the score model counts no match left among the unvoted items.
- **The media list no longer leaves a gap beside its last column of
  thumbnails** (issue #4347). Train fits the left panel to its thumbnail grid
  as it opens, but it measured the grid before the minimap strip beside it
  appeared. The strip then took its width from the grid, so the panel often
  showed one column fewer than it had room for, with empty space where the
  missing column should be. Dragging the divider fixed it only until your
  next visit to Train. The minimap now holds its place, as an empty strip,
  until there is a ranking to draw, and the list keeps room for its
  scrollbar before it needs one. Separately, the first time you open Manual
  in a new install (Train starts on Autopilot, which has no grid), the panel
  is now fitted to the grid as soon as Manual shows it.

## 2026-09-30

### Changed

- **The Dashboard's RAM / Disk bars appear only when they matter.** On the
  **Default** setting each bar now stays hidden until its free space is
  running low *for your datasets*: when it would hold fewer than three more
  datasets the size of your largest one (1 GB is assumed before you have
  any). A nearly full but enormous disk no longer raises the bar, and a
  half-empty small one can. Hovering a bar says how many more datasets fit.
  The bars no longer wait for your first detector, and **View** / **Hide**
  still show them always or never.
- **The precision floor is now the Threshold, a spectrum with three radios**
  (issue #4317). The **Lean: Complete / Centered / Correct** pulldown in Train
  and Find is gone. In its place, **Threshold:** heads a spectrum from **False
  Positives** to **False Negatives**, with a radio button under each third of
  it; the radios carry no words or numbers, and hovering one says what it
  does. The floors behind them are unchanged (10, 50 and 90%, the middle one
  the default). The **?** beside it is two short sentences, not a paragraph,
  and the note under it no longer names the floor: it reads *Top 32 kept,
  unchecked*, *Confirmed · …* or *Fell short · …*. Find no longer offers
  **Check 5 picks**: Find tests the threshold you set in Train, so the spot
  check lives in Train only. The Find **Stats** chart calls its floor line
  **Threshold**.
- **Each Autopilot phase has one progress light** (issue #4319). The current
  phase's marker is now a single light: a red circle, a yellow one past
  halfway, then a green check once the phase finishes, lined up with the
  checks the finished phases keep. The Find phases are paced by
  their vote target, Refine Boundary shows the lower of Smart and Stable
  (replacing its two dots), and Explore Diversity is paced against its
  coverage goal, now shown as *Diversity: 13/40*. The labeling-status span
  indicator reports that goal as `target`.
- **Required fields you haven't filled in are outlined in red** (issue
  #4311). A form that stars a field as required now marks the box you answer
  in as well: until it holds a value, it has a red border over a faint red
  tint. It looks normal again while you type in it, and stays normal once
  filled. This covers every plugin form (Add Dataset, Import Labels, Export,
  AutoRun, and the Settings importer and exporter), the drop zones for a
  required folder or file, **Combine Detectors**' name, and **New
  Detector**'s example. Add Dataset's **Folder to import**, always required
  but never starred, now says so. New Detector's **Detector name** stays
  unmarked: the app fills it in from the example.
- **Check the line from the floor control, and see how close it got** (issue
  #4273, the app half of #4272). Beside the precision floor's note, **Check 5
  picks** (29 at Correct) opens the spot check: a random pick at a time
  from the set the line keeps, in the order it was drawn, with no rank or
  score. Vote each one with → / ← or the Good / Bad buttons (↓ goes back to
  change one); the last vote sends the round. A round that falls short says
  *Not there yet: checking a shorter list* and draws a fresh one, and the
  check ends on the result. The note then reads *Confirmed · likely 55–100%
  right (checked 5) · 32 kept*, or *Aimed at Centered: likely 19–92% right
  (checked 5) · top 32 kept*, naming no cause. The Find **Stats** chart stands
  the same likely range at the line where it meets the floor. A range that
  later votes have left stale looks the same everywhere; only its tooltip says
  it was measured before them. The threshold line in the list and on the
  minimap is no longer dashed or marked *unpromised*: it keeps a set in every
  state. Cancelling a check leaves the floor as it was. A Find pass that
  reuses the detector's cached head (re-entering Find, or Find straight after
  training) now draws the floor's set too, rather than the head's old score
  cut, and can be checked.
- **A spot check, not an estimate, decides a detector's line and says how
  close it got** (issue #4272, the backend of #4267; the check's step in the
  app is #4273). Under a precision floor the line now always keeps a set: the
  top of the ranking, sized to the floor - the top 128 unvoted items at 10%,
  the top 64 at 25%, the top 32 at 50% and above. Nothing falls back to the old
  Inclusion 0 cut any more, and no floor empties the results. A **spot check**
  measures the set: you vote on a few random picks from it (5 a round at
  10-50%, 11 at 75%, 29 at 90%), and a bound on those picks either confirms
  the floor or, round by round, halves the set down to the top 32 and reports
  a **likely range** for how much of it is right - from your picks alone,
  never from the model. The check's votes are ordinary votes and train the
  detector. A finished result stays with the detector: later votes move the
  line along the new ranking at the same count, and the range is only marked
  *stale*. The floor's state is now `unchecked`, `confirmed` or `short`, with
  the count kept and the range, in every response that carries a line
  (`/api/min-precision`, the learned sort, `/api/find-label`,
  `/api/auto-detect`, `/api/find/stats`, the CLI's results); the old
  `promised` / `unreachable` / `insufficient_evidence` states and the
  calibration-positive gate are gone from it. New endpoints:
  `GET /api/precision-check`, `POST /api/precision-check/start`, `.../votes`
  and `.../cancel`; see
  [the spot check](docs/api/labeling.md#the-spot-check). AutoRun and
  command-line runs, where nobody can vote, export the unchecked starting
  set and say so (the CLI's `detector_unpromised` event is now
  `detector_unchecked`, with the set's size).

- **Tighter New Detector and Add Dataset dialogs** (#4305). The collapsed
  **Advanced ▾** toggle no longer takes a line of its own above
  **Cancel** / **Create** (or **Import**): it sits at the left end of that
  row, and the options it opens appear at the foot of the form, scrolled into
  view. In New Detector, a typed description now names the detector with your
  own words, first letter capitalised and "detector" on the end ("large
  books" becomes **Large books detector**, "NASA rockets" **NASA rockets
  detector**), instead of title-casing every word.

- **The precision floor offers three named floors: Lean: Complete, Centered or
  Correct** (issue #4298). The picker read **At least [50%] right**, with five
  percentages to pick from, which claimed a precision the cautious estimate
  behind the line rarely delivers exactly. It now reads **Lean: [Centered]**,
  with **Complete** (the old 10%), **Centered** (50%, still the default) and
  **Correct** (90%). The number is gone everywhere the floor is named: the
  note under the picker says *Confirmed*, *Aimed at Correct: likely 11–73%
  right (checked 5)* or *Top 32 kept, unchecked · aiming at Centered*, and
  Find's **Stats** legend reads *Floor: Correct*. What a check measured - its
  likely range - and the chart's axis stay numbers. A floor
  that is not one of the three - a 25% or 75% picked before, or one set from
  the command line or `POST /api/min-precision` - shows as the nearest of
  them, and the picker moves the detector to it once no sort is running. The
  CLI's `--min-precision` and the API still take any value.

- **The Export window says whether it is sending a detector's labels or
  Find's results** (issue #4079). The same window, with the same
  destinations, opens from the labeling view, the dashboard and Find, which
  read as one list mixing two kinds of exporter. Its title is now **Export
  Detector Labels** or **Export Results**, the button of a destination that
  opens a website says **Open Labels in …** or **Open Results in …** (it said
  **Open Labelset in …** everywhere), and the export messages count *labels*
  or *results* to match.

- **Inclusion is gone as a setting; every detector has a precision floor**
  (issue #4269). The floor replaced the Inclusion stepper in #4246, and nothing
  in the app wrote Inclusion after that, so the setting and its endpoint are
  removed: `GET|POST /api/inclusion` answers 404, `PUT /api/settings` drops an
  `inclusion` key like any unknown key, and `GET /api/settings` no longer
  reports one. A detector whose floor can promise nothing draws its line at
  the Inclusion 0 cut, as before; one that promises draws the floor's. There is
  no "no floor" any more: `POST /api/min-precision` and `PUT /api/settings`
  refuse `min_precision: null` with a 422, a `null` left in a settings file
  reads as the default 50%, and the floor picker's *No floor* entry is gone.
  If you had cleared the floor through the API or the settings file to let
  Inclusion draw your line, your detectors are back on the 50% floor.

- **The Inclusion stepper is gone: pick a precision floor instead** (issue
  #4246). Where the Manual tab and Find's left pane had the -10..10
  Inclusion box, they now read **At least [50%] right**, with **10%**,
  **25%**, **50%**, **75%** and **90%** to pick from. A note under it says what the
  floor is doing to the line: *At least 50% right* with how many items it
  returns, *Can't reach 50% on this dataset*, or *Not enough evidence yet*
  with the Good votes it has - the last two showing the default cut, as the
  dashed *unpromised* line already said. The floor is the detector's own,
  seeded from the last one you picked. In Find, **Stats** draws the floor
  across its precision chart and says whether the line keeps it; the chart's
  "Current cut (incl N)" legend is gone, and so are the unused `sweep` and
  `inclusion` fields of `GET /api/find/stats`, which gains the line's
  `floor`. Inclusion itself is retired too (issue #4269, below). The how-to
  *Catch the borderline matches* now covers the floor.

- **Find Stats charts precision against how many items are returned** (issue
  #4242). The chart that plotted wrong and missed matches at each Inclusion
  stop now reads down the ranked list: for the top N items, on a log-scale
  count axis, it draws the precision VTSearch estimates (a cautious lower
  bound from the detector's own held-out votes, shown once they include 10
  Good ones) and the precision of the items you have checked. A dashed line
  marks the current cut, the line under the chart reads both numbers there,
  and hovering reads them at any count. **Kept rate** now counts only the
  matches you checked, with the count beside it ("7 of 10 checked"); it used
  to count every unchecked match as right, so it read close to 100% however
  the checks went.

- **The Smart indicator measures every detector at Inclusion 0** (issue
  #4243). Smart asks whether the detector is still getting better, by
  re-scoring the recent detectors against your current votes. It used to
  price their mistakes at your Inclusion and measure each at the line it
  showed you. It now counts a false alarm and a miss equally, at the line
  each detector would draw at Inclusion 0, whatever Inclusion you have set.
  Nothing changes at the default Inclusion. This keeps the light steady once
  a precision floor, rather than Inclusion, sets the line (#4224).

- **The User Guide is illustrated with the yellow smiley example** (issue
  #4240). Every screenshot in [the guide](docs/user/USER_GUIDE.md) now follows
  a detector learning to find the yellow smiley faces among Synthetic Media's
  drawings, instead of books in COCO photographs, and *Step by step* says which
  Size and Seed make the very same pictures, so you can follow along without
  any data of your own.

- **`--import-labels-into` runs the detector it imports into, and only that
  one** (issue #4235). Importing labels from the command line used to merge
  them into the detector and then score with whatever was on the settings
  file's Auto-Find list, so the detector you had just labelled only ran if you
  had first opened the UI and moved it to **AutoRun**. Now
  `--autodetect --import-labels-into NAME --label-importer-file …` scores with
  NAME alone, whether or not it is on AutoRun, and nothing else on AutoRun
  runs with it. A pipeline file's `import_labels:` block does the same unless
  the file also lists `detectors:`. `--dry-run` shows the detector under
  `Detectors (1; overrides the settings' Auto-Find list)`.

- **`--autodetect` saves the dataset it imports to the dashboard** (issue
  #4226). A CLI run used to import a dataset, score it, and throw it away. It
  now imports through the same pipeline as **Add dataset**, saves the result,
  and scores that saved copy, so the next time the UI is opened the dataset is
  there (owned by `--user`, or the default user). With no Auto-Find detector
  for the dataset, the import still succeeds and the run exits 0 with a
  `Detection skipped` note, which makes `--autodetect` a plain headless import
  too. **Add `--tempimport` to keep the old import-and-discard behaviour** —
  cron jobs that should not grow the dashboard need it. `--tempimport` implies
  `--autodetect`. `--stream-results` now requires `--tempimport`, since a
  streamed source is never held whole and so cannot be saved. Pipeline files
  follow the same default and take a `tempimport: true` key.

### Added

- **A deployment can list its own docs in the Help modal** (issue #4310). An
  operator who adds plugins or extensions points users at the docs for them
  with a new `docs_links` key in `data/settings.json`: an ordered list of
  `{"label": ..., "url": ...}` objects. The Help modal lists them under **Docs
  for this server**, above the *Email us* line, on every tab; each opens in a
  new browser tab. A URL must be an absolute `http(s)` URL or a `/path` on the
  same host; an entry that isn't, or has no label, is left out, and the startup
  log names it. Read-only over the API, like the other operator settings.
- **AutoRun detectors really run on what you import, and on demand** (issue
  #4252). The Dashboard's AutoRun tab and the user guide promised that AutoRun
  detectors run on every imported dataset, but only the CLI's `--autodetect`
  ever ran them. Now a web import runs the importing user's AutoRun detectors
  on the new dataset once it is saved: the run shows on the dataset's row
  (cancellable), its results go to the Auto-Find exporter if one is set, and a
  notice with **View results** opens them. The Add Dataset dialog has a **Run
  AutoRun detectors on this dataset** checkbox (shown once you have an AutoRun
  detector) that remembers how you left it, as the new `autorun_on_import`
  setting. A dataset's ⋯ menu gains **Run AutoRun**, which runs them on an
  existing dataset right away and opens the results when done. The **AutoRun
  Results** dialog (the old Auto-Detect Results dialog, which nothing opened)
  now has a working **Export** button that sends the rows it lists.

- **Detectors draw their line at a precision floor: "show me what's at least
  half right"** (issue #4245, the backend of #4224). A detector's line is now
  the cut that returns as much as it can while at least a set share of it is
  estimated right. Every detector starts at **50%**, taken from your new
  `min_precision` setting, and each keeps its own. The estimate is cautious: it
  only promises once it has seen about ten positives among the votes it holds
  back to check itself, and it only counts votes you made off the learned sort
  (Autopilot's Hard picks, or working down a list sorted by the detector). Until
  then, or when no cut can reach the floor, the line stays exactly where
  Inclusion 0 puts it, so nothing you see empties or jumps. A set floor wins
  over Inclusion: while the Inclusion stepper is still on screen it does not
  move a floored line. Clear the floor (`POST /api/min-precision` with `null`,
  or `min_precision: null` in `PUT /api/settings`) to get the stepper back. The
  on-screen control that replaces the stepper arrives in #4246. New endpoint:
  `GET|POST /api/min-precision` (removed with the floor, #4421).

- **An unpromised line says so** (issue #4247). When a detector can't yet
  promise its precision floor - too little evidence, or no cut on the
  dataset reaches it - its line stays at the Inclusion 0 cut and is now
  labelled: the threshold line in the Find and Label lists is dashed and
  reads *unpromised*, the minimap marker is dashed too, and hovering says
  why. Nothing stops working on it: the Unverified Good count, the Find
  review walk, To Dataset, Export and Browse all act on the items above the
  line as before. AutoRun and command-line runs export the same set and
  record that it was unpromised, in the log and as a `floor` entry beside
  each detector's `threshold`. Every response that carries a detector's
  line (the learned sort, `/api/find-label`, `/api/auto-detect`) now
  carries that `floor` too (replaced by `balance`, #4413, #4421).

- **Step-by-step how-to pages, readable in the Help panel.** Seventeen new
  pages under `docs/user/howto/` each walk through one task click by click,
  in the style of the user guide's *Step by step*, on the same Synthetic
  Media drawings and `Yellow Smileys` detector: checking and correcting Find's
  calls, borderline matches and Inclusion, how far to trust a detector,
  exporting matches, starting from an example picture, region voting,
  getting Autopilot unstuck, Manual mode, moving a detector, importing
  labels, AutoRun from the command line, combining, Browse, dataset and
  detector stats, import options, demo datasets, and saving settings. The
  guide lists them under **How-to guides**, and the in-app Help panel now
  opens a linked page in place, with **← Back** to return.

- **Synthetic Media draws cartoon smiley faces, and takes a Seed** (issue
  #4240). The **Demo → Synthetic Media** image generator used to draw one
  smiley or a few flat shapes on a plain background. It now draws round
  cartoon faces in seven colours and seven expressions, piles of shapes and
  busy little scenes, on plain, polka-dot, striped, checked or gradient
  backgrounds, with enough near-misses (a frowning yellow face, a smiling
  orange one, a yellow disc) that "find the yellow smiley faces" is a real
  search. A new **Seed** field picks which set is made: the same seed always
  makes the same media, and two seeds make two sets with nothing in common.
  A synthetic dataset imported before this keeps its old pictures; import
  Synthetic Media again for the new ones.

- **`--create-detector` makes the detector `--import-labels-into` names**
  (issue #4238). A label file and a dataset are now enough for a headless run:
  `--autodetect --import-labels-into NAME --create-detector --label-importer-file …`
  creates NAME from the imported labels when it doesn't exist, then scores the
  dataset with it. The detector is registered like one made with **New
  Detector**, so it shows up on the Dashboard's Drafts tab for the user the run
  ran as. Its media type comes from the source (a pickle's recorded type, or the
  importer's `--media-type`), or from `--detector-media-type`. Without the flag
  a missing detector still fails, now saying which flag would create it.
  Pipeline files take `import_labels.create: true` and
  `import_labels.media_type`.

- **Operators can hide the ETA on import progress bars** (issue #4233). On
  some servers an import's speed is too erratic to predict, and its
  remaining-time estimate could climb from "About 10 sec left" to "About
  45 min left" in a single import. Setting `--hide-ingest-eta`,
  `VTSEARCH_HIDE_INGEST_ETA=1` or `"hide_ingest_eta": true` in the server
  settings file removes the estimate from dataset imports, staging imports
  and labelset missing-media fetches. Those bars still fill and show their
  counts, and every other progress bar keeps its estimate. Settings ▸ Server
  shows whether the switch is on.

- **A friendlier first run on the Dashboard** (issue #4227). An empty
  Datasets or Detectors panel now shows a working **+** inside its "Click + to
  add one." message, with an arrow to the real **+** in the panel header so
  you know where it lives next time. While there are no detectors, the
  **Drafts** / **AutoRun** tabs are dimmed and locked to Drafts, and the
  disabled Combine and Delete icons beside **+** are fainter. Once a new
  detector with no labels is selected next to a matching dataset, a
  "Click Train to teach your new detector." hint points at **Train**. The
  RAM / Disk bars now stay hidden until you have a detector; **Settings →
  Appearance → RAM / Disk bars** switches them to always (**View**) or never
  (**Hide**). In the New Detector dialog the examples no longer assume sound
  ("e.g. large books", "e.g. Large Book Detector"), the hint under the example
  tabs names only what that tab takes, a typed description becomes a
  title-cased "… Detector" name, and Enter in the name field creates the
  detector.

### Fixed

- **The stall watchdog can no longer crash the app** (issue #4345). When the
  heartbeat missed its 1 s threshold, `faulthandler` dumped every thread's
  frames from a thread that holds no GIL, while those threads kept running.
  During a CPU import that read a frame another thread was popping, and the
  app segfaulted partway through the dump, so a harmless 1 s GC pause became
  a lost import. The watchdog now takes every thread's stack itself, holding
  the GIL, the moment the heartbeat wakes. It writes them just above the
  `stall:` line as before, with the thread that burned the most CPU first,
  and the stall report is unchanged. `faulthandler`'s dump from *during* the
  stall is still available as `VTSEARCH_STALL_LIVE_DUMP=1` for a diagnostic
  session that accepts the risk, and the startup `diagnostics config:` line
  says whether it is on. The screenshot harness no longer turns the watchdog
  off.

- **Train switches to the detector's own ranking even when the text-hint sort
  is slow** (issue #4326). Entering Train with a detector that already had
  Good and Bad labels, but too few Goods on this dataset to move Autopilot
  past its first step (labels made on another dataset, say), could leave the
  list on the text hint's ranking. It happened when the hint's sort was still
  running as the window noticed the detector was trained, or when the last
  session had ended on the Learned sort. Both now end on the detector's ranking.
- **Opening Train shows the same first item every time** (issue #4318).
  Entering Train with a detector that already had labels could show one of
  several items, depending on which of the sorts it starts on entry answered
  first. Autopilot's text-hint sort could even land after the detector's own
  ranking and replace it. A newer sort now always wins over an older one
  still running, and until you click, vote or step, the first item follows
  the ranking the window settles on.
- **Undo gets you out of "Nothing left in this ranking" in the New select
  mode** (issue #4312). Once New had no unseen items left to offer, Cmd/Ctrl-Z
  undid the vote but left the message on screen. The undone item now comes
  straight back, as it already did under Top and Hard, and your next vote
  checks for unseen items again.
- **`↓` then `↑` returns you to the item you were on** (issue #4306). `↑`
  re-ran the advance instead, and the ranking has often moved since the item
  was picked (in Train the re-sort a vote triggers lands after it; in Find each
  advance switches sides of the cutoff), so it landed on an item you had not
  seen. `↑` now goes back to where the first `↓` started, and only takes the
  usual advance once you have voted or picked something else in between.
- **Voting in Train no longer flashes the item you just voted on** (issue
  #4307). In the New select mode, and in Autopilot's Explore Diversity phase,
  the next item is fetched from the server after each vote. While that
  request was out, the item you had just swiped away slid back into view,
  then snapped to the next one. It now stays off-screen until the next item
  arrives.
- **The Inclusion stepper no longer jumps the line early in a session.** With
  too few votes for the calibration splits, the first change of the stepper
  replaced the trained cutoff with a fixed 0.5, so the matches could change in
  either direction, even shrinking on a step toward lenient. The line now stays
  put until there are enough votes for the stepper to move it.
- **Find with a detector that isn't loaded now uses your Inclusion and
  calibration settings.** It always cut at Inclusion 0 with two calibration
  splits, so the same detector could return different matches depending on
  whether it happened to be loaded.
- **Changing Inclusion on one detector no longer moves another detector's
  line.** Switching to a detector afterwards showed its own Inclusion value
  over a line cut at the value you'd set elsewhere.

- **Combined detectors appear on the Dashboard.** **Combine selected
  detectors** wrote the new detector but never registered it, so it showed up
  nowhere, and trying the same name again failed as taken. It now lands on the
  Drafts tab like any new detector.

- **"Dropped N item(s) whose embedding failed" now says which items, and why**
  (issue #4232). The warning ended with "See the server log for which embedder
  declined", which a GUI user has no way to do. It now names the embedder and
  what went wrong (it returned no vector for those items, crashed on the batch,
  returned the wrong number of vectors, or none is installed for the media
  type), and its new **Details** button lists every dropped item by file name,
  with **Copy list** to put the list on your clipboard, one item per line.

- **Find no longer runs a detector hidden on the other Dashboard tab**
  (issue #4228). With a single detector on the AutoRun tab and none in
  Drafts, the Dashboard selected that detector even while Drafts was
  showing, and reselected it on every registry refresh after you switched
  away from AutoRun, so Find stayed enabled with nothing visible selected.
  Moving your only draft to AutoRun did the same. The detector selection
  now only ever holds rows on the visible tab: Drafts stays empty, Find is
  disabled until you select a detector you can see, and picking a detector
  from the top bar switches to its tab.

## 2026-09-27

### Changed

- **The Autopilot "Update Sort Example?" prompt says what it is asking**
  (issue #4200). It used to show the current example and ask whether to keep
  it. It now reports how the sort has gone ("You've clicked 10 times and only
  found 1 positive while sorting based on …") and lays out the two answers
  side by side: **Keep clicking** that sort for the next interval on the
  left, **Supply a different sort** (text or media example) on the right.

### Added

- **A click-by-click walkthrough in the user guide** (#4202). The guide opens
  with *Step by step: your first search* — load a folder of photos, make a
  detector, train it, load a second folder, and Find — with a screenshot per
  step whose red numbered markers show exactly where to click, in order. Small
  pictures of the buttons now sit in the sentences that name them ("click the
  **+**"), in the in-app Help panel as well as on GitHub, and every screenshot
  in the guide now shows real photographs (the slide deck's books example)
  instead of synthetic shapes.

### Fixed

- **The folder importer's Browse opens at the folder you typed** (issue
  #4207). In **Add Dataset → Files → Folder**, clicking **Browse** after
  typing a path opened the browser at the server root, replaced the path with
  `/`, and re-ran media-type detection on the whole filesystem. The browser
  now opens inside the typed folder, and opening it leaves the field and the
  detection alone; only navigating in the browser changes them. A typed path
  that doesn't exist opens the browser at the root, still without touching
  the field.

- **Find scores with the detector's current labels, not the ones it had when
  it last trained** (issue #4204). After you changed a detector's labels
  without a Learned sort in between (voting under a text, example or random
  sort, clearing the votes, or flipping labels in the dashboard's saved-label
  review), Find kept giving the old detector's verdicts until the app was
  restarted. A new browser page didn't help, because the cached model lives on
  the server. Find now reuses the cached model only while it was trained from
  the detector's saved labels, and retrains when they have changed. The
  legacy multi-dataset Find does the same. Learned sort's own cache now also
  counts a redrawn region as a label change.

- **Find (and Train) on an unloaded detector waits for the load to finish**
  (issue #4187). The route sometimes opened as soon as the detector load
  started, showing an empty page and a stream of "Detector is not loaded"
  errors until you went back and pressed Find again. A new loading task used
  to be published as "idle" for an instant before it reported "loading", and
  the navigation guard read that first frame as the load already finishing.
  The guard also now ignores a finished or failed row left on the progress
  channel by an earlier load of the same dataset or detector, so a retry soon
  after a cancelled load is no longer refused.

- **Pipeline files and `--import-labels-into` accept any label importer's
  fields** (issue #4174). `import_labels:` required a `file:` and passed it as
  the importer's only field, so a label importer that reads no file could not
  be driven from the CLI. `import_labels.importer` now takes the same
  `{name, fields}` mapping as `importer:` / `exporter:` (the old
  `importer: <name>` + `file:` form still works), and the flag CLI gains a
  repeatable `--label-importer-field KEY=VALUE`.

- **Sorting a SIFT/VLAD dataset by several examples now geometrically
  verifies against every example** (issue #4161). The example sort ran its
  Stage-2 RANSAC re-rank only when given exactly one example; with two or
  more it silently fell back to the VLAD centroid, which on a structural
  dataset ranks at chance. Every example is now a template and a candidate
  scores as the max over templates, the same rule a detector applies to its
  Good-vote templates, so several crops of one mark, or of several marks,
  each find their own instances. Also `vtscore`:
  `maybe_structural_rerank_example` accepts a sequence of templates
  (a single `StructuralFeatures` still works).

## 2026-09-23

### Fixed

- **A tab left open on a deleted detector or dataset now says so, and can move
  off it** (issue #4086). Requests naming an id the registry no longer lists
  answered 409 "Detector is not loaded", which sent you looking for a load
  that could never succeed. They now answer 404 with `error_code`
  `detector_not_found` / `dataset_not_found` and a message telling you to
  reload. Loading a different detector from such a tab no longer fails on the
  stale one either.
- **Opening Train on a new dataset/detector pair now re-runs the sort you
  left it on, instead of showing a stale one** (issue #4092). The sort
  controls (Sort mode, Select mode, the text query) carried over from the last
  Train session, but nothing re-ran them. You could see "aaa" in the Text box
  above a ranking that had nothing to do with it, or above the previous
  dataset's ranking. The rule now is that the controls carry over and the
  ranking is re-run for the new pair. This applies both when you open Train
  from the dashboard and when you switch pairs in the top bar. If the new pair
  can't run that sort, the controls fall back to Text with your query: Learned
  needs a good and a bad label on the new detector, and "Sort by this" needs
  its own dataset. When Autopilot is running, it still picks the sort, as
  before.

## 2026-09-17

### Changed

- **Structural (instance-matching) search is ~3x faster on both of its hot
  paths** (#3900). Ingest with the `sift_vlad` embedder no longer runs SIFT
  detection at the source's full resolution: detection cost scales with pixel
  count while the keypoint set is capped regardless, so a high-resolution
  source was paying many times over for the same descriptors. Detection is now
  bounded by `VTSEARCH_MAX_STRUCTURAL_DETECT_PIXELS` (default 2 MP, `0` opts
  out) — measured 2.8x faster on a 4.5 MP corpus, and it *improves* the
  verified-pair rate, because the keypoints an uncapped detection spends its
  budget on sit in fine texture that does not survive a rescale. Separately,
  the Stage-2 geometric re-rank now matches the whole shortlist in one batched
  `torch` computation instead of a `cv2.BFMatcher` call per pair — 2.9x on CPU
  with identical ranking, and it is the one part of the pipeline that uses a
  GPU when there is one.

- **Every request and phase now reports CPU and GC time beside wall time**
  (#3853). A 4918 ms vote POST that did 12 ms of work and one that did 4900 ms
  are the same number to a `perf_counter` pair, which is why the captured stall
  could be seen but not explained: six of the eight slow votes in that trace
  were slow *alone*, so something released the GIL, and nothing recorded
  whether it had blocked or merely been descheduled. `slow request` and
  `slow phase` lines now carry `cpu=` and `gc=`, and below the slow bar (at
  `VTSEARCH_LOG_LEVEL=INFO`) every request is logged as `request trace:` with
  the same figures, so a diagnostic run can add up a vote cycle instead of
  hunting for an outlier in it -- the shape the remaining felt pauses actually
  have. `VTSEARCH_GC_WARN_MS`, left unset, now tracks `VTSEARCH_SLOW_PHASE_MS`
  rather than sitting at a fixed 200 ms: a collection under the GC bar is
  invisible but still lands inside whatever phase was running, so the old
  default silently inflated phases whenever the phase bar was lowered below it.

### Added

- **Double-click the image to zoom in** (#3934). Looking closer at a borderline
  item meant reaching for the zoom control below the image, which breaks the
  rhythm of keyboard voting. A double-click on the image in the Train / Find
  centre panel now zooms 2x about the point you clicked, the way it already
  does on the Browse map. Repeat to go deeper; because the viewer caps at 5x,
  a double-click *at* the cap returns to fit instead of doing nothing, so the
  mouse alone gets you both in and out. Any rotation you applied is kept, and
  the gesture stands aside while a region draw owns it (Shift held, or the
  Marquee toggle on).

- **`gc.freeze()` after the model preload** (#3870). A labeling session logged
  a gen-2 collection of ~300 ms every ~2 minutes - 35 of them over 2,400 votes,
  flat with label count - and each one holds the GIL, so whatever was in flight
  froze with it (a vote POST to 333 ms, a learned sort to 351 ms). The pause is
  dominated by the object graph the process starts with: `transformers`,
  `torch`, `sklearn`, `cuml`/`numba` contribute millions of tracked containers
  that every full collection traverses and never frees. The app now freezes
  that graph into the permanent generation once the preload finishes, which
  full collections skip. Measured on the GRID over an otherwise identical
  600-vote run: **ten pauses of 290-360 ms became zero**, and vote POST max
  fell 377 ms → 121 ms. Datasets and detectors load lazily afterwards and stay
  collectable, so unloading one still frees its cycles. `VTSEARCH_GC_FREEZE=0`
  skips it.

- **One switch for a diagnostic session, and a log that says what its bars
  were** (#3853). `VTSEARCH_DIAGNOSE=1` sets the whole set together — INFO
  level, a 400 ms request bar, a 150 ms phase bar, and by the coupling a 75 ms
  GC bar — each as a default, so a variable you set yourself still wins. It
  deliberately does not pin `VTSEARCH_GC_WARN_MS`, since that would bypass the
  coupling. Two sessions in that issue produced inconclusive logs for
  configuration reasons alone: one ran at the shipped 1 s request bar, so a
  600–900 ms vote was invisible to it, and one got lower bars only through
  uncommitted edits to two source files. Every run now also logs a
  `diagnostics config:` line at startup (at WARNING, so a stock deployment has
  it), because a log that omits its own thresholds makes every absence in it
  ambiguous — "no slow requests" reads as *nothing was slow* and as *the bar
  was a second* equally well.

### Fixed

- **Pressing Enter on a Text sort query now hands focus back, so you can vote
  with the arrow keys straight away** (issue #3935). In Manual mode, typing a
  keyword and hitting Enter resorted the left panel and selected a new item in
  the centre, but focus stayed in the query box - and keyboard shortcuts are
  deliberately suppressed while focus sits in a text field, so left/right did
  nothing until you clicked elsewhere. Submitting the sort now blurs the box.
  A query you are still typing keeps focus, as before.

- **A `PluginField`'s `default` is now a value everywhere, not just on the CLI**
  (issue #3874). A plugin declaring `default=DEFAULT_EMAIL` on a field showed
  an empty box in the GUI, and saving the form without touching the field
  stored a blank - so a default the plugin author could set programmatically
  was invisible to the user and absent from what ran. Three layers disagreed
  about what a blank meant. Marshmallow's `load_default` fires on a *missing*
  key, but a form posts every input it rendered, an untouched one as `""`: the
  plugin-arg schema now drops a blank for a defaulted field before loading, so
  a blank loads exactly as an omitted key does (which also lets a blank
  `number` take its default instead of failing to parse). `normalize_field_values`
  - the only pass a schema-less caller such as the Auto-Find results exporter
  gets - fills a missing or blank field from its default before the required
  check, so a declared default now satisfies `required` rather than raising
  `"<Label> is required."`; the CLI's presence check defers to it too, so
  `--email-address ""` no longer fails where omitting the flag succeeds. And
  the Auto-Find settings tab seeds defaults on every arrival at an exporter
  rather than only on the first pick, so an exporter restored from saved
  settings - or a field that *gained* a default after the exporter was first
  configured - shows and persists it.

## 2026-09-15

### Added

- **Stall diagnostics, on by default** (#3853). A rare 5-20 s freeze during
  labeling in which every in-flight request finishes at once could not be
  told apart from a slow endpoint by the request timer alone. The app now runs
  a heartbeat watchdog that, when the interpreter cannot run it for
  `VTSEARCH_STALL_WATCHDOG_MS` (default 1 s), logs which thread burned the
  wall clock (or that none did, pointing at memory pressure) and has
  `faulthandler` dump every thread's frames from inside the stall; logs any GC
  pause over `VTSEARCH_GC_WARN_MS`; and logs a phase breakdown of the
  learned-sort retrain, the per-vote labelset rewrite, the labeling-status
  replay and a vote rehydrate - plus waits on the locks they share - when
  one exceeds `VTSEARCH_SLOW_PHASE_MS`. `VTSEARCH_LOG_FILE` appends the log
  (and the dump) to a file, and the SLURM launcher sets it under
  `data/logs/`, so the pane scrolling away no longer loses the evidence. See
  `docs/DEPLOYMENT.md` → "Diagnosing a stall".

### Fixed

- **A plugin's `checkbox` field now renders as a checkbox everywhere, not as a
  text box you were invited to type `true` into** (issue #3851). The SPA has
  ten near-duplicate blocks that pick a widget from a `PluginField`'s
  `field_type`, one per surface that shows plugin configuration. When
  `"checkbox"` was added to `FieldType`, only two of them grew a branch for it
  - so on the other eight (results exporters, settings importers and
  exporters, label importers, the New Model form, Auto-Find, the autodetect
  results modal, the source-specs picker) a checkbox field fell through to the
  generic text input. Every checkbox field shipped in this repo happens to
  belong to a dataset importer, which is rendered by one of the two surfaces
  that worked, so the bug was only reachable from a third-party plugin. All
  ten now delegate to one shared `<vt-plugin-checkbox>`, which draws the box
  inside the field's label (so clicking the label toggles it) and reads
  `default` the way `vtscore.plugins.parse_checkbox` does - case-insensitively,
  so a Python-style `default="False"` no longer renders as ticked.

- **Docker images now ship the `toponymy` signpost labeler** (issue #3852). A
  Docker build never runs `scripts/install.sh`, and that script is the only
  place `toponymy` was installed - it cannot be declared in `pyproject.toml`
  or a requirements file, because its `transformers<5.0.0` pin would drag the
  app's transformers stack backwards and pip rejects `--no-deps` inside a
  requirements file. So every image built from `docker/` shipped without it,
  and VTSBrowse logged `VTSBrowse signposts are disabled: the required
  'toponymy' library is not importable` and rendered every map unlettered.
  Each Dockerfile now carries a dedicated `--no-deps` install step mirroring
  the script, and the two slim requirements files (`labbench.txt`,
  `image-embedders.txt`) declare toponymy's real dependencies on its behalf,
  since those images install VTSearch itself with `--no-deps -e .`. A new meta
  test fails the suite if an image drops the step, installs toponymy with its
  deps, or pins a version the other install paths do not.

## 2026-09-14

### Changed

- **The Smart indicator no longer flaps on a category that has plateaued**
  (#3832). Smart called the error cost "still declining" whenever a line
  fitted through the last ten models sloped down by more than 1.5% of the mean
  per step - with no notion of how much that cost bounces around between
  retrains. On a category the embedding cannot resolve the cost is flat on
  average but noisy, so the test fired on a quarter to a third of windows with
  nothing having changed about the detector, and Autopilot's phase display
  bounced between Done and Boundary with it. A decline now has to be bigger
  than the window's own scatter (the slope at least two standard errors below
  zero) before it holds the light yellow. A genuine improvement still does:
  a run losing 5% of its cost per step reads yellow on 99% of windows, and the
  synthetic dice reproduction's cleanly separable control reaches Done on the
  same click it did before and never leaves. The indicator's tooltip says
  which kind of green it is, and the status carries `slope_t` beside `slope`.

- **The Stable indicator no longer waits for a category the embedding cannot
  separate, and no longer degenerates as the haystack fills up** (#3831). It
  now counts only *confident* flips - items that sat clear of the cut under
  both the previous detector and this one - and divides by the whole pool
  rather than the shrinking unlabeled remainder. A pool of dice labeled by
  their roll used to hold Autopilot in the boundary phase for 127 of 150
  clicks because the d8s flipped every retrain; it now reaches Done and
  stays there for most of the run, while a cleanly separable category stops
  at exactly the click it did before. When Stable goes green with items
  still wobbling across the cut, the indicator tooltip and the Autopilot
  Done step say so ("the remaining ambiguity looks irreducible in this
  embedding") instead of implying the pool converged.

### Fixed

- **A dataset imported with some of its vectors already computed no longer
  fails every Browse, Train and text sort afterwards** (issue #3798). An
  importer plugin that ships pre-computed vectors for part of a dataset
  (`content_vectors` / `custom_metadata_map`, with no embedder name) and leaves
  the rest for VTSearch to embed produced a dataset that was one embedding
  space in fact and two by name: the items VTSearch embedded were keyed under
  the embedder it resolved, the shipped vectors stayed nameless. The first
  request for that embedder's matrix then raised
  `media N has no embedding for embedder '<name>'` on every shipped item. This
  happened whenever the import named no embedder - the CLI never does, and the
  GUI need not - and became visible with the mixed-space guard added on
  2026-09-04, which stopped reading a nameless vector as "the same space" on
  the strength of the first media alone. The embed step now stamps the
  embedder it resolved onto the nameless vectors whenever it embeds alongside
  them (or the dataset already carries that embedder's name), so the dataset
  leaves the import keyed under one name. A vector whose width contradicts
  that embedder's declared dimension is rejected at import, naming both widths,
  instead of surfacing later as a missing vector. A fully pre-computed nameless
  import with nothing left to embed is unchanged.

- **An import whose embedder produced nothing now says so.** Items the embedder
  returned no vector for were dropped at the end of the load with one log line
  and a progress message that the next stage overwrote within seconds, so a
  dataset that silently shrank looked like a healthy one. The embed step now
  logs which embedder declined and for how many items (and when a bulk
  embedder returns the wrong number of vectors, or no embedder is registered
  for the media type at all), and the drop raises a warning toast that stays
  until dismissed.

## 2026-09-09

### Changed

- **Opening a saved dataset paces its progress bar for the branch its coverage
  atlas actually takes.** That step either restores the atlas cached in the
  dataset's pickle (~10 ms) or rebuilds a hierarchical k-means from scratch
  (0.0026 s/item, so seconds at the sizes anybody has swept and minutes only
  near the auto-build threshold) - measured 110-700x apart on the same
  datasets - and a
  timing profile could hold only one number for both, so whichever it held made
  the other case's bar up to 0.94 of a bar wrong. A profile can now carry
  coefficients for each branch, and the load route names the branch it is taking
  as soon as it knows, before the expensive part starts. It also remembers on
  the registry entry which branch that dataset took last time, so the weights
  are right from the first update rather than from the middle of the load.
  Pacing only: nothing about what is loaded or stored changes.

### Fixed

- **Startup no longer stalls for minutes on a cold NFS install** (issue #3715).
  `transformers` builds `importlib.metadata.packages_distributions()` when it is
  imported, and the stdlib version of that stats every file recorded by every
  installed distribution - ~85,000 of them in a venv carrying torch, onnx and
  RAPIDS. With the venv's metadata in page cache that is milliseconds; on an
  NFS-mounted venv whose dentries have been evicted it is 85,000 serialized
  round trips, measured at 78/sec on the GRID: **16 minutes 23 seconds** during
  which the process sat in `D` state after printing
  `Running in PRODUCTION mode` and looked hung. Startup now installs a
  stat-free replacement that reads each distribution's `top_level.txt` (falling
  back to parsing `RECORD` as text) before anything can import transformers, so
  the walk never happens.

- **A mixed-media dataset is no longer scored against another embedding space's
  vectors.** Asking the matrix layer for a specific embedder checked only the
  *first* media to decide whether that name was the dataset's primary - and if
  it was, every media then contributed whatever vector it happened to carry.
  On a dataset holding, say, native images in one space and videos in another,
  that stacked the videos' vectors into the images' matrix and scored them
  through the images' detector head: no error, plausible-looking numbers, and a
  different answer if the same items were loaded in a different order. It was
  reachable whenever the two spaces share a dimension, which is common. The
  check now requires every media to agree, so a request for one space reads
  only that space and reports the media it had to leave out.

- **A CLI Auto-Find run that converts or re-clips its dataset now calibrates the
  threshold on what it actually scores.** The cut was fitted on the loaded
  medias while scoring read the converted frames, pages or clips those medias
  fan out into - and those are systematically different populations, because a
  media's score is the *max* over its sub-items and is therefore never below its
  own whole-item score. A cut chosen as a quantile of the first distribution
  lands far lower in the second, so the run reported more hits than the
  algorithm ever chose, with nothing in the output looking wrong. On a dataset
  the detector needs no conversion or re-clip for - the common case, and the
  only one anyone had noticed - the two populations are the same set and
  thresholds are unchanged. Everywhere else the threshold moves, generally up.
  A pure converter route was the sharper edge of the same bug: none of the
  loaded medias carried a vector in the detector's space yet, so the population
  estimator saw an empty haystack and silently did not run at all, shipping the
  plain cross-calibration cut. Both now read the routed snapshot, which is
  prepared once and shared between calibration and scoring rather than built
  twice.

- **The Dashboard's `⋯` › Export labels now exports the detector whose row you
  clicked.** It exported the *active* pair's live labels instead - whatever the
  top-bar pulldown was on, which the row's checkbox does not change - so the
  same row gave three different answers depending only on where the app had
  been: the right labels when the pulldown happened to agree, nothing at all
  after a refresh left no detector active, and the entire dataset after a Find
  run, because Find fills that pair's votes with the detector's own call for
  every item (they are presumptions, deliberately kept out of the labelset, and
  the export was reading them as labels). The row action now names its detector
  and reads that detector's persisted labelset - the exact artefact that
  re-imports as the detector - so it is right whatever else the app is pointed
  at. The Find and Train windows' exports are unchanged: there the live session
  *is* what you are exporting.

- **The text-sort progress bar no longer reserves most of itself for a model
  load that has already happened.** `text_sort` paces three steps -- load the
  embedder, embed the query, score every media -- and the first one is either
  seconds (the first sort a server process runs) or *exactly zero* (every sort
  after it, since the encoder stays resident). One static weight vector cannot
  serve both, and every vector the app has ever shipped or measured was the
  cold one: [#3521](docs/experiments/2026-09-03-drive-cold-3521/REPORT.md)
  scored both fitted timing profiles and the shipped defaults at 0.80-0.85
  *bar error* on this task -- the fraction of the bar budgeted to the wrong
  step -- while their per-step predictions were off by only ~20 %. So the most
  frequently run bar in the app spent three quarters of itself parked on a step
  that was already over. The sort route now asks whether the encoder is
  resident (it is a lookup, not a guess) and drops the load step out of the
  pacing when it is, which is the overwhelmingly common case.

- **CLI autodetect no longer drops media the GUI keeps, and its detector
  threshold no longer moves as a result.** The CLI forced *thin* loading on
  every import -- storing a path reference in place of each media's bytes --
  while the GUI passed the user's "Reference files in place" choice. Thin is
  only a deferral when something outside the source can reproduce the bytes; a
  self-contained pickle, or an importer whose items have no local file, lost
  its only copy. Those media could not be embedded, so they were skipped at
  scoring, and because a detector's threshold is calibrated against the
  population actually being scored, the smaller survivor set also moved the
  cut. The same dataset and detector therefore returned more hits, at a lower
  threshold, from the CLI than from the GUI. Two fixes: the pickle loader now
  keeps inline bytes that nothing can re-read (thin still drops bytes that are
  also on disk, in an archive member, or behind a URL), and the CLI honours the
  importer's own `--reference-files` / `--no-reference-files` flag -- which
  previously did nothing at all -- defaulting to off, as the GUI does.

## 2026-09-03

### Removed

- **Four REST endpoints with no consumer are gone.** `GET /api/dashboard/dataset-info`,
  `PUT /api/dashboard/dataset-rename`, `POST /api/dataset/load-folder` and
  `POST /api/votes/seed-from-examples` had no caller anywhere in the app -- the
  SPA reads dataset metadata and renames through `/api/datasets/registry`,
  loads folders through the generic importer flow, and seeds examples as part
  of loading a detector. Nothing in the UI changes. An out-of-repo script
  calling one of them directly will now get a 404; the same work is available
  through `GET /api/datasets/registry`,
  `PUT /api/datasets/registry/{id}/rename`,
  `POST /api/dataset/import/server_folder`, and detector load respectively.
  (Issue #3438.)

- **Old settings-file shapes are no longer migrated forward.** VTSearch used to
  carry three shims for settings written by older versions: a one-shot rewrite
  that split a pre-tier-split `data/settings.json` across the two files, and a
  pair of coercions that read a pre-enum boolean `show_animations` as
  `"show"` / `"hide"`. `CLAUDE.md`'s backwards-compatibility policy allows
  breaking saved data freely and forbids exactly these shims, so they are gone.
  A value the settings models reject -- one written before a field changed
  shape, or a hand-edit out of range -- is now **ignored on load** and the
  field's default applies. Your file is never rewritten, so nothing is lost:
  fix the value and it takes effect on the next start. Concretely, a boolean
  `show_animations` now reads as `"show"` (the default) rather than mapping
  True-ish to `"show"` and False-ish to `"hide"`, and `PUT /api/settings` now
  rejects the boolean with a 422 instead of silently rewriting it. Per-user
  keys sitting in `data/settings.json` are inert rather than migrated into the
  default user's file. The one deliberate tier exception is unchanged: the
  built-in `default` user still reads `autofind_detectors`,
  `autofind_exporter` and `autofind_exporter_field_values` through to
  `data/settings.json`, which is what keeps the CLI's `--settings` flat-file
  workflow working. (Issue #3413.)

### Fixed

- **Staging a dataset for the combine flow now queues behind the same
  concurrency limits a regular import does, and a cancelled staging no longer
  reports itself as a failure.** Staging ran its importer and its embed pass on
  a bare background thread that acquired neither the download nor the embed
  gate, so N stagings fetched and embedded fully in parallel with each other
  *and* with gated imports -- exactly the pressure the
  `max_concurrent_dataset_downloads` / `max_concurrent_dataset_embeddings`
  settings exist to bound. On a RAM-constrained host, staging a handful of
  image datasets at once multiplied resident model weights past the configured
  budget with nothing to stop it. Staging now makes the same download -> embed
  gate handoff as an import, and shows the same "Waiting for other datasets..."
  message while queued. Separately, staging's error handling had no branch for
  a user-requested cancel, so stopping one surfaced the raw exception text and
  the dashboard and toasts read it as a red failure; both import paths now
  share one exception taxonomy and a cancel reads as `Cancelled` either side.

- **Autopilot opens on the detector you already trained, instead of on its text
  hint.** Whether a detector arrives already trained -- and so whether Autopilot
  ranks with the model from its first screen instead of seeding from the text or
  example hint -- was decided the instant the Autopilot panel mounted. On entry
  to the Train window that instant is always two round trips before
  `/api/votes` can answer (the window ends any live Find session before it reads
  the votes), so the labelset counts it read were the not-yet-loaded zeroes and
  the answer was always "untrained", however trained the detector was. Only the
  Manual -> Autopilot tab switch, which rebuilds the panel with the counts
  already loaded, ever got it right. The mount-time reading is now a guess that
  the run's first *real* reading of the labelset corrects, and the ranking
  follows that correction. It matters most for a detector trained on one dataset
  and opened on another, where there are no votes to move the phase and so
  nothing else would ever have corrected it. Two smaller things read the same
  flag and were deciding from a value that was false for reasons of timing
  rather than of fact: the re-sort prompt, and the sort mode Autopilot leaves
  selected when you stop it.

- **Find now calibrates each detector against the corpus it is searching, and
  scores each head the way that head was trained.** Two independent faults met
  in the cross-dataset Find route. A detector that is not loaded against the
  dataset being searched is retrained on the fly, and that retrain was handed no
  haystack -- so its Good/Bad line came from the pooled cross-calibration rule,
  which caps false negatives and only floors false positives, i.e. sits below
  the cut the data supports and returns more matches than the detector actually
  makes (on a synthetic 2k-media patch corpus it called all 2000 a match, where
  the population-fitted cut called 728). The corpus was in memory the whole
  time; it is now what the threshold is fitted on. Separately, both scorers read
  one image-level vector per media, which is right for the on-the-fly head
  (trained on image-level label vectors) but wrong for an already-loaded one,
  whose threshold was calibrated on max-pooled patch scores -- so on a patch
  dataset a loaded detector was compared against a line drawn for a higher
  quantity and under-returned. Each path now scores at the geometry its own head
  was trained and calibrated in. A media with no usable vector in the scored
  space is also reported as `N/A` instead of falling out of both result tables.

- **Switching dataset or detector in the Train window now re-ranks the pair you
  land on.** Opening the window seeds a ranking -- Autopilot activates, its
  seed sort runs, and an item lands in the centre. A pair *switch* re-ran none
  of that: it reloaded the media list and the votes and left the new pair with
  the empty ranking the reset had just installed, so you arrived at an empty
  work queue and a placeholder centre with no way back short of leaving and
  re-entering the window. Two faults had to meet. The reload spends a moment
  with the vote cache cleared, and Autopilot read that moment as "this detector
  has no labels" rather than "the labels have not arrived yet" -- on a dataset
  whose embedder cannot search by text that dropped you into Manual for good,
  and rewrote the sort mode on the way out. And the only re-sort a switch could
  ever produce was an Autopilot *phase change*, which a pair that lands in the
  phase you left it in never fires. Autopilot now waits for the vote read
  before deciding it has nothing to work with, and a switch that nothing else
  ranked falls back to the sort a fresh entry would have run -- learned sort
  when the detector has both label classes, otherwise Autopilot's text or
  example seed. The re-rank never moves the centre off an item you have already
  started labelling.

- **Switching dataset or detector no longer leaves the previous pair's item in
  the centre viewer.** Media ids are per-dataset, so the pair switch cleared the
  ranking, the threshold and the vote cache but left the *selection* pointing at
  an item that only existed under the pair you just left. Because the viewer
  stamps the dataset id into the media URL when it builds it, the stranded item
  kept loading from its own dataset and rendered normally -- so the grid showed
  the new pair while the centre showed the old one, with nothing on screen
  saying so. The selection is now dropped with the rest of the pair's state; the
  centre reads "Select a media item to view" until the new pair's first pick
  lands, exactly as it does on a fresh entry.

## 2026-09-02

### Changed

- **Your Dashboard selection now survives leaving the Dashboard.** Going to
  Train and back used to drop the highlighted rows and blank the top bar to
  "Select a dataset" -- even though the pair you had just opened was still
  loaded -- because the selection lived on the Dashboard component and died
  with it. It now lives in `DashboardSelectionService`, so the rows come back
  highlighted and the top bar keeps naming them. The detector grid's
  Drafts/AutoRun tab travels with the selection it scopes, so returning can no
  longer leave a hidden AutoRun row feeding the section actions. (Issue #3445.)

- **Switching between two loaded detectors no longer throws away the labeling
  indicators' cached work.** The Smart / Stable per-step cache retrains one MLP
  per label-history step, and it used to be a single slot stamped with whichever
  `(dataset, detector)` pair last touched it -- so re-selecting a detector you
  had already been labeling in dropped the other one's cache outright, and the
  next `/api/labeling-status` poll rebuilt it from step zero. The cache is now
  keyed by the pair, with the three most recent kept warm, so an A-to-B-and-back
  switch costs nothing. The stability pool tensor -- the largest thing the cache
  holds -- is keyed by dataset instead and shared across that dataset's
  detectors, so keeping several pairs warm does not multiply memory. (Issue
  #3390.)

### Added

- **New demo dataset: Rico Icons -- screenshots with boxed, labelled icons.**
  Four new image demos (`rico_icons_s/m/l/a`) built on the Rico UI-semantics
  corpus: 66,261 Android screenshots whose annotations sit on the *elements*
  rather than the screen. Each media carries the icon classes visible on it as
  multi-label categories (32 curated semantics -- Search, Back arrow, Overflow
  menu, Notification bell, ...) plus one ground-truth bounding box per icon
  instance. This is the first demo in the tree that boxes something *inside* a
  screenshot: every other born-digital source (Enrico, RICO App UIs) labels the
  screen as a whole, and the only two boxed sources (Visual Genome, OpenLogo)
  are natural photographs. Boxes are stored normalised, exactly like Visual
  Genome's.

  Unlike every other demo, the four size variants advertise **different**
  download figures (~0.9 / 1.1 / 1.5 / 8.3 GB). The corpus's screenshots run to
  ~7.7 GB across 67 shard folders, so the loader fetches the annotation manifest
  first, slices it, and then pulls only the shard folders that slice actually
  lands in -- an (S) load costs two folders, not sixty-seven. Re-loading, or
  moving from (S) to (M), pays only for the shards it adds.

### Fixed

- **The "arranging your items" wait now shows a remaining-time estimate.**
  Preparing a subset map from Find results renders an ETA chip beside the
  progress bar, but the projection build's status payload never carried an
  estimate for it to show, so the chip was always blank. Background jobs are
  now backed by the same progress tracker the dataset loads use, which derives
  one from the rate the build is actually sustaining (rebased at each phase
  boundary, published on a coarse sticky ladder so the figure doesn't twitch),
  and the projection status payload passes it through as `eta_seconds`.

## 2026-09-01

### Fixed

- **A results exporter's `dynamic_options` select is now filled in, in both
  places an exporter is configured.** A `"select"` field declared with
  `dynamic_options=True` is supposed to have its options computed at runtime by
  the plugin's `get_field_options()`, which is how an exporter whose
  destinations are only knowable then (mailboxes, buckets, remote queues) offers
  real choices. Exporters never had the route the importer families have, so the
  dropdown rendered the (usually empty) list frozen into the plugin definition —
  the only way to get options was to hard-code them at definition time. Both the
  Export modal and Settings › Auto-Find's **Results Exporter** tab now fetch the
  live list (`POST /api/exporters/field-options/<name>`), re-fetch a field when
  something it declares in `depends_on` changes, show fetch failures inline, and
  honour `allow_free_text` by rendering a combobox. (Issue #3360.)

## 2026-08-31

### Changed

- **"Enrich descriptions" is now a per-model choice, and can no longer make
  your search worse.** The setting averages a typed query over several
  phrasings ("the sound of a dog", "a recording of a dog", "a dog", ...)
  instead of embedding it as typed. Measured across 22 evaluation collections
  and 560 queries, that helps on some models and hurts on others: it is a gain
  on CLAP General (audio) and X-CLIP (video), and a loss on SigLIP (images),
  E5 and BGE (text) and the faster CLAP -- for text it ranked *worse on all 45
  categories tested*. The phrasings are now attached to the models they
  actually help, so turning the setting on is simply a no-op for the rest,
  rather than a small silent cost. The default stays **off**. (Issue #3341,
  following #3127.)

- **The Settings -> Sorting "Enrich descriptions" tooltip described a
  different feature.** It read "Prepend item filenames to text-sort queries to
  improve matching for named items"; the setting has never touched filenames.
  It averages the text-sort query over the embedder's phrasing templates
  ("a photo of ...", "the sound of ...") instead of embedding it as typed. The
  tooltip now says that, and says where it helps: the #3127 measurement across
  every media-type default found it worth +0.014 AP on CLAP audio search,
  inert on images, and -0.057 on text search -- so the default stays **off**.
  (Issue #3127.)

- **The calibrated cutoff no longer counts your own votes in its picture of
  the collection.** The threshold estimator reads score distributions over
  the whole collection to place the Good/Bad line; the voted items' scores
  in those distributions are optimistically shifted (the models were trained
  on them), so they are now dropped before the line is placed. On large
  collections nothing visibly changes; on small ones (demo-sized, or heavy
  voting) the cutoff gets slightly more accurate. The correction steps
  aside when almost everything has been voted — a tiny leftover pool is a
  worse guide than the full collection — so no regime pays for it.
  (Issue #3308.)

## 2026-08-28

### Changed

- **The Tuning-fraction default is now per-model.** With no explicit setting,
  the Train/Calibrate split of each calibration fold is 0.3 (70% Train / 30%
  Calibrate) for detectors that learn in a single-vector space and stays 0.5
  for patch-grid models — the #3287 measurement found more Train buys
  −0.012 to −0.013 cost on single-vector embedders in every vote band, while
  patch embedders want the incumbent 0.5 in both their voting styles. The
  Settings → Sorting "Tuning fraction" field now reads empty ("auto") by
  default; typing a value pins it for every detector as before, and clearing
  the field returns to the automatic per-model default. Stored settings that
  already carry an explicit `calibration_fraction` keep winning unchanged.
  (Issues #3287/#3290.)

## 2026-08-27

### Changed

- **The calibration deck is a talk about ideas again, and every reveal has a
  name.** `slides/decks/hold-the-line.deck` was rebuilt end to end: the
  measurement slides are parked after the Questions slide as backup, so the
  main line is what we found rather than how we ran the study; the two slides
  that argued the threshold's double duty in the abstract are gone, and the
  point is now made on the field of items where it can be seen — one detector
  curve, then the same curve cut looser and tighter, then the item the loose
  and tight cuts disagree about, which is also the item the user gets asked. A
  new slide sets up what the Inclusion knob is *for* before the section that
  shows it failing, and the epilogue's two compressed bullets became two
  slides: why the midpoint of two means is not the Bayes-optimal cut, and why
  a region-voted score is an extreme-value statistic. Every page of a build now
  carries a letter after the shared page number (5a, 5b, 5c), the speaker view
  shows the whole build as a lettered contact sheet under the slide, and
  presenter notes that would have been clipped spill onto a continuation page
  instead.

## 2026-08-23

### Changed

- **The Add Dataset dialog has one consistent vertical rhythm, and Advanced
  really is hidden.** The Folder, Manifest and Demo forms all laid their fields
  out differently: a field's own controls could sit further apart than two
  unrelated fields, the "Folder to import" path and its **Browse** button were
  separated as if they were different questions while the checkboxes below ran
  together with no gap at all, and the folder browser opened as loose rows with
  no frame. Every field in every importer now shares the same spacing, the path
  input and **Browse** sit on one line (matching the Manifest importer's file
  field), and the browser opens in a framed panel under it. Separately, the
  **Advanced** section now shows *nothing* until you open it: **Embedder** and
  the Demo importer's **Convert to** used to appear on the collapsed form
  whenever their value differed from the default — which, on a demo dataset
  that picks its own embedder, was most of the time. Any non-default choice is
  still disclosed, in the **Advanced** toggle's tooltip. (#3215)

- **Autopilot's "you're done" hand-off is a dialog you answer, and it appears
  once.** Reaching the end of training used to raise a toast that counted down
  and then returned you to the Dashboard unless you cancelled it — and because
  the countdown re-armed on every entry to the Train window, anyone who thought
  their detector needed more work had to dismiss the same redirect each time
  they came back. It is now a **Detector Trained** dialog with two plain
  buttons, **Continue Training** and **Head to Dashboard**, and nothing happens
  until you pick one. It is also raised only for the autopilot run that
  actually trained the detector: continuing afterwards, or picking up a
  detector already trained on another dataset, no longer announces anything.
  (#3201)

- **The detector head is now a linear SVM.** Every trained detector — new
  detectors, saved ones re-derived from their labels, and the per-step models
  behind the labeling-progress indicators — is fitted to the class-balanced
  maximum-margin boundary between your Good and Bad votes (scikit-learn's
  `LinearSVC`) instead of by logistic regression. It is the same shape of model
  as before, a single linear boundary over the embedding space, so nothing
  about detector files, exports, or the ONNX bundle changes: only where the
  boundary lands. Measurements in a separate environment put the SVM's ranking
  clearly ahead of the logistic head's, and while *why* is still under
  investigation, the best-measured head is the one that ships. Detector scores
  will move — a detector retrained after this change can put items in a
  different order and cut at a different threshold than the same votes did
  before. The regularisation strength is tunable via `VTSEARCH_SVM_HEAD_C`
  (default `1.0`), and `VTSEARCH_TRAIN_EPOCHS` / `VTSEARCH_TRAIN_PATIENCE` no
  longer affect a detector fit. See [`docs/ML.md`](docs/ML.md).

- **A seed importer's results now appear on its own tab.** Running a seed
  importer in the New Detector modal used to switch the user to the media
  tab, where the batch had been appended — an odd jump mid-import, and one
  that hid the form they were still working in. The example stack is now
  mirrored under each seed importer's form, so seeds land in view where they
  were added. It stays one list: the mirrored rows carry the same Seed badges
  and Remove buttons, and edits from either tab hit the same stack. Picking an
  exemplar by hand still lands on the media tab, which is where the picker
  lives. (#3192)

### Fixed

- **One file a host won't serve no longer sinks a whole multi-file demo
  download.** The Apollo 11 Mission Audio demo pulls its tracks as separate
  files from the Internet Archive, which serves each one from a data node that
  can answer HTTP 500 for minutes at a time while its siblings stay healthy.
  A single such track spent its six retries, then failed the entire dataset
  load with a raw `500 Server Error` naming a `dn721903.ca.archive.org` URL the
  user had never asked for. A file the host refuses is now set aside, retried
  once after the rest of the set (by which point a wobbling node has usually
  recovered), and otherwise skipped with a note in the progress line — the
  download only fails when more than a quarter of the set is missing, and a
  skipped track is fetched the next time the dataset loads. When a server does
  keep returning 500/502/503/504/429 until the retries run out, that now reads
  as *"archive.org kept returning an internal server error (HTTP 500) on all 6
  attempts. That is a problem on the server's side, not yours…"* rather than a
  raw `HTTPError` ending in a CDN node URL. (#3227)

- **A demo download that can't reach its host now says so in a sentence, and
  tries harder before giving up.** Loading the Apollo 11 Mission Audio demo
  while archive.org was refusing connections failed with a hundred-line
  `MaxRetryError` traceback pasted into the Dataset-load-failed box, after
  six identical 10-second connection attempts — and the progress bar said
  "resuming" a file that had never downloaded a single byte. The failure now
  reads *"Couldn't reach archive.org: the connection timed out before the
  server answered, on all 6 attempts. The site may be down or blocked by your
  network/proxy…"*, the connect budget escalates across retries (10 s → 30 s)
  so a host that is merely slow to accept isn't written off six times over,
  the retry notice says "retrying" until there are bytes to resume, and the
  track-list fetch that precedes the download gets the same retry budget
  instead of dying on a single unlucky handshake. (#3216)

- **Rotated photos are no longer processed sideways.** A JPEG carrying an EXIF
  orientation tag — the ordinary output of a phone camera, which stores the
  sensor frame plus "rotate me" rather than rotating pixels — reached the
  embedder, OCR, face detection and every crop path 90/180/270 degrees from the
  way the browser (and every other photo viewer) displays it. Nothing errored;
  the picture was simply the wrong way up in a space nobody looks at directly,
  so a sideways photo embedded as a sideways photo and landed in the wrong part
  of the vector space. Orientation is now applied once, in the image decode
  layer, so every consumer sees the same upright pixels; a media's stored
  `width`/`height` are the displayed dimensions to match, and cropping, lazy
  clip resolution and cross-dataset origin resolution decode upright so a box
  drawn on screen cuts the region the user drew. The `image_exif_orient`
  cleaner still exists for anyone who wants the rotation baked into the *stored
  bytes* (for tools outside VTSearch that ignore EXIF), but it is now off by
  default: it costs a lossy re-encode and no longer changes anything VTSearch
  itself sees. Images already imported keep the dimensions and embeddings they
  were ingested with; re-import a rotated corpus to pick up the fix. (#3172)

## 2026-08-20

### Changed

- **Image preprocessing now names its backend instead of inheriting one.**
  Every image embedder builds its processor by asking `transformers` for the
  `torchvision` backend outright (`VTSEARCH_IMAGE_PROCESSOR_BACKEND`, new
  default `torchvision`; set `auto` for the previous behaviour). Nothing in the
  code used to say which implementation resized and normalised an image, and
  the answer changed *inside* the version range we pin: `transformers` 5
  removed the `Fast` suffix, so the bare `SiglipImageProcessor` means the PIL
  implementation below 5 and the torchvision one at 5+, while
  `requirements/image-embedders.txt` asks only for `>=4.49`. The two are not
  interchangeable — they disagree on 53–59% of pixel elements and by a median
  `1 − cos` of ~1.5e-04 on `siglip2_l`, 50× the perturbation half precision
  causes — so two hosts resolving different wheels produced different vectors
  from identical code and weights, with nothing recording which. **On a
  `transformers` 5 host this changes nothing** (the pre-embedded pile is
  torchvision-built, reproduced to 7.6e-13). **On a 4.x host it changes the
  vectors**, which is the point: that host was quietly disagreeing with the
  pile and now agrees with it. Because a backend request is a request and not a
  guarantee — DINOv3 ships no PIL implementation, and `transformers` warns and
  falls back rather than raising — each embedder now reads back the class it
  actually loaded and logs a warning naming itself when it differs. (#3173)

### Added

- **Three long-form audio demos: Apollo 11, BirdVox Full Night, and the Nixon
  White House Tapes.** Every audio demo so far was a corpus of short labelled
  clips (ESC-50, GTZAN, UrbanSound8K) or, in TUT's case, 32 four-minute street
  soundscapes. These three are hours-long *unlabelled* recordings where the
  interesting content is discrete events scattered through the runtime — the
  Quindar beeps, master alarms and MOCR applause in 174 hours of NASA mission
  loops; the sub-second bird flight calls in six ten-hour night recordings from
  BirdVox-full-night; the telephone rings, laughter and room noise under 12
  tapes' worth of Nixon's secret taping system. Each loads as one
  undifferentiated bucket, so you clip it yourself, vote on a handful of hits,
  and let the detector rank the rest. All three sources are freely
  redistributable (CC PD Mark, Creative Commons, and US federal public domain
  respectively).

  Unlike the older demos, **each size variant downloads only its own slice** of
  the source rather than the whole thing — at 5-10 GB apiece that difference
  matters, so (S) costs a twelfth (Apollo, Nixon) or a sixth (BirdVox) of the
  figure shown in [`docs/demos.md`](docs/demos.md). BirdVox's ten-hour FLAC
  units are segmented into 10-minute chunks as they download, since a ten-hour
  file cannot be handed to the clipper as a single item.

### Fixed

- **CLI autodetect no longer reports every media as a hit, and no longer
  disagrees with the GUI's Find.** A run against a dataset and detector that
  the GUI cut at ~0.475 came back with a threshold of `-0.375` and a positive
  hit for every image. Two separate defects were behind it. First, a media the
  detector head cannot score (a corrupt vector, a destabilised fit) is recorded
  at the `-1.0` sentinel — deliberately outside the sigmoid range so it can
  never clear a threshold — and those sentinels were being fed to the threshold
  estimators as if they were scores. A spike a full unit below the range pulls
  the fitted cut under zero, at which point every real score clears it: 2%
  unscorable media moved a threshold from `+0.58` to `-0.50` and a 30-of-600
  shortlist to 588 of 600. Every estimator now fits on the scorable population
  only — fold haystacks, held-out anchors, the pooled conformal orderings, and
  the blend's GMM — and the run warns, naming the count, when media had to be
  excluded. Second, CLI scoring forwarded each media's image-level vector while
  the threshold it compared against (and the GUI) max-pool the media's patch
  rows; on a patch dataset that is a different distribution, enough to turn a
  GUI Find's dozens of hits into zero CLI hits. Both now build their rows
  through the same builder. (#3180)

- **One image that fails to embed no longer aborts a CLI run.** Every CLI
  scoring path fed the raw media chunk straight to the embedding-matrix
  builders, which raise on a media with no vector (`ValueError`, from
  `vtscore/embedding/matrix.py`) or one whose vector is the wrong width
  (`MismatchedVectorError`, from `vtscore/embedding/precomputed.py`). Those
  raises are correct for the dataset's own matrix — the load pipeline has
  already dropped vector-less media by then — but not for a snapshot handed to
  the scorer, so a single corrupt or undecodable file took the whole run down
  with it. The scoring paths now filter first and score what is left, matching
  the drop-and-log policy the load pipeline and converter routing already used,
  and each skip is announced on the CLI event stream (`medias_skipped`) so a
  short hit count is never silent. This also fixes
  `--autodetect --importer …`, which failed on *every* run: the safe-threshold
  population pass scored the chunk before anything had been embedded, so it hit
  the same raise on the first media. (#3179)

- **A detector's labelset no longer stores the same media twice.** After one
  pass over a 300-image dataset a detector reported `num_training: 356` — 300
  distinct images, 56 of them held as a duplicate pair. The two halves of the
  labelset round-trip disagreed on what "the same media" means: loading a
  detector turned an entry into a vote when it matched a dataset item by
  origin **or** content hash, while saving decided an entry belonged to the
  active dataset by comparing origins alone. Anything that matched only on its
  hash — an exemplar carrying the `example_media` sentinel, a label imported
  from a plain md5 list, a label saved under another dataset's importer — was
  restored as a vote, re-emitted as a fresh element, and kept beside its
  original. Both writers now use the same origin-or-hash resolution, so a
  re-vote updates the existing element instead of appending, and a labelset
  that already carries duplicates collapses on the next write. Two related
  leaks went with it: the Find "add corrections to detector" fold left the
  stale entry in place beside its correction (one media, two contradicting
  labels), and a drawn Good region was erased whenever a detector reload
  resynced the labelset, because the restored vote came back image-level.
  Duplicated entries were also double-weighted at training time. (#3174)

## 2026-08-18

### Changed

- **Bad pre-computed vectors are now rejected at import, with an error that says
  what is wrong.** Importing an `.npz` manifest of pre-computed embeddings used
  to accept anything: vectors of the wrong width for the embedder the manifest
  named, `NaN`/infinite rows from a failed embed, ragged archives, `float64` or
  half-precision exports. None of those failed at import. A wrong-width row
  surfaced later as `could not broadcast input array from shape (768,) into
  shape (1152,)` on an unrelated search, naming neither the file nor the
  manifest; a non-finite row never raised at all and silently corrupted every
  score and threshold it touched. Manifests are now checked as they are read —
  including against the declared embedder's own dimension, so an archive that
  says `siglip2_l` while shipping 768-dim rows is caught immediately — and
  vectors are widened to `float32`, so a half-precision or double-precision
  export imports cleanly instead of leaving the dataset mixed. If a dataset
  still ends up holding two widths, sorting and training now name the offending
  item and both dimensions instead of failing with a bare numpy shape error.

### Added

- **Seed importers: a new plugin family for unlabeled seed media.** An
  external package can now contribute its own tab to the New Detector modal's
  **Blank** flow, beside Text and the media picker, by registering a
  `SeedImporter` in the `vtscore.seed_importers` entry-point group. Where a
  label importer imports media that already carry a good/bad verdict, a seed
  importer imports a *batch* of media with **no verdict** — items that are
  "close but not quite" what the user is hunting for. Seeds are stored on the
  detector as `{"type": "media", "value": …, "labeled": false}`: they steer
  the first sort (Autopilot ranks against the centroid of every media
  example) but never become a Good label or vote, so a detector seeded this
  way starts untrained. Nothing ships in-tree, so an install with no such
  plugin looks exactly as before. New endpoints: `GET /api/seed-importers`,
  `POST /api/seed-import/<name>`, `POST /api/seed-import/<name>/options`.

### Fixed

- **A finished dataset import no longer looks like a wedged one.** An import
  that had already succeeded — pickle written, dataset registered — kept the
  progress channel parked on its last message ("Loading SigLIP processor…")
  indefinitely, with no loader thread left in the process. Three things fed
  that: a model load taken through the app-wide progress sink narrated itself
  on the dataset channel and never said it had finished, the load task's
  success path wrote no terminal state (only its failure paths did), and
  `POST /api/dataset/cancel` answered `{"ok": true}` while doing nothing,
  because cancellation is cooperative and there was no worker left to observe
  the flag. Model loads now terminate whatever channel they borrowed
  (background warm-ups are silent, and an import's model load reports on the
  import's own row); a load parks its tracker when the work ends, whichever
  way it ended; and cancel reports what it actually reached — `409` with
  `ok: false` when it reached nothing, clearing the stale progress on the way
  out. The dataset registry also re-reads its manifest when the file on disk
  changes, so a dataset registered by another process (a CLI `--autodetect`
  run against the same data dir) is listed without a restart. (#3167)

- **Detector load can no longer hang forever at "Preparing".** Loading a
  detector while the selected dataset was not yet (re)loaded — typical right
  after an app restart, while the dataset was still being read from its
  pickle — left the dashboard row stuck at "Loading detector · Step 1 of 3 ·
  Preparing" indefinitely: Cancel did nothing, every retry reported "Detector
  load already in progress", voting returned 409, and only a restart
  recovered. The load now fails fast with a clean 409 (`dataset_not_loaded`)
  in that case, any other failure before the background worker starts
  releases the load reservation and surfaces an error on the row, and load
  failures are written to the server log. (#3139)

## 2026-08-17

### Changed

- **Audio now defaults to the larger CLAP checkpoint.** New audio datasets and
  text queries use `clap_general` (`laion/larger_clap_general`, shown as "CLAP
  (general, larger)") instead of `clap`. It wins every measured retrieval
  comparison on ESC-50, at roughly 2.1x the embedding time. The old checkpoint
  is still selectable as "CLAP (general, faster)" for large collections where
  ingest speed matters more, and existing datasets and detectors built with it
  keep working. Cached demo-dataset pickles built with `clap` are re-embedded
  the next time they are loaded with the new default.

### Added

- **Server-side code can raise a toast.** A new `notify()`
  (`vtscore/concurrency/notifications.py`) lets any backend code — most
  usefully a plugin that hit a recoverable problem — tell the user something
  happened *without* failing the operation: "skipped 3 unreadable files",
  "the remote API rate-limited us, results are partial". The message is
  broadcast over a new `notification` channel on `/api/events` and rendered
  as a toast; toasts gained `warning` and `info` levels alongside the
  existing `error` and `success`. Plugin subclasses get `self.notify(...)`
  with their display name attached. Headless runs print the same messages
  (stderr in text mode, `notification` NDJSON records under
  `--progress-format json`). Delivery is live-only — there is no replay for
  a client that connects afterwards. See
  [`docs/EXTENDING-plugins.md`](docs/EXTENDING-plugins.md#notifying-the-user-toasts).

- **The app now tells you when your browser is running an out-of-date build.**
  `static/` is a build artifact that git does not track, so pulling new code and
  restarting the server used to leave the browser loading whichever bundle was
  last built — silently, since the version in Settings is the *server's* and
  looks current regardless. The bundle now carries the commit it was built from,
  and a mismatch raises a toast naming both versions and the rebuild command,
  plus a `⚠ bundle v …` chip beside the version in the Settings footer.

## 2026-07-09

### Changed

- **Library extracted.** The reusable core of VTSearch was carved out into a
  separate `vtscore/` package. The user-facing application surface (the Flask
  app, the Angular SPA, the settings system, the auth layer) is unchanged.
  Internally, every library-candidate import path moved from `vtsearch.<lib>`
  to `vtscore.<lib>`; `vtsearch.state` is now a thin app-tier shim
  that re-exports `vtscore.state` and layers the proxy view (`medias`,
  `good_votes`, …) on top. See
  [`vtscore/docs/architecture.md`](vtscore/docs/architecture.md) for the
  seven seams the refactor introduced.
- **Plugin entry-point groups renamed.** Library-tier plugin families now
  register under `vtscore.<family>` instead of `vtsearch.<family>`
  (`vtscore.importers`, `vtscore.label_importers`, `vtscore.labelset_sources`,
  `vtscore.media_sources`, `vtscore.converters`). Settings-related families
  remain under `vtsearch.<family>` because they stay app-side
  (`vtsearch.settings_importers`, `vtsearch.settings_exporters`,
  `vtsearch.settings_sources`). Third-party plugin authors targeting the
  library tier need to update their `pyproject.toml` entry-point group
  names.

### Added

- `vtscore` library distribution with its own [README](vtscore/README.md) and
  [CHANGELOG](vtscore/CHANGELOG.md). See the
  [package reference](vtscore/docs/README.md#package-reference) for the
  documented public surface.
