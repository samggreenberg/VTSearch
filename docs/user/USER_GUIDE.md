<!-- This file is served raw at GET /api/achievements/docs/user_guide/raw and
     its footer phrase is hash-matched against _DOCS_RAW in
     vtsearch/achievements_catalog.py. Don't remove or reword the "Readme
     Reader code phrase" line without updating achievements_catalog.py to
     match. See CLAUDE.md. -->

# VTSearch User Guide

## Contents

1. [What VTSearch does](#what-vtsearch-does)
2. [Step by step: your first search](#step-by-step-your-first-search) *(start here)*
3. [How-to guides: one task at a time](#how-to-guides-one-task-at-a-time)
4. [Loading a dataset](#loading-a-dataset)
5. [The three-panel layout](#the-three-panel-layout)
6. [Autopilot: the guided workflow](#autopilot-the-guided-workflow)
7. [Manual mode: for power users](#manual-mode-for-power-users)
8. [Region voting on images](#region-voting-on-images)
9. [Creating a detector](#creating-a-detector)
10. [Tuning a detector](#tuning-a-detector)
11. [Running AutoFind on a new dataset](#running-autofind-on-a-new-dataset)
12. [Faces: find a person in a set of photos](#faces-find-a-person-in-a-set-of-photos)
13. [View options](#view-options)
14. [Blurred images](#blurred-images)
15. [Settings tabs](#settings-tabs)
16. [Dashboard: managing datasets and detectors](#dashboard-managing-datasets-and-detectors)
17. [Browse: exploring a dataset spatially](#browse-exploring-a-dataset-spatially)
18. [Exporting your work](#exporting-your-work)
19. [Importing pre-trained detectors](#importing-pre-trained-detectors)
20. [Achievements](#achievements)
21. [Tips and shortcuts](#tips-and-shortcuts)

---

## What VTSearch does

VTSearch helps you **find the items you care about** inside a large
collection of audio clips, images, text paragraphs, videos, or
documents. You search using a **detector** - a small trained ranker
that scores every item in the dataset by how well it matches what
you're looking for. There are two ways to search:

1. **Train a new detector.** Vote a handful of items **good** or
   **bad** and the detector learns from your votes to rank the
   rest of the dataset. Detectors are reusable - once trained, you can
   save one and re-apply it to any other dataset that shares its **media
   type** *and* a **compatible embedder** (the model that powers search
   and matching), or share it with another VTSearch user. A detector
   only works on a dataset set up with a compatible embedder, so reuse is
   scoped to that pairing rather than to "any future dataset of the same
   media type."
2. **Use an existing detector.** Load one you (or someone else)
   trained earlier and score a fresh dataset with it. No new labeling
   required. Loaded detectors can also be re-trained against the new
   dataset's votes if you want to refine them further.

A natural-language query ("dog barking", "red car in snow") seeds
either flow: VTSearch ranks items by how well they match your words,
giving the detector a useful starting point. This text ranking also
works as a quick stand-alone search when you don't need the precision
of a trained detector.

VTSearch's **Autopilot** drives the training loop for you - picking
which item to show next and when each phase ends - so most users never
need to think about sort modes or selection strategies directly.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dashboard-loaded.dark.webp" />
  <img src="assets/dashboard-loaded.light.webp" alt="The VTSearch dashboard: datasets of drawings on the top card, the Yellow Smileys detector on the bottom one, and Train / Tune / Find beneath them" width="720" />
</picture>

> Every screenshot in this guide follows one example: a few hundred cartoon
> drawings - faces in every colour and mood, piles of shapes, busy little
> scenes - and a detector that learns to find the **yellow smiley faces**
> among them. VTSearch draws the pictures itself, so you can make the very
> same ones and follow along (see
> [Step by step](#step-by-step-your-first-search)). The one exception is
> [Faces](#faces-find-a-person-in-a-set-of-photos), shot on photos from the
> Celebrities in Context demo, since drawings have no faces to find.
> Screenshots follow your light or dark theme.

### Words this guide uses

- **Dataset** - a collection of media items (audio clips, images, text,
  videos, document pages, or faces cropped from photos) imported into
  VTSearch. Every dataset holds one kind of media, its **media type**.
- **Embedder** - the model that reads every item as a dataset is imported and
  turns it into a *fingerprint* (an embedding), so items can be compared with
  each other and with your words. A detector works only on datasets set up
  with a compatible embedder.
- **Detector** - what you train: it scores every item by how well it matches
  what you are looking for. A detector *is* its labels; VTSearch rebuilds it
  from them whenever it loads.
- **Good** and **Bad** - your answer on one item: what you are looking for,
  or not. The guide also calls an answer a *vote* or a *label*.
- **Train**, **Tune** and **Find** - the three buttons under the Dashboard's
  tables: teach a detector with your answers, test its line on a new dataset
  and correct what it gets wrong, and collect its matches without opening a
  view.
- **Autopilot** - the guided mode that picks which item to show you next and
  says when the detector is done. The **Manual** tab (in Train) and the
  **Review** tab (in Tune) let you choose yourself.
- **The line** and **the Threshold** - the cut through a detector's ranking
  between its matches and the rest, and the setting that says which way it
  leans (below).
- **Spot check** - a few items drawn at random from the list for you to
  answer, which measure how much of what the line keeps is right.
- **Drafts** and **AutoFind** - the two tabs of the Dashboard's **Detectors**
  card: detectors you are still building, and detectors you trust to run on
  every dataset you import.
- **Toasty** - King Toasty, the toast in the logo, who stands beside the next
  thing to click (see [Toasty's hints](#toastys-hints)).

### Matches, the line, precision and recall

A trained detector gives every item a **score** and ranks the dataset by
it, best match first. It also draws a **line** through that ranking (the
*threshold*): items at or above the line are its **matches**, and items
below it are not. Everything that acts on "the matches" acts on exactly the
items above the line: the *Unverified Good* count in Tune, **To Dataset**,
**Export**, **Browse**, and the exports an AutoFind detector sends.

Two numbers describe how good a set of matches is:

- **Precision** - of the items the detector returns, the share that really
  are what you are looking for. At 80% precision, 8 in every 10 returned
  items are right.
- **Recall** - of all the items in the dataset that really are what you are
  looking for, the share the detector returns. At 80% recall it found 8 in
  every 10 of them.

The two trade off against each other. Moving the line down the ranking
returns more items, so recall goes up, but the extra items are the ones the
detector is least sure of, so precision usually goes down. Moving the line
up does the reverse. Moving the line never changes the ranking itself: the
same items stay in the same order. Which way to lean depends on what you
will do with the results. If you will read every match, lean toward
precision; if missing one is the costly mistake, lean toward recall.

In the Tune view, the Tune autopilot measures both on the collection in
front of you: **Right** is the likely share of what the line keeps that is a
match, and **Found** the likely share of all the matches it keeps, each from
random picks you voted on rather than from the detector's own guess (see
[Tuning a detector](#tuning-a-detector)). How the line is drawn, and how the
**Threshold** leans it, is under [Threshold](#3-threshold); how Autopilot
checks the line before it calls a detector done is under
[How close the line got](#how-close-the-line-got). You can leave both alone
for your first search.

---

## Step by step: your first search

This walkthrough assumes VTSearch is already running and open in your
browser; if it isn't, see the setup guide, `docs/SETUP.md` (or ask
whoever runs your server for its address).

Four steps take you from a folder of pictures to a detector that finds what
you are looking for in pictures it has never seen. The red numbers in each
screenshot show where to click, in order.

The example uses two folders of drawings: `drawings` to train the detector
on, and `drawings-new`, a second set that shares no drawing with the first,
to run the finished detector over. Any two folders of your own work the same
way, whether they hold photos, audio, text, video or documents.

**No data of your own?** The drawings come from VTSearch's own
**Synthetic Media** demo, so you can make the very same ones. In Steps 1
and 3, use the **Demo** tab of the same dialog instead of **Files**: pick
**Synthetic Media**, set **Size** to 240, and set **Seed** to 1 for the
training set (Step 1) and to 2 for the new one (Step 3). Name them `drawings`
and `drawings-new` to match the screenshots. Everything else is the same.

### Step 1: Load a training dataset

On the dashboard, click the **+** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-add-dataset.dark.webp" /><img src="assets/icon-add-dataset.light.webp" alt="The + button on the Datasets card" height="24" /></picture> at the top right of the
**Datasets** card. In the **Add Dataset** dialog:

1. Click the **Files** tab.
2. Click **Folder**.
3. Type the path of your folder on the server, or click **Browse** to find
   it. VTSearch looks inside, picks the media type it finds there (here,
   *Image*) and names the dataset after the folder.
4. Click **Import**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/step-import-train.dark.webp" />
  <img src="assets/step-import-train.light.webp" alt="Step 1: in Add Dataset, (1) the Files tab, (2) the Folder importer, (3) the path of the folder of pictures on the server, (4) Import" width="720" />
</picture>

The dataset appears on the **Datasets** card. VTSearch works out a
fingerprint for every item as it imports them, which takes a minute or two
for a few hundred pictures on an ordinary computer. For the other ways to
bring data in, including ready-made demo datasets that need no data of your
own, see [Loading a dataset](#loading-a-dataset).

### Step 2: Make a detector and train it

Click the **+** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-new-detector.dark.webp" /><img src="assets/icon-new-detector.light.webp" alt="The + button on the Detectors card" height="24" /></picture> at the top right of the **Detectors** card. In
the **New Detector** dialog:

1. Describe what you are looking for, in a word or a phrase:
   `yellow smiley face`.
2. Give the detector a name: `Yellow Smileys`.
3. Click **Create**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/step-new-detector.dark.webp" />
  <img src="assets/step-new-detector.light.webp" alt="Step 2: in the New Detector dialog, (1) describe what you are looking for, (2) name the detector, (3) Create" width="720" />
</picture>

The description only gives the detector somewhere to start:
`yellow smiley face` puts the yellow faces first, but it is not sure which
of them are smiling. From here on, your answers teach it. Back on the
dashboard:

1. Tick the training dataset (`drawings`).
2. Tick the new detector (`Yellow Smileys`).
3. Click **Train** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-train.dark.webp" /><img src="assets/icon-train.light.webp" alt="The Train button" height="24" /></picture>.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/step-train.dark.webp" />
  <img src="assets/step-train.light.webp" alt="Step 2: tick (1) the training dataset and (2) the new detector, then (3) Train" width="720" />
</picture>

VTSearch opens the labeling view, and Autopilot shows you one picture at a
time. For each one:

1. Click **Good** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-good.dark.webp" /><img src="assets/icon-good.light.webp" alt="The Good vote button" height="24" /></picture> (or press `→`) if it is what you are looking for.
2. Click **Bad** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-bad.dark.webp" /><img src="assets/icon-bad.light.webp" alt="The Bad vote button" height="24" /></picture> (or press `←`) if it is not.
3. Your answers collect in the right panel, which starts folded to a thin
   strip: click the strip to open it (see
   [The three-panel layout](#the-three-panel-layout)). The detector retrains
   after every one, and Autopilot picks the next picture from what it has just
   learned.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/step-vote.dark.webp" />
  <img src="assets/step-vote.light.webp" alt="Step 2: Autopilot shows one picture at a time. Answer (1) Good if it is what you are looking for, (2) Bad if it is not; (3) your answers collect on the right" width="720" />
</picture>

Answer the hard cases too. A yellow face that is frowning, or an orange one
that is smiling, is exactly the kind of picture Autopilot will ask about, and
whether it counts as a yellow smiley is your call: the detector learns where
*you* draw the line. Twenty or thirty
answers is usually enough, and the phase list on the left shows how far
along you are (see [Autopilot](#autopilot-the-guided-workflow)).

**Misclicked?** Open the **Labels** panel on the right and click the
picture: it comes back in the middle with its answer's button filled in.
Click the other button to change it, and Autopilot carries on. To leave it as
it is, click Autopilot's current step in the strip on the left (or press
`↑`), which brings back the picture Autopilot picked. `↓` steps back through the pictures you just answered, too
(see [Tips and shortcuts](#tips-and-shortcuts)).

### Step 3: Load a test dataset

Load the pictures you want to search the same way as in Step 1, but point
the **Folder** importer at the second folder (`drawings-new` here). The
detector never saw any of these pictures while you were training it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/step-import-test.dark.webp" />
  <img src="assets/step-import-test.light.webp" alt="Step 3: the same Folder importer, (3) pointed at a second folder of pictures the detector has never seen, then (4) Import" width="720" />
</picture>

### Step 4: Tune the detector on the new dataset

Back on the dashboard:

1. Tick the new dataset (`drawings-new`).
2. Tick the trained detector (`Yellow Smileys`).
3. Click **Tune** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-find.dark.webp" /><img src="assets/icon-find.light.webp" alt="The Tune button" height="24" /></picture>.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/step-find.dark.webp" />
  <img src="assets/step-find.light.webp" alt="Step 4: tick (1) the new dataset and (2) the trained detector, then (3) Tune" width="720" />
</picture>

Tune scores every picture in the dataset and opens on its **Autopilot**
tab, which tests the detector's line: it shows you pictures picked at random
from either side of the line, you answer each with **Good** or **Bad**, and
the result on the right says how much of what the detector would ship is
likely right and how many of the real matches it likely found. Click until
**Done!**; a few dozen answers is usual. The verdict then takes the middle of
the screen, with **Move to AutoFind** under it, and the result panel opens on
its own, if you have not opened it already. Then open the **Review** tab for
the results in full:

1. The pictures, best match first. How many the detector calls a match (the
   pictures above its line), and how many it doesn't, is counted on the right
   as *Unverified Good* and *Unverified Bad*.
2. Click any picture to look at it, and confirm or correct the detector
   with **Good** or **Bad**. Checking is optional; the test's picks are
   already checked.
3. The pictures you check collect in **Verified Good** and **Verified Bad**.
4. **Export** sends the matches - checked or not - to a file, the
   clipboard, an email and more (see
   [Exporting your work](#exporting-your-work)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/step-find-results.dark.webp" />
  <img src="assets/step-find-results.light.webp" alt="Step 4, the Review tab: Tune ranks the new pictures, best match first (1). Check any you like with Good or Bad (2); the checked ones collect on the right (3), and Export sends the matches on (4)" width="720" />
</picture>

That is the whole loop. Once you trust the detector, the **Find** button
beside **Tune** runs it on new datasets without a test: tick the detectors
and the datasets, and click **Find**. Or move the detector to the
**AutoFind** tab, and it runs on every dataset you import (see
[Running AutoFind on a new dataset](#running-autofind-on-a-new-dataset)).

The [how-to guides](#how-to-guides-one-task-at-a-time) below take each next
step the same way, one task at a time; the rest of this guide covers each
part of VTSearch in more depth.

---

## How-to guides: one task at a time

Each of these pages walks through one more job, click by click, on the same
drawings and the same `Yellow Smileys` detector as
[Step by step](#step-by-step-your-first-search). Do that first: every page
picks up where it leaves off.

**Tune a detector and use its matches**

- [Check and correct a detector's calls](howto/check-and-correct.md): verify
  the pictures near the line and hand your corrections back to the detector.
- [Catch the borderline matches](howto/borderline-matches.md): review the
  pictures either side of the line, and move the **Threshold** toward
  **False Positives** to let more in.
- [Decide how far to trust a detector](howto/trust-a-detector.md): read the
  test result's trust checks, which say which calls it is qualified to make.
- [Send your matches somewhere](howto/export-matches.md): export to the
  clipboard, a file or another website, or keep them as a dataset.

**Other ways to build a detector**

- [Start a detector from an example picture](howto/start-from-an-example.md):
  show it what you want instead of describing it.
- [Point at the part of the picture that matters](howto/vote-on-a-region.md):
  vote on a region of an image.
- [Get Autopilot unstuck](howto/unstick-autopilot.md): when it can't find
  matches to start from.
- [Label in Manual mode](howto/label-in-manual-mode.md): choose the sort and
  the next picture yourself.

**Reuse and automate detectors**

- [Move a detector to another VTSearch](howto/move-a-detector.md): export its
  answers and rebuild it elsewhere.
- [Share a detector, receive one, fork one](howto/share-a-detector.md): on a
  VTSearch that shares, give a detector to other people, add the ones they
  share with you, and fork one to change it.
- [Add labels you already have](howto/import-labels.md): import answers from a
  CSV file.
- [Run your detectors on new pictures from the command line](howto/autofind-from-the-command-line.md):
  **AutoFind** and `--autodetect`.
- [Combine datasets or detectors](howto/combine.md): merge several into one.

**Explore and manage your data**

- [Explore a dataset with Browse](howto/explore-with-browse.md): the whole
  dataset as a map, and a tested detector's matches on it.
- [Check what's in a dataset or a detector](howto/check-a-dataset.md): their
  **Stats**.
- [Choose how a dataset is imported](howto/advanced-import.md): the
  **Advanced** import options, and watching an import run.
- [Load a ready-made demo dataset](howto/load-a-demo.md): the **Downloaded
  Media** catalogue.
- [Save and restore your settings](howto/save-your-settings.md): export them to
  a file and load them again.

---

## Loading a dataset

Click the **+** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-add-dataset.dark.webp" /><img src="assets/icon-add-dataset.light.webp" alt="The + button on the Datasets card" height="24" /></picture> button on the **Datasets** card to open the
**Add Dataset** dialog. Its top row of tabs is one tab per *category* of source; picking a
category shows the importers in it as a second row of tabs, and picking an
importer shows its form underneath. Both rows stay on screen, so switching
sources is always one click away.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dataset-panel.dark.webp" />
  <img src="assets/dataset-panel.light.webp" alt="The Add Dataset dialog: the Demo tab lists ready-made datasets (Downloaded and Synthetic Media), while the Services and Files tabs import your own data" width="720" />
</picture>

VTSearch ships two populated categories, which boil down to two choices:

- **Demo datasets** (the **Demo** tab) - two importers, neither of which
  needs data of your own:
  - **Downloaded Media** - a catalogue of open datasets of audio, images,
    text, video and documents, narrowed by a
    **per-media-type dropdown** so you can filter to just audio, just
    images, and so on. Each demo downloads on first use (from a few MB
    to over 10 GB depending on the dataset and size; see
    the demo catalogue, `docs/demos.md`) and is cached, so subsequent loads
    are instant.
  - **Synthetic Media** - fabricates images, audio, or video on the
    fly. This is the quickest way to try VTSearch, since nothing is
    downloaded at all. Its images are the cartoon faces, shapes and scenes
    this guide's screenshots are taken on. **Seed** picks which set it
    makes: the same seed always makes the same media, and two seeds make two
    sets with nothing in common - one to train a detector on and one it has
    never seen.
- **Import your own** (the **Files** tab) - two importers, both reading
  from the **server's** filesystem (VTSearch has no browser-side upload
  importer; media must already be somewhere the server can see):
  - **Folder** - browse the server's filesystem and import a directory of
    media files, or an archive to unpack.
  - **Manifest** - point at a `.txt`/`.list` file of media paths, one per
    line. A line that names no file (a stray CSV header, the tail of a
    quoted value that held a line break, a typo) is skipped and listed in
    a warning toast with its line number and reason; the rest still
    import. A CSV row is read for its path column (the column a header row
    names `path`, `filepath`, `image`, …, else the first), and its other
    columns are ignored. It also
    accepts a `.npz` archive of pre-computed fingerprints, so you can
    import media you have already processed offline without doing the work
    twice (see [Pre-computed embeddings (.npz)](#pre-computed-embeddings-npz)),
    and a `.npz` that references members inside tar/zip shards, which
    imports them without unpacking anything (see
    [Archive members, no extraction (WebDataset shards)](#archive-members-no-extraction-webdataset-shards)).

There is also a **Services** tab, which is an extension point rather than a
feature: it is where an installed plugin's service importers appear (a
corporate media archive, a third-party search API). Nothing in the stock
install registers one, so on a default deployment the tab reads *"No
importers in this category."* Developers adding one should see the
plugin guide, `docs/EXTENDING-plugins.md`.

The **Downloaded Media** catalogue is a table: pick a media type from the
dropdown, click the dataset you want to choose it, then click **Import**.
Each row carries a readiness badge: **Ready** (cached and analysed),
**Needs setup** (nothing left to download, but still to be analysed with the
embedder you chose) or **Needs Download**. See [Load a ready-made demo dataset](howto/load-a-demo.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/importer-picker.dark.webp" />
  <img src="assets/importer-picker.light.webp" alt="The Demo importer on Downloaded Media: the per-media-type dropdown and the demo-dataset catalogue with per-row readiness badges" width="720" />
</picture>

Every other importer shows a small form for the fields it needs. The
**Folder** importer takes a path on the server, and its **Browse** button
opens a file browser on the server's disk so you can click your way to the
folder instead of typing it:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/importer-form.dark.webp" />
  <img src="assets/importer-form.light.webp" alt="The Folder importer with its server file browser open on the folder of drawings" width="720" />
</picture>

### Advanced import options

Every importer exposes a collapsible **Advanced** section, opened by the
**Advanced ▾** toggle at the bottom left of the dialog, beside **Cancel**. It
starts collapsed and *nothing* inside it renders until you open it - not even a
control whose value differs from the default; hover the **Advanced** toggle
and its tooltip names a non-default embedder, clipper or cleanup in effect. The most important
control there is the embedder picker, which is actually a three-role picker:

- **Embedder** - the main model that powers search and matching for the
  dataset. VTSearch picks a sensible default for each media type.
- **Region embedder (optional)** - a region-aware model that lets you
  vote on parts of an image ([region voting on images](#region-voting-on-images)).
- **Instance embedder (optional)** - a pattern-matching model for
  finding a specific object or logo.

**Which embedder for photos?** The default, SigLIP, is fast on any machine.
If a GPU analyzes your collection, **SigLIP2-L (SO400M/384)** is the better
choice, especially when what you are looking for is small in a busy scene:
a fork on a dining table, a distant chair.

- **What it gains.** Its typed-query search and its detectors are better at
  every object size. It also cut by about two thirds how often a search for a
  small object turned up fewer than three examples in its first 150 votes.
- **What it costs on a GPU.** Analysis takes about 10× as long as SigLIP's, or
  about 3× with half precision (`VTSEARCH_EMBED_PRECISION=fp16`, see the
  deployment guide, `docs/DEPLOYMENT.md`).
- **Not on a CPU-only machine.** There it is about 19× slower, so keep SigLIP.

The choice is made once, at import: a dataset's detectors are trained in its
embedder's space, so switching later means analyzing the dataset again.

The rest of the Advanced section, and one toggle on the importer's own
form:

- **Multi-Dataset** - first in the section, on importers that can make
  several datasets from one import: one per kind of media you tick, in place
  of the single dataset's settings below. See
  [Multi-Dataset import](#multi-dataset-import-several-datasets-from-one-folder).
- **Include media** - which source media types feed the dataset. The
  dataset's own type is included directly; other types are pulled in and
  converted (images out of videos, pages out of documents).
- **Convert to** - on the **Demo** importer, whose dataset is fixed:
  which type to convert the demo's media into on load (scanned documents
  into page images, say). The equivalent choice on the other importers is
  *Include media* above. To keep the demo's own media too, linked to what is
  converted from it, use [Multi-Dataset](#multi-dataset-import-several-datasets-from-one-folder)
  instead.
- **Clipper** - a pre-processing pass applied before each item is
  analyzed, e.g. cutting long audio into shorter segments. On most importers
  it is the **Details ▸** button beside each media type under *Include
  media*; **Downloaded Media**, which has no *Include media*, shows it as its
  own control.
- **Cleanup** - optional passes that strip content-free regions from each
  item just before it's analyzed, so the analysis isn't spent on them.
  They're independent; tick any combination.
- **Build Browse map now** - build the spatial
  [Browse](#browse-exploring-a-dataset-spatially) map (and its region
  signposts, where it has them) during import instead of the first time you open Browse.
  Costs time up front, opens instantly later.
- **Merge near-duplicates** - in addition to exact duplicates, fold in
  visually/textually near-identical copies (resizes, recompressions,
  trivial edits). VTSearch keeps the largest copy of each group, and
  exporting one member exports the whole group.
- **Reference files in place (don't copy)** - on the **Folder** and
  **Manifest** importer forms (not under Advanced): store a path reference
  to each original file on the server instead of copying its bytes in.
  Saves storage, but the dataset then depends on the source files staying
  put.

Loading a dataset does three things: downloads or reads the media,
analyzes every item with the embedder so it can be searched, and groups
similar items together so VTSearch can later suggest a broad mix.
The dialog closes when you click **Import**, and progress is shown in a row
at the top of the **Datasets** card, with a **Cancel** button, while it runs
(see [Choose how a dataset is imported](howto/advanced-import.md)).

If the import fails, that row stays, tinted red: it shows the error, what
the import was reading (a folder path or URL) and when it failed, until you
click **Dismiss**. The copy button beside **Dismiss** puts all of that on the
clipboard, for a bug report. On a shared server, only you see your failed
imports.

If the model for your media type isn't downloaded yet, the first dataset
of that type triggers a one-time download (around 1 GB). Subsequent
datasets of the same type reuse the downloaded model.

#### Save as default

The **Advanced** section starts from your saved defaults for the kind of media
being imported. When an import's settings differ from them, the notification
that follows it offers **Save as Default** and lists what saving would change,
one setting at a time (`Embedder: DINOv3, Merge near-duplicates: on`), cut short
with "…" when there are more than four. Click it, and the next import of that
kind starts the same way. It covers the embedder, clipper, included media
and cleanup, **Build Browse map now** and **Merge near-duplicates**, and, for a
[Multi-Dataset](#multi-dataset-import-several-datasets-from-one-folder) import,
**Multi-Dataset** itself with the rows you ticked. A Multi-Dataset import is
saved under the kind you started from: a demo's own kind, or the importer's
*Dataset media type*. Nothing is remembered unless you click it; the saved
defaults are under **Import** in Settings, where you can change or reset them.

### Multi-Dataset import: several datasets from one folder

A folder (or archive) often holds more than one kind of media: photos, the
PDFs that go with them, a few recordings. Each kind needs its own dataset,
and importing the folder once per kind means reading it once per kind. Open
**Advanced ▾** and tick **Multi-Dataset**, the first box in the section, on the
**Folder** and **Manifest** importers (and on any Services importer that lists
a media type). The single dataset's settings give way to a **Datasets to
make** list: one row per kind of media, each a dataset of its own. The folder
is read once; every ticked row becomes a dataset named after the import and
the kind (`holiday – Image`, `holiday – Document`), with its own row on the
Dashboard while it loads, its own **Cancel**, and its own AutoFind run.

- Rows are pre-ticked from what the folder scan finds; tick or untick as you
  like. A kind another ticked row already takes in is left unticked: with
  *Video → Images* in the Image row's *Include media*, the videos become
  frames of the Image dataset, so **Video** is not ticked as well (tick it to
  make a video dataset too). A row you tick or untick yourself stays as you
  left it. **Document** makes an image dataset of the rendered pages (or, under
  its **Details ▾**, extracted text); **Face** makes a dataset of the faces
  cropped out of the images, so it has no files of its own to find. This list
  is the only place Face is offered: the *Dataset media type* dropdown leaves
  it out, because a Face dataset made on its own could not show the photo any
  of its faces came from. Face appears only on a server with face models
  installed; if the row is missing, ask whoever runs the server.
- Each ticked row's **Details ▾** opens that dataset's own settings
  (*Include media*, embedders, clipper, cleanup). *Build Browse map now* and
  *Merge near-duplicates* apply to every dataset of the import and sit once,
  under the list. The **Face** dataset merges with the **Image** dataset: when
  two copies of a photo are merged into one, their faces are too, so a face
  appears once rather than once per copy, cut from the photo the Image dataset
  kept.
- The *Dataset media type* dropdown gives way to a **Datasets to make** line
  naming the ticked kinds, so what the import will make stays in sight with
  **Advanced** closed (and an **Import** button greyed out for want of a ticked
  row says why).
- **Dataset name** becomes the shared base name; leave it blank for the
  folder's name.

Cancelling one row while the folder is still being read stops that dataset
alone; the others carry on.

**Demos.** The **Downloaded Media** catalogue has the box too, under its
**Advanced ▾**. Its media-type dropdown stays, with the **Datasets to make**
line beneath it: there the dropdown picks which demos are listed. Its
rows are the kinds the demo can be loaded as, its own and each it converts
into, so an Image demo offers **Image**, **Face** and **Text**. Every row reads
the demo's own files, so the datasets are linked just as a folder's are. A
row's **Details ▾** has its embedder, clipper and cleanup; a conversion runs
with its default settings.

**Every time.** To have imports of a kind of media open in Multi-Dataset mode
with the same rows ticked, click **Save as Default** on the notification that
follows one such import (see [Save as default](#save-as-default)).

### Pre-computed embeddings (.npz)

If you have already embedded your media offline - for example with
your own script using the same model VTSearch uses - you can skip the
server-side re-embedding step by handing VTSearch a NumPy `.npz`
archive of pre-computed vectors. The **Files → Manifest** importer
accepts this: instead of a `.txt`/`.list` paths file, point the
*Paths file* field at a `.npz`. The archive holds both the media-file
paths AND their vectors; VTSearch reads the paths from disk and reuses
the supplied vectors.

VTSearch accepts three NPZ layouts:

1. **`filenames` + `vectors` arrays** - produced by
   `np.savez(path, filenames=names, vectors=vecs)` where `names` is
   a 1-D string array of length *N* and `vecs` is a 2-D float array
   of shape *(N, D)*. The i-th name maps to the i-th row of `vecs`.
2. **Per-key** - produced by
   `np.savez(path, **{name: vec for name, vec in zip(names, vecs)})`.
   Each archive key is a filename; the corresponding value is its
   vector.
3. **`filenames` + one `vectors_<embedder>` array per embedder** (for
   example `vectors_siglip` and `vectors_dinov3_patch`), so one archive
   fills every embedder a dataset is set up with.

The vector dimension and the embedding model must match what
VTSearch would have used (e.g. 512-d CLAP for audio, 768-d SigLIP for
images). An NPZ may name the embedder that made its vectors in a scalar
`embedder_name`; VTSearch rejects a name it doesn't know for the media
type, and records it on each item it has a vector for. The importer's
*Embedder* setting still analyzes any file that doesn't have a
pre-computed vector. Pick an embedder that matches the vectors in your
NPZ.

### Archive members, no extraction (WebDataset shards)

Some collections are too large to unpack: WebDataset-style corpora pack
tens of thousands of audio or video chunks inside a handful of multi-GB
`shard_*.tar` (or `.zip`) files. The **Files → Manifest** importer handles
this case too: point its *Paths file* field at a `.npz` that references
members inside tar/zip shards, and VTSearch loads a chosen subset of those
chunks **without unpacking anything**. It recognises this kind of manifest
by its `members` array, so there is no separate tab or mode to pick. Each
item reads only its own member from the shard when you play or view it, and
nothing is copied to disk.

Set the *Dataset media type* to the kind of media the referenced members
hold (e.g. `video` or `audio`). Because the manifest supplies the
embeddings, the import needs no GPU and skips the embed stage entirely.

**Manifest schema.** The archive-member `.npz` holds these arrays, one
entry per row:

| Array | Shape | Required | Meaning |
|-------|-------|----------|---------|
| `vectors` (or `embeddings`) | *(N, D)* float | yes | one pre-computed vector per row |
| `members` | *(N,)* string | yes | member name within its archive |
| `archives` | *(N,)* string, or a single value | yes | archive path per row; a scalar is broadcast to every row (one-shard manifests). Relative paths resolve against the manifest's own directory |
| `filenames` | *(N,)* string | no | display names (default: the member's basename) |
| `clip_start` / `clip_end` | *(N,)* float seconds | no | sub-file **clip window** extents; a blank/`NaN` extent means a whole-member row |
| `window_id` | *(N,)* | no | per-window id (default: the clip start) |
| `embedder_name` | scalar string | no | the embedder that produced the vectors |

**Clip windows.** When rows carry `clip_start` / `clip_end`, the *same*
member can appear in several rows as distinct **sub-file clip windows**
(e.g. ≈14 × 10 s CLAP windows per chunk), each becoming its own
searchable item with its own pre-computed vector. The player plays the
whole member but seeks to, and loops within, the window's extents. Each
window is its own item for voting, labels and de-duplication.

The vector dimension and embedder must match what VTSearch uses for that
media type, exactly as for the [`.npz` manifest importer](#pre-computed-embeddings-npz)
above - pick an *Embedder* (or set `embedder_name` in the manifest) that
matches the vectors you supplied.

---

## The three-panel layout

Once a dataset is loaded, VTSearch shows three panels left to right:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/three-panel.dark.webp" />
  <img src="assets/three-panel.light.webp" alt="The three-panel labeling layout: media list (left), viewer (centre), vote piles (right)" width="720" />
</picture>

- **Left panel** - the sort bar, your selection-strategy controls,
  the Threshold, and the **media list** (ranked by the current
  sort). This is where you pick what to look at next. In Train, the
  dataset's name heads it, and under the name its counts, on both the
  Manual and Autopilot tabs: **Dataset** says how many items the dataset
  holds (**240 images**), and **Labelset** how many labels the detector's
  labelset holds, from every dataset it has been trained on, and how many
  of them are from this dataset (**120 labels · 30 from this dataset**).
- **Centre panel** - the **media viewer**. The selected item plays
  (audio), displays (image, video, text, document page), and offers
  two big vote buttons: **Good** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-good.dark.webp" /><img src="assets/icon-good.light.webp" alt="The Good vote button" height="24" /></picture> (green) and **Bad** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-bad.dark.webp" /><img src="assets/icon-bad.light.webp" alt="The Bad vote button" height="24" /></picture> (red).  On
  image datasets whose embedder supports regions - a region-aware or
  pattern-matching embedder - the centre panel also supports **region
  voting** - see "Region voting on images" below.
- **Right panel** - your **vote piles**. Everything you've voted good
  or bad is stacked here, most-recent first, so you can scan your
  work, un-vote, or re-vote. A label whose item is not in the dataset you
  have open (one you voted on another dataset, say) has a blue outline.
  Click it and the centre shows its thumbnail, with a note saying that is
  all it can show. Its **Good** and **Bad** buttons still work, but removing
  its label asks you to press again first: an item outside this dataset
  can't be labeled again from here.

The dividers between panels can be dragged to resize them. The app
remembers your layout per media type.

Train and Tune open with both side panels **folded** to a thin strip, so the
item in the middle has the room. The left one folds on the **Autopilot** tab
only (Manual and Review are driven from its list); the right one folds on
every tab. Click a strip, or drag its divider out, to open the panel, and the
small ◀ / ▶ at the top of an open panel folds it again. Each side remembers
your choice; **Hide left panel in Train and Tune** and **Hide right panel in
Train and Tune**, in the Settings modal's **Panels** tab, set it too. A test
that reaches **Done!** opens its result panel on its own.

---

## Autopilot: the guided workflow

**Start here.** Autopilot is the recommended way to use VTSearch.
Most users should never need Manual mode.

Click the **Autopilot** tab in the left panel. Autopilot breaks
labeling into phases and tells you what to do at each step.
You still click **Good** or **Bad** on each item shown - Autopilot
just picks *which* items to show you and *when* each phase ends.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/autopilot-vote.dark.webp" />
  <img src="assets/autopilot-vote.light.webp" alt="An item in the centre viewer with the green Good and red Bad vote buttons, alongside the Autopilot phase panel" width="720" />
</picture>

### The phases

The phase panel labels them, in order:

1. **Find Initial Goods.** - Vote some **good** items (default: 3).
   The detector needs good examples before it can learn anything.
   Autopilot offers strong candidates first, using the same text
   ranking the Text sort uses. If you don't see anything good,
   Autopilot eventually offers to change what it sorts by; you can also
   find a few matches yourself on the **Manual** tab (see
   [Get Autopilot unstuck](howto/unstick-autopilot.md)). Once you have one
   Good, 16 picks in a row with no Good end the phase with the Goods you
   have: the sort has run dry. If 200 votes go by without the Goods it
   needs, Autopilot stops: the panel says **Autopilot has stopped** and how
   many it found, and it offers the change of sort once more. Your search may not reach what you are after
   in this collection; voting on keeps looking, and if the Goods turn up
   Autopilot checks the line and calls the detector done straight away.
2. **Find Initial Bads.** - Vote some **bad** items (default: 4). Now
   the detector has examples of both what you want and what you don't.
   Autopilot flips to items ranked low, so finding clear bad examples
   is usually quick.
3. **Refine Boundary.** - Autopilot serves items the detector is
   **uncertain about** - the borderline cases it can't yet call
   confidently. Voting these teaches the detector fastest. This phase
   continues until the detector's judgments settle down (the "smart"
   and "stable" indicators in the status bar both turn green). The two
   indicators need 5 goods and 5 bads before they judge anything, but a
   target with fewer than 5 to find (one person's face, often) does not
   wait forever: once **16 borderline picks in a row were not good**,
   they judge the detector on the goods you have. If you
   started from a typed description on photos, the ranking behind the
   item stays the description's until your 30th vote: the detector asks
   the questions, but its matches only beat the description's from about
   there.
4. **Explore Diversity** (off by default). - Autopilot serves items from
   parts of the dataset the detector hasn't seen yet, so your votes cover
   a broad mix. The phase ends when this coverage hits your goal. The
   goal is 0 by default, which skips the phase and leaves it off the
   panel: measured on faces and photos, skipping it stops a session
   about 20 votes sooner, with the same detector on faces and a slightly
   weaker one on photos. Set **Goal
   diversity** in Settings (40, say) to turn it back on
   for a model or collection where it helps.
5. **Spot Check.** - With every quality light green, or once the
   detector expects an F-beta of at least 0.5 at your balance (its own
   estimate of how much of what it returns is right, and how much of what
   is there it finds), or once you have cast 200 votes, Autopilot checks
   the line before it calls the detector done. The second way ends a
   session that is already good without waiting on the last light, and the
   panel then quotes the F-beta it expects instead of saying every light is
   green. The third ends every session that has not got there by 200
   votes: past that, sessions that are still going gain little, from
   little, and the panel says so ("as many as Autopilot asks for"). The check is
   a few items drawn at random from bands of the list, and they are simply
   your next items: you vote on them as on any others, and nothing else on
   screen changes (see [How close the line got](#how-close-the-line-got)).
   It measures how much of what the detector returns is right, and your
   votes train the detector like any others. It runs once a session;
   while your Good and Bad labels still overlap, Autopilot also runs one
   earlier (once a session), and the panel goes back to the phase it
   interrupted afterwards.

The current phase carries one light that shows how close it is to done.
It starts as a **red** circle, turns **yellow** once the phase is past
halfway, and becomes a **green check** when the phase is finished, at
which point Autopilot moves on to the next one; every finished phase
keeps its check. For the two Find phases, halfway is half the
vote target (2 of 3 goods, 2 of 4 bads); for Refine Boundary the light
shows whichever of the smart and stable indicators is further behind;
for Explore Diversity it is half the coverage goal; Spot Check stays
yellow until the check ends. Hover the light for the details.

The **from this dataset** count under the dataset's name, above the
phases, is your votes on this dataset so far, Goods and Bads together
(see [The three-panel layout](#the-three-panel-layout)). With the panel
folded to its strip, the strip counts them instead (**42 votes**). No phase
can say how many votes are left, since nobody knows how many your detector
will need, but most detectors are trained within 50, and Autopilot never
asks for more than 200. Hover either count for the same reminder.

When the phases are done, Autopilot shows **Done!** and stops. The
middle of the screen says **Your detector is trained** where the next item
would be, and the **Good** / **Bad** buttons and keys do nothing, so a fast
run of clicks cannot carry you past it. Click **Go to Dashboard** to export
the detector or run it over another dataset, or **Keep labeling in Manual**
to go on labeling this dataset yourself (the same as clicking the **Manual**
tab). On a server set to **Autopilot only** there is no Manual tab, so
the Dashboard is the only way on. Toasty also appears under the top bar's
**Dashboard** button to say the detector is trained.
Nothing happens on its own. Toasty's hint only appears for the run that
trained the detector, but the stop comes at every **Done!**: open the Train
view in Autopilot on a detector that is already trained and you land on it
again, so refining a finished detector is Manual's job. If you label every
item before then, Toasty says so instead and points you back to the
Dashboard. When you open the Train view on a
detector with no labels yet, Toasty also stands over the **Good** / **Bad**
buttons: asking for your first vote, then, through the run that trains the
detector, saying in a few words what Autopilot is doing at each step, Spot
Check included, and to keep clicking. While Autopilot sharpens the detector
he also says how long that usually takes: most detectors are trained within
50 votes, and Autopilot never asks for more than 200. See
[Toasty's hints](#toastys-hints).

Once **Done!** is reached it stays the current step, checked, and
Autopilot stays stopped until you switch to Manual or leave the Train
view: no step follows it. You can still change a label: pick the item in
the **Labels** panel (or press ↓ to walk back through your votes) and vote
it again, and the stop comes back after. Such a vote can knock an
indicator off green for a while as the detector takes it in, but the panel
does not drop back to Refine Boundary: the line under **Done!** reads
**Detector trained**, where it otherwise says what reached Done.

### Document collections stop on a dry run

On a collection of document pages, where a detector finds logos and
stamps by matching their shape, Autopilot has a different four phases.
After the initial goods and bads, **Find More Goods.** offers the
detector's own best matches, re-ranked after every vote, with no
target number of Goods. It ends when **16 of them in a row were not
good**: the top of the ranking has run dry, and the documents the detector
can find are likely found. That is **Done!**, with the same stop and the
same hand-off from Toasty. There is no Refine Boundary, Explore Diversity or Spot Check
phase.

The phase's light counts that run (yellow from 8, green at 16), and a
good match starts the count again. On the Manual tab the three status
indicators give way to one readout, **Dry run n/16**: your votes in a
row since the last good one. In very large collections some matches rank
too low for any amount of clicking to reach, so a dry run there means the
detector has found what it can.

### The collapsed bar

Autopilot starts collapsed to a thin strip that just shows the
phase indicators, with the current phase's light above its name
(the left panel's fold; see [The three-panel layout](#the-three-panel-layout)).
Click the active phase to go back to
Autopilot's pick: after clicking an item in **Labels** to check or
change its answer, say, or for a fresh suggestion. The ▶ at the top of the strip opens the
full phase list, and its ◀ collapses it again.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/autopilot-progress.dark.webp" />
  <img src="assets/autopilot-progress.light.webp" alt="The Autopilot phase panel: the phases (Find Initial Goods, Find Initial Bads, Refine Boundary, Explore Diversity, Spot Check) tracked in order" width="320" />
</picture>

### Configuring Autopilot

Most people never touch these, but the **Training** tab in the Settings
modal (the gear <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-settings.dark.webp" /><img src="assets/icon-settings.light.webp" alt="The Settings (gear) button" height="24" /></picture> at the top right) exposes, under **Autopilot**:

- **# Good to start** - how many good votes phase 1 requires (default 3).
- **# Bad to start** - how many bad votes phase 2 requires (default 4).
- **# Start to re-sort** - how many answers Autopilot takes in phase 1
  without enough matches before it asks whether to sort by something else
  (default 10; see [Get Autopilot unstuck](howto/unstick-autopilot.md)).
- **Goal diversity** - how much of your collection phase 4 must cover
  before finishing (default 0, which skips the phase).

Raising these numbers trains a more thorough detector at the cost of
more labelling effort.

### How close the line got

Until something **checks** the items above the line, nothing has measured how
much of them is right or how much of what is there they found, and the note
under the Threshold says so: **32 more kept, unchecked** (or however many it
kept besides the items you voted on).

**The spot check.** Autopilot runs it for you, as its **Spot Check.** step,
just before it says **Done!** (see [The phases](#the-phases)). There is no
button for it; only Autopilot starts a check. VTSearch cuts the list you
haven't voted on into bands from the top (the top 8, the next 8, then 16, 32,
64, and so on), draws 5 items at random from a band, and makes them your next
items. Nothing on screen says so, and there is nothing to do differently: vote
on them as on any others, with the usual keys, and ↓ to go back and change
one. Once all 5 have a vote, the check moves to the next band. Stopping
Autopilot ends it early. If a check ended in your last 25
answers, Autopilot skips this one: that check has just measured the line. It
also runs none when you come back to a detector that had already reached
**Done!** when Autopilot started: the session that finished it had its check.
Tune runs no spot check: it tests the Threshold you set in Train with picks of
its own, on data the detector never trained on.

**When your labels still overlap**, Autopilot checks sooner. If the detector
scores your Good and Bad answers close together, a note under the Threshold
says your labels still overlap. A check's picks, spread evenly down the list,
are exactly the answers that show the detector where its line falls, so
Autopilot runs the Spot Check step at that point too, once you have given it
10 answers to learn from. It does this once a session, and never
on faces cropped from photos, whose few matches are usually found before a
check could help. Measured on COCO, sessions whose labels overlap returned
far fewer wrong pictures and found more right ones for the same number of
clicks.

The picks come in the order they were drawn, which is random, with no rank
and no score. They are a sample from the band, not the top of the list. A
round is 5 picks from one band, whatever the radio.

The check **walks** the list. It starts with the top bands (the top 32 on
the middle and False Negatives radios, the top 128 on False Positives), one
round each. Once those are in, it weighs the
picks by the size of their bands to estimate how many of the set are right,
reads that against the detector's own count of how many matches the whole
list holds to estimate how many it found, and scores the set on the balance
your radio asks for. While a longer list scores better, the check draws from
the next band down; the first time a longer list scores worse it steps back
without drawing again. It ends on the set
where the balance peaked, or at either end of the list: on a long list of
good matches that can be hundreds, on a short or sparse one as few as 8.
**The check does not move the line**: it measures, and your picks become
votes that the next retrain learns from like any other, but the line stays
where your labels put it. What it reports is about the items the line kept,
as they stood when the check started: of those, it counts the picks that
fell among them. When it ends, Autopilot carries on, and the note under the
Threshold, on the **Manual** tab, shows what it found:

- **Checked the 36 kept you hadn't voted on · likely 68 ± 13% right, about half
  of them found (checked 12) · 30 more kept** - when the check started the
  line kept 36 items you hadn't voted on; now, with the check's own picks
  voted and the line re-drawn, it keeps 30 more besides your votes. The range
  is how much of those 36 is likely right; the phrase after it is how much of
  the matches you hadn't voted on they likely held (**few of them**, **about a quarter**, **about half**,
  **about three quarters** or **nearly all of them**). Hovering the note
  gives both as numbers. The note names no cause for a poor result: a dataset with very few
  matches and a detector that can't yet tell them apart look the same from
  here.

**Neither range counts your own votes.** The check samples only the items
you haven't voted on, so the Goods you have already found are in neither the
share right nor the share found. Late in a session, once you have voted on
most of the matches near the top, the items left there hold few of them, so
the check before **Done!** can read low after a session that went well.

**The likely range** says how much of the items the line kept, when the
check started, is probably right. It reads as its centre and how far it
reaches either way: *68 ± 13%* is roughly 55% to 80%. It comes from your picks alone, never from
the detector's own guess: the picks that fell in each band's part of that
set bound that part, exactly for its size (in a band of 8, 4 right of 5
means 4 to 7 of the 8 are), and the parts are weighed by their size. With 5
picks a band it is still wide; that width is the honest answer to "how close
did we get?". The **found** phrase is the rougher of the two: it reads
the same picks against the detector's own estimate of how many matches the
list holds, which is the one thing the picks cannot measure. The check
decides where to stop on the picks' plain share, so the range says how sure
the picks are, and the count says where the balance peaked. The Tune view does
not show this range: there the Tune autopilot measures the line on the
collection you are testing, and its result pane draws its own ranges.

**A range measures the list as it was when you checked it.** Your check
votes are ordinary votes, so they train the detector like any other. Later
votes retrain it, and the line moves with what your labels now say, so the
items at the line change. The range stays on screen as it
was, and hovering it says it was measured before your later votes. A fresh
range comes only from Autopilot's next check, which needs the list to have
changed since the last one; any vote does that. A check belongs to the radio
it was run on: move to another radio and the line is unchecked there until a
check runs on it; move back and the earlier check shows again.

Stopping Autopilot during a check leaves the Threshold as it was. Every
answer you gave the check stays a vote.

Everything that uses the matches works on the line in every state: the
*Unverified Good* count, Tune's review walk, **To Dataset**, **Export**
and **Browse** all act on the items above it. An AutoFind or command-line run
has nobody to vote, so it can't be checked: it exports the line your labels
draw for that collection and records it as unchecked, with a line in the run's log and a
`balance` entry beside the threshold in exports that carry the full results
(see "Auto-detect" in the command-line guide, `docs/CLI.md`).

---

## Manual mode: for power users

Manual mode gives you direct control over what the sort bar ranks
by and which unlabeled item is served next. Use it if Autopilot's
defaults don't fit your workflow, you're debugging a weird
ranking, or you want to label under an unusual regime (e.g. pure
diversity sampling with no voting).

Your server may not offer it: an administrator can set VTSearch to
**Autopilot only**, which removes the Manual tab (and Tune's **Review** tab),
leaving Autopilot with no tab bar. Settings ▸ Server shows whether it is on.

The Manual tab shows three control rows above the media list.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/manual-controls.dark.webp" />
  <img src="assets/manual-controls.light.webp" alt="The three Manual-mode control rows: Sort mode, Selection strategy, and the Threshold" width="720" />
</picture>

### 1. Sort mode

Picks how the left-panel list is ordered. The sort bar offers three
modes, in order: **Text**, **Load**, **Learned**.

- **Text** - Type a natural-language query (e.g. "dog barking",
  "aerial photo of farmland"). Items are ranked by how well they
  match your query.
- **Load** - Apply a previously saved detector. Click the **+** beside
  *No sort loaded* to open the **Load Sort** window, where you can
  **Sort by Detector** (pick a saved detector with answers) or **Sort by
  Examples** (sort by similarity to one or more example media items).
- **Learned** - Trains the detector on your current good/bad
  votes and ranks items by its scores. Needs at least one
  good vote and one bad vote before it works.

You can freely switch modes - votes and the detector persist across
switches.

### 2. Selection strategy

Picks *which unlabeled item* the app highlights next.

- **Top** - Pick the highest-ranked unlabeled item. Best for
  quickly finding strong matches.
- **Hard** - Pick the most borderline item - the one the detector
  is least sure about. These uncertain cases improve the detector fastest.
- **New** - Pick an item from a part of the dataset you haven't
  covered yet. Ensures a broad mix.

Autopilot cycles through these automatically in its phases,
but in Manual mode you choose directly.

### 3. Threshold

A spectrum from **False Positives** to **False Negatives**, with three radio
buttons under it, one under each third: which of the two mistakes the
detector's line leans toward. In Train it sits on the Manual tab, under the
two rows above; in Tune it is at the top of the left panel; and the New
Detector form asks for it under **Advanced ▾**. Toward False Positives the
line returns the most, with more wrong ones in it; toward False Negatives it
returns only the surest, and misses more; the middle radio (the default)
weighs the two mistakes equally. Each radio is a **balance** of precision and
recall - how many wrong items you will take in the results against how many
right ones you will accept missing - and the line (see
[Matches, the line, precision and recall](#matches-the-line-precision-and-recall))
is drawn where that balance is best: the False Positives radio counts a miss
as the dearer mistake, the False Negatives radio a wrong item. (For the
statisticians: the three are F-beta at 4, 1 and 1/4.) The radios carry no
numbers because what the line keeps is measured, not promised: a check says
how close it got. Hover a radio for what it does; the **?** beside
**Threshold:** explains it in two short sentences.

The detector keeps its Threshold: it is saved with the detector. Autopilot,
which has no Threshold of its own, draws the line there, and the next New
Detector form starts on your last pick (the middle radio until you have one).
Moving it later, in Manual or Tune, changes it for that detector only, and
moves the line over the scores the detector already has; the ranking itself
does not change. A Threshold set some other way, such as from the command
line, shows on the nearest of the three radios, and moves to it. Leave it on
the middle radio unless you want to lean toward catching everything (False
Positives) or toward only the surest matches (False Negatives).

**The line is where your labels put it.** VTSearch holds out each of your
votes in turn, scores it with a detector that never saw it, and learns from
those scores how high a match and how high a non-match tend to score. It then
estimates how common matches are in the collection in front of you, and draws
the line where the balance your radio asks for is best for a collection like
that. The line keeps every item above it that you haven't voted on - as many
as clear it, and on a collection with nothing like your target, few or none.
Nothing caps it at a fixed number. While the detector has only a handful of
Goods, the line keeps instead the items that stand out from the rest of its
scores (more of them toward False Positives), until there are Goods enough
for your labels to place it. Because the line comes from your labels, it
travels with them: export the detector, run it on another collection, and
VTSearch draws the line the same way there.

Once the list is ranked by the detector (a **Learned** sort, or Tune), the
note under the spectrum says what the line keeps:

- **32 more kept, unchecked** - the line keeps 32 items you haven't voted
  on, besides your votes, and nothing has measured them yet.
- **Checked the 36 kept you hadn't voted on · likely 68 ± 13% right, about half
  of them found (checked 12) · 30 more kept** - a spot check has measured
  it; see [How close the line got](#how-close-the-line-got).
- **12 pass the verification gate** - on a pattern-matching (**Structural**)
  detector the line is where its verification stage stops, not a cut on a
  ranking, so no check applies to it.

In Tune the note reads that collection's test result instead (*Untested*, or
*Tested · …*; see [The Tune autopilot](#the-tune-autopilot)), and there is no
spot check: Tune tests the Threshold you set in Train with picks of its own.

A Threshold toward False Positives keeps a longer list, and the lists nest:
the line always keeps the top of one ranking, so everything it keeps on the
False Negatives radio it still keeps on the False Positives radio, plus a
band of borderline items. That makes a two-pass workflow natural: work
toward False Negatives first, then move toward False Positives and review
the newly admitted band - the items just above the moved line (see
[Catch the borderline matches](howto/borderline-matches.md)).

---

## Region voting on images

When the dataset was imported with a **Region embedder** (or its main
embedder is region-aware) and the detector is a **Patch Semantic** one, you
can vote **good** on a *region* of the image instead of the whole image. This
tells the detector "this specific part is what I like", and the learned
sort uses that hint to find similar regions elsewhere in the dataset.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/region-voting.dark.webp" />
  <img src="assets/region-voting.light.webp" alt="A drawing with a region drawn round the one yellow smiley face in it (8 resize handles), ready to submit a good vote" width="720" />
</picture>

The binary vote experience is **unchanged**: `→` is good, `←` is
bad.  Region voting is opt-in via a modifier key and never gets in
the way of fast keyboard voting.

On a dataset that also has a whole-picture embedder, a new detector is
**Semantic** unless you set **Detector Embedder Type** to **Patch Semantic**
under **Advanced** in the New Detector dialog; a Semantic detector stores the
boxes you draw but learns nothing from them. The steps are in
[Point at the part of the picture that matters](howto/vote-on-a-region.md).

### Drawing a region

There are two ways into region-draw mode:

- **Marquee button** - click the dashed-rectangle toggle in the
  image view controls (below the image, next to Rotate / Zoom).
  While the toggle is on, the cursor stays a crosshair and a normal
  left-drag draws a region.  The toggle persists across items, so
  you can annotate many in a row.  Click the button again to leave
  marquee mode and restore the default pan-on-drag behaviour.
- **`Shift`+drag** - a power-user shortcut that works whether or
  not marquee mode is on.  Hold `Shift` while the focus pane is
  showing an image: the cursor flips to a crosshair and the normal
  pan-on-drag gesture is suppressed.

Either way, **click-drag-release** to draw a rectangle over the
region you want to vote good on.  After release the rectangle shows
8 resize handles plus a draggable body, so you can adjust it.
Then **press `→`** (or click **Good**) to submit a good vote with
the region attached.

**You can start the drag outside the image.**  A region that runs
right to an edge is awkward to start from inside the picture, so a
drag begun anywhere in the centre column - the empty space beside
the image, or the band just below it holding the image controls and
the Good / Bad buttons - anchors the rectangle at the point of the
image nearest to where you pressed.

Two things are deliberately left out.  Buttons and sliders still
press: a drag started on one does what it always did, so the
controls keep working normally (including while the Marquee toggle
is on).  And the **metadata tray** at the very bottom is not part
of the draw area at all, so you can still select and drag across a
filename or an MD5 there.

The rectangle is stored in *normalised image coordinates* - it
stays anchored to the same pixels of the image even if you zoom in,
pan, or rotate before voting.  A click without dragging (a
zero-area "click") restores the previously drawn rectangle rather
than discarding it.  `Esc` clears the rectangle without voting.

### The Highlight toggle

The image controls also include a **Highlight** toggle ("Highlight:
outline the region the detector matched best"). When on, VTSearch
draws the region the current detector keyed off of for the displayed
item, so you can see *why* it scored the way it did.

### Voting bad while a region is drawn

A `←` press while a region is drawn would normally throw the
rectangle away - and drawing a rectangle is real work, so VTSearch
**asks for confirmation**:

- The rectangle pulses red and a hint banner reads
  *"Press ← again to vote no and discard the box, or Esc to keep
  the box."*
- A second `←` confirms - the no-vote fires and the rectangle is
  discarded.
- `Esc`, clicking on the rectangle, drawing a new one, or
  navigating to the next item all cancel the confirmation and keep
  the rectangle.

There is **no timer** - the confirmation state waits as long as you
need.

### What region voting does to the detector

Region-voted good examples train the detector on the *region* you
drew instead of the full image.  Bad votes are
unaffected - VTSearch already treats every bad vote as "no region
in this image is good" regardless of whether you drew a rectangle.

Region voting is image-only.  Audio, text, video, and document
media types have no region affordance.

---

## Creating a detector

Every search starts from a detector. Click the **+** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-new-detector.dark.webp" /><img src="assets/icon-new-detector.light.webp" alt="The + button on the Detectors card" height="24" /></picture> button on
the **Detectors** card on the Dashboard to open the **New Detector** modal.
It has two tabs:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/new-detector.dark.webp" />
  <img src="assets/new-detector.light.webp" alt="The New Detector modal on the Blank tab: seed from a text description or a media example, then pick the embedder type" width="720" />
</picture>

- **Blank** - start a fresh detector that learns from your votes as you
  label. Pick its **Media type** at the top of the form (hidden entirely
  on a solo-media-type server). When you have a dataset selected, the type
  is already set to that dataset's and locked, so the field moves out of the
  way, under **Advanced ▾** (the toggle at the bottom left, beside
  **Cancel**; collapsed by default), with an unlock button beside it if you
  do want another type. Give the detector a **Detector name**, or leave
  it blank to name it after its example, and seed it
  under **Example** one of two ways: the **Text** tab takes a short description (such as
  "large books"), and the media tab next to it (named for the media
  type, e.g. **Image**) takes one or more **media examples**. A typed
  description also fills in the name: your words as typed, with the first
  letter capitalised and "detector" on the end ("large books" becomes
  **Large books detector**), until you type a name of your own; pressing
  Enter in the name field clicks **Create**. The
  quickest way to supply the first one is the drop zone
  right there on the tab - drag a file from your computer onto it, or
  click it to browse; it asks **Use This Example?** and offers to crop it
  first. To take an item the dataset already holds, **Pick from Dataset…**
  shows the selected dataset's items as a grid; click one to add it. It is
  there while that dataset is loaded and of the detector's media type. For
  anything else, the **Browse Images…** button
  (it's named for the dataset's media type) opens a picker with the same
  two-row tab bar as the Add Dataset dialog, offering three sources out of
  the box: **Downloaded Media** (the path of a file inside a downloaded demo
  dataset), **Server File** (the path of one file on the server), and
  **URL** (VTSearch downloads the file for you); plugins can add more.
  Picked examples stack vertically, each with its own **Remove**
  button; use **+ Add** below the stack to append another (from the picker's
  sources; only the first example can come from your own computer), or
  **+ Pick from Dataset…** for another of the dataset's items. An
  example picture also names the detector after its file until you type a
  name. With several
  examples, Autopilot's first sort ranks the dataset against their
  *average* - it surfaces items resembling what the examples have in
  common, and each example is seeded as a Good vote when the detector
  loads. When the active dataset offers more than one kind of embedder, a
  **Detector Embedder Type** picker sits under **Advanced ▾** too, so you
  can choose which one this detector uses: **Semantic**, **Patch Semantic**,
  or **Structural**.
  That choice fixes what the detector is compatible with later. If the
  dataset's embedder can't search by text, a text description has nothing to
  rank by there, so the **Text** box says so and **Create** stays disabled
  until you add an example item.
- **Threshold** (both tabs, under **Advanced ▾**) - which mistake this
  detector leans toward, the same three radios as the [Threshold](#3-threshold)
  in Manual mode. The detector keeps it, and Autopilot draws its line there.
  It starts on your last pick, so most detectors never need it opened; you
  can change it later in Manual or Tune.
- **Auto-export** (both tabs, only on a server set up for it) - where the
  detector's labels are copied as you label, so a copy outside VTSearch stays
  current (see [Auto-export](#auto-export)). The form asks only for what
  the server left for you to fill in, such as a file name; often there is
  nothing to fill in and it just says where the labels go.
- **Trained** - create a detector pre-trained on labels imported from an
  external source. It shows a label-importer picker (**Import labels
  from**); a stock install offers a JSON or CSV label file on the server
  (**Server JSON File** / **Server CSV File**), and plugins can add other
  sources. Pick one, fill its form, and VTSearch trains the detector on
  the imported labels (the button reads **Create & Import**). As you fill
  the form, **Detector name** fills in with the name the source suggests:
  an uploaded file's name, else the source's own (*Server JSON File
  detector*), or whatever a plugin source names after what you picked.
  Type over it to choose your own. It takes files
  exported from VTSearch, which record where each item came from (see
  [Move a detector to another VTSearch](howto/move-a-detector.md)); to add
  labels made elsewhere, use **Import Labels** on an existing detector
  ([Add labels you already have](howto/import-labels.md)).

You can also reach the Blank flow with an item pre-selected as the
example via the right-click media context menu's **Use as detector
seed** option (see [Tips and shortcuts](#tips-and-shortcuts)). The steps are
in [Start a detector from an example picture](howto/start-from-an-example.md).

---

## Tuning a detector

**Tune** scores an entire dataset with a detector and drops you into a
dedicated **three-pane view** to test the detector's line on it and make the
detector better there: correct its calls, lean its Threshold, and put it on
AutoFind once it ships what you want. Start it from the Dashboard: select a
dataset row and a detector row, then click **Tune** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-find.dark.webp" /><img src="assets/icon-find.light.webp" alt="The Tune button" height="24" /></picture> in
the action bar. A bar under the button fills while VTSearch loads the dataset
and the detector, if either isn't loaded yet; then the view opens and scores
every item, showing progress while it runs. The left pane then carries two
tabs, the Train view's Autopilot / Manual split applied to tuning:

- **Autopilot** - the Tune autopilot, which tests the line: the guided
  flow, and the tab Tune opens on.
- **Review** - the ranked list under the line, the boundary walk, and the
  **Verified Good** / **Verified Bad** piles: every result, a tab away, with
  the test's picks already in the piles. A user who wants the list without
  testing clicks **Review** once scoring ends; the test waits on its tab, and
  the Threshold stays frozen until it reaches **Done!**.

On a server set to **Autopilot only**, Tune shows the Autopilot alone, with
no tab bar and no Review tab.

Tune is where a detector gets better on data it never trained on, and where
you find out how far to trust it. To run detectors you
already trust and collect what they match, with no view to work through, use
the Dashboard's **Find** button instead (see
[Running AutoFind on a new dataset](#running-autofind-on-a-new-dataset)).

**A detector with too few labels is tested as its typed description, or as the
Goods' centroid.** Until it has 3 Goods and 4 Bads, or one Good and 16 Bads,
VTSearch does not train a detector from its labels.

- **A detector made from a typed description** (the **Text** tab of New
  Detector) is that description instead. Tune, Find and AutoFind keep the
  images its text sort keeps in Train, at the detector's Threshold, so you can
  test it before your first vote. Those are the matches Autopilot shows you
  while it gathers the first labels, and on those first votes they are better
  than the Goods' centroid's. On photos, where a picture is one point rather
  than a set of regions, the description stays past those counts too, until
  the detector has 30 labels: a detector trained on a few examples already
  asks good questions, but until then its matches are worse than the
  description's.
- **A detector with no typed description** (made from media examples, or from
  a labels file) ranks everything by how close it is to the average of its
  Goods, and keeps the images that stand out from the rest. One Good is enough
  to test it; with no Good at all it can't be tested.

Either way the Threshold moves the line (fewer toward the false-negative end,
more toward the false-positive end), and the Tune view says so under its tabs,
with how many more Goods and Bads a trained detector needs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/find-view.dark.webp" />
  <img src="assets/find-view.light.webp" alt="The Tune view's Autopilot tab: the Threshold and the test's phases (left), the current pick with Good/Bad (centre), and the result as it forms (right)" width="720" />
</picture>

### The Tune autopilot

The question the Tune autopilot answers is the one AutoFind needs answered: *if
this detector shipped the matches it finds in a future dataset like this one,
unchecked, what share would be right, and what share of the real matches
would it ship?* The answer comes from **random picks** rather than from the
top of the list or the detector's own guess: the ranked list is cut into
bands on either side of the line, and each round deals five pictures drawn at
random from one band. The picks come one at a time in the centre, as in
Train's Autopilot, with nothing over them to say they are a test: a pick
carries no rank and no score (that would be the ranking talking, not the
sample). Vote each one **Good** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-good.dark.webp" /><img src="assets/icon-good.light.webp" alt="The Good vote button" height="24" /></picture> or **Bad** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-bad.dark.webp" /><img src="assets/icon-bad.light.webp" alt="The Bad vote button" height="24" /></picture> (or `→` / `←`). To put a
slip right, `↓` walks back through the picks you have voted, from any round
and from the verdict at **Done!** too, each with its vote lit; vote it again
to correct it, and `↑` takes you back to where you were. A correction moves
the ranges at once; the rounds already dealt stay as they were.

The phases, each with a light that climbs red, yellow, green as it nears its
end, as Train's do:

1. **Score.** The detector scores every item and the Threshold draws its
   line. The light is the pass's progress.
2. **Check the matches.** Picks from above the line: a round from every
   band there, starting with the band holding the line (where the detector
   is least sure and the set is largest) and working up, then whichever band
   would narrow the answer most. The light tracks how narrow the likely range
   for the share right has got.
3. **Check the misses.** Picks from below the line, the band just under it
   first, then one band deeper a round until the step has spent its picks,
   so the answer rests on picks from deep in the list and not only on the
   detector's own count of what is there. A detector with no class model (a
   document or structural one) stops instead at the first band that turns
   up nothing. The light tracks the range for the share of all the matches
   found.
4. **Done!** The ranges have stopped moving usefully. You click until Done,
   not until the dataset runs out: Check the matches stops at 20 picks (or
   once every band above the line has had a round, if that takes more), and
   Check the misses at 40.

**Nothing to test** replaces the phases when the line keeps fewer than one
round of pictures on this collection: move the **Threshold** toward **False
Positives** to keep more, or train the detector further.

The **Threshold** sits above the phases (and above the list on **Review**).
It is frozen from the first round of picks until **Done!**, because moving
the line would move the bands under the picks. The note under it reads this
collection's result (*Tested · likely 78 ± 8% right, about half of them found
(checked 32) · 64 kept*), or *Untested · top 64 kept*; it never shows the
check Train ran, which measured the training collection and would read as
this one's.

### The result

The right pane shows the result as it forms. Each range reads as its centre
and how far it reaches either way (*78 ± 8%* is roughly 70% to 85%):

- **Balance (F-beta)** - the one number that weighs the two kinds of mistake
  the way the Threshold does, with its likely range.
- **Right** - of what the line keeps, the likely share that is a match: a
  number, from the picks above the line.
- **Found** - of all the matches in the collection, the share the line keeps,
  in words, with the range beside it. The deepest part of the list is never
  checked; the matches it holds are the detector's own estimate, and the pane
  says so. A detector with no class model has no such estimate, so Found is
  given in words only and the pane says it is unmeasured below the bands the
  picks reached.
- **Precision by Number Returned** - how right the top N likely are, at every
  band edge, from the picks alone, with the line marked: the clearest way to
  see how much you give up in precision for each extra match. Point at the
  chart to read it at any band edge. The count axis is logarithmic, so the top
  of the ranking, where precision changes fastest, gets as much room as the
  long tail.
- **Picks by band** - where the picks came from and what each band said.

At **Done!** the verdict takes the middle of the screen, where the picks
were. It lays the ranges out as a form, one value to a row: **Line Keeps**
(how many items the line keeps), **Fraction Correct** (the likely share of
them that is right) and **Fraction Found** (the likely share of all the
matches the line keeps; in words, for a detector with no class model). It
then offers three ways out, as Toasty does when Autopilot finishes in Train. If the result is out of date, or the
line has moved since the test, a note over the verdict says so. The right pane
keeps the numbers behind it.

- **Move to AutoFind** - the reason the test exists. The detector joins your
  AutoFind list, and you land on the Dashboard. It is offered whatever the
  ranges say; the verdict sits over the button.
- **Lean the Threshold** - the same picks read at the line each balance would
  draw on this collection: how many each keeps, the likely share right, and
  the share found. Pick one to move the Threshold there; nothing is re-scored,
  and the result reads *tested at another line* until you test again.
- **Add Corrections and retrain** - the failed-the-test exit: hand the picks
  you disagreed with (and anything you corrected in Review) to the detector.
  The result is then *out of date*, since the detector has seen the test set;
  running Tune again retrains and re-scores, and every item you verified
  keeps the call *you* made. See
  [Check and correct a detector's calls](howto/check-and-correct.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/test-verdict.dark.webp" />
  <img src="assets/test-verdict.light.webp" alt="The verdict at Done, in the middle of the Tune view: the form reading the ranges (Line Keeps, Fraction Correct, Fraction Found), Move to AutoFind, Add Corrections and retrain, and the Lean the Threshold table" width="560" />
</picture>

**The verdict is kept on the detector.** Reaching Done saves it with the
detector, one verdict per collection it was tested on (testing the same
collection again replaces it): the ranges, the balance, the date, and the
picks with what you said about each, never a score. The detector's **Stats**
lists it under *Tested on*, and an AutoFind detector shows its latest under its
name on the Dashboard. Once the detector is retrained (more votes in Train,
**Add Corrections**, imported labels), the ranking those picks were drawn
from no longer exists, so the verdict is marked *out of date*; it stays, so
you can see what the detector used to ship. Open Tune on a collection you
tested before, with the detector and its ranking unchanged, and the test
picks up where it left off: the kept picks come back, already in the Review
tab's piles, and the result says when you took them, so there is nothing to
vote again.

Under the result, **Your checks** sets the detector's calls against the
answers the collection has now (the test's picks and anything you verified in
Review): matches you both agree on, wrong matches you took out, matches the
detector missed and you rescued, and the agreement rate over the whole
collection.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/find-stats.dark.webp" />
  <img src="assets/find-stats.light.webp" alt="The Tune view's result pane at Done: the balance headline, the Right and Found ranges, the Precision by Number Returned chart, and the picks by band" width="400" />
</picture>

### Review

The **Review** tab holds the whole result:

- **Left pane** - the **work queue** of items the detector hasn't been
  confirmed on yet, ranked by score, under the same
  [Threshold](#3-threshold). The line through it is the Threshold's line
  drawn from your labels for this collection (it estimates how common matches
  are here), so a collection with nothing like your target shows few or none
  above it.
- **Centre pane** - the **viewer** with Good / Bad buttons, so you verify the
  current item just like you vote during training. Review serves the item
  nearest the line, taking turns between just above it and just below it.
- **Right pane** - the **Verified Good** and **Verified Bad** piles, where
  confirmed items accumulate; the test's picks are already there.

The action buttons let you act on the result:

- **To Dataset** - promote the full good set (verified + unverified)
  into its own new dataset.
- **Add Corrections to Detector** - the same exit as the verdict's: fold the
  items you changed from the detector's call back into the detector's
  examples. Nothing is re-scored straight away (the test result is marked out
  of date); running Tune again retrains the detector and re-scores the
  dataset with it.
- **Export** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-export.dark.webp" /><img src="assets/icon-export.light.webp" alt="The Export button in the Tune view" height="24" /></picture> - send the good set to clipboard, a file, email, a webhook,
  or another website (see [Exporting your work](#exporting-your-work)).
- **Browse** - open the positive items in the spatial
  [Browse](#browse-exploring-a-dataset-spatially) view.

### How far to trust the score

The result pane also answers a question the ranges can't: *which of these
calls is the detector actually qualified to make, and will the next
collection look like this one?* Two trust checks under the result flag the
items to verify by hand, each reported as a percentage chip with a one-line
verdict and a line of supporting numbers:

- **Training-domain overlap** - how much of *this* dataset looks unlike
  the dataset the detector was trained on. VTSearch compares against the
  loaded dataset holding most of the detector's labelled examples (else the
  first candidate); if that is the wrong one, pick another from the
  **Compare against** dropdown, which lists every *other* loaded dataset
  sharing this one's embedder - the section is hidden entirely when there
  is no such candidate. A high
  atypical share means domain shift: the detector is scoring media unlike
  anything it ever saw, and that share is the part to check yourself.
- **Evidence coverage** - how much of the dataset sits farther from the
  detector's labelled examples than 95% of its training data does. The
  detector records that yardstick when you run **Tune** on the dataset it
  was trained on, so afterwards it works even when the training data isn't
  loaded at all. About 5% is in-domain; well above it, the items past the
  yardstick are where a handed-over detector is least reliable. Before
  that first Tune (or after a new vote) the chip shows the share in an
  "evidence vacuum" and draws no verdict. The yardstick is a distance in
  this server's embedder, so exported labels don't carry it: a detector
  rebuilt from them on another VTSearch records its own there
  ([Move a detector](howto/move-a-detector.md)).

If either share is large, the fastest fix is usually to label a few items
from the flagged region and retrain, rather than to move the Threshold.

---

## Running AutoFind on a new dataset

Once you have a detector on the Dashboard's **AutoFind** tab, every
importer shows a **Run AutoFind detectors on this dataset** checkbox
(outside **Advanced**). Ticked, VTSearch runs your AutoFind detectors on
the dataset as soon as it is saved - the ones for the dataset's media
type, provided the dataset has the kind of embedder each one scores
with. The dialog remembers the box the way you left it at your last
import.

The run shows on the new dataset's Dashboard row while it works, and its
**Cancel** stops it. Its bar fills as each detector resolves its labels,
calibrates and scores, and counts the labels and then the items it has
scored, so it moves even when there is only one detector. When it finishes, a notice tells you how many hits
it found; its **View Results** button opens the **Find Results**
dialog, which lists every item each detector called Good, under a line
naming the detectors that ran (past three, their count, with every name on
hover). The controls above the list change what it shows, left to right in
the order each acts on it: the **Threshold**, whose three radios show what
each notch of [Tune's Threshold](#tuning-a-detector) would have called Good -
the same scores, split where that notch draws the line, with nothing
retrained and no detector's own Threshold changed (the radios are frozen
when no notch would list anything different); **Good**, **Bad** or
**Both**; and **Columns**, a checkbox per column, including a
**Thumbnail** of each item, whose size the two picture buttons at the end
of that row set, and a **Similarity** column: each item's place in a
one-dimensional map of the whole dataset that VTSearch builds along with its
Browse map (so a dataset you have not browsed yet takes a moment the first
time you tick it). The list itself is a grid like the Dashboard's: click a
column heading to sort by it (Score, highest first, to start; sort by
Similarity for look-alikes side by side), click it again to turn the order
round, drag a heading onto another to reorder the columns, and drag the line
between two headings to resize them (a click on the line fits the column to
its contents). Below the list, the tabs say where the listed rows go:
**Clipboard** first, then each exporter, with whatever it needs filled in
under its tab, and last **AutoFind**, which sends the run through the
exporter you set up on the Settings **AutoFind** tab exactly as a finished
run does, so you can try that setup without importing another dataset; its
tab shows, read-only, what will go where. **Export** sends the rows, in the
ticked columns and in the order listed, to the open tab's destination, and
**Export and Close** does the same and closes the dialog. A detector with too few
labels for a trained one runs as its typed description, or as the Goods'
centroid, as in [Tune](#tuning-a-detector), and the dialog names it, with the
labels it still needs. If you picked a results
exporter on the Settings **AutoFind** tab, the run has already sent the
results there too, unless you untick **Export results when AutoFind
finishes** there to pause it. If that export failed, the dialog says so
the first time it opens the run. It doesn't repeat it when you open the
run again, since opening it sends nothing. If none of your AutoFind detectors can run on the new
dataset - they are all for another media type, or were built with a kind
of embedder the dataset doesn't have - a notice says so instead.

To run AutoFind on a dataset you already have - to try a detector you
just moved to AutoFind, say - pick **Run AutoFind** from the dataset's
**⋯** menu. It loads the dataset if it isn't loaded, runs the same
detectors, and says when it is done with the same notice an import's run
gives, its **View Results** button a click away. AutoFind is the
unattended path, the app's twin of the
[command line's](howto/autofind-from-the-command-line.md) run, so it opens
nothing on its own; to look through the hits as soon as they land, use
**Find** below. The item is greyed out when none of your AutoFind
detectors are for that dataset's media type.

To run detectors of your choosing instead - drafts included, without
moving them to the AutoFind tab - tick them and the datasets to run them
on, and click the big **Find** button in the Dashboard's action bar,
beside **Train** and **Tune**. It is enabled once at least one dataset
and one detector are ticked, all of one media type, and every ticked
detector has labels or was made from a typed description. Unlike Tune,
which takes exactly one dataset and one detector, it uses every ticked row:
each ticked dataset gets its own run with every ticked detector, loading
first if it isn't loaded, and shows on its own row. The first run to
finish opens the Find Results dialog; any that finish while the
dialog is open announce themselves with a **View Results** notice
instead, so none of them is lost. The **Browse** button under the list opens
the listed items - the Good ones, or whichever side you switched to - in
[Browse](#browse-exploring-a-dataset-spatially), laid out as a map of their own;
**&larr; Back to Find Results** there brings you back to the Dashboard with
the results open again. While the dialog is open, the server starts building
the map of the Good results whenever it has nothing else to do, so Browse often
opens straight away. Like every AutoFind, the runs also go to your Settings
**AutoFind** exporter when you have picked one.

Every Find and AutoFind also checks each detector against the dataset it was
trained on. When the dataset it ran on looks unlike that one, the Find Results
dialog says so under its summary ("68% of this dataset looks atypical vs
**photos**: likely domain shift"), an AutoFind's notice turns to a warning
naming the detector, and the exported results carry the figure. See
[Decide how far to trust a detector](howto/trust-a-detector.md) for what to do
about it.

---

## Faces: find a person in a set of photos

VTSearch can search the faces in photos rather than the photos themselves: it
finds each face, cuts it out, and compares faces by who they are rather than
by how the picture looks. A Face dataset is always made beside the photos it
is cut from, so that every face can show you its photo.

1. Click **+** on the **Datasets** card, then **Demo** and **Downloaded
   Media**, and pick **Image** in the media-type dropdown.
2. Click **Advanced ▾**, tick **Multi-Dataset**, then tick **Face** beside
   the ticked **Image**.
3. Pick **Celebrities in Context (S)**, 1,200 event photos of 60 well-known
   people, and click **Import**. Two datasets load side by side,
   `Celebrities in Context (S) – Image` and `Celebrities in Context (S) – Face`.
   For photos of your own, use **Files** › **Folder** instead, with the same
   two rows ticked.
4. With the Face dataset selected, click **Train**. A face can't be
   described in words, so **New Detector** asks for an example on its
   **Face** tab: click **Pick from Dataset…**, click one of the person's
   faces in the grid of the dataset's faces, and click **Create**. (A
   picture of the face from your own computer works too, dropped on the box
   below; crop it to the face, since an uncropped photo is not searched for
   faces first.) Then vote as usual; every vote goes on a face, never a
   photo. If the face you picked is turned away, covered or small, the
   form says it is a *hard view*: a search started from it alone may miss
   the person. You can still click **Create**, but adding a clearer face of
   the same person first helps, and one clear face is enough.
5. To see the whole photos, rank the faces (in Train's **Manual** tab,
   **Sort: Learned**; or Tune's **Review** tab) and switch **Show: Faces |
   Photos** to **Photos**: every photo with a matching face, the face
   outlined. **Show in photo** under a face opens its photo.

**Show in photo.** When an import made both a Face and an Image dataset, a
face in Train or Tune is one click from the photo it was cut out of. Click
**Show in photo** under the face, or, in Train, right-click it in the list. In
[Browse](#browse-exploring-a-dataset-spatially) the button sits in the bin
details header, for the face shown large, and in the Selection panel, for a
selection of one face. The photo
opens over the ranking with the face outlined, under the main viewer's rotate,
zoom and reset controls (its keys work too: `+` / `-` zoom, `[` / `]` rotate).
**← Back** (or Esc) returns you to the face you were on, with the ranking as
you left it. If the Image
dataset isn't loaded, the window offers to load it first. A face whose photo
isn't in the Image dataset (you left that image out, say) has no button.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/show-in-photo.dark.webp" />
  <img src="assets/show-in-photo.light.webp" alt="Show in photo from Train: the photo a face was cut from, opened over the ranking with that face outlined, and ← Back to return to the face" width="720" />
</picture>

**Compare with a reference.** While you vote on a face, a second face of the
person you are looking for stays on screen beside it: the **reference** on the
left, the face you are voting on (the *candidate*) on the right. Compare the
two part by part instead of trusting your memory of the person.

- **Which face is the reference.** Before your first vote it is the example
  you made the detector from. After that it is your **Good** pile, the
  clearest face first; hard views (turned away, covered or small) come last.
- **Next** (or `R`) shows another reference without moving the candidate, so
  you can find one at the same angle. Each new candidate starts on the best
  one again.
- **Pin** keeps the reference on screen as the one every candidate starts on,
  until you click **Pinned** or leave the page.
- **The two faces are shown the same size and in the same place.** The
  reference is enlarged or shrunk, and moved, so its eyes sit where the
  candidate's do and the distance from its eyes to its mouth is the same.
  Nothing else changes: the face is not stretched or bent to fit.
- **Zoom and move them together.** Zoom in on one face's ear and the other
  zooms in on its ear too; drag either to move both. Each face still has its
  own rotate, zoom and reset controls under it, and both zoom readouts show the
  same zoom. Turning one face does not turn the other. Reset on either goes
  back to both whole faces. **Next** keeps the zoom, so you can look at the
  same part of each reference in turn. `+` / `-` and `[` / `]` act on the
  candidate.
- A face from an older Face dataset, made before the app kept where each
  face's eyes and mouth are, has nothing to match by, and nor has a reference
  that is your example picture. Such a pair is shown at its own sizes, and
  each face zooms on its own. Re-import an older dataset to have its faces
  matched.
- **Wider**, beside **Compare**, shows both faces from the photos they were
  cut from, with twice as much around each as its crop has, so the ears and
  the hairline are in view: a crop often cuts them off, and the ears are among
  the best things to compare. It is there when the Image dataset with the
  photos is loaded. The photos are shown as they were taken: a crop is turned
  so the eyes are level, but the photo is not, so a tilted head stays tilted.
  A face whose photo can't be found, or a reference that is your example
  picture, stays as it is. The photos are not matched in size or zoomed
  together, since a tilted head's eyes and mouth are not where the crop
  measured them; each zooms as usual, further in than on a crop for a small
  face in a big photo, and reset returns to the wider view. **Wider** stays on
  until you turn it off or leave the page.
- **What to compare**, down the right of the panel, lists the parts worth
  comparing, the most telling first: marks (moles, scars, freckles), the ears,
  the nose, the eyes and brows, and last the mouth, chin and outline of the
  face, which expression changes. Hair, beards, makeup and skin tone change
  too easily to go by. Nothing in the list is ticked off or saved; it is there
  to look down while you compare. When the candidate or the reference is a
  hard view, the list says so, since such a pair is harder to judge.
- **Click a part in the list** to zoom both faces to it: click **Nose** and
  both noses fill their panes. Click the same part again to zoom back out to
  the whole faces. **Ears** shows one ear, then the other on the next click,
  then zooms back out. A part is greyed when either picture does not hold it:
  an ear the crop cut off, or the one on the far side of a turned head. The
  app works out where a part is from the eyes, nose and mouth, so the view can
  be a little off on a turned face; drag to adjust it. The parts can be
  clicked whenever the two faces are matched in size, so not on a face from an
  older dataset, with an example picture as the reference, or under **Wider**.
- **Even out the photos**, at the foot of the What to compare strip, makes two
  photos of one person look alike where only the camera or the light differs.
  Each change is made to the whole picture, the same at every point, and is
  capped, so neither face is pushed far from how it was taken; the stored
  pictures never change, and nor does what the detector sees. Everything is
  measured on the face's skin alone: small patches on the forehead, the bridge
  of the nose and each cheek, found from the eyes, nose and mouth, so the wall
  behind a person, white or black, and their hair, eyes and lips don't count.
  The cheek on the far side of a turned head is left out. Each is a checkbox,
  and the choices are remembered:
  - **Exposure** brings both faces' skin to the same brightness, and
    **Contrast** to the same contrast. A dark face is lifted, which can show a
    mark the shadow hid.
  - **White balance** moves each face's skin toward a typical skin colour,
    which takes a colour cast out (the orange of a lamp, the blue of shade).
    Read from the skin, it can't tell a cast from a person's own colouring, so
    it also narrows the difference between two people's skin, as far as its
    limit allows: one more reason not to weigh skin tone.
  - **Greyscale when either is** shows both faces in greyscale when either is a
    black-and-white photo: a colour face beside a grey one makes people more
    likely to call two different people the same. **Both in greyscale**, the
    one box not ticked to begin with, greys any pair.
  - **Reference turned the same way** is the choice of reference above.
    Unticked, the clearest Good face comes first, whichever way it is turned.
  - Hold `O` to see both faces as they were taken, and let go to see them
    evened out again.

  A face from an older dataset, or an example picture, has no eye and mouth
  points to find its skin by, so it is measured where a face sits in a face
  crop; an example picture whose face is elsewhere is measured in the wrong
  place.
- **Compare**, under the candidate, turns the reference off and gives the
  candidate the whole panel. The choice is remembered.

The two faces are always side by side, never laid over one another: overlays
have been found to make people worse at telling two faces apart.

**Collapse to photos.** On the same kind of Face dataset, the list in Train's
**Manual** tab and Tune's **Review** tab has a **Show: Faces | Photos** switch
under its header. **Photos** shows the ranking as the photos the faces came
from: each photo once, where its best face ranks, with every ranked face in it
outlined and a small picture of each face underneath. Faces below the line are
outlined faintly; the others are the matches. An outlined face (or its small
picture) works just like that face's card in the list: click it to show it in
the middle, or, with hover focus, click and right-click to vote it Bad and
Good. Votes always go on the face, never the photo, and the counts and Tune's
**Browse**, **To Dataset** and **Export** still count and send faces, as the
line above the photos reminds you. A face whose photo isn't in the Image
dataset shows on its own, marked "photo not found". If the Image dataset isn't
loaded, the list offers to load it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/collapse-to-photos.dark.webp" />
  <img src="assets/collapse-to-photos.light.webp" alt="Train's Manual list with Show set to Photos: each photo once, where its best face ranks, every ranked face in it outlined (a voted Good in green, faces below the line faintly) and a small picture of each face underneath" width="400" />
</picture>

**People.** A Face dataset can also be read as the people in it: VTSearch
merges the faces that are one person, at the same cut Find uses to say a face
is someone's, and shows who appears with whom in the photos. Open it from the
Face dataset's **⋯** menu on the Dashboard (**People**), or with the
**People** button in its Browse toolbar. The first time, the dataset's row
shows the people being found; after that, People opens at once.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/people-view.dark.webp" />
  <img src="assets/people-view.light.webp" alt="The People view of a Face dataset: everyone in it on the left, Person 1's faces in the middle with one shown large, and on the right the people Person 1 appears with, the photos they share with Person 2 underneath, Person 1 and Person 2 outlined and anyone else dashed" width="720" />
</picture>

The view has three panes:

- **People**, on the left: everyone, the person with the most faces first,
  each with how many faces and photos they are in. People are numbered by
  rank (`Person 1`), and **Rebuild people** can renumber them. **At least _N_
  faces** folds away the people seen only once or twice; **+_K_ with fewer**
  lists them again. **Unplaced**, last, holds the faces that matched no one,
  usually faces too small, turned away or covered to say whose they are.
- **The person**, in the middle: one face shown large, with its details and a
  **Show in photo** button, over all their faces. Point at a face to see it
  large, and click it to keep it there.
- **Appears with**, on the right: the people who share a photo with them, the
  most shared first. Click one to see the photos the two share underneath.
  In each photo the person in the middle is outlined most heavily, the person
  they appear with next, and anyone else faintly, with dashes; hover a box to
  see whose face it is. Click a photo to open it large, with the same
  outlines.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/show-in-photo-people.dark.webp" />
  <img src="assets/show-in-photo-people.light.webp" alt="A shared photo opened from People: the person in the middle outlined most heavily, the person they appear with next, and the others dashed" width="720" />
</picture>

The photos come from the Image dataset the import made beside the faces. If
it isn't loaded, **Appears with** offers to load it; the people and their
faces don't need it. A face embedder VTSearch has no cut for (one a plugin
added) shows no people, and says so. People only shows: it adds no votes,
labels or detectors, and two people merged by mistake (or one split in two)
stay that way until **Rebuild people** finds them differently.

---

## View options

The controls above the media list are an inline toolbar (no "View"
button and no separate view-settings modal). It carries just two
controls, remembered per media type:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/view-options.dark.webp" />
  <img src="assets/view-options.light.webp" alt="The inline view-controls toolbar: thumbnail size and focus mode" width="720" />
</picture>

- **Thumbnail size** - the two image icons shrink or grow the
  thumbnails. Larger thumbnails = fewer per screen but more readable.
  After training, the list ranks the thumbnails by the detector's score,
  with a threshold line marking the good/bad cut (where it sits, and what a
  check found on the set it keeps, is in
  [How close the line got](#how-close-the-line-got)):

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-grid.dark.webp" />
    <img src="assets/results-grid.light.webp" alt="The left-panel media list after training - ranked thumbnails with a threshold line" width="320" />
  </picture>
- **Focus mode** - Click-focus means you select an item by
  clicking it. Hover-focus means just moving your cursor over
  an item selects it (faster for scanning, more mis-clicks).

### Solo media type: streamline for one media type

If everyone on a server only ever works with one kind of media (e.g.
they exclusively search images, optionally pulled in from videos and
documents via the built-in converters), an operator can restrict the
whole instance to that type. This is an **admin setting, not a user
preference**: it's set when the server starts and shown read-only on the
Settings modal's **Server** tab. Once set:

- The dataset importer and new-detector dialogs stop asking which
  media type you want - they lock to your chosen type.
- Converter offerings filter to those that produce your type
  (so picking "image" still lets you import videos-as-frames and
  documents-as-pages, just not raw audio).
- Fields that could only ever name your type drop out: the **Media Type**
  in Find Results and in the metadata panes, the Dashboard's **Type**
  columns, the type rows in the Stats windows and the combine dialogs, the
  type tags in the top-bar pulldowns, and the per-type tab bars under
  Settings' Scroll Style and Browse Map. A dataset or detector of another
  type, kept from before the restriction, still shows its type, and brings
  its table's Type column back.
- The chosen type's default embedder is warmed at startup so the
  first detector run is fast.

Operators set it when starting the server (see `solo_media_type` in the
settings reference, `docs/SETTINGS.md`). It
applies to every user, and there is no per-user override.

---

## Blurred images

Some servers blur the images that the service supplying them has marked as
sensitive (nudity or gore, say), so that nobody comes across one unprepared. A
blurred image is drawn as a smear of its colours everywhere it appears: the
media list, the vote piles, the centre viewer, the Browse map, and a video
while it plays. Whoever runs your server decides which images start blurred
(see [Which images start blurred](#which-images-start-blurred) below), and
anyone can change it for one image with the **Blur** / **Unblur** button.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/blurred-image.dark.webp" />
  <img src="assets/blurred-image.light.webp" alt="A blurred drawing in the centre viewer and in the media list, with the Unblur button at the end of the viewer's toolbar" width="720" />
</picture>

### Peeking at a blurred image

Rest the pointer on a blurred image. After a second the blur fades away, and
the image stays sharp for as long as the pointer is on it; move off and it is
blurred again straight away. A peek changes nothing: the image is still
blurred the next time it appears, for you and for everyone else.

- **In the centre viewer** the second's wait starts again for every new image,
  so voting with the arrow keys while the pointer rests on the viewer does not
  show you the next image sharp.
- **On the Browse map**, an enlarged tile peeks the same way: the one under
  the pointer, or the one whose items you opened with a right-click.
- **A video** peeks the same way while it plays. While it is blurred, it plays
  under VTSearch's own control bar (play / pause, the seek bar, the time, mute
  and volume) instead of the browser's, and it cannot go picture-in-picture or
  full screen, since either would show it sharp.

### Blurring or unblurring an image

The centre viewer's toolbar ends with a **Blur** button, which reads
**Unblur** while the image is blurred. A video has no toolbar, so its button
sits under the player. **`b`** does the same as the button. The **Show in
photo** view of a face has both, and they blur the photo, in the photo's own
dataset.

One press changes the image **for good, everywhere it appears, and for
everyone who uses the dataset**. Its thumbnail in the list, its place in the
vote piles and its tile on the Browse map follow at once, and other people's
screens catch up within half a minute. It works both ways, so the same button
fixes an image the server blurred by mistake and one it missed. Your choice
also outlasts the server's: if whoever runs it changes which images start
blurred, every image someone has blurred or unblurred stays as they left it.

- **It belongs to the dataset, not a detector.** Switching detectors changes
  nothing, and a copy of the dataset (one you export and import again, a
  detector's matches kept with **To Dataset**, datasets you combine) keeps
  every choice made on it.
- **Faces, frames and pages start from where they came from.** A face cut from
  a photo, a frame taken from a video and a page from a document start
  blurred when the item they came from would, but each has its own button:
  unblurring a photo leaves its faces blurred, and the other way round.

### What stays sharp

- **Audio and text**, which have no picture to hide.
- **A document open in the centre viewer.** Its thumbnail is blurred with
  everything else, but the document itself is not.
- **The example you made a face detector from**, while the reference beside
  the face you vote on shows it (its caption reads **Your example**): it is
  your own file, not an item of the dataset, so it has no blur and no button.

When you open a dataset on a server that blurs, every image of it is drawn
blurred for a moment, until VTSearch has heard which ones should be. If it
cannot find out, they stay blurred.

### Which images start blurred

The service that supplies a server's images can mark each one, in fields you
can read in the item's metadata. Whoever runs the server names the fields that
mean "blur this", such as a score over a threshold or a yes / no flag. The
Settings modal's **Server** tab lists their rules under **Blur rules**; if it
says **None**, nothing starts blurred, and an image is only blurred when
someone presses **Blur** on it.

The blur is a courtesy, not a lock. Your browser still receives the image
itself, so anyone who opens the image's address directly sees it sharp.

---

## Settings tabs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/settings-general.dark.webp" />
  <img src="assets/settings-general.light.webp" alt="The Settings, General pane: the tab rail, theme picker, animation and usage-bar pulldowns, and Toasty's hints" width="720" />
</picture>

The Settings modal (the gear <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-settings.dark.webp" /><img src="assets/icon-settings.light.webp" alt="The Settings (gear) button" height="24" /></picture> at the top right) is organised into
eight tabs. The first six are your preferences, in the order you meet the
work; below a divider, **HuggingFace** and **Server** are an account and the
server's own values:

- **General** - theme, animations, the Dashboard's **RAM / Disk
  bars** (**Default** shows each one only when its free space is getting
  low, meaning it would hold fewer than three more datasets the size of your
  largest; **View** and **Hide** show them always or never), the **Enable
  achievements** toggle, and **Hide All** / **Show All** for
  [Toasty's hints](#toastys-hints).
- **Panels** - the metadata panel, the **Hide left panel** / **Hide right
  panel in Train and Tune** toggles, and per-media-type Scroll Style (focus
  mode and thumbnail size for each side of Train, Tune and Find).
- **Import** - default embedder, clipper, converters, **Build Browse map
  now** and **Merge near-duplicates** per media type, and a saved
  Multi-Dataset default with a **Clear** button (see
  [Save as default](#save-as-default)). On a server set up to tell you when an import finishes
  (often by email), **Alert me when an import finishes** is here too:
  untick it to ask the server not to.
- **Browse Map** - per-media-type look of the spatial Browse view
  (signposts, signpost text, colormap, cell size, thumbnail border,
  popup thumbnail size, mouse-zooms per level; the tile shape is not a
  setting, see [Navigating](#navigating)), plus a
  **Graphics** control that applies to every media type. Leave Graphics
  on **Auto** and VTSearch picks for you: browsers without hardware
  acceleration get the cheaper
  animations automatically. Choose **Reduced** if panning or zooming the
  map still feels laggy - every animation keeps playing, but the costly
  effects (image smoothing during motion, drop shadows) are dropped.
  **Full** always uses the richest animations.
- **Training** - the knobs most people never touch: Autopilot's thresholds
  (see [Configuring Autopilot](#configuring-autopilot)), **Enrich
  descriptions** for text sorting, and how training places
  [the line](#3-threshold): **Rounds** is how many times it holds out part of
  your votes, trains on the rest and scores the held-out ones (default 2;
  more rounds give a steadier line and take longer), and **Held-out
  fraction** is the share held out each round (empty picks per model).
- **AutoFind** - what exporter to send AutoFind results to, whether to
  send them (untick **Export results when AutoFind finishes** to pause the
  exporter without losing its settings), and whether
  a command-line run deletes the dataset it imported once AutoFind has run
  (see [Run your detectors from the command line](howto/autofind-from-the-command-line.md)).
  (Which detectors run is chosen on the Dashboard's **AutoFind** tab; see
  [Running AutoFind on a new dataset](#running-autofind-on-a-new-dataset).)
- **HuggingFace** - sign in with HuggingFace to download gated demo
  datasets and gated AI models.
- **Server** - read-only settings fixed when the server started and
  shared by everyone, including the **Solo media type** and **Autopilot
  only** restrictions.

Settings save as you change them. The buttons at the bottom of the window
export them to a file, import them again, or put everything back to
**Default** (see [Save and restore your settings](howto/save-your-settings.md)).

---

## Dashboard: managing datasets and detectors

The Dashboard is your inventory view. Two tables stacked vertically
with bulk-action and per-card controls.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dashboard-manage.dark.webp" />
  <img src="assets/dashboard-manage.light.webp" alt="A dataset row and a detector row selected, with the per-row overflow (⋯) menu open" width="720" />
</picture>

- **Datasets** - every dataset on the server. Each row shows **Type**,
  **# Items** and **Created**; **Age-Off** appears when the server deletes
  old datasets, and **Creator** / **Readers** on servers where people log in.
  A row that isn't in memory shows an inline **Load**
  button, which disappears once the dataset is loaded. The name has a
  pencil for **Rename**, **Delete** is an inline button, and the
  remaining actions (**Browse dataset**, **Run AutoFind**, **Stats**, and -
  on multi-user deployments - access controls) live behind a **⋯** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-overflow.dark.webp" /><img src="assets/icon-overflow.light.webp" alt="The ⋯ row menu" height="24" /></picture> overflow
  menu.
- **Detectors** - every saved detector. Each row shows **Type**,
  **# Training**, **Last Trained** and **Created**, and **Creator** /
  **Readers** where people log in. On a server that deletes old datasets,
  **Age-Off** says when the label vectors the detector keeps on disk are
  deleted too. They spare a Load from embedding the labels again; once they
  go, the detector and its labels stay, and its next Load embeds them anew.
  The cell says **Never** for vectors kept from before the server set an
  age-off, and **—** while none are kept yet. The detectors are split across
  two tabs:
  - **Drafts** holds detectors you're still building or evaluating.
    Like datasets, the name carries a **Rename** pencil and **Delete**
    is inline; the **⋯** overflow menu holds the rest, including
    **Import Labels** (import labels into this detector), **Export
    labels** (see [Exporting your work](#exporting-your-work)),
    **Auto-export…** (on a server set up for it; see
    [Auto-export](#auto-export)), and **Move to AutoFind**. A row whose
    auto-export still needs a value says **⚠ Auto-export not set up**
    under its name; click it to fill the value in.
  - **AutoFind** holds finalized detectors. They run automatically
    against every dataset you import (see
    [Running AutoFind on a new dataset](#running-autofind-on-a-new-dataset))
    and during CLI autodetect, and they are *frozen*: no rename, delete,
    retrain, or label import until you pick **Move to Drafts** from the
    **⋯** menu to unfreeze them. Read-only actions (**Load**, **Browse
    positives**, **Stats**, **Export labels**) stay available, and
    **Tune** and **Find** work as usual. Under each name is the latest
    [test verdict](#the-result) the detector keeps (*Tested on
    drawings-new: likely 78 ± 8% right, about half of them found (34
    picks, 2026-10-05)*), marked *Out of date* if it was retrained
    since, or *Untested*: an AutoFind detector ships its matches
    unchecked, and this is what it was measured to ship.

  A detector lives on exactly one tab at a time, and every user
  curates their own AutoFind list. The typical loop: build and test a
  detector in **Drafts**, move it to **AutoFind** once you trust it,
  and move it back to Drafts later if it needs more tuning. Until you
  have a detector at all, both tabs are dimmed and the grid stays on
  Drafts, where a new detector lands.

  Your first detector on the AutoFind tab asks where its results should
  go, if you haven't picked a results exporter on the Settings
  **AutoFind** tab. **Set up AutoFind…** opens that tab. **Import
  settings…** opens it with the settings importer up, for a new server
  your saved settings haven't reached yet; the detector you just moved
  stays on AutoFind whatever the file says. **Not now** keeps the results
  in the app. **Move to AutoFind** on the [test verdict](#the-result) asks
  the same.

  Only detectors on the tab you're looking at can be selected, so
  **Train**, **Tune** and **Find** always act on rows you can see. Switching
  tabs clears the detector selection, and picking a detector from the
  top bar switches to its tab.

The **+** button on each card creates a new dataset (the Add Dataset
dialog) or a new detector (the [New Detector](#creating-a-detector)
modal).

**Bulk actions.** Each table has a header **select-all** checkbox, and the
**Combine selected datasets** / **Combine selected detectors** and **Delete
selected** buttons at the top of each card act on the ticked rows (they stay
greyed out until the selection suits them) - so you can merge or clean up
several at once. See
[Combining datasets and detectors](#combining-datasets-and-detectors).

**Starting a labeling session:** click a dataset row and a detector
row to select them (a detector you just made, with no labels yet, gets one
of [Toasty's hints](#toastys-hints) pointing at **Train**), then click the **Train** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-train.dark.webp" /><img src="assets/icon-train.light.webp" alt="The Train button" height="24" /></picture> button in the action
bar below the two tables. That opens the three-panel labeling view
against your selection.

**Tuning a detector:** select a dataset and a detector, then click
**Tune** in the action bar to open the Tune view (see
[Tuning a detector](#tuning-a-detector)). A bar under the button fills while
the dataset and the detector load.

**Finding with detectors of your choice:** select any number of datasets
and detectors of one media type, then click **Find** in the action bar.
It opens no view: each selected dataset gets a background run of every
selected detector, shown on its row, and the results open in the
**Find Results** dialog as the runs finish (see
[Running AutoFind on a new dataset](#running-autofind-on-a-new-dataset)).

You can keep multiple datasets and multiple detectors loaded at once.
Loading just pulls them into memory; the Train / Tune / Find buttons
work on whichever rows you currently have selected.

### Toasty's hints

King Toasty (the toast with the magnifying glass in the logo) stands beside
the next thing to click, with a speech bubble that says where you are and what
to do about it. There is one hint at a time, all the way from an empty
Dashboard to a detector's matches. On the Dashboard he shows one step at a
time:

- the **Datasets** card's **+** while you have no datasets, a nudge to select
  one when you have some but none is selected, and a note to wait while your
  only dataset is still importing;
- a warning (he looks surprised) when the selected datasets hold different
  kinds of media;
- the **Detectors** card's **+** once a dataset is in, a nudge to select a
  detector when you have some but none is selected, and a pointer to the
  other tab (**Drafts** or **AutoFind**) when the open one is empty;
- a warning when the selected dataset and detector are for different kinds of
  media, when a new detector is ticked under several datasets (it trains on
  one at a time), or when a detector with no labels is ticked among others
  (it has nothing to search with);
- **Train** once a new detector with no labels is selected beside a matching
  dataset, **Tune** or **Find** once the selected detector is trained, and
  **Find** alone when you have ticked several datasets or detectors. On the
  dataset you trained the detector on, he looks surprised and asks you to
  select a different dataset or detector instead: the detector has already
  seen those items.

While one of his hints is up, the reason under a disabled **Train**, **Tune**
or **Find** button is hidden, and so is an empty table's "Click **+** to add
one", since the hint says the same thing; both come back if you hide the
hint.

In the Train view he asks for your first vote over **Good** / **Bad** while
Autopilot runs on a detector with no labels. Once you have voted, he moves
beside the **Labels** panel until your next vote, saying that your votes go
there and that you can change one by clicking it. Then he is back over **Good** / **Bad** through the run
that trains the detector, saying at every step what Autopilot is doing
(looking for Goods, then Bads, then sharpening and double-checking your
detector) and to keep clicking. While it sharpens the detector he adds that
most detectors are trained within 50 votes, and that it never asks for more
than 200. He speaks as Autopilot, in the first person:
"I'm looking for Goods now. Keep clicking." On any run, when you click an item you
have already labeled, he says what it is labeled, which button changes it, and
that clicking Autopilot's current step on the left (or `↑`) goes back to
Autopilot's pick. He explains the **Update Sort
Example?** prompt from just below it (see [Get Autopilot
unstuck](howto/unstick-autopilot.md)), and when Autopilot finishes he stands
under the top bar's **Dashboard** button (see [Autopilot: the guided
workflow](#autopilot-the-guided-workflow)). In the Tune view he explains the
first pick, the verdict once the test is done, and the **Review** tab the
first time you open it.

On the [Browse](#browse-exploring-a-dataset-spatially) map he shows you round
one feature at a time: how to move around, the thumbnail-size buttons,
right-clicking a tile to see everything in it, clicking a tile to select it,
and, on a map opened from Tune, **Verified Bad**. Each of these stays up until
the first time you use what it shows, on any visit, and then the next one
takes over, so once you know your way around the map he says nothing there.

The dialogs on that path have hints too: **Add Dataset**, **New Detector**,
**Use This Example?**, **Find Results** and **Export Results**. Toasty stands
below the dialog box, or beside its top corner when the box fills the window.
Dialogs off the path (Settings, Help, a dataset's Stats, and the like) have
none; they can always be cancelled. Only one hint shows at a time: opening any
dialog hides the hint on the view behind it, and a dialog opened over another
hides the first one's.

If the app can't reach the server, Toasty stands sadly over the offline
banner's **Retry** button, over any dialog, and every other hint steps aside
until the server answers again, since none of their steps could work without
it. That hint has no hide boxes: nothing can be saved while the server is
away.

If a hint is in your way, drag Toasty or his bubble aside. The hint doesn't
remember where you put it: the next one stands in its usual place. Point at
Toasty and he pulls a face.

Each hint goes away as soon as you take its step. Tick **Hide this hint** in a
bubble to stop seeing that one, or **Hide all hints** to stop seeing any;
**Settings → General → Toasty's hints** has **Hide All** and **Show All**,
which brings back every hint, including ones you hid one at a time and the
Browse map's, even for features you have already tried. Toasty
also turns up on the notifications at the top of the screen: happy on good
news, surprised on a warning, sad on an error.

### Combining datasets and detectors

Selecting two or more rows of the same media type and clicking **Combine
selected datasets** merges them into a single new dataset, keeping one copy
of any item that is in more than one; **Combine selected detectors**
likewise merges detectors (pooling their votes, and dropping any item they
disagree about). The originals are kept. This is handy for stitching
together work that started out split across several imports; see
[Combine datasets or detectors](howto/combine.md).

---

## Browse: exploring a dataset spatially

Open Browse from a dataset row's **⋯** overflow menu (**Browse
dataset**) to get a bird's-eye map of the whole collection. VTSearch
arranges every item on a two-dimensional map - similar items land near
each other - and renders it as a pannable, zoomable density map.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/browse-view.dark.webp" />
  <img src="assets/browse-view.light.webp" alt="The Browse map: a pannable square-tile map of a dataset of drawings, with the legend and minimap on the right" width="720" />
</picture>

Browse is a way to *see
the shape* of a dataset - where the clusters are, how big they are, what
sits between them - without training anything. It never votes, trains, or
scores; it's a pure explorer.

The first time you browse a dataset, VTSearch builds the map (a
progress bar shows the work). The layout is cached on the dataset, so
later visits skip that step. Once the map is up, the tiles' thumbnails
load in: each tile shows as grey until its picture arrives, and a bar
at the bottom of the map counts them in.

### Reading the map

Each tile aggregates the items that landed in that part of the
map, and its **colour encodes how many** items are there - denser
regions are brighter. The **legend** on the right decodes the colour
scale; the **minimap** above it shows where your current view sits within
the whole map.

Hovering a tile previews a representative item from that region:

- **Audio** clips play on a loop while you hover (browsers need one
  click anywhere on the page first to unlock audio playback).
- **Images, video, and documents** enlarge the tile's thumbnail on the map.
- **Text** shows a snippet in a popup anchored to your cursor.

### Signposts: named regions

A density map tells you *where* the clusters are but not *what* they are.
**Signposts** letter the map like street signs: a broad name over each big
region when you're zoomed out, finer names inside it as you zoom in. They
turn "there's a dense blob at the top-left" into "that blob is dogs
barking." Maps of images carry none: their names read poorly, and working
them out made an image map slow to open.

Some names come with a visible hedge: `~ Foraging birds`, in italics and
without the slight shadow the other names carry. That marks the broadest
couple of zoom bands, where a region covers so much ground that no single
name really describes it: about half the regions there have no majority
category at all. The name is still the best short answer to "what is over
here", and it is still worth steering by; the `~` is there so you read it as a direction rather than a
label. Names at the finer bands, and names lettered from a dataset's own
category paths, never carry it.

The signpost toggle sits in the control cluster at the top right of the map,
next to Region select, and appears only on a map that has names to show. Naming
happens when the map is built, so a freshly built map may letter itself a
moment after it appears; if the naming settings change, VTSearch re-runs
the naming in the background the next time you browse rather than making
you rebuild.

Settings → **Browse Map** controls them per media type (the Image tab has
no signpost controls):

- **Signposts** - show or hide the lettering (the same thing the canvas
  toggle does, but remembered as your default).
- **Signpost text** - how the names are generated. **Tags** names each
  region from a fixed vocabulary; it is fast and downloads nothing.
  **Captions** runs a generative model to describe each item instead,
  which is sharper on fine-grained collections but downloads a multi-GB
  model and runs at map-build time. Not every media type offers the
  choice; the control only appears where it applies.

A server operator can replace the tag vocabulary with their own term list;
when they have, the Settings → **Server** tab shows it read-only under
**Custom signpost tags**. Datasets other than images whose items carry a
hierarchical category path (`Europe/France/Paris`) skip the naming pipeline entirely
and are lettered straight from that taxonomy, so they light up the moment
you browse them - which also means they're the one case that works on an
install without the optional naming dependency.

### Navigating

The control cluster at the top right of the canvas gives you:

- **Zoom in / Zoom to fit / Zoom out** - or drag to pan and scroll to
  zoom directly on the canvas. The arrow keys pan and `+` / `-` zoom too,
  and `Ctrl`+`A` selects every tile fully in view.
- **Thumbnail size** - smaller or bigger tiles.
- **Region select** - the dashed-rectangle toggle (or `Shift`+drag) lets
  you drag a box to select every item inside it.
- **Signposts** - the signpost toggle described above, shown only when the
  map has names.

The tiles are **squares** for media with browsable thumbnails (images,
video, documents, faces, and audio by its waveform) so the thumbnails pack
edge-to-edge, and **hexagons** for text, where the tile is a density cell
rather than a picture. The shape is chosen automatically from the dataset's media type -
there's nothing to set.

To return to the inventory, use the **Dashboard** button in the top bar.

### Looking inside a tile

Hovering shows you one representative item; **right-click a tile** to see
everything in it. That fills the **bin details** panel, docked on the left
of the map:

- A **grid of every item in the tile**, with a running count at the top.
  It scrolls, so a dense tile holding thousands of items is fine, and its
  own thumbnail smaller/larger buttons size the grid independently of the
  map.
- A **large preview** of the item you're pointing at in that grid (a
  waveform that plays for audio), with its own size buttons. When the pointer
  leaves the grid, it rests on the item you last clicked, else the tile's
  representative.
- On faces cut from photos, a **Show in photo** button in the header, which
  opens the photo the face in the large preview was cut from, with the face
  outlined (see [Faces](#faces-find-a-person-in-a-set-of-photos)). Click a face in
  the grid, then the button.
- An optional **metadata column** - name, media type, MD5, and whatever
  custom fields the dataset carries - toggled by the ⓘ button. Each value
  has a copy button next to it.
- **Selection controls**: clicking any thumbnail (or the big preview)
  selects that item, and a **select-all** checkbox takes the whole tile at
  once. These feed the same Selection panel described below.

The panel's pop-out button turns it into a floating window anchored where
you clicked, which can be dragged around by its header; the window's **dock**
button in its top-left corner puts it back at the side - the better place when
you're working through many tiles in a row. Docked, the dividers inside it
resize the metadata column and the panel itself. VTSearch remembers
docked-or-floating per media type.

### Selecting items

Click a tile to add its items to the **Selection** panel on the right, and
click it again to take them out; dragging a region adds every tile inside it.
The panel lists what you've picked - sortable by recency, name, or ID - and
clicking any entry drops it from the selection. The checkbox at the top of
the panel selects everything in view, or clears the whole selection. On faces
cut from photos, the panel's **Show in photo** opens the photo of the one face
selected; with more than one selected it is greyed out. This is
how you carve a region of interest out of a large collection by eye; on a
whole dataset the selection is for looking, and is gone when you leave
Browse.

Browse can also open **scoped to a Tune result**: after scoring a dataset
you can map just the matched items and use **Verified Good** /
**Verified Bad** to lasso and prune wrong matches before exporting.
Verified items leave the map and the rest stay where they were, so once
you have verified some, a **Rebuild Map** button appears at the top left
to lay the remaining items out afresh. It is there only then: a map that
still shows everything it was built from has nothing to rebuild.
(See [Tuning a detector](#tuning-a-detector), and
[Explore a dataset with Browse](howto/explore-with-browse.md).)

---

## Exporting your work

In the labeling view, the right panel's **Export** button saves your current
labels. In Tune, the **Export** icons at the top of the **Verified Good** and
**Verified Bad** piles send each set (checked or not), and the one beside
the Threshold sends only the matches you haven't checked (see
[Send your matches somewhere](howto/export-matches.md)). Both open the same
window with the same destinations, and its title says what is leaving:
**Export Detector Labels** for your answers (the thing that rebuilds the
detector), **Export Results** for what the detector matched in Tune (**Export Unverified
Good** from the Threshold's button). Formats (by their display names):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/export-picker.dark.webp" />
  <img src="assets/export-picker.light.webp" alt="The exporter with a chosen format and its configuration form" width="720" />
</picture>

- **Server JSON File** - saves a JSON file on the server.
- **Server CSV File** - same, but CSV.
- **Webhook (HTTP POST)** - POSTs the result to a URL you configure.
- **Send by Email** - emails the result if SMTP is configured.
- **Open in Website** - for the review tool that has no ingest API but
  *does* take identifiers in its URL. You give it a URL template such as
  `https://example.com/review?ids={ids}`; VTSearch fills `{ids}` with the
  exported items' identifiers (`{count}` works too, and you choose which
  field to use as the identifier, the separator, and how many to include),
  then opens the finished URL in a new browser tab. Nothing is sent from
  the server - the only request is the one your own browser makes - but
  everything you put in the template is visible to the destination site
  and lands in your browser history, so keep it to identifiers. Only
  `http://` and `https://` URLs are accepted, and a formatted URL longer
  than about 2000 characters is reported as an error rather than
  truncated (lower **Max items** if you hit it).

The exporter also offers a **Clipboard** copy. It copies a
column-selected, delimited table (a header row plus one line per item),
not a raw JSON list. Every column starts ticked - **Label**, **MD5**,
**Filename** and **Category** first, then any the dataset's items carry -
and you can pick which columns and which delimiter to use.

The **Categories** filter at the top of the window picks which items go:
**All**, **Good**, **Bad**, or **Corrections** (only the items whose label
was changed from the detector's call; greyed out when there are none).

### Exporting a detector

The Detectors dashboard's **⋯** overflow menu offers **Export labels**:
the same exporter modal described above, scoped to that detector. This
is how you move a detector to another VTSearch instance. A detector *is*
its labels - VTSearch re-derives the trained ranker from them every time
it loads - so exporting the labels and making a detector from them there
(New Detector's **Trained** tab) reconstructs it; see
[Move a detector to another VTSearch](howto/move-a-detector.md).

Opened this way the modal's **Categories** filter starts on **All**,
which is what you want: the negatives are half of what the ranker learns
from, and a good-only or bad-only file can't rebuild the detector at the
other end (a labels file carries no typed description, so a good-only one
gives only the Goods' centroid, as in [Tune](#tuning-a-detector), and a
bad-only one nothing). Narrowing to **Good** or **Bad** is still available - it's a
useful way to get just the hits as a list - and the modal says what
you're giving up when you do.

#### Auto-export

On a server whose administrator has set it up, you don't have to remember
to export at all: every detector's labels are copied to one place outside
VTSearch (a backup folder, say) as you label, at most about once a minute,
and once more when the server shuts down. The **New Detector** form and the
**Auto-export…** item in a detector's **⋯** menu show where, and ask for
anything the server left you to fill in. A detector the server does not
have every value for is not copied until you fill them in; its row says
**⚠ Auto-export not set up**.

The copy also comes back. When a detector loads, VTSearch adds any labels
its copy holds that the detector lacks (the detector's own label wins where
the two disagree). So if the server loses its data, make a new detector with
the **same name**: when it loads, its labels are restored from the copy.
Renaming a detector moves its copy to the new name.

#### Portable ONNX bundles (advanced)

There is a second, quite different thing you can export: a **portable,
standalone scoring bundle**. It is a zip holding `detector.onnx` (the
trained ranker, which runs anywhere ONNX does), `manifest.json` (which
embedder to use and where the good/bad cutoff sits), and a `README.md`
with a copy-paste scoring snippet. Where **Export labels** moves a
detector *between VTSearch instances*, this hands a frozen scorer to
someone who doesn't run VTSearch at all.

It is **not** on any menu, since most people never need it. Reach it one of
two ways:

- **From the API**, against a loaded dataset (see "Export portable
  bundle" in the API reference, `docs/api/detectors.md`), which streams the
  zip back.
- **From the CLI**, as part of an autodetect run: the
  `portable_detector` exporter, which writes one bundle per detector the
  run trained (see "Auto-detect" in `docs/CLI.md`).

Both paths behave the same way. This is the one place VTSearch writes a
trained ranker to disk - it normally keeps them in memory only. The
bundle contains **no media and no fingerprints**, just the small trained
ranker, but a trained ranker can still reveal something about the data it
was trained on, so share it only with people you'd trust with the labels
themselves. A compatible dataset must be loaded, since the ranker is
trained against that dataset's embedder. A detector made from a typed
description that has too few labels for a trained ranker exports its
description instead, which scores with the dataset's text embedder; the
manifest names that embedder. Pattern-matching (structural)
detectors can't be exported this way - their second verification stage
has no ONNX equivalent - and region (patch) detectors export in a
whole-item-only scoring mode.

---

## Importing pre-trained detectors

Two ways to bring in existing work:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/import-detector.dark.webp" />
  <img src="assets/import-detector.light.webp" alt="The Load-sort detector picker: choose a saved detector to score a fresh dataset" width="720" />
</picture>

- **Labels** - the right panel's **Import Labels** button opens a list of
  import sources, each with its own small form, and adds the labels it reads
  to your vote piles. The detector card's **Import Labels** overflow item uses
  the same sources but adds the labels to that detector directly, whether or not it
  is open. Useful for continuing labelling across sessions or merging work
  from multiple labellers; see [Add labels you already have](howto/import-labels.md).
  New Detector's **Trained** tab makes a new detector from a file of labels
  exported from VTSearch.
- **Detectors** - the **Load** sort mode's **Sort by Detector** option
  lists the saved detectors on the Dashboard, so you can rank a fresh
  dataset by one without retraining; [Tune](#tuning-a-detector) and **Find**
  run one over a whole dataset. To bring in a detector from another
  VTSearch, see [Move a detector to another VTSearch](howto/move-a-detector.md).

---

## Achievements

VTSearch has an optional light gamification layer. When **Enable
achievements** is on (Settings → General; it is on unless you turn it off), a **trophy button** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-achievements.dark.webp" /><img src="assets/icon-achievements.light.webp" alt="The Achievements (trophy) button" height="24" /></picture>
appears in the top bar; click it to open the **Achievements** panel, which lists the
achievements and your tier progress on each.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/achievements.dark.webp" />
  <img src="assets/achievements.light.webp" alt="The Achievements panel: total score and tiered milestones (Bronze/Silver/Gold/Platinum) with progress to the next tier" width="720" />
</picture>

### Tiers and the Total Score

Each achievement counts one thing, and has four **tiers**: **Bronze**,
**Silver**, **Gold** and **Platinum**, each reached when the count gets to
that tier's threshold. Until it reaches Bronze an achievement is **Locked**,
and its badge is drawn dim inside a dashed ring. Each tier then adds to the
badge: a ring at Bronze, a second ring at Silver, laurels at Gold and
sparkles at Platinum. Under each achievement a bar shows the count so far
and how far it is to the next tier; hover a locked achievement's tier to see
what it takes to unlock it.

The **Total Score** at the top of the panel adds up a number of points for
each achievement: 1 at Bronze, 2 at Silver, 4 at Gold and 8 at Platinum. An
achievement scores for its highest tier only, so one at Gold is worth 4,
not 1 + 2 + 4.

### The achievements

<!-- BEGIN GENERATED: achievements -->
<!-- Generated by scripts/gates/gen-docs-inventories.py; do not edit by hand. Refresh with: python scripts/gates/gen-docs-inventories.py -->

| Achievement | What it counts | Bronze | Silver | Gold | Platinum |
|---|---|---|---|---|---|
| **Data: Set** | Load datasets you imported. Demos and synthetic don't count. | 1 | 10 | 100 | 1,000 |
| **Get Out the Vote** | Every Good or Bad you cast on a media item. | 100 | 1,000 | 10,000 | 100,000 |
| **Teacher's Pet** | Each detector you trained, counted on its first vote. | 2 | 20 | 200 | 2,000 |
| **Detector Collector** | Detectors built up from imported labels. | 1 | 10 | 100 | 1,000 |
| **Finders Keepers** | Media items scored by Tune, Find and AutoFind (GUI and CLI combined). | 2,000 | 20,000 | 200,000 | 2,000,000 |
| **Your Days are Numbered** | Distinct calendar days on which you cast at least one vote. | 2 | 20 | 200 | 2,000 |
| **Multi Media** | Distinct media types you've voted on (audio, image, text, video, document). | 2 | 3 | 4 | 5 |
| **Marathoner** | Longest run of consecutive votes with at most a 10-minute gap. | 200 | 400 | 600 | 1,000 |
| **Around the Clock** | Distinct hours of the day (0-23) in which you've cast at least one vote. | 6 | 12 | 20 | 24 |
| **Readme Reader** | Find the code phrase at the bottom of each documentation page and paste it in to claim credit. Four docs hide a phrase; Platinum is all four. | 1 | 2 | 3 | 4 |

<!-- END GENERATED: achievements -->

A few things the table leaves out:

- **What counts as a vote.** Every Good or Bad you cast counts, wherever you
  cast it, and so does switching an item from one to the other. Clearing a
  vote does not, and nor does casting the vote an item already has. The
  labels Find applies to its results are the detector's, not yours, so they
  do not count either. Votes applied in bulk (**Verified Good** / **Verified
  Bad** on a selection, filling from a sort, importing labels) count toward
  everything vote-driven except **Marathoner**, which counts only votes you
  click one at a time. A bulk vote neither adds to nor breaks your current
  run.
- **Marathoner** keeps your longest run, not your current one: a gap of more
  than ten minutes between two votes starts a new run, but the record stays.
- **Days and hours are your own.** **Your Days are Numbered** and **Around
  the Clock** count by the clock on your computer, not the server's, so a
  vote at 9pm counts toward 21:00 wherever the server is.
- **Teacher's Pet** counts a detector the first time you vote on it, so a
  detector you only ever ran from a typed description does not count.
- Three rows open with **Expand**. **Multi Media** ticks off the media types
  you have voted on, **Around the Clock** lights the hours you have voted in,
  and **Readme Reader** lists its docs, as below.

### Readme Reader

Four documentation pages end in a **code phrase**: this guide, the README,
the CLI reference and the HTTP API reference. Expand **Readme Reader** in the
panel to see which you have claimed and to open each page; then paste a
page's phrase into the **Paste a code phrase** box and click **Submit**. Case
and extra spaces don't matter. The footer line of this guide is one such
phrase.

### Unlocks

When something you do takes an achievement to a new tier, two things
happen:

- A **toast** pops up in the corner, naming the tier and the achievement
  ("Bronze: Get Out the Vote"), with a **View** button that opens the panel.
  It shows once: reloading the page or restarting the app does not bring it
  back.
- A **dot** lights on the trophy button. It stays lit, across reloads and
  restarts, until you open the panel, so a toast you missed is not a
  milestone you missed.

### Where your progress lives

Achievements are tracked per user and saved with your settings, so they carry
over between sessions, and if your settings sync to a settings source, your
achievements sync with them.

Turning **Enable achievements** off zeros all counters and tier progress, and
hides the trophy button and unlock pop-ups, until you turn it back on. Turning
it back on starts every count again from zero.

---

## Tips and shortcuts

- **Top-bar dataset/detector pulldowns.** The pulldowns in the top bar
  let you switch the active dataset or detector without going back to the
  Dashboard, and offer an "Add New" shortcut to create one.
- **Keyboard shortcuts and the in-app guide.** Press **`?`** any time, or
  click the **?** <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-help.dark.webp" /><img src="assets/icon-help.light.webp" alt="The Help (?) button" height="24" /></picture> at the top right, to open the help sheet. It has two tabs: a **Keyboard shortcuts**
  reference and a **User guide** that renders this document inside the
  app (matching your theme). If whoever runs your server has written docs of
  their own (for the plugins they added, say), they are listed at the bottom
  under **Docs for this server**, and each opens in a new tab.
- **Step back and forward through the queue.** `→` and `←` cast the
  vote; `↓` and `↑` move you around it without casting one. **`↓`**
  returns you to the item you just voted on - press it again to step
  further back through the ones before it - so you can take a second
  look or change the vote with `→` / `←`. **`↑`** is the way out
  again: it puts you back on the item you were looking at when you
  first pressed `↓`, so `↓` then `↑` returns you to where you were.
  If you have moved on since - cast a vote, or picked another item -
  `↑` instead drops you on the next unlabeled item, wherever the
  current selection strategy says that is. Because the arrows carry this, **volume moved to
  `Shift`+`↑` / `Shift`+`↓`**.
- **Double-click the image to zoom in.** In Train / Tune, a double-click
  on the image zooms in on the spot you clicked - the quick way to check a
  detail before voting without leaving the keyboard rhythm. Double-click
  again to go deeper; the viewer stops at 5x, and a double-click there
  returns you to the fitted view. Any rotation you set is kept. While the
  **Marquee** toggle is on (or `Shift` is held) the gesture belongs to the
  region draw instead, so it does not zoom.
- **Right-click a media item** for a context menu: **Sort by similarity
  to this**, **Crop, then sort by similarity…**, **Use as detector seed**,
  **Crop, then use as detector seed…**, and, on faces cut from photos,
  **Show in photo**. The crop options, on audio and images only, open the
  **crop modal**, where you trim an image region or audio span before using
  the item as a sort example or detector seed.
- **The Autopilot resort prompt.** While Autopilot is looking for
  positives by sorting on an example, VTSearch periodically stops to say
  how that sort is going (**Update Sort Example?**): one line of
  read-only fields gives how many items you have labelled with it
  (**Clicked**), how many were positive (**Positives**) and the sort
  itself (**Sort**), and Toasty, below the dialog, says the sort isn't
  finding many and what you can do about it. On the left,
  **Continue** (under **Keep clicking:**) carries on with the same sort
  for a set number of labels (the interval grows each time you keep
  it); on the right, **Supply a different sort:** swaps in a new
  example. A new example
  can be typed as text, uploaded from your computer (**Upload File…**), or
  picked with **Browse Media…**, which offers the same single-item sources
  as the New Detector modal - a path on the server, a URL, a file inside a
  demo dataset, or whatever a plugin adds (see
  [Creating a detector](#creating-a-detector) and
  [Get Autopilot unstuck](howto/unstick-autopilot.md)).
- **Drag-and-drop upload.** The New Detector modal's media-example field
  is a drop zone - drag a file from your computer onto it instead of
  clicking to browse.
- **Login-gated deployments.** Some servers ask for your name on first
  load before you can start.
- **Offline banner.** If the app can't reach the server, a banner reads
  "Can't reach the server. Background updates are paused." with a
  **Retry** button, and Toasty over it (see [Toasty's hints](#toastys-hints)).
- **Toasts.** Transient confirmations and errors appear as toast
  notifications in the corner.

---

*Readme Reader code phrase:* `label like nobody's watching`
