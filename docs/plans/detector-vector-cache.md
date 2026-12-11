# Detector Load: a persisted label-vector cache

**What this is:** the design for making a detector start fast by caching its
labels' vectors on disk, with the same age-off datasets have. Scoped from
#5760. Each slice is its own issue (pointers under [Slices](#slices)); this file
carries the shape and the reasons.

## Background: where a detector's start-up time goes

A detector's labelset is origin-keyed, so before it can train a head every label
needs a vector in the space it will score in. `populate_label_embeddings`
(`vtscore/detectors/labelset_embeddings.py`) finds one per element, cheapest
first:

1. the context's in-memory caches (`DetectorContext.label_embeddings` and the
   region caches beside it);
2. the dataset being scored, when the element resolves to one of its medias (no
   I/O);
3. otherwise the **origin path**: resolve the element's file through its
   importer and run the embedder on it. On a patch detector that is two
   resolutions and two forward passes per label, one for the training vector and
   one for the score-row stack that calibration and Bad flooding read. A
   structural detector also resolves the file for its local features
   (`vtscore/detectors/labelset_structural.py`).

Step 3 is what takes minutes. A few dozen labels, each needing an importer fetch
and one or two forward passes, run one after another. Three things make it
happen again and again:

- **Nothing survives an Unload or a restart.** The step-1 caches are in memory
  only, under the "No Persisted Vectors or MLPs" rule, so the first Load after a
  restart always starts at step 3.
- **Step 2 sees one dataset.** A detector's labels usually come from the dataset
  it was trained on (the registry entry's `trained_on`), and that dataset's
  pickle already holds their vectors. Running the detector on any *other*
  dataset still sends every label to step 3, even when the training dataset is
  loaded in the same process.
- **Find, AutoFind and export start cold every time.** Find scores through a
  throwaway `DetectorContext` (`_cold_detector_context` in
  `vtsearch/routes/detectors/find.py`), and AutoFind and portable export train a
  never-loaded detector on another one (`vtscore/detectors/model_loading.py`).
  A label resolved in the last run is resolved again in this one. The CLI's
  autodetect builds its own context per run too.

Datasets never pay this cost, because their vectors live in the pickle. The
server's age-off (`dataset_max_age_days`; see [`SETTINGS.md`](../SETTINGS.md))
limits how long the pickle lives: a dataset is stamped `expires_at` when it is
created, and once that date passes the dataset is unregistered, pickle and
sidecars included.

[`scalability.md`](scalability.md) § S11 complements this plan. S11 makes step 3
faster (parallel, deduplicated resolution); this plan makes step 3 rare.

## Decisions (made with the owner, 2026-12-11)

- **Age-off removes the cached vectors, never the detector.** A detector's
  labels are the user's work and hold no vectors. Datasets age off to limit how
  long vectors sit on disk, and dropping the cache meets that goal. After
  age-off, the next Load re-embeds and starts a fresh cache.
- **The rule gets a second, narrow exception.** "No Persisted Vectors or MLPs"
  will allow label vectors to be written beside a detector, under the conditions
  in [What the exception allows](#what-the-exception-allows). Trained heads,
  thresholds and calibration stay in memory: training on a few dozen cached
  vectors is quick, so persisting a head would gain little.
- **One age-off setting.** The cache ages off on the server's existing
  `dataset_max_age_days` (flag `--dataset-max-age-days`, env
  `VTSEARCH_DATASET_MAX_AGE_DAYS`). There is no detector-specific setting. Unset
  still means never.
- **An embedder mismatch re-embeds, as it does today.** A detector may meet a
  dataset whose embedder of the detector's type differs from the one its vectors
  are in. It then re-embeds in the dataset's embedder; `maybe_start_label_reembed`
  (`vtscore/detectors/embedder_sync.py`) already does this in memory. Caches are
  kept per embedder, so switching back costs nothing, and each cache ages off on
  its own date.

## The design

### What the exception allows

The CLAUDE.md rule gains a second exception, worded like the test for the
dataset-pickle derived caches. A detector's label-vector cache qualifies only
while all of these hold:

- **It is a pure function of the labelset.** Each entry is what resolving one
  labelset element in one named embedder produced, and nothing else: no head,
  no threshold, no vector of a media that is not a label.
- **It is validated on read.** An entry is used only when its element id,
  embedder name and vector dimension match the live ones and its age-off date
  has not passed. Any other entry is deleted and resolved again.
- **It is deleted with its detector.** Deleting a detector deletes its cache,
  and age-off deletes it on the server's schedule.
- **Losing it costs only time.** Everything that reads the cache can re-derive
  the same vectors from origins.
- **It never leaves the server.** Export, sharing, portable bundles and label
  sources carry origins only.

### What is cached

Entries are kept per detector, per concrete embedder and per labelset element.
The element key is `stable_element_id`, which does not include the label, so
flipping a label between Good and Bad keeps its entry. Each entry holds:

- the training vector `_resolve_uncached_embedding` produced, with the
  `region_box` that vector is final for;
- on a patch detector, the score-row stack `_resolve_score_rows` produced;
- on a structural detector, the local features `populate_label_local_features`
  produced.

Each is stored **exactly as computed**, dtype included. A cache hit must be
bit-identical to the resolution that filled it, so a warm Load trains the same
head as a cold Load. That leaves the eval default arm untouched (see "The Eval
Default Arm IS the App" in `CLAUDE.md`): the cache changes when a vector is
computed, never what it is.

The score-row stack takes most of the space. A DINOv3 patch label is 197 rows of
768 dimensions: about 300 KB at float16, or 600 KB at float32. A 50-label patch
detector therefore needs 15 to 30 MB; a 50-label SigLIP detector needs under 1 MB.

### Where it lives

The cache lives under `data/detectors/`, in a directory keyed first by the
registry's detector id and then by the embedder name. It is never keyed by the
name slug the labelset file uses, so renaming a detector moves nothing. The
file format is the implementer's choice, within these limits:

- one file per element, so a new label is a small write rather than a rewrite
  of the whole cache, plus a small per-embedder manifest holding `created_at`,
  `expires_at` and the vector dimension;
- numpy arrays loaded with `allow_pickle=False`, and no pickle anywhere in the
  cache;
- atomic writes, under the same cross-process `file_lock` discipline the
  detector registry uses.

### When it is read and written

- **Read** after the in-memory caches and the dataset being scored, and before
  the origin path. Steps 1 and 2 stay first because they cost no I/O.
- **Written** whenever step 2 or step 3 produces a vector. Writing the step-2
  vectors is what turns "the vectors are right there in the training dataset"
  into a saving. A label is cached the first time a labelset pass (a Load, a
  learned sort, a Find) resolves it in any dataset. After that, scoring another
  dataset never sends it down the origin path.
- **Pruned** at the end of each full pass: entries whose element is no longer in
  the labelset are deleted.

The cache is found by the **registry detector id, passed in explicitly**, not
read off `DetectorContext.detector_id`. The throwaway contexts in Find, AutoFind
and export leave that id empty on purpose, so `record_detector_embedder` cannot
write a foreign embedder into the registry. The CLI names its contexts after the
detector rather than giving them a registry id. Code that has no registry id,
the eval harness included, gets no cache and behaves exactly as it does today.

### Age-off

- `expires_at` is stamped when an embedder's cache is first written: the current
  time plus the effective `dataset_max_age_days`, or never when that is unset.
  Later writes and reads do not extend it, just as a dataset's date is fixed at
  creation.
- Expired caches are swept lazily, as datasets are. A read deletes an expired
  cache and treats it as a miss, and `GET /api/detectors/registry` sweeps
  expired caches the way `GET /api/datasets/registry` sweeps expired datasets.
- The registry entry carries a summary (per embedder: `expires_at` and the entry
  count), so the dashboard can show the cache without reading it.

### On the dashboard

The detector table's existing Load button stays the only way in. What changes is
its cost: with a warm cache, the "Embedding labels…" step reads vectors instead
of computing them. The table gains an **Age-Off** column, shown under the same
condition as the dataset table's (`serverSetsAgeOff`). It shows the date the
detector's cached vectors age off, "Never" when the server has no age-off, and
"—" when nothing is cached yet. Its tooltip says the detector itself stays.

Each detector is then in one of three states:

- **Cold:** nothing is cached, so Load embeds.
- **Warm:** vectors are cached on disk but not in memory, so Load reads them.
- **Loaded:** the detector is in memory (today's `detector_loaded`).

## Slices

Each slice is its own issue. The borrow slice depends on nothing else and can
land first. The cache store must land before the wiring and dashboard slices.

<!-- item-sep -->

- [ ] #5761 — Borrow detector label vectors from every loaded dataset

<!-- item-sep -->

- [ ] #5762 — Detector label-vector cache store, and its No-Persisted-Vectors exception

<!-- item-sep -->

- [ ] #5763 — Read and write the label-vector cache wherever labels are resolved

<!-- item-sep -->

- [ ] #5764 — Detector Age-Off: expired-cache cleanup, API fields, dashboard column

<!-- item-sep -->

## Non-goals

- **Persisting heads, thresholds or calibration.** See the decisions above.
- **One vector store shared by all detectors.** Two detectors that label the same
  media each cache it. Deduplicate only if disk use ever becomes a problem.
- **Reading vectors from an unloaded dataset's pickle.** Finding a few dozen
  vectors in a `trained_on` dataset that is not in memory means unpickling the
  whole dataset, which costs more than embedding them.
- **A detector-specific age-off setting**, or an age-off that renews on use.
- **Embedding freshness checks** beyond the dimension check. Datasets have the
  same non-goal (see
  [ARCHITECTURE.md](../ARCHITECTURE.md#three-role-slots-per-dataset)).
