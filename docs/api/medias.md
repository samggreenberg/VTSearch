# Medias & Sorting

[← Back to API index](../API.md)

> Media, vote, and sort endpoints are scoped to the active dataset/detector via
> the [`X-Dataset-Id` / `X-Detector-Id` context headers](../API.md#context-headers-x-dataset-id--x-detector-id).
> Vote- and label-mutating routes **require** them (400 otherwise).
>
> This page covers purpose and non-obvious semantics. Exact request and
> response fields are in the [OpenAPI spec](../API.md#machine-readable-schema)
> (`frontend/openapi.json`).

---

## Medias

### List media IDs

```
GET /api/medias/ids
```

→ Lightweight JSON array of stubs, one per media in the loaded dataset.
Every stub carries `id` and `media_type`; `embedder` (and the plural
`embedders` array, when a media was embedded by more than one embedder, e.g.
a semantic + region-patch pair) is included when present.  Display-worthy
metadata (`filename`, `md5`, `custom_metadata`,
`origin_name`, `description`, `clip_*`) is fetched on demand for the IDs
the client actually needs via [Batch fetch](#batch-fetch-metadata); this
keeps the listing payload bounded even for datasets with tens of
thousands of items.

### List the example picker's items

```
GET /api/medias/picker?q=<words>
X-Dataset-Id: <dataset id>
```

→ `{ "ids": [...], "total": N, "order": "similarity" | "dataset" }`: the ids
New Detector's **Pick from Dataset** grid lists, in the order it lists them.
They come in `similarity` order, look-alikes side by side, when the dataset has
one: its ids sorted by a 1-D UMAP of their embeddings, kept in its container
(see [Similarity order](#similarity-order)). A Face dataset's is fit when the
dataset is built (or here, once, for a dataset built before that); any other
dataset has one once its Browse layout has been built, and lists in `dataset`
(import) order until then. `q` keeps only the items whose
`filename` or `origin_name` holds every whitespace-separated word of it,
ignoring case; a face's name starts with the photo it was cropped from, so a
photo's name finds its faces. `total` counts the dataset's items, matching or
not. Answers 400 without a dataset header. Names and thumbnails come from
[Batch fetch](#batch-fetch-metadata) and the [thumbnail](#thumbnail) route.

### Similarity order

```
POST /api/medias/similarity-order
X-Dataset-Id: <dataset id>
Content-Type: application/json

{ "ids": [12, 7, 40] }
```

→ `{ "status": "ready", "ids": [...], "method": "umap" | "pca" | "trivial" }`:
the asked ids in the dataset's similarity order, look-alikes side by side (the
Find Results list's **Similarity** sort). Ids the dataset lacks are dropped.
The order is a 1-D UMAP of the whole dataset's embeddings, fit together with
its 2-D [Browse layout](datasets.md#vtsbrowse-projection) and kept in its container, so a dataset
that has been browsed answers at once.

One that has not answers `{ "status": "building", "job_id": ..., ... }`, with
the progress fields of [`GET /api/projection/meta`](datasets.md#vtsbrowse-projection), while the
fit runs: the full Browse layout with the order, or, for a layout built before
the order came with it, the order alone. Ask again until it is `ready`. A fit
that failed answers `{ "status": "error", "error": ... }` once; the next ask
starts over. A Face dataset's order is fit at build, or synchronously on its
first ask. Answers 400 without a dataset header and 409 when the dataset has no
embeddings to order.

### Batch fetch metadata

```
POST /api/medias/batch
Content-Type: application/json

{ "ids": [0, 1, 2] }
```

→ JSON array of full metadata objects for the requested IDs (unknown IDs
are silently omitted). Every item carries `id`, `media_type`, `filename`,
`md5` and `custom_metadata`; the optional keys appear only when present.
On byte-sliced audio clips `clip_start` / `clip_end` are left out (the served
WAV is already the clip, so the absolute offsets would seek past its end);
they still reach the UI as `custom_metadata` provenance.

`has_original: true` marks an item a
[MediaCleaner](../EXTENDING-media.md#adding-a-media-cleaner) rewrote at load
time, whose pre-clean payload was kept alongside the canonical (cleaned) one.
Those items accept `?variant=original` on every payload route below, and the
detail viewer offers a Clean/Original toggle. The key is absent otherwise.

`face_landmarks` is a face crop's five landmarks, as `[[x, y], ...]` fractions
of the crop as served: left eye, right eye, nose tip, left mouth corner, right
mouth corner, where left is the image's left. They are measured after the
crop's `align` turn, so `[0, 0]` is the top-left corner of the image the
`/image` route returns. A point may lie outside `[0, 1]` when the face runs
past the crop's edge. The key is absent on anything that is not a face, on a
face whose detection gave no landmarks, and on a Face dataset imported before
they were kept (re-import it to get them).

`face_hard_view` is a face's verdict from the Face Quality its converter
stamped: `true` for a hard view (turned, covered or small), which is harder to
compare and to search from, `false` otherwise. The Face compare layout's
checklist says so when either face is one. The key is absent on anything that
is not a face, and on a face with no stamped quality or from an embedding space
with no hard-view cut.

The `custom_metadata` dict is the media type's display fields — e.g.
`duration`/`frequency` for audio, `width`/`height` for images, `word_count`
for text — with any importer-supplied `custom_metadata` layered on top.

It also carries up to four curated **provenance** lines distilled from the
media's `origin.params` (and, for `Source Box`, its top-level `source_box`):

| Field | Present on | Example |
|-------|-----------|---------|
| `Source` | Converter / clipper output | `/data/videos/movie.mp4` |
| `Source Box` | Converter output that recorded where it sat in its source (every `image2face` crop) | `0.120,0.300,0.250,0.480` |
| `Derived Via` | Converter / clipper output | `Video → Images (n_clips=2)` |
| `Imported Via` | Any media whose origin names an importer | `Manifest (paths_file=/data/list.txt)` |

`Source` is the original file the item came from — the video an extracted
frame was cut from, the recording an audio clip was sliced out of.  A plainly
imported file gets neither `Source` nor `Derived Via`; it is its own source.

Each is one line rather than a key-per-`origin.params`-entry, because a
dataset-level import knob (`size=60`) is not a fact about one item and reads
wrong in a per-item grid.  The machine-only replay recipe
(`converter_content_hash`, `converter_out_index`, `clipper_chain`,
`converter_param_*`, …) is folded into these lines rather than listed raw.
The enriched label export (`GET /api/labels/export?enrich=true`) does
flatten the *full* `origin.params` key-by-key — an export is a machine-facing
artifact with opt-in columns, where the raw recipe is the point.

### Resolve a derived item's source

```
GET /api/medias/{media_id}/source
X-Dataset-Id: <the face dataset's id>
```

→ the item a converter output was made from, as a media item of its
**sibling dataset**: the dataset the same multi-dataset import produced for
the converter's source type (they share an `import_group`; see
[List registered datasets](datasets.md#list-registered-datasets)).  A face
crop's photo is in the "– Image" sibling; a video frame's video in the
"– Video" one.

```json
{ "dataset_id": "9f2c…", "media_id": 412, "box": [0.12, 0.30, 0.25, 0.48] }
```

`box` is the item's `source_box`, where it sat in its source as a normalised
`[x0, y0, x1, y1]`, or `null` when its converter records none.  The source
file itself is usually gone (an archive's extract dir, an upload's staging
dir), which is why the source is found as an item: the output's
`origin.params.source_file` names the sibling item's `origin_name`, and
`source_path` settles a name two items share.

| Status | `error_code` | When |
|--------|--------------|------|
| 404 | — | No media with that id in the requesting dataset |
| 404 | `not_derived` | The item is no converter output |
| 404 | `no_source_dataset` | Its dataset has no import group, or no dataset of the group *that you can read* holds the source type |
| 404 | `source_not_found` | The sibling is loaded but no item in it matches |
| 409 | `source_not_loaded` | The sibling is registered but not loaded; `dataset_id` names it — load it with `POST /api/datasets/registry/{dataset_id}/load` and ask again |

A rendered document page has no source item: its source category is the
Document dataset it sits in.  A sibling you cannot read is reported exactly
as no sibling, so the reply says nothing about it.

```
POST /api/medias/source-batch
X-Dataset-Id: <the face dataset's id>
Content-Type: application/json

{ "ids": [3, 7, 11] }
```

→ the batch form, for a whole results page in one round trip: a JSON array
with one entry per id that resolved, in request order, each the triple above
plus the requested `id`:

```json
[{ "id": 3, "dataset_id": "9f2c…", "media_id": 412, "box": [0.12, 0.30, 0.25, 0.48] }]
```

Ids that do not resolve (unknown, not derived, no sibling, no match) are
omitted, as `POST /api/medias/batch` omits unknown ids.  If any id needs a
sibling that is not loaded, the whole request is the 409 above.

### Payload variants (`?variant=original`)

Every per-media payload route below — `/audio`, `/video`, `/image`,
`/thumbnail`, `/text`, `/paragraph`, `/media` — accepts an optional
`variant` query:

| `variant` | Serves |
|-----------|--------|
| omitted / `""` | The **canonical** payload: the cleaned bytes that were actually hashed, embedded, and scored. |
| `original` | The pre-clean payload of an item a cleaner rewrote at load time. |

`?variant=original` on an item with no snapshot (`has_original` absent) falls
back to the canonical payload rather than 404ing, so a stale link still shows
the item. Any other value is rejected with `422`.

Derived metadata is recomputed from what is actually served rather than reused
from the canonical item: the `original` variant regenerates the thumbnail
(the stored one describes the cleaned bytes), recounts `word_count` /
`character_count` for text, and hashes the served bytes for its `ETag`.

### Stream audio

```
GET /api/medias/{media_id}/audio
```

→ `audio/wav` binary stream, with an `ETag`. An item stored as an archive
member streams that member with `Range` support instead, typed by its
container (e.g. `audio/aac`, `audio/mp4`).
404 if media not found.

### Stream video

```
GET /api/medias/{media_id}/video
```

→ Video binary stream (`video/mp4`, `video/webm`, or `video/ogg` based on
filename extension). Non-browser-playable formats are transcoded to MP4.
400 if not a video. 404 if not found. 415 if transcoding is needed but neither
ffmpeg nor OpenCV is available.

### Stream image

```
GET /api/medias/{media_id}/image
```

→ Image binary stream (`image/jpeg`, `image/png`, `image/gif`, `image/webp`, or
`image/bmp` based on filename extension).
A source in a format browsers cannot draw (TIFF, Netpbm, JPEG 2000, …) is
served instead as a lossless `image/png` of the same pixels, upright and
within the usual decode budget; bytes the server cannot decode either are
served as they are.
For a non-image media type the route delegates to that type's
`image_response` hook, so audio serves its waveform PNG, video its
mid-frame, and a PDF document its first page.
Cached like `/thumbnail`: an `ETag` over the bytes served (for audio and
video, the picture rather than the media's own bytes), a `304` on a matching
`If-None-Match`, and `private, max-age=86400`. So the Browse map's largest
cells, which paint from this route, come from the browser cache on a revisit,
and the reviewers' prefetch warms the next items by fetching these URLs.
400 if the media is not an image and its `image_response` hook yielded
nothing. 404 if not found.

### Get text content

```
GET /api/medias/{media_id}/paragraph
GET /api/medias/{media_id}/text
```

Both paths serve the same handler. Returns the text content and statistics
for a text media item.

→ `{"content": "...", "word_count": 150, "character_count": 900}`
400 if not a text media. 404 if not found.

### Generic media endpoint

```
GET /api/medias/{media_id}/media
```

Delegates to the registered media type's handler. Works for all media types.
400 for unsupported type. 404 if not found.

### Vote on a media

```
POST /api/medias/{media_id}/vote
```

**Body:** `{"target": "good"}`, `{"target": "bad"}`, or `{"target": "none"}`

**Absolute-target semantics**, not toggle semantics: `target` is the state the
media should be in *after* the call, so un-voting is an explicit
`{"target": "none"}` rather than a repeated vote in the same direction.

The call is **idempotent**: sending the state the media is already in is a
no-op — it does not append to the label history, does not credit achievements,
and returns the existing click-time, so two stale-view tabs clicking the same
media cannot flip it back and forth or inflate the achievement counters.

**Optional `region_box`** (`"good"` targets only): a 4-float array
`[x0, y0, x1, y1]` in normalised image coordinates (`0..1`,
pre-rotation) that annotates *which region of the image* the user
is voting good on. Persisted alongside the vote and consumed by
region-aware head training (on a patch dataset the vote trains on the raw
patch nearest the box; see [learned sort](#learned-sort)). The box is dropped when the vote is removed
(`target: "none"`) or switched good → bad; sending one with a
`"bad"` or `"none"` target is rejected.

```json
{"target": "good", "region_box": [0.2, 0.3, 0.55, 0.7]}
```

**Optional `provenance`**: how the item came to be in front of the user.
Recorded per vote, read by nothing — the recording exists because the
surfacing context is *not re-derivable later*: the ranking is client-side
state and the model behind the score is overwritten by the next retrain, so a
vote not annotated at click time is annotated never. It is stored in the
element's labelset `metadata` under `"vt:provenance"` and round-trips through
label export/import, except `rank_at_vote` and `score_at_vote`: they were
measured by this server's embedder and head, so the detector keeps them and a
labelset export (an exporter or a labelset-source push) leaves them behind.
`GET /api/labels/export`, the server's own read of the detector's labels that
the Export window sends on to an exporter, still shows them.

Six optional fields, four of them independent categorical axes rather than one
fused enum (the bias this recording exists to measure tracks *how the item was
drawn*, not *who was driving*, and the two come apart — a user can pick the
`hard` select mode by hand and get autopilot's exact margin-sampled draw):

| Field | Values | Meaning |
|-------|--------|---------|
| `flow` | `autopilot`, `list_review`, `find_verify`, `labelset_review`, `seed_example`, `import`, `bulk`, `undo`, `check`, `test`, `unknown` | Which UI flow drove the vote (`check` is a spot-check pick, `test` a Tune test pick that never trains). |
| `phase` | `good`, `bad`, `more`, `hard`, `new` | Autopilot phase; ignored unless `flow` is `autopilot`. |
| `select_mode` | `top`, `hard`, `new` | How the item was drawn off the ranking. |
| `sort_kind` | `learned`, `text`, `load` | Which ranking the user was looking at. |
| `rank_at_vote` | integer ≥ 0 | The item's position in that ranking. |
| `score_at_vote` | float | The item's model score when it was surfaced. |

Recorded **only when the call actually changes the vote state**, so an
idempotent re-send from a stale tab cannot overwrite what the original click
recorded. An unrecognised *value* for any of these fields is rejected (422); a
payload carrying nothing beyond `{"flow": "unknown"}` is dropped rather than
stored.

```json
{"target": "good", "provenance": {"flow": "autopilot", "phase": "hard",
                                  "select_mode": "hard", "sort_kind": "learned",
                                  "rank_at_vote": 12, "score_at_vote": 0.44}}
```

→
```json
{"ok": true, "state": "good", "click_time": 17}
```

`state` is the media's vote state after the call (`"good"` / `"bad"` /
`"none"`), so a client can reconcile its optimistic view without a follow-up
`GET /api/votes`. `click_time` is the click-time ordinal assigned to the new
label, and is `null` when the target was `"none"` or when the call was an
idempotent no-op.

Unknown body fields are silently dropped, so a client may attach advisory keys
(e.g. `confidence`, `note`) without failing schema validation.

| Status | Cause |
|--------|-------|
| `400` | `region_box` on a `"bad"` / `"none"` target; `region_box` outside `[0, 1]`, not a 4-element list, or non-numeric. |
| `404` | Media not found. |
| `422` | Missing `target`, a `target` outside `good` / `bad` / `none`, or an unrecognised `provenance` value (marshmallow validation envelope). |
| `500` | The vote was applied in memory but the detector labelset could not be persisted. |

### Bulk vote

```
POST /api/medias/vote-bulk
```

**Body:** `{"ids": [1, 2, 3], "target": "good"}`, plus an optional
`provenance` block (same shape as the per-media vote) applied to every id in
the batch. It defaults to `{"flow": "bulk"}` when omitted.

Applies one absolute vote `target` (`"good"` / `"bad"` / `"none"`) to many
medias in a single request, with the same idempotent semantics as the
per-media vote (including Find-mode verification: a good/bad target marks the
item verified). The detector labelset is persisted once rather than per id.
Bulk votes are image-level (no region boxes). Powers the Browser's "Verified
Good" / "Verified Bad" actions. Unlike a hand-click, a bulk vote does not build
the Marathoner streak.

→ `{"ok": true, "changed": 2, "missing": [3]}` — `changed` counts only ids
whose state actually moved (idempotent re-applies don't count); ids not in the
loaded dataset are reported in `missing`.
400 if no ids supplied; 422 on an unrecognised `provenance` value.

### Blurred items

```
GET /api/medias/blurred
X-Dataset-Id: <dataset id>
```

→ `{"ids": [4, 17, 230]}`: the ascending ids of the dataset's items that show
blurred. An item's **effective** blur state is its override when someone set
one with [Set an item's blur](#set-an-items-blur), else whether any of the
server's [`blur_rules`](../SETTINGS.md#server-tier--datasettingsjson) matches its raw ingest metadata
(`custom_metadata`). Only overrides are stored, so changing the rules
re-decides every item nobody has overruled, at once, and leaves the overruled
ones alone.

One compact list for the whole dataset, because most places an image is drawn
hold a bare id and no metadata. The set is cached on the dataset and recomputed
only when its items, its overrides or the rules change, so polling it is cheap.
The state applies to every media type; it is the client that decides what a
blurred item looks like.

| Status | When |
|---|---|
| `400` | No dataset header. |
| `403` | The current user may not read the dataset (checked before anything else, so the answer says nothing about it). |
| `409` | The dataset is not loaded (404 when the id names no dataset at all). |

### Set an item's blur

```
PUT /api/medias/{media_id}/blur
X-Dataset-Id: <dataset id>
Content-Type: application/json

{ "blurred": true }
```

→ `{"ok": true, "id": 12, "blurred": true}`. The Blur / Unblur button: records
`blurred` as the item's override, which wins over the `blur_rules` from then
on in either direction, so it corrects a wrong "sensitive" ruling and a missed
one with the same write. Sending the state the item already has is a no-op.

There is **one state per dataset**, shared by everyone who can read it; a
detector has no part in it. It persists in a `<stem>.blur.json` sidecar beside
the dataset's container (`{"<media_id>": true|false}`), written atomically
about half a second after the click so a burst of clicks lands as one write,
and deleted with the dataset. Reopening the dataset, or restarting the server,
keeps every override.

| Status | When |
|---|---|
| `400` | No dataset header. |
| `403` | The current user may not read the dataset. |
| `404` | The id names no item of the dataset. |
| `409` | The dataset is not loaded. |
| `422` | `blurred` is missing, `null` or not a boolean. |

### Thumbnail

```
GET /api/medias/{media_id}/thumbnail
```

**Query (optional):** `region=x0,y0,x1,y1` (normalised fractions in `[0, 1]`)
crops the thumbnail to a sub-region (used so the Good pile shows a
region-voted item's crop rather than the whole frame).

Streams a downscaled thumbnail bounded to a fixed longest-side length, the
same regardless of zoom level (an `ETag` lets the browser reuse it across
scrolls/zoom). Grid and list tiles use this instead of `/image` so a gallery
of high-resolution items doesn't decode every full-size bitmap at once.
400 if the media is not an image and its `image_response` hook yielded
nothing. 404 if
not found or bytes unavailable.

### Thumbnails in a batch

```
GET /api/medias/thumbnails?ids=3,17,42
```

The whole-frame thumbnails of up to 256 media in one response, each exactly
what [`/thumbnail`](#thumbnail) serves for that id. The Browse map asks for its
missing thumbnails here, sorted and 32 at a time, rather than one request per
bin: over HTTP/1.1 a browser runs only about six requests at a time per host,
so on a remote server per-thumbnail requests spent most of the wait on round
trips. Cached like `/thumbnail` (`ETag`, `private, max-age=86400`), so the
same view's batches come from the browser cache on a revisit.

The body is `application/octet-stream`, one entry per requested id in request
order:

| Field | Size | Content |
|---|---|---|
| length | 4 bytes, big-endian | byte length of the image, `0` when the id has no thumbnail |
| mimetype length | 1 byte | `0` when the id has no thumbnail |
| mimetype | as given | ASCII, e.g. `image/jpeg` |
| image | `length` bytes | the thumbnail |

An id that is not loaded, or whose media type has no picture, is an empty
entry rather than an error, so one missing picture never fails the batch.
422 on a malformed `ids` or more than 256 of them.

---

## Sorting

### Sort response shape (windowing)

The sorts that rank the whole dataset — [text sort](#text-sort),
[learned sort](#learned-sort), [example sort (upload)](#example-sort-upload)
and [label-file sort](#label-file-sort) — do **not** return a bare
`{results, threshold}` pair. They return a windowed envelope (the three
`example-sort-{by-id,server,origin}` routes return it too, but never window
it; see [example sort by id](#example-sort-by-loaded-media-id)):

| Field | Meaning |
|-------|---------|
| `results` | The transmitted ranking rows, **descending by score**. May be a *head window* of the full ranking (see below), not the whole thing. |
| `threshold` | The decision line (see [learned sort](#learned-sort) for `threshold` vs `acq_threshold`). |
| `acq_threshold` | The acquisition cut: the rank position Autopilot's Hard / New picks sample around. Set by the learned, text and example sorts; `null` on the label-file sort, where a client falls back to `threshold`. |
| `balance` | The [line state](labeling.md#the-line-state) of `threshold`; `null` on every sort but the learned sort. |
| `sort_token` | Opaque handle for [`GET /api/sort/page`](#sort-page), [`GET /api/sort/collapsed`](#sort-collapsed-to-photos) and, on a text or example sort, [`GET /api/sort/line`](#sort-line). Also the sort-generation token: a re-sort mints a new one. |
| `total` | Length of the **full** ranking — `>= results.length`. |
| `above_threshold` | Rows at or above `threshold` across the full ranking (not just the window). |
| `has_more_below` | `true` when `results` is a head window and more rows follow. |

**Windowing only engages on large sorts.** Below `SORT_WINDOW_THRESHOLD`
(20 000 rows, `vtscore/state/sort_results_cache.py`) the full ranking is
transmitted unchanged and `has_more_below` is `false`. At or above it the
response carries only the initial window — up to `SORT_WINDOW_HEAD` (500)
above-threshold rows plus `SORT_WINDOW_TAIL` (200) rows just past the
boundary — and the client pages the rest through `/api/sort/page`.

A client that ignores `has_more_below` therefore gets a **silently truncated
ranking** on datasets past 20 k items. Page until `has_more` is `false` (or
until `offset + results.length == total`) when you need the whole order.

The full ranking is held server-side in a process-global LRU cache of the 8
most recent sorts, holding at most 8 000 000 rows across them
(`SORT_CACHE_MAX_ROWS`). The newest sort always stays. On a dataset of up to a
million items all eight are kept; past that fewer are (four on two million
items, only the newest on eight million or more), so an older sort's token can
expire after fewer newer sorts. Nothing is persisted: it holds only the lightweight
`{id, score}` / `{id, similarity}` rows, never embeddings or model weights.

### Sort page

```
GET /api/sort/page?token=<sort_token>&offset=0&limit=200
```

Returns one window of a previously-computed ranking, so a client can scroll
deep into a large sort without receiving the whole list up front.

| Query | Default | Notes |
|-------|---------|-------|
| `token` | *(required)* | The `sort_token` from the sort response. |
| `offset` | `0` | Start index into the full ranking; `>= 0`. |
| `limit` | `200` | Window size, `1`–`2000`. |

→ `{results, offset, limit, total, threshold, has_more}`: the rows
`[offset, offset + limit)` of the full ranking. `threshold` is the line the
ranking now carries, which a [`GET /api/sort/line`](#sort-line) redraw updates.

404 when the token is unknown, has been evicted from the cache, or belongs to
a different dataset than the active `X-Dataset-Id` — in every case the client
should re-run the sort and start from the new token.

### Sort collapsed to photos

```
GET /api/sort/collapsed?token=<sort_token>&offset=0&limit=200
X-Dataset-Id: <the face dataset's id>
```

One window of a ranking of face crops **grouped by the photo each face was cut
from** (issue #4751): the server half of Train and Tune's **Collapse to photos**.
The photo is found as an item of the Image dataset the same multi-dataset
import produced, as [`GET /api/medias/{media_id}/source`](#resolve-a-derived-items-source)
finds it. Takes the `sort_token` of any sort, including
[`/api/find-label`](find.md#find-label-score--label-the-active-dataset)'s; the
query is as for [`/api/sort/page`](#sort-page), with `offset` / `limit` counting
rows of the grouped list.

→ `{results, offset, limit, total, face_total, has_more}`, each row
`{source_dataset_id, source_media_id, score, faces: [{media_id, score, box, vote}]}`.

- **A row is a photo**, scored as its best face; rows keep the order of their
  best faces. `faces` are every face of the ranking cut from that photo, best
  first, each with its `box` in the photo (normalised `[x0, y0, x1, y1]`, the
  face's `source_box`) and its `vote` under the active detector, read at
  request time. Votes stay on the faces: there is no vote on a photo.
- **A face whose photo cannot be named** (not a converter output, no Image
  dataset you can read, no matching photo) is a row of its own, with
  `source_dataset_id` / `source_media_id` `null`.
- **Every face is in exactly one row**, so the sort response's `total` and
  `above_threshold` are counts of faces; `face_total` here is the same number,
  and `total` counts rows.
- **Grouped before windowing.** The whole ranking is grouped once per token and
  kept with it in the sort cache, so a photo whose faces straddle a window edge
  is still one row, and paging never regroups.

404 as for the page route. **409** with `error_code: source_not_loaded` and
`dataset_id` when the Image dataset is registered but not loaded, as for
`/api/medias/{media_id}/source`: load it with
`POST /api/datasets/registry/{dataset_id}/load` and ask again. A 409 also answers a
window whose Image dataset was unloaded after the grouping was built.

### Sort line

```
GET /api/sort/line?token=<sort_token>
```

Redraws the display line of a text or example sort at the balance now set
(issue #4760), over the ranking the token names. The ranking does not depend on
the balance, but the line does: a typed query's is the count line at beta 1 or
below (#4603), an example sort's is the Goods' centroid's count line at every
balance (#4732), and a tiled structural example's rises at the precision end
(#4479). So after [`POST /api/balance`](labeling.md#get--set-the-balance) a client sends the token of
the text or example sort on screen, rather than re-running it:

→
```json
{"threshold": 0.4127, "above_threshold": 38, "total": 250000}
```

`threshold` is the line the sort would have drawn at this balance, drawn on the
scores it was first drawn on, so nothing is re-scored; `above_threshold`
counts the rows at or above it across the whole ranking. The acquisition cut
does not move with the balance, so it is not returned. A later
[`/api/sort/page`](#sort-page) reports the redrawn line.

404 when the token is unknown, evicted or another dataset's (as for the page
route), and when it names a sort whose line is not redrawn here: a learned
sort's line moves with its detector through `POST /api/balance` and a re-sort,
and a label-file sort's takes no balance.

### Text sort

```
POST /api/sort
```

**Body:** `{"text": "dog barking"}`

Embeds the text query with the dataset's text embedder, then sorts all
medias by cosine similarity, and draws two lines over the ranking
(issue #4136). `threshold` is the **display** line the green region ends
at, drawn at the balance now set: at a balance of 1 or below it is the
**count line** (#4603), which keeps a balance-scaled multiple of the
estimated number of matches; above 1 (or with fewer than 50 media) it is
the guarded rule of #3826 (the mixture midpoint only when the two fitted
components are separated, else the bulk's median + 3 robust sigmas). The
`VTSEARCH_TEXT_SORT_CUT=gmm_midpoint` environment variable restores the plain
midpoint at every balance. `acq_threshold`, the **acquisition** cut
Autopilot's Bad phase samples around, is always the mixture midpoint and does
not move with the balance. The split exists because the display line is the
better thing to paint and the worse place to sample negatives (see
[`docs/ML.md`](../ML.md#threshold-calibration)).

→ A [windowed sort response](#sort-response-shape-windowing) whose rows are
`{"id", "similarity"}`, with both `threshold` and `acq_threshold` set.

When the dataset's embedder is patch-region-aware (e.g.
`dinov3_patch`), each result additionally carries
`"best_region": [x0, y0, x1, y1]`: the normalised box of the
region whose vector matched best against the query, used by the
gallery card to draw a faint outline. Boxes that cover the full
image (the single-vector fallback `[0, 0, 1, 1]`) are suppressed by
the frontend.

400 when `text` is blank, no medias are loaded, or the dataset binds no
text-capable embedder.

### Text sort progress (SSE)

Text-sort progress streams on the `sort` channel of
[`/api/events`](events.md), as a progress object whose `status` is `"idle"`
or `"sorting"`.

### Learned sort

```
POST /api/learned-sort
```

Trains the detector head on the current good/bad votes and scores all medias. Requires at
least one good and one bad vote.

**Asynchronous by default.** Training is GIL-bound, so the endpoint hands the
work to a background thread and returns immediately:

→ `{"job_id": "…", "status": "running", "current": 0, "total": 1}`

Poll [`GET /api/learned-sort/result`](#learned-sort-result-poll) with that
`job_id` until `status == "done"` to receive the results. A no-op call (votes,
detector, balance, and threshold settings unchanged from the most recent
successful run) short-circuits and returns the cached `done` payload directly.

Pass `{"wait": true}` in the body to block until the job finishes and receive
the result inline (used by tests; the frontend leaves it `false`):

→ A [windowed sort response](#sort-response-shape-windowing) whose rows are
`{"id", "score"}`.

The `done` payload — whether returned inline (`wait=true`) or via the result
poll — is that same windowed envelope. This is the only sort with a detector
behind it, so the only one whose `balance` is non-`null`; `balance` is the
[line state](labeling.md#the-line-state) of `threshold`: the set the line
keeps, and what the spot check found on it.

The `done` payload also carries `query_hold` (#4736): whether a session opened
on a typed query still shows that query's set rather than this ranking. It is
`true` on a single-vector space while the labels number fewer than
`QUERY_HOLD_LABELS` (`vtscore.detectors.label_quota.query_holds`; a patch space
has no hold). That is 0 since #5556 (30 before), so the app sends `false`. The
Train view then keeps the text sort on screen and takes Autopilot's Hard pick
from this ranking; from the first payload without it, it shows this ranking.

`threshold` is the **decision line**: the cutoff shown to the user, what
`above_threshold` counts against, and what Find calls a match. `acq_threshold`
is the **acquisition cut**, and it is a different number — Autopilot's Hard and
New picks read a threshold as a *rank position* rather than a boundary. It is
the score where the labels line's corpus posterior falls to even odds
(`ACQUISITION_TARGET_PRECISION`, 0.5); a detector with no labels line falls
back to a cut four inclusion steps stricter than the line
(`ACQUISITION_INCLUSION_OFFSET`), and a typed-query or Goods'-centroid head
samples at its cosines' midpoint (`vtscore.state.core.detector_acquisition_threshold`).
Nothing shown to the user reads it. The [text](#text-sort) and example sorts
carry the same pair; it is `null` on the label-file sort, which draws one
line, where a client should fall back to `threshold`. See
[`docs/ML.md`](../ML.md#threshold-calibration) for the mechanism and the
measurements behind it.

On patch datasets the head is max-pooled over each image's score-row
stack (the image-level vector plus every raw patch of its
`patch_grid`), and each result carries `"best_region": [x0, y0, x1,
y1]` for the row whose score won - the whole image when the
image-level row wins, otherwise the single winning grid cell.
Region-annotated Good votes (`region_box` on `LabeledElement`) train
on the raw patch nearest the user's box; Bad votes flood the whole
stack (a region-aware asymmetric loss). See [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md#embedder-binding-and-routing)
for the design.

#### Learned sort result (poll)

```
GET /api/learned-sort/result?job_id=<id>
```

Polls a background learned-sort job.

- Running: `{"job_id": "…", "status": "running", "current": N, "total": M}`
- Done: the [windowed sort response](#sort-response-shape-windowing), plus
  `job_id` and `status`.
- Cancelled: `{"job_id": "…", "status": "cancelled"}`
- Job failed: HTTP 500.
- Unknown `job_id`: HTTP 404.

#### Cancel learned sort

```
POST /api/learned-sort/cancel/{job_id}
```

Sets the cancel flag on the job; the training loop polls it cooperatively.
Returns `{"ok": true}` (HTTP 200) even when the job has already finished — the
contract is "make sure it's no longer running". Unknown `job_id`: HTTP 404.

### Example sort (upload)

```
POST /api/example-sort
```

**Form:** `file`: media file to use as the query example; optional
`crop_params` (a JSON object, audio `{"start", "end"}` or image
`{"box": [...]}`) crops it server-side before embedding.

Embeds the uploaded file with the dataset's score embedder and sorts by cosine
similarity. The display `threshold` is the line a Goods'-centroid head draws
on the same corpus (counting only unvoted media, and redrawn with the balance
through [`GET /api/sort/line`](#sort-line)); `acq_threshold` is the
two-Gaussian midpoint.

→ A [windowed sort response](#sort-response-shape-windowing) whose rows are
`{"id", "similarity"}`.

`best_region` is included per-result on patch-region-aware datasets,
same shape as text sort.

### Example sort (by loaded media id)

```
POST /api/example-sort-by-id
```

**Body:** `{"media_id": 42}` (optionally `{"media_id": 42, "crop_params": {...}}`)

Sorts all medias by similarity to an already-loaded media item. When
`crop_params` is absent the media's existing embedding vector is reused (no
fetch, no re-embed); when set, the media's bytes are materialised, cropped,
and re-embedded before sorting. Powers the right-click "sort by similarity" /
"crop then sort" context-menu actions. The line leaves the example itself,
and the voted media, out of its count.

The three `example-sort-{by-id,server,origin}` routes return the
[sort envelope](#sort-response-shape-windowing) but never window it: `results`
is always the full ranking and `has_more_below` is `false`. They mint a
`sort_token` all the same, so a balance change can redraw their line through
[`GET /api/sort/line`](#sort-line).

400 if no medias loaded, `media_id` not in the loaded snapshot, or the media
has no embedding. 404 if the media's bytes are unavailable when cropping is
requested.

### Example sort (server files)

```
POST /api/example-sort-server
```

**Body:** `{"filenames": ["example.wav"]}` (optionally with `"crop_params"`)

Same as example sort but uses one or more files already on the server in
the user's `example_media/` directory. With multiple filenames the haystack is ranked
against the centroid (mean of the L2-normalised embeddings) of all
examples — this is how Autopilot's Good phase sorts for a detector seeded
with several media examples. On a structural (SIFT/VLAD) dataset that
centroid order is then geometrically re-ranked against *every* example as a
template, max over templates, so two crops of different marks each surface
their own instances rather than being averaged into a query that matches
neither. `crop_params` describes a single example, so
it is rejected (400) when more than one filename is given.

→ The unwindowed [sort envelope](#sort-response-shape-windowing). 400 for an
empty or escaping filename, 404 for a missing file.

### List server media files

```
GET /api/server-media-files
```

→ `{"files": [{"name", "filename", "size_bytes"}]}`: every file in the user's
`example_media/` directory (dot-files skipped); `name` is the filename's stem.

### Example sort (origin)

```
POST /api/example-sort-origin
```

**Body:** `{"origin": {"importer": "server_folder", "params": {"path": "/data/sounds"}}, "key": "subdir/audio123.wav"}`
(optionally with `"crop_params"`)

Sorts by similarity to a file resolved from an origin dict. Path-like origin
params are confined to the user's allowed directory (400 otherwise). An
archive-member source that re-supplies the item's stored vector sorts on that
vector and cannot be cropped (400).

→ The unwindowed [sort envelope](#sort-response-shape-windowing). 404 if no
file is found at `key`.

### Upload server media file

```
POST /api/server-media-files/upload
```

**Form:**
- `file`: media file to upload.
- `crop_params` (optional): JSON object with the user-cropped bounds
  (audio `{"start", "end"}`, image `{"box": [...]}`). When set, the file is
  cropped server-side before being saved, so the persisted example *is* the
  cropped sub-region.
- `media_type` (required when `crop_params` is present): `"audio"` or
  `"image"`; selects which bounded clipper to apply.

→ `{"filename": "abc123.wav", "original_name": "dog_bark.wav"}` (201)

`filename` is the server-generated UUID name (the persistence key);
`original_name` is the user's file name, kept for display.
400 if the multipart body is missing a file/filename, or `crop_params` is
invalid for the given media type.

### Save loaded media as a server example file

```
POST /api/server-media-files/from-media-id
```

**Body:** `{"media_id": 42}` (optionally `{"media_id": 42, "crop_params": {...}}`
— e.g. audio `{"start", "end"}` or image `{"box": [...]}`).

Materialises a loaded media's bytes (optionally cropped) into the per-user
`example_media/` dir so the new-detector form can reference it as a seed.

→ `{"filename": "abc123.wav", "original_name": "dog_bark.wav"}` (201)

400 (media not loaded, or invalid `crop_params`), 404 (media bytes unavailable).

### Server media file thumbnail

```
GET /api/server-media-files/{filename}/thumbnail
```

Small preview image of an example file in the user's `example_media/` dir:
image bytes, an audio waveform PNG, or a video mid-frame PNG (binary, not JSON).

400 (filename escapes the media dir), 404 (not found / no thumbnail for the
type), 500 (generation failed).

### Server media file image

```
GET /api/server-media-files/{filename}/image
```

The full-size bytes of an image example in the user's `example_media/` dir
(binary, not JSON). The Face compare layout shows a detector's example beside
the face being voted on, where the thumbnail is too small to compare by.

400 (filename escapes the media dir), 404 (not found, or not an image).

### Server media file face hard view

```
GET /api/server-media-files/{filename}/face-hard-view
```

→ `{"face_hard_view": true | false | null}`

Whether the face in an image example is a hard view (turned, covered or small),
read by the server's face provider: the first face it finds, as the face
embedder would embed it. A face of a dataset carries the same verdict on its
[batch metadata](#batch-fetch-metadata); an example picture has no stamped
quality, so the Face compare layout asks here when the reference is one.
`null` when there is no verdict: Face is off, no face is found, the embedding
space has no hard-view cut, or the provider fails.

400 (filename escapes the media dir), 404 (not found, or not an image).

### Seed importers

A **seed importer** is a plugin that contributes a *batch* of unlabeled seed
media — items that are "close but not quite" what the user is hunting for —
to a new blank detector. No seed importer ships in-tree; the family is an
extension point third-party packages register into (see
[`EXTENDING-plugins.md` § Adding a Seed Importer](../EXTENDING-plugins.md#adding-a-seed-importer)).

```
GET /api/seed-importers
```

→ `{"importers": [{"name": ..., "display_name": ..., "icon": ..., "fields": [...], "max_items": 100, ...}]}`

`{"importers": []}` on a vanilla install.

```
POST /api/seed-import/{importer_name}
```

**Body:** plugin-dependent — the fields the named importer declares (JSON, or
multipart when it declares a `file` field). The spec carries no body schema
for that reason; see [Routes with no typed schema](../API.md#routes-with-no-typed-schema).

Runs the importer and saves each returned item's bytes into the per-user
`example_media/` directory (an item with no bytes is skipped).

→ (201)
```json
{
  "items": [
    {"filename": "abc123.wav", "original_name": "near-miss-1.wav", "origin": null}
  ],
  "count": 1,
  "truncated": false
}
```

Each item plugs into the detector-example model as
`{"type": "media", "value": <filename>, "labeled": false}` — the `labeled`
flag is what keeps a seed a query rather than a Good vote (see
[Register detector](detectors.md#register-detector)). `truncated` is
`true` when the importer returned more than its `max_items` cap and the tail
was dropped. `count: 0` is a valid "nothing matched" answer, not an error.

400 (bad user input), 404 (unknown importer), 422 (missing/invalid field),
501 (`run` not implemented), 502 (upstream/source failure).

```
POST /api/seed-import/{importer_name}/options
```

Dynamic select options, same contract as the dataset-importer variant.

```
POST /api/seed-import/{importer_name}/listing
```

One folder of a `plugin_path` field's tree, same contract as the
[dataset-importer variant](datasets.md#importer-field-listing-plugin-served-browser).

### Datasource importers

A **datasource importer** is the single-item sibling of a dataset importer: it
fetches exactly one media item from some source (a URL, a server path, a
third-party service) into the per-user `example_media/` directory. It powers
the example-media picker in the New Detector modal. Plugins live in
`vtscore.datasource_importers`.

```
GET /api/datasource-importers
```

→ `{"importers": [{"name": ..., "display_name": ..., "fields": [...], ...}], "tabs": [...]}`

`tabs` are the dataset-importer picker-tab declarations; datasource importers
use the same category ids so both families share one tab bar.

```
POST /api/datasource-import/{importer_name}
```

**Body:** plugin-dependent — the importer's declared fields (JSON, or multipart
when it declares a `file` field); see
[Routes with no typed schema](../API.md#routes-with-no-typed-schema).

→ `{"filename": "abc123.wav", "original_name": "bark.wav", "origin": {...}}` (201)

The same `{filename, original_name}` contract as
[`POST /api/server-media-files/upload`](#upload-server-media-file), so the
result plugs into a `{"type": "media", "value": <filename>}` detector example
unchanged. `origin` is the item's durable origin when the importer reports one
(`null` otherwise); store it on the example to keep the item re-fetchable after
the cached file is gone.

400 (bad user input), 404 (unknown importer), 422 (missing/invalid field),
501 (`fetch` not implemented), 502 (source failure, or the importer returned no
data).

```
POST /api/datasource-import/{importer_name}/options
```

Dynamic select options, same contract as the dataset-importer variant.

```
POST /api/datasource-import/{importer_name}/listing
```

One folder of a `plugin_path` field's tree, same contract as the
[dataset-importer variant](datasets.md#importer-field-listing-plugin-served-browser).

### Label-file sort

```
POST /api/label-file-sort
```

**Form:** `file`: JSON file with a `labels` array. Each entry has `label`
(`"good"` / `"bad"`) and a `path`/`file`/`filename` naming a media file on the
server (confined to the user's allowed directory).

Embeds the labeled files with the dataset's score embedder, trains a head on
them, then scores all loaded medias. Entries with another label, no path, an
escaping or missing file, or no vector are skipped.

→ A [windowed sort response](#sort-response-shape-windowing) plus `loaded` and
`skipped` counts for the label file; `acq_threshold` is `null`. 400 when the
file is not a JSON label file, fewer than two entries load, or the loaded ones
lack a good/bad split.

---

## Votes & Labels

### Get votes

```
GET /api/votes
```

→ `{good, bad, verified, click_times, learned_scores, labelset_good_count,
labelset_bad_count, good_region_boxes}`: the active pair's vote state, with
media ids as the keys of the three maps. Every key is always present. `verified` lists the ids the human has explicitly
verified this session (Find mode splits verified from the unverified work
queue); it is empty outside Find mode. `labelset_good_count` /
`labelset_bad_count` are the **active detector's** persisted label counts,
which include elements that don't resolve into the loaded dataset — so they
can exceed `good.length` / `bad.length`. They fall back to the session vote
counts when no detector context is active. `good_region_boxes` maps media id
(as a string) to the normalised `[x0, y0, x1, y1]` box of a good vote cast by
drawing on the image; only good votes that carry a box appear.

**Query:**
- `?scope=all` (default): every vote the pair holds.
- `?scope=verified`: only the `verified` ids. `good`, `bad`, `click_times`,
  `learned_scores` and `good_region_boxes` are limited to them; the labelset
  counts are unchanged. In Find every other item carries the detector's
  presumed label, which the client places by the frozen ranking and the
  cutoff, so the full scope there is a megabyte or more on a large dataset.
  Find's Review tab polls this scope (#5115). Any other value is a 422.

### Clear votes

```
POST /api/votes/clear
```

Clears all good/bad votes without clearing the loaded dataset. Used by the
Label flow to reset votes before importing a model's labelset.

→ `{"ok": true}`

### Text-sort suggestions

```
GET /api/textsort-suggestions
```

→ `{"suggestions": ["dog barking", "cat meowing"]}`

```
POST /api/textsort-suggestions
```

**Body:** `{"text": "dog barking"}`

→ `{"ok": true}`

### Export labels

```
GET /api/labels/export
```

**Query:**
- `?goods_only=1` (optional): export only good labels.
- `?label_filter=<mode>` (optional): `good`, `bad`, `both` (default),
  `corrections` (entries where the user changed the detector's original
  label), `unverified` (Find work-queue items the human hasn't acted on), or
  `verified` (items the human has confirmed). Overrides `goods_only`. The
  session-scoped modes (`corrections` / `unverified` / `verified`) never
  include `origin_only` fallback entries.
- `?enrich=1` (optional): add per-entry `custom_metadata` and a top-level
  `available_columns` list (see the flattened `origin.params` note above).
- `?detector_name=<name>` (optional): export **that** detector's persisted
  labelset, read from its JSON file, instead of the active pair's live
  labels. Independent of `X-Dataset-Id` / `X-Detector-Id` and of any live
  Find session, so a caller naming a detector in a list (the Dashboard's row
  action) gets that detector's labels whatever the app is pointed at. The
  session-scoped `label_filter` modes are refused with 400 here — they
  partition a session this export has no part in — and an unknown name is a
  404.
- `?format=ndjson` (optional): stream the response as newline-delimited JSON
  (`application/x-ndjson`), one label entry per line, instead of the buffered
  `{"labels": [...]}` object. Use for large exports that shouldn't be
  materialised in memory server-side. The top-level `available_columns` list
  (see `enrich`) is omitted in this mode.

→ LabelSet JSON, `{"labels": [...]}`, with per-element origin and MD5 info.
Only `md5` and `label` are guaranteed on an entry; `origin`, `origin_name`,
`filename`, `category`, `metadata`, and `region_box` (good votes cast on a
region) appear when the underlying element has them. The export is a faithful
rendering of the **detector's** labelset, not just the session's votes: elements
that don't resolve into the active dataset are appended and marked
`"origin_only": true`. Entries where the user changed the detector's original
label carry `"is_correction": true` (never under `detector_name`, whose rows
belong to a detector the live session says nothing about).

### Import labels

```
POST /api/labels/import
```

**Body:** `{"labels": [{"origin": {...}, "origin_name": "...", "md5": "...", "label": "good"}]}`

Matches by origin+origin_name first, falls back to MD5. An entry whose `label`
is neither `"good"` nor `"bad"`, or that resolves to no loaded media, is
counted in `skipped` rather than failing the request. A `region_box` on a
`"good"` entry is round-tripped back onto the vote (ignored on `"bad"`).

→ `{"applied": 8, "skipped": 2}`

### Upload media to pile

```
POST /api/medias/add-to-pile
```

**Form:**
- `file`: the media file to upload.
- `label`: `"good"` or `"bad"`.

Uploads a media file and adds it to the Good or Bad pile. If a media with
the same MD5 already exists, the existing media is voted accordingly.
Otherwise, the file is embedded using the dataset's embedder, inserted as
a new media item, and then voted.

→ `{"ok": true, "media_id": 123, "is_new": true}` (201 if new, 200 if existing)
400 if no file, empty file, or invalid label; also 400 if no dataset is
loaded, it has no embedder, or the upload doesn't embed.

---

### Fill labels from sort results

```
POST /api/labels/fill-from-sort
```

**Body:** `{"sort_results": [{"id": 0, "score": 0.8}], "threshold": 0.5, "sides": "good", "confirm": false}`

Labels the currently **unlabeled** loaded items on one or both sides of
`threshold` (`sides`: `"good"` (the default), `"bad"` or `"both"`); a row's
score is its `score`, else its `similarity`, and items already voted are left
alone.

When `confirm` is `false` (the default; a dry run):

→ `{"good_count": 15, "bad_count": 10}`

When `confirm` is `true`, the labels are applied and persisted:

→ `{"good_applied": 15, "bad_applied": 10, "results": {...}}`, where
`results` is a results dict any [exporter](io.md) accepts. A persistence
failure rolls the votes back and returns 500.
