# VTSearch User Reference

This page has the detail behind a few parts of the
[User Guide](USER_GUIDE.md): file formats, how a measurement is worked out,
and every control in a panel. You don't need any of it for a first search.
The guide links here from each section that has more to it.

## Contents

1. [Pre-computed embeddings (.npz)](#pre-computed-embeddings-npz)
2. [Archive members, no extraction (WebDataset shards)](#archive-members-no-extraction-webdataset-shards)
3. [The spot check in detail](#the-spot-check-in-detail)
4. [Comparing two faces](#comparing-two-faces)

---

## Pre-computed embeddings (.npz)

*From [Loading a dataset](USER_GUIDE.md#loading-a-dataset) in the guide.*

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

---

## Archive members, no extraction (WebDataset shards)

*From [Loading a dataset](USER_GUIDE.md#loading-a-dataset) in the guide.*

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

## The spot check in detail

*From [How close the line got](USER_GUIDE.md#how-close-the-line-got) in the
guide, which says what the check is and when Autopilot runs it.*

**Bands.** VTSearch cuts the list you haven't voted on into bands from the
top: the top 8, the next 8, then 16, 32, 64, and so on. A round is 5 items
drawn at random from one band, whatever the radio, and they become your next
items. They come in the order they were drawn, with no rank and no score:
they are a sample from the band, not the top of the list. Once all 5 have a
vote, the check moves to the next band.

**When Autopilot skips it.** If a check ended in your last 25 answers,
Autopilot skips this one: that check has just measured the line. It also
runs none when you come back to a detector that had already reached
**Done!** when Autopilot started: the session that finished it had its
check.

**When your labels still overlap.** If the detector scores your Good and Bad
answers close together, a note under the Threshold says your labels still
overlap. A check's picks, spread evenly down the list, are exactly the
answers that show the detector where its line falls, so Autopilot runs the
Spot Check step at that point too, once you have given it 10 answers to learn
from. It does this once a session, and never on faces cropped from photos,
whose few matches are usually found before a check could help. Measured on
COCO, sessions whose labels overlap returned far fewer wrong pictures and
found more right ones for the same number of clicks.

**The walk.** The check starts with the top bands (the top 32 on the middle
and False Negatives radios, the top 128 on False Positives), one round each.
Once those are in, it weighs the picks by the size of their bands to estimate
how many of the set are right, reads that against the detector's own count of
how many matches the whole list holds to estimate how many it found, and
scores the set on the balance your radio asks for. While a longer list scores
better, the check draws from the next band down; the first time a longer list
scores worse it steps back without drawing again. It ends on the set where
the balance peaked, or at either end of the list: on a long list of good
matches that can be hundreds, on a short or sparse one as few as 8.

**What it reports.** The check does not move the line. What it reports is
about the items the line kept as they stood when the check started: of
those, it counts the picks that fell among them. The note under the
Threshold, on the **Manual** tab, then reads:

- **Checked the 36 kept you hadn't voted on · likely 68 ± 13% right, about half
  of them found (checked 12) · 30 more kept** - when the check started the
  line kept 36 items you hadn't voted on; now, with the check's own picks
  voted and the line re-drawn, it keeps 30 more besides your votes. The range
  is how much of those 36 is likely right; the phrase after it is how much of
  the matches you hadn't voted on they likely held (**few of them**, **about
  a quarter**, **about half**, **about three quarters** or **nearly all of
  them**). Hovering the note gives both as numbers. The note names no cause
  for a poor result: a dataset with very few matches and a detector that
  can't yet tell them apart look the same from here.

**Neither range counts your own votes.** The check samples only the items
you haven't voted on, so the Goods you have already found are in neither the
share right nor the share found. Late in a session, once you have voted on
most of the matches near the top, the items left there hold few of them, so
the check before **Done!** can read low after a session that went well.

**The likely range** says how much of the items the line kept, when the
check started, is probably right. It reads as its centre and how far it
reaches either way: *68 ± 13%* is roughly 55% to 80%. It comes from your
picks alone, never from the detector's own guess: the picks that fell in each
band's part of that set bound that part, exactly for its size (in a band of
8, 4 right of 5 means 4 to 7 of the 8 are), and the parts are weighed by
their size. With 5 picks a band it is still wide; that width is the honest
answer to "how close did we get?". The **found** phrase is the rougher of the
two: it reads the same picks against the detector's own estimate of how many
matches the list holds, which is the one thing the picks cannot measure. The
check decides where to stop on the picks' plain share, so the range says how
sure the picks are, and the count says where the balance peaked. The Tune
view does not show this range: there the Tune autopilot measures the line on
the collection you are testing, and its result pane draws its own ranges.

**A range measures the list as it was when you checked it.** Your check
votes are ordinary votes, so they train the detector like any other. Later
votes retrain it, and the line moves with what your labels now say, so the
items at the line change. The range stays on screen as it was, and hovering
it says it was measured before your later votes. A fresh range comes only
from Autopilot's next check, which needs the list to have changed since the
last one; any vote does that. A check belongs to the radio it was run on:
move to another radio and the line is unchecked there until a check runs on
it; move back and the earlier check shows again.

---

## Comparing two faces

*From [Faces](USER_GUIDE.md#faces-find-a-person-in-a-set-of-photos) in the
guide.*

While you vote on a face, a second face of the person you are looking for
stays on screen beside it: the **reference** on the left, the face you are
voting on (the *candidate*) on the right. Compare the two part by part
instead of trusting your memory of the person.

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
