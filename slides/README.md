# VTSearch slide decks

Text-based slides, so git can actually version them. Slides live as individual
markdown fragments in `slides/fragments/`; a deck is a manifest in
`slides/decks/` that names fragments in order. Re-tailoring a talk for a new
audience means writing a new manifest, not copying a deck.

```
fragments/  one fragment per slide — the reusable library
decks/      *.deck manifests: front matter + an ordered list of fragments
figs/       committed WebP/SVG figures (figs/src/ holds their generators)
themes/     vtsearch.css — the Marp theme
_build/     assembled markdown (gitignored)
_out/       rendered decks (gitignored)
```

`build.py --check` runs as a `./run-tests.sh` gate, so a deck that names a
missing fragment or figure — or a headline that has grown to three lines —
fails the suite rather than rotting quietly.

**Test a deck change with `./run-tests.sh slides`** (~8s, against many minutes
for the full suite). For a change confined to `slides/` it is the whole gate,
not a shortcut, and it refuses to run once the branch touches anything else;
which gates it keeps and why that is safe is in
[`docs/TESTING.md`](../docs/TESTING.md#test-groups).

**Read [`STYLE.md`](STYLE.md) before writing or editing a deck.** It holds the
house rules that apply to every talk — no running footer, real subscripts,
colour reserved for meaning, the 20px type floor, and the opening outline
slide. This file is the mechanics; that one is the choices.

## Build

Needs node, python3 and PyMuPDF. Nothing else to install — `npx` fetches Marp
on first run (~1 min, once), and PyMuPDF, which writes a PDF's bookmarks and
page labels (see **Navigation** below), is already in the project's `agpl`
extra (else `pip install pymupdf`). Run from this directory:

```bash
./render.sh hold-the-line           # -> _out/hold-the-line.pdf
./render.sh hold-the-line html      # or pptx / png
./render.sh hold-the-line --watch   # live-reloading preview while writing
./render.sh hold-the-line pdf --speaker  # -> _out/hold-the-line.speaker.pdf
./render.sh hold-the-line pptx --no-pageno  # -> _out/hold-the-line.unnumbered.pptx
./render.sh hold-the-line pptx --editable   # -> _out/hold-the-line.editable.pptx
./render.sh hold-the-line png --no-pageno  # -> _out/hold-the-line.unnumbered-pngs*.zip
./build.py --check                  # preflight all manifests, build nothing
./build.py --list                   # decks, slide counts, unused fragments
```

Headline breaks are decided by measurement rather than by eye —
`node balance-titles.mjs _out/<deck>.html [--write]` against a rendered HTML
build. See *A title is two lines at most* in [`STYLE.md`](STYLE.md) for what it
is enforcing and why the browser's own wrap is the wrong answer.

## Publishing (the always-current PDF)

The newest render of every deck lives on a rolling GitHub release, so the
current talk has a stable URL that nobody has to clone the repo and run Marp to
read:

```
https://github.com/samggreenberg/VTSearch/releases/download/slides-latest/hold-the-line.pdf
https://github.com/samggreenberg/VTSearch/releases/download/slides-latest/hold-the-line.speaker.pdf
```

Release assets are the only GitHub surface that stores a binary *against* a
repository without putting it *in* one — which is exactly the split a rendered
deck wants. `_out/` stays gitignored and no PDF is ever committed, so the
derivation (fragments, manifests, figures, theme) remains the tracked thing and
the artifact is just the newest build of it. The near-misses all fail on
durability: an issue attachment gets a fresh URL per upload, an Actions artifact
expires and needs a login, and Pages would put the bytes back on a branch.

**It republishes itself.** [`.github/workflows/publish-slides.yml`](../.github/workflows/publish-slides.yml)
runs on every push to `dev` that touches `slides/`, rendering the audience and
speaker cuts of every deck in `decks/` and uploading them with `--clobber`. The
tag moves to the commit that triggered the run, so the release always names the
source of the PDF hanging off it, and a deck deleted from `decks/` has its
assets swept off the release rather than left to go stale.

**A deck can opt out** with `publish: false` in its manifest's front matter. That
is for a talk cut from the master deck (`search-and-research`), whose every page
the master already publishes. The workflow skips it, and if it was published
before, its assets are swept off like a deleted deck's. Naming it on the script's
command line still publishes it. `./build.py --list` marks such a deck
`[not published]`, and Marp never sees the key.

To publish by hand — a deck rendered from a branch that is not going to `dev`
soon, say — run the same script the workflow runs, from the repository root:

```bash
./scripts/release/publish-slides.sh                  # every deck
./scripts/release/publish-slides.sh hold-the-line    # just this one
./scripts/release/publish-slides.sh --dry-run        # render, print the plan, upload nothing
```

(The workflow also has a **Run workflow** button in the repository's Actions
tab, since its `workflow_dispatch` trigger is on `main`; that renders on
GitHub's runner rather than yours.)

It needs `gh` authenticated with write access, which a Claude Code on the web
container does not have — that is the reason the work happens in a workflow
rather than at the end of a session. It also refuses to publish while `slides/`
has uncommitted changes (`--allow-dirty` overrides), because the release body
names the commit the PDFs came from and a dirty tree would make that a lie.

## Attaching an excerpt (Claude sessions)

CLAUDE.md requires a session that changes a deck to end by attaching the pages
it changed. This is how.

A full `hold-the-line.pdf` is ~75 MiB and the speaker cut ~36 MiB, against a 30 MiB attachment limit, so attaching the deck fails every time; and the user wants the slides that moved anyway. So cut an excerpt from each rendered PDF holding the affected section (or the affected slides plus one either side, when the change is narrower than a section), and attach *that* — around 3–5 MiB for both cuts. Extract it with PyMuPDF, already a project dependency (the `agpl` extra):

```python
import pymupdf
doc = pymupdf.open("slides/_out/hold-the-line.pdf")
ex = pymupdf.open(); ex.insert_pdf(doc, from_page=first, to_page=last)   # 0-based, inclusive
ex.save("<scratchpad>/hold-the-line.section3.pdf", garbage=4, deflate=True)
```

Find `first`/`last` from the assembled deck: `_build/<deck>.md` splits on `\n---\n` into chunks whose index is the PDF page **plus one** (chunk 0 is the front matter), so a page is located by grepping its chunk for the figure it names or its outline `+atN` class. The speaker PDF has one page per fragment; pick its pages by searching each page's text (`page.get_text()`) for a phrase from the section's notes. A theme or tooling change that reflows every deck is the case where "the affected pages" *is* the deck — attach an excerpt per deck anyway (the opening outline, one full-bleed figure, one build, one screenshot slide) and say the rest changed the same way.

## Exporting a pile of images

`./render.sh <deck> png` renders one PNG per page and zips the pile:

```bash
./render.sh hold-the-line png --no-pageno   # -> _out/hold-the-line.unnumbered-pngs*.zip
PNG_SCALE=3 ./render.sh hold-the-line png   # 3840x2160 instead of 2560x1440
```

This is the export for **somebody else's template**: the slides go in as
pictures, the receiving deck owns the layout, and this one owns nothing but the
pixels. Every page comes out at the same size — 1280x720 times `PNG_SCALE`,
which defaults to 2 — because that is what lets them be placed with one drag
instead of per-picture fiddling. `pack_pngs.py` asserts it rather than assuming
it; a set that came out ragged would be a render bug, not something to work
around downstream.

Pair it with `--no-pageno` unless you have a reason not to. A number from
*this* deck landing in a deck that does its own numbering is the one thing the
receiving template is guaranteed to disagree with.

The pile is dealt into **complete, independent zips** of at most `PNG_MAX_MB`
(default 25, the smallest attachment limit these decks meet in practice), not
one split archive: `zip -s` is fewer lines and produces `.z01`, `.z02`, … that
cannot be opened without every sibling present, which is a bad trade for a file
whose whole purpose is being emailed to somebody.

`--no-pageno` is the handover cut: same deck, no page numbers drawn, written
to `_out/<deck>.unnumbered.<fmt>` so the numbered one is still there beside it.
The numbers are how a question from the room names a slide, so this is an
export option rather than a style choice — the numbering is still *computed*,
and a page's address is the same whether or not it is printed on it. It is
refused together with `--speaker`, whose contact sheet is navigated by exactly
those numbers.

There's also a `Makefile` (`make`, `make FMT=html`, `make watch DECK=…`) but
**`make` is not installed on the laptop** — `render.sh` is the working path
here. The Makefile is for the grid or wherever make exists.

For live preview while writing, use `./render.sh <deck> --watch`. Always go
through `render.sh` (or `make`, which delegates to it) rather than calling Marp
by hand: it passes `--no-stdin`, without which Marp waits forever for EOF in a
script or agent shell, and it fails the render when Marp dies or a figure does
not resolve, which bare Marp reports as success.

If Marp can't find a browser (it drives one to rasterise), point it at one:
`CHROME_PATH=/path/to/chrome ./render.sh <deck>`.

## Writing a slide

Copy `slides/fragments/_template.md`. Keep it short — if a slide needs more
than ~25 words it wants to be two slides or a figure.

Every deck opens with its own outline fragment (`fragments/outline-<deck>.md`,
`<!-- _class: outline -->`) right after the title slide; see
[`STYLE.md`](STYLE.md).

Layout is a background-image directive, which is why placement survives in
version control as a diffable line rather than a repacked binary. The standard
figure slide is full-bleed, with the headline in the top-left notch the figure
leaves for it (see *A figure owns the whole slide* in [`STYLE.md`](STYLE.md)):

```markdown
<!-- _class: full -->

![bg fit](figs/book-boundary.webp)

## Judge a Book<br>by its Cover
```

Figure paths are written relative to `slides/`, not to the fragment — `build.py`
repoints them when it assembles into `_build/`.

`![bg right:56% fit]` (or `left:`) is the older sidebar layout, figure in 56% of
the slide beside a text column; `_template.md` still lists it, but no fragment
in a deck uses it now. If you do use a sidebar, keep it at 56%: the generators'
type-floor check (`slide_figure.SIDEBAR`) assumes that slot's 717x720 box, so a
one-off `54%` quietly changes what the check was measuring. Classes `lead`,
`statement`, `outline`, `full`, and `caveat` are defined in the theme and set
per-slide with `<!-- _class: full -->`.

Any HTML comment that isn't a Marp directive becomes a **presenter note** —
visible in `--preview` and exported into PPTX/HTML notes, not on the slide.
Write them as what you will actually say, a sentence or three per page, and
leave the provenance out (see *Presenter notes are what you say* in
[`STYLE.md`](STYLE.md)).

PDF has no native speaker view, so there are two renderers for the same deck.
The plain build ignores the notes; the **speaker build**
(`./render.sh <deck> pdf --speaker`) produces `_out/<deck>.speaker.pdf` beside
the audience `_out/<deck>.pdf`, PowerPoint notes-page style: each page shows a
miniature of the real rendered slide (pixel-identical — it *is* a PNG of the
audience deck, rendered in a first pass) with that slide's notes beside it.
Same fragments, same manifest — the notes are authored once, as comments.

The one difference is the page number. The miniatures come from the deck's
unnumbered cut, because a 20px number shrunk into a thumbnail is too small to
read and repeats on every frame of the contact sheet. The speaker page prints
the slide's number once instead, large, in its own bottom-right corner — the
same number the room sees, plus this showing's letters for a slide the deck
shows more than once (the outline before section 3 reads `1d`).

**Never put a bare `---` in a fragment**: Marp reads it as a slide break and
would silently split one slide into two. `build.py` errors on it. Use `***`
for a horizontal rule.

## Builds (progressive reveal)

PDF has no animation, so a slide that should assemble step by step is printed
as a **series of pages**. Author the fragment as the *final* slide — the
complete figure, the full bullet list — then chop it with build markers where
the reveals go:

```markdown
<!-- _class: full -->

![bg fit](figs/calib-xcal-flow.webp)

## Grade My Own<br>Homework

<!-- build: figs/calib-xcal-flow.build1.webp -->

<!-- build: figs/calib-xcal-flow.build2.webp -->
```

(`fragments/xcal.md`, abridged — the real one has six stages.)

Each marker becomes one earlier page in the audience deck: the content above
the marker, with the slide's figure swapped for the marker's stage figure.
The full fragment renders last. A bare `<!-- build -->` chops without
swapping the figure (a text-only reveal); back-to-back markers advance the
figure without revealing another bullet. The whole progression shares one
page number, so "the slide with the mixture plot" still names one slide, and
every page of the group gets the theme's top-anchoring `build` class — a
reveal adds ink below what is already on screen, rather than re-centring the
column between pages.

### Build-up, or equal weight?

A fragment declares which kind of animation it is, with a directive at the top:

```markdown
<!-- _class: full -->
<!-- frames: equal -->
```

The declaration steers the **speaker page** only; the audience deck is
identical either way. Two shapes, because a group's frames are not all the
same kind of thing:

| | What it is | What the speaker page draws |
|---|---|---|
| `build` (the default) | One picture revealed in stages, so the last frame contains all of them | The earlier frames in letter order, in the smallest square grid that holds them (1×1, 2×2, 3×3, …), then that last frame large beneath them |
| `equal` | Frames of equal standing — three screens of a click-through, six votes in a row | Every frame at one size, no hero, so each is bigger than a strip thumbnail: a pair stacks, three or four sit in a 2×2, more go three to a row |

Build-up is the default because that is what a build marker usually means, and
most figure builds are additive. Declare `equal` when no frame contains the
others: picking one of them to blow up would be picking arbitrarily, and the
frames carrying the argument would stay thumbnails. The difference is semantic
— whether a later frame *contains* an earlier one — so it is declared rather
than guessed at from the images.

### One slide, one speaker page

A speaker page never continues onto a second one. `build.py --check` fails a
fragment whose presenter notes would not fit, naming it and roughly how many
characters it is over:

```
fragments/train-loop.md: presenter notes overflow the speaker page by about
2 of 23 lines — trim roughly 336 characters …
```

That is a deliberate wall: a presenter mid-sentence does not turn over to a
continuation page, and often never notices it is there. The page is laid out to give
the notes as much room as it can (the pictures float, so a note starts beside
them and finishes across the full width underneath), and past that the answer
is a shorter note.

**Every page of a group also carries a letter after the number** — 5a, 5b,
5c — set a step lighter than the number. A one-page slide carries no letter,
so a deck reads `3, 4, 5a, 5b, …`. `build.py` emits it and `.pageno-letter` in
the theme places it; why notes are written against the letters is in *Builds*
in [`STYLE.md`](STYLE.md).

## Numbering

`build.py` draws the page number itself — the front matter it assembles sets
`paginate: false` (`DEFAULT_FRONTMATTER`) and the theme styles a `.pageno`
div — because the two rules these decks want are rules about *fragments*,
which Marpit cannot see:

- **The title slide takes no number, and does not consume one.** It opts out
  with `<!-- _paginate: false -->`, so the first real slide is 1 rather than
  2. Marpit's own counter would number it and hide the number.
- **A fragment used more than once is one slide, shown several ways.** All its
  pages share a number and take consecutive letters — the outline reads
  `1a … 1p` however far apart its sixteen pages fall — which is the same rule a
  build already follows, applied to the other way a slide can have pages.
  Marpit can hold the previous page's number, which is no help when the pages
  are eighty slides apart.

A numbering group's presenter notes are written per letter, as for a build,
and the speaker build then gives each showing only the notes naming *its*
letters (plus, on the first showing, any note naming none). That is what
keeps a slide the room sees sixteen times from printing the same four paragraphs
into the speaker's hand sixteen times.

A talk cut from the master deck may show such a slide fewer times than the
master does — `vision-find` is shown twice in `hold-the-line` and once in
`search-and-research`. Its notes stay written for the master's letters: the
preflight accepts a note letter that *any* deck prints, and the speaker build
leaves off the notes naming only letters this deck does not print.

The **speaker build shows the whole group at once**: one page per fragment,
with every earlier page of the group as a lettered contact sheet, in letter
order, and the final stage large under it, beside the notes. A picture the
deck shows more than once the same way (a fragment repeated with the same
`+class` tokens) is drawn once, captioned with all its letters (`a, c`), so a
repeat does not shrink the frames it repeats. The speaker
narrates from the complete picture,
sees what each advance will put on screen, and refers to them by the letters
the audience deck prints. Markers never leak into presenter notes.

`build.py` estimates the notes' fit (see *One slide, one speaker page* above)
against `NOTES_LINES` conservatively.

`--check` also requires a numbering group's notes to **name every page of it** —
one `**c** —` per reveal, though one note may cover several. That counts the
group across the whole deck, so a fragment shown sixteen times owes sixteen lettered
notes even though it carries no build markers. A frame nobody wrote a line for
is invisible until you are standing in front of a room.

Stage figures are committed like any other figure, named
`<figure>.buildN.webp` beside their final `<figure>.webp`, and generated by the
same generator: draw cumulatively (stage *k* = the first *k* steps on the
same canvas) and save every stage through `slide_figure.tight_box(final)` so
all stages share the final stage's crop — otherwise each stage would be
cropped to its own ink and the drawing would jump between pages instead of
assembling in place. `xcal_flow_fig` in `slides/figs/src/make-calib-figs.py`
is the worked example. `build.py --check` verifies every marker's figure
exists, like any other figure reference.

## Variants

For a slide that needs an audience-specific cut, add a suffix rather than
branching the deck: `foo.md` and `foo.short.md` are both fragments, and each
manifest picks the one it wants — which is how one library serves a 25-minute
talk and a 5-minute one without either deck owning a slide. Comment a line out
of a manifest with `#` to park a slide without losing it.

A manifest line may also carry trailing `+class` tokens, which are merged into
that *use* of the fragment:

```
outline-hold-the-line +at2
```

That exists for the one thing a fragment cannot say about itself. A deck that
shows its outline again before each section wants the same list once per
section with a different line marked; near-identical fragments are copies to
keep in step, and one fragment used five ways cannot drift. Because
it is one fragment, it is also one *slide*: see **Numbering** above.

## Navigation (links, bookmarks, page labels)

A rendered PDF is navigable five ways besides turning its pages, and none of
them changes a pixel of any slide:

- **Click the slide for the next one.** The middle of every page — inset a
  tenth of the page from each edge, so 80% by 80% of it — is a link to the next
  page, so a PDF viewer with no slideshow mode is one anyway (#4563). On the
  outline it is carved around the section numerals, which are links of their
  own, so clicking anywhere else on an outline moves on like any other slide
  (#4618). The last page is left out, having nowhere to go. The area stops
  short of the corner, so the page number's own link still works.

- **The outline's numerals are clickable.** Every line's Roman numeral links
  to the page its section starts on — the showing of the outline marked `+atN`
  for that line, or `+end` for the closing one. Only the numeral: the rest of
  the slide advances, so a presenter clicking through the deck is never thrown
  into a section by an outline in the way (#4618). The links are invisible (an
  empty anchor laid over the numeral, `section.outline ol li > a:empty`), so the
  room sees the slide it always saw and only a click finds them. That makes the
  outline the deck's contents page when a question sends you back to section
  III.
- **The page number is the way back.** On every slide inside a section, the
  number in the corner (and its letter) links to the outline showing that
  opened the section — the "you are here" list, from which any other section
  is one more click. Outline pages, and the slides before the first section,
  print a plain number. The handover cut prints none, so it has no way back.
- **Bookmarks.** The PDF opens with an outline in the reader's sidebar
  (Acrobat and Preview honour that; Chrome's viewer keeps it a click away): the slides
  before the first section at the top level, then each section, with its slides
  one level under it. One entry per slide, never per reveal: a build's entry
  lands on its first page. Each entry leads with the address the deck uses for
  it — a section its Roman numeral, `IV. Inclination`, and a slide its page
  number, `17. The Cutting Room` — followed by the section's line or the
  slide's headline, with the line break taken out.
- **Page labels.** The viewer's page box reads the address the page prints —
  `17c`, not `83` — so a reader told to look at 17c can type exactly that. The
  title slide reads `title`. The handover cut (`--no-pageno`) carries them too,
  for the reason it keeps the numbering: an address is the same whether or not
  it is printed.

The speaker deck gets all five, aimed at *its* pages: clicking the middle of a
speaker page turns to the next slide's speaker page (#4634), the outline's
numerals are clickable on the miniature, jumping to the speaker page where that
section starts, the number the page prints in its corner links back to the
speaker page of the section's outline, a bookmark lands on the slide's one
speaker page, and a label is that printed number.

**How.** The links are markdown links that `build.py` writes at the start of
the outline's lines, with no text because the numeral is the theme's counter,

```markdown
1. [](#3)Mission
```

and they work because Marpit gives every slide its page number as its `id`,
and Chromium prints a link to an `id` as a link to that page; the page numbers'
links are the same thing in HTML. They work in the HTML export too. Bookmarks, labels and
the click-to-advance areas Chromium cannot write, so `build.py` leaves them in
`_build/<deck>.nav.json` (the last as the list of pages that get one,
`advance_pages`) and `pdf_nav.py`, which `render.sh` runs after every PDF
render, writes them in. `pdf_nav.py` carves a page's click-to-advance area
around any link of its own that reaches into it, rather than let the two
overlap and leave the viewer to pick which one a click means. On a speaker page
the outline is a picture, so its links have to be measured: `render.sh` renders
the outline's showings alone (`_build/<deck>.probe.md`, a few seconds), and
`pdf_nav.py` scales each link Chromium drew there onto the miniature — before
it lays the click-to-advance area, which is then carved around them exactly as
on the audience page.

**A headline that repeats needs a bookmark of its own.** Bookmarks exist to
tell pages apart, so `build.py --check` fails a deck where two different
fragments would get the same entry — the four "Data, Set" cards, say. Name each
with a line of its own, which renders nothing:

```markdown
<!-- bookmark: Data, Set: COCO Better -->
```

`--check` also fails a `+atN` or `+end` that names a line the outline does not
have, since the section would have nowhere to start.

## Figures

Commit them. That is deliberate: a re-rendered figure costs one ~150 KB blob,
and only when *that figure* changes — editing slide text touches nothing but a
few KB of markdown. This is the property a `.pptx` lacks, where every edit
rewrites the whole archive.

- **Lossless WebP for data-heavy plots.** An SVG scatter of 26 000 points is
  one `<circle>` per point — far larger than a raster, and it diffs as a
  single enormous line anyway. `slide_figure.save()` writes lossless WebP,
  which keeps every pixel a PNG would and was 41% of the bytes when the deck's
  262 PNGs were converted. That matters more than it looks: every
  regeneration is a blob git keeps forever. `save()` refuses a name that does
  not end in `.webp`, and pass `photo=True` for a frame that carries
  photographs (the data cards, the scans, the logo grid), which it writes
  lossy.
- **SVG for diagrams** with a few dozen shapes: smaller, and genuinely
  diffable.
- **Lossy WebP for screenshots.** A screenshot is a photograph behind UI chrome,
  which is the one thing PNG is bad at: measured on the two UI figures this
  started with, 2.7 MB as PNG against 0.4 MB as WebP, at a quality no projector
  resolves the difference at — and there are a dozen of them now, re-shot on
  every GUI change, so the cost is paid again and again.
  Marp rasterises through Chromium, which reads WebP natively.
- Iterate in the working tree and `--amend` while a figure is still ugly, so
  only the final render becomes permanent history.

A figure generated from code keeps that code beside it in `figs/src/`, so the
plot can be regenerated when the underlying numbers move —
`slides/figs/src/make-calib-figs.py` is the worked example. Save through
`slide_figure.save()` rather than `fig.savefig`: it enforces the type floor
(see [`STYLE.md`](STYLE.md)) and refuses to write a figure whose labels would
be unreadable in its slot.

**A figure draws the same wherever it is generated.** A machine's own
matplotlib settings never reach it: importing `slide_figure` resets matplotlib
to its stock defaults, which a Claude Code on the web container needs, since
its `/etc/matplotlib/matplotlibrc` sets the Inter face and turns hinting off.
And `save()` refuses a label set in a font the machine supplied rather than
matplotlib or `themes/fonts/` (see *The typeface ships with the deck* in
[`STYLE.md`](STYLE.md)). So there is no `MATPLOTLIBRC` to set any more.

What can still differ is matplotlib itself: 3.11 rasterises text a pixel
differently from the release most committed figures were drawn with. A
generator that rewrites figures you did not change can therefore leave them
"modified" with nothing moved; restore those with `git checkout` rather than
committing the churn, and keep a re-rendered build stage only when the rest of
its build is being redrawn with it, so its pages match.

**Screenshots of the app are generated too.** `figs/ui-make-detector*.webp`,
`figs/ui-train-loop*.webp`, `figs/ui-find*.webp`, `figs/ui-steps-*.webp` and
`figs/ui-region-voting.webp` come from `figs/src/shoot-ui-figs.mjs`, which builds a corpus of real
photographs out of COCO val2017 (`figs/src/coco_fixture.py` downloads it and
files it by subject), trains a detector on **books** by voting — the deck's
running example, and a concept with real near-misses in that pile — and drives
headless chromium:

```bash
cd scripts/screenshots && npm install     # once — playwright lives here
node ../../slides/figs/src/shoot-ui-figs.mjs
```

One of those files is not a screenshot: `figs/ui-find-grid.webp` is a contact
sheet with no app around it, built by `figs/src/results_grid.py` from twelve
named frames of the production pile's `book/` folder (`SHEET`; its docstring
says why not the top of the live ranking). It is
composed into the same box a screenshot occupies, so the Find slide's build
reveals into the same frame rather than moving it.

The intro groups are **one session**, shot in the order a user works, from an
app with nothing in it: import `photos-train` through the Add Dataset dialog, create
the detector through the modal, answer what autopilot serves until the Good and
Bad piles have something in them, import `photos-prod` the same way, then run
the trained head over it — a second COCO corpus that shares no frame with the
one the votes came from, so the Find slide's claim that it is scoring unseen
media is enforced by `coco_fixture.DISJOINT_FROM` rather than asserted in a
caption. Nothing is staged through the API that a slide says was done by hand:
the button `train-loop` clicks is chosen from the served item's own file name,
so the piles are a real session's.

The **Instruction** figures (`figs/ui-steps-*.webp`, section XIV) are that same
session photographed a second time at the moments a user has to click, with a
red numbered disc on each control (`scripts/screenshots/callouts.mjs`, shared
with the user guide's screenshots). Where a moment is also an intro frame, the
two are shot back to back — clean, then numbered — so the two sections show one
session rather than two. The disc size is set for the slot (`CALLOUT_SCALE`):
its digit lands at 22px on the slide, above the type floor.

The **Vision** figures (`figs/ui-vision-*.webp`, section VII, the `browse` group)
come after the session and use its detector, on a third pile:
`photos-all`, all of val2017 that `photos-train` does not hold (about 4,700
photographs, `coco_fixture.WHOLE`), because a map of `photos-prod`'s 240 is a
dozen tiles under two layers of signposts. Find runs over it from the
Dashboard; its results dialog and the map its Browse button opens are the first
slide, and the pile's own map at its fit and two zooms in on the books
(`bookSign`) the second. The pile is imported with its map built at ingest
(Build Browse map now), which saves each photo's tags beside the map, and that
is what `figs/src/make-signpost-figs.py` draws What's in a Name from once the
shots are taken. The group always puts its own fixed, named votes on the
detector through the API (`BROWSE_STAGED_VOTES`), after a session's as well, so
Find returns the same photos whether the group is shot alone or in a full run
(#5634); none of its slides shows voting. Embedding the pile takes about a
quarter of an hour on CPU.

The COCO download is idempotent, but the session is deliberately *not*: its
datasets and detector are deleted and rebuilt every run, because the first
shot's subject is an app with nothing in it. That costs a re-embed of both piles
(~470 photographs, a few minutes on CPU) per run.

With nothing serving on `$APP`, the harness **starts its app on a fresh data
dir**, `data/.slides-app`, emptied every run, and stops it at the end, as
`scripts/screenshots/refresh.sh` does with `data/.screenshots-app`. It never
uses the `VTSEARCH_DATA_DIR` it inherits, which may be a live install's: on the
GRID, `~/.bashrc` exports the live app's, and a run that inherited it imported
`photos-train` into the live registry (#4697). The model cache is shared
(`VTSEARCH_MODELS_DIR`, else `data/models`). An app you started yourself is
used as it is, with its own data, so its first frame shows whatever that app
already holds.

The corpus and the detector are the **Book example**
(`scripts/screenshots/book-example.mjs`). The user guide's screenshots use the
Smiley example instead (`scripts/screenshots/smiley-example.mjs`), which needs
no COCO download. The two harnesses still drive one app, so each clears
the other's datasets and detectors before it shoots. **A GUI change that moves
the docs screenshots moves these too**, so queue both: a GUI-changing session
names the groups it moved as `slides:<group>` in its
[`docs/reshoot-queue/`](../docs/reshoot-queue/README.md) entry, and the release
run reshoots them, or the deck keeps showing an app that no longer exists.

**Never drop a report figure straight onto a slide.** It was sized for a page,
and in a slide slot its labels land around 8px. `slides/figs/src/make-bench-figs.py`
is the worked example of the alternative: it reads the plotted series back out
of the committed report SVGs (`slides/figs/src/report_svg.py`) and redraws them
at slide scale, so the slide and the report cannot disagree about a number. Generators may
import `vtscore` directly (they run from a checkout that has it), which is what
lets a mechanism figure plot the *shipped* estimator rather than a redrawing of
it. matplotlib is already a project dependency, so a normal checkout install
runs them; if a generator ever wants something more exotic, install it ad hoc
rather than adding it to `requirements/` for a figure's sake.

## Exporting to PowerPoint

`./render.sh <deck> pptx` (or `make FMT=pptx`) produces one full-slide image
per slide — fine for handing over a read-only deck, not editable.

**`--editable` gives real PowerPoint shapes**: headlines and lists arrive as
text you can retype, figures as pictures you can move or replace.

```bash
./render.sh hold-the-line pptx --editable              # -> _out/hold-the-line.editable.pptx
./render.sh hold-the-line pptx --editable --no-pageno  # ...editable.unnumbered.pptx
make editable                                          # every deck
```

It needs **LibreOffice** on `PATH` — `brew install --cask libreoffice` on macOS,
`apt-get install libreoffice-impress` on Debian/Ubuntu, and about 230 MB on
disk. `render.sh` checks for `soffice` and says so rather than failing inside
Marp. The full deck takes ~90 seconds.

Marp builds it by rendering the deck to PDF and having Impress import that with
`impress_pdf_import`, which reconstructs shapes from the PDF's drawing
operators — and that reconstruction is why `--editable` builds its **own cut of
the deck** (`build.py --editable`, which adds `EDITABLE_STYLE`) rather than
exporting the same one:

- **A CSS text shadow imports as one extra text frame *and* a greyscale bitmap
  of the glyphs, per shadow layer.** The headline's white halo has four, so
  every full-bleed title used to arrive as five stacked copies of itself behind
  four alpha masks. `EDITABLE_STYLE` drops the halo, which this deck can afford:
  it exists to separate the headline from a screenshot's own chrome, and the
  screenshots are composed with the app's left edge at 375px against a title
  notch that ends at 360, so the headline already sits on plain white.
- Everything else survives intact. Figures land full-bleed at exactly
  13.333 x 7.5in, and the exported deck renders indistinguishably from the
  image export.

If you add a CSS effect that Chromium rasterises — a text shadow, an outline, a
blur — check the editable export, and add the override to `EDITABLE_STYLE` if
it comes back as a pile of bitmaps. Export at the end and don't commit the
result; `_out/` is gitignored.
