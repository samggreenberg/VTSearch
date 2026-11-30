#!/usr/bin/env python3
"""Assemble a Marp deck from a .deck manifest and a library of slide fragments.

A manifest names slides in order; this script concatenates them with `---`
separators, prepends Marp front matter, and preflights everything that would
otherwise fail late (missing fragment, missing figure, a stray `---` inside a
fragment that would silently split one slide into two, a build marker naming a
missing stage figure).

A fragment may carry `<!-- build -->` / `<!-- build: figs/x.webp -->` markers:
progressive-reveal chop points. The audience build expands each marker into an
earlier stage of the slide (the content above the marker, the figure swapped
when the marker names one), all sharing one page number; the speaker build
keeps one page per fragment — the final stage. See slides/README.md.

    ./build.py hold-the-line         # -> _build/hold-the-line.md
    ./build.py --speaker hold-the-line   # -> _build/hold-the-line.speaker.md
    ./build.py --all
    ./build.py --check               # preflight only, write nothing
    ./build.py --list                # decks, slide counts, unused fragments

Beside every assembled deck goes `_build/<deck>[...].nav.json`: the PDF's
bookmarks and page labels, which Chromium cannot write and pdf_nav.py writes in
after the render (see "Navigation" below, and slides/README.md). The outline's
section numerals become links here too, as an anchor laid over each one.

The --speaker variant renders presenter notes *visibly*, PowerPoint
notes-page style: each speaker page shows a miniature of the real rendered
slide beside the notes for it. Notes are the HTML comments that are not Marp
directives — the same comments Marp exports as PPTX/HTML presenter notes, so
they are authored once. The speaker build references per-slide PNGs of the
audience deck's unnumbered cut under _build/imgs/, which render.sh produces
first, and prints each slide's number large in the page's corner instead; run
`./render.sh <deck> pdf --speaker` rather than calling this mode directly.
The audience build is untouched.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SLIDES = ROOT / "fragments"
DECKS = ROOT / "decks"
BUILD = ROOT / "_build"

# ![alt](path)  — captures the path, ignoring any "title" suffix.
IMAGE_RE = re.compile(r"!\[[^\]]*\]\(\s*([^)\s]+)")
# src="path" — the speaker build's frame strip writes raw <img> tags, because a
# markdown image cannot sit inside a <figure> without a blank line either side.
SRC_RE = re.compile(r'src="([^"]+)"')
# A build marker, alone on its line: `<!-- build -->` repeats the slide in the
# audience deck with only the content above the marker; `<!-- build: figs/x.webp -->`
# additionally swaps the slide's (first) figure for that stage's figure. The
# speaker build ignores markers and keeps one page per fragment.
BUILD_RE = re.compile(r"^\s*<!--\s*build(?:\s*:\s*(\S+))?\s*-->\s*$")
# The same marker as a comment body, so notes extraction can skip it.
BUILD_BODY_RE = re.compile(r"\s*build(?:\s*:\s*\S+)?\s*")
# Which of the two frame-overview shapes a fragment's reveals get on the
# speaker page, alone on its line: `<!-- frames: equal -->` for reveals of
# equal standing (a click-through, a run of votes), `<!-- frames: build -->`
# for one picture drawn in stages. Build-up is the default because that is what
# a build marker usually means; the declaration exists because the difference
# is semantic — later frames of a build *contain* the earlier ones — and no
# amount of looking at the PNGs can be trusted to tell. Stripped from every
# emitted deck, and never a presenter note.
FRAMES_RE = re.compile(r"^\s*<!--\s*frames\s*:\s*(\S+)\s*-->\s*$")
FRAMES_BODY_RE = re.compile(r"\s*frames\s*:\s*\S+\s*")
FRAME_STYLES = ("build", "equal")
# What a fragment is called in the PDF's bookmarks when its headline will not
# do, alone on its line: `<!-- bookmark: Data, Set: COCO -->`. The headline is
# the default and is almost always right; this exists for the slide whose
# headline repeats — four "Data, Set" cards would be four identical entries in
# a list whose only job is telling pages apart. Stripped from every emitted
# deck, and never a presenter note.
BOOKMARK_RE = re.compile(r"^\s*<!--\s*bookmark\s*:\s*(.*?)\s*-->\s*$")
BOOKMARK_BODY_RE = re.compile(r"\s*bookmark\s*:.*", re.DOTALL)
# A slide's headline, for its bookmark: the first `#` or `##` line outside a
# comment.
HEADLINE_RE = re.compile(r"^#{1,2}\s+(.+?)\s*$", re.M)
# A top-level item of an ordered list, as the outline fragment writes one:
# `3. Preference`. The *position* of the item is what `+at3` names (the theme
# marks `li:nth-of-type(3)`), so the number written is not read.
OUTLINE_ITEM_RE = re.compile(r"^(\d+\.\s+)(\S.*?)\s*$")
# The link `link_outline` puts on an outline line: an empty anchor the theme
# lays over the line's Roman numeral (`section.outline ol li > a:empty`), so
# the numeral jumps to its section and the rest of the slide is left to the
# click-to-advance area (#4618). Empty, because the numeral is drawn by the
# theme's counter, not by the markdown; *before* the line's text, so the
# closing line's `<span class="closing">` stays the item's child, which is how
# the theme finds it (`li:has(> .closing)`); and a markdown link rather than
# an `<a>` tag, because Marp sanitises raw HTML and drops an `href` in a scheme
# it does not know, which is every link in the probe (`PROBE_SCHEME`).
SECTION_LINK = "[]({})"
# What the outline-link probe links to instead of `#<page>`: a page number
# Chromium cannot resolve inside a deck holding only the outline. See
# `probe_bodies` and pdf_nav.py.
PROBE_SCHEME = "vtsnav:"
# The page label of a page that carries no number — the title slide, which is
# the only thing `_paginate: false` is for.
UNNUMBERED_LABEL = "title"
# The page number, emitted by this script rather than by Marpit. Marpit can
# only count pages or hold the previous count, and this deck needs neither: the
# title slide takes no number at all (so the first real slide is 1, not 2), and
# a fragment shown six times over is *one* slide shown six ways, which wants one
# number and six letters however far apart the six pages fall. Both are rules
# about fragments, which Marpit cannot see, so `paginate: false` goes in the
# front matter and the number is drawn here.
PAGENO_DIV = '<div class="pageno">{}</div>'
# Emitted on every page of a numbering group, and nowhere else: the letter that
# distinguishes 5a from 5b. Absolutely positioned by the theme just right of the
# page number, and drawn fainter than it, so the pair reads as one label with
# the letter subordinate to the number.
LETTER_DIV = '<div class="pageno-letter">{}</div>'
# A page number is also the way back: on every slide inside a section, the
# number (and its letter) links to the outline showing that opened the section
# — the "you are here" list, from which any other section is one more click.
# Raw HTML, because the folio divs above are HTML blocks, which markdown does
# not reach into. See `section_homes`.
HOME_LINK = '<a href="#{}">{}</a>'
# A fragment that opts out of numbering entirely — the title slide. It keeps
# Marpit's own spelling because that is what the directive means; what this
# script adds is that such a slide does not *consume* a number either.
UNPAGINATED_RE = re.compile(r"<!--\s*_paginate:\s*false\s*-->")
# A fragment's own per-slide class directive, merged into the injected one.
CLASS_RE = re.compile(r"<!--\s*_class:\s*(.+?)\s*-->")
# A line that is exactly a Marp slide separator.
RULE_RE = re.compile(r"^-{3,}\s*$")
#: A line break inside a headline. See `check_headline`.
BR_RE = re.compile(r"<br\s*/?>", re.I)
# An HTML comment, possibly spanning lines.
COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
# A line that sets a Marp/Marpit directive (`_class: lead`, `paginate: false`,
# ...). A comment whose every non-blank line matches is a directive comment;
# any other comment is a presenter note (mirrors Marp's own reading).
DIRECTIVE_LINE_RE = re.compile(
    r"^\s*_?(?:marp|theme|style|class|paginate|header|footer|color|transition"
    r"|headingDivider|math|lang|size|background[A-Za-z]*)\s*:"
)

# Front-matter keys we default when a manifest doesn't set them.
DEFAULT_FRONTMATTER = {"marp": "true", "theme": "vtsearch", "paginate": "false"}

#: Manifest keys that are for the repository's tooling, not for Marp, and so are
#: kept out of the assembled deck's front matter. `publish: false` keeps a deck
#: off the rolling `slides-latest` release (scripts/release/publish-slides.sh):
#: for a talk cut from the master, whose every page is already published there.
MANIFEST_ONLY_KEYS = {"publish"}

# Extra CSS for the editable-PowerPoint cut, injected as a `style:` front-matter
# key so the theme itself is untouched.
#
# Marp builds an editable `.pptx` by rendering the deck to PDF and importing it
# into Impress with `impress_pdf_import`; that importer reconstructs shapes from
# the PDF's drawing operators, and it reconstructs a **CSS text shadow** as one
# more text frame plus a greyscale bitmap of the glyphs, per shadow layer. The
# headline's white halo has four layers, so every full-bleed title arrived in
# PowerPoint as five stacked copies of itself behind four alpha masks — which
# is what made the editable export look broken, and the only thing that did:
# the figures themselves import at exactly the right size and position (#3779).
#
# Dropping the halo costs this deck almost nothing. It exists to separate the
# headline from a screenshot's own chrome, and the screenshots are composed with
# the app's left edge at 375px while the title notch ends at 360 — so on every
# slide in this deck the headline already sits on plain white.
EDITABLE_STYLE = "section.full h2 { text-shadow: none; }"


class DeckError(Exception):
    pass


def parse_manifest(path: Path) -> tuple[dict[str, str], list[tuple[str, list[str]]]]:
    """Return (front-matter dict, ordered `(slide name, extra classes)` pairs).

    Format: `key: value` lines, then a `slides:` line, then one slide name per
    line. `#` starts a comment anywhere, so a slide can be parked by commenting
    it out rather than deleting it.

    A slide line may carry trailing `+class` tokens — `outline-foo +at2` — which
    are merged into that *use* of the fragment. It exists for the one thing a
    fragment cannot say about itself: a deck that shows its outline again
    before each section wants the same five lines six times over, with a
    different one marked each time. Six near-identical fragments would be six
    copies to keep in step; one fragment used six ways cannot drift.
    """
    front: dict[str, str] = {}
    slides: list[tuple[str, list[str]]] = []
    in_slides = False

    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line == "slides:":
            in_slides = True
            continue
        if in_slides:
            name, *tokens = line.split()
            bad = [t for t in tokens if not t.startswith("+")]
            if bad:
                raise DeckError(f"{path.name}:{lineno}: expected `+class` after the fragment name, got {bad[0]!r}")
            slides.append((name, [t[1:] for t in tokens]))
        elif ":" in line:
            key, value = line.split(":", 1)
            front[key.strip()] = value.strip()
        else:
            raise DeckError(f"{path.name}:{lineno}: expected `key: value`, got {line!r}")

    if not in_slides:
        raise DeckError(f"{path.name}: no `slides:` section")
    if not slides:
        raise DeckError(f"{path.name}: `slides:` section is empty")
    return front, slides


def with_extra_classes(text: str, extras: list[str]) -> str:
    """Append a `_class` directive merging *extras* into whatever the fragment sets.

    Marpit takes the last `_class` on a slide, so the new directive has to
    restate the fragment's own classes rather than only adding to them.
    """
    if not extras:
        return text
    own = CLASS_RE.findall(text)
    merged = " ".join(dict.fromkeys((own[-1].split() if own else []) + extras))
    return f"{text}\n\n<!-- _class: {merged} -->"


def yaml_scalar(value: str) -> str:
    """Quote a front-matter value if bare YAML would misread it."""
    if value and (value[0] in "\"'" or re.fullmatch(r"[\w./+-]+", value)):
        return value
    return '"' + value.replace('"', '\\"') + '"'


def rewrite_images(text: str) -> str:
    """Repoint image paths from repo-root-relative to _build/-relative.

    Fragments are authored with paths like `figs/x.webp` relative to the repo
    root, but the assembled deck lives in _build/, so Marp would resolve them
    one directory too deep. Marp only *warns* about missing local files and
    still exits 0, so this must be right rather than merely checked.
    """

    def repoint(match: re.Match[str]) -> str:
        target = match.group(1)
        if target.startswith(("http://", "https://", "data:", "/")):
            return match.group(0)
        relative = os.path.relpath(ROOT / target, BUILD)
        return match.group(0).replace(target, relative)

    return SRC_RE.sub(repoint, IMAGE_RE.sub(repoint, text))


def stage_letter(index: int) -> str:
    """The suffix a build's *index*-th page carries after the slide number.

    Pages of one build group share a page number (`_paginate: hold`), which is
    what makes "the slide with the mixture plot" name one slide — but it also
    leaves the room and the presenter with no way to say *which* reveal. So
    every page of a group carries a letter after the number: 5a, 5b, 5c. A
    fragment with no build markers is one page and carries no letter.
    """
    letters = ""
    while True:
        index, remainder = divmod(index, 26)
        letters = chr(ord("a") + remainder) + letters
        if index == 0:
            return letters
        index -= 1


def is_directive_comment(body: str) -> bool:
    lines = [line for line in body.splitlines() if line.strip()]
    return bool(lines) and all(DIRECTIVE_LINE_RE.match(line) for line in lines)


def fragment_notes(text: str) -> list[str]:
    """A fragment's presenter notes, one entry per paragraph.

    Notes are the non-directive HTML comments; note text is markdown, and the
    continuation-line indentation of the comment style is stripped so it can't
    be misread as a code block. The return value is flat — a paragraph, not a
    comment, is the unit — because that is the granularity the speaker build
    has to page at: one comment holding a slide's whole narration is longer
    than any page can show, so a splitter working comment by comment would
    have nothing to split.
    """
    notes: list[str] = []
    for match in COMMENT_RE.finditer(text):
        body = match.group(1)
        if is_directive_comment(body) or any(
            pattern.fullmatch(body) for pattern in (BUILD_BODY_RE, FRAMES_BODY_RE, BOOKMARK_BODY_RE)
        ):
            continue
        # Reflow: Marp renders single newlines as hard breaks, so joining the
        # comment's wrapped lines with "\n" would keep its ragged wrapping.
        # Collapse each blank-line-separated block to one line instead.
        for block in re.split(r"\n\s*\n", body):
            paragraph = " ".join(line.strip() for line in block.split("\n") if line.strip())
            if paragraph:
                notes.append(paragraph)
    return notes


def strip_notes(text: str) -> str:
    """Remove presenter-note comments, keeping directive comments."""

    def drop(match: re.Match[str]) -> str:
        return match.group(0) if is_directive_comment(match.group(1)) else ""

    return COMMENT_RE.sub(drop, text)


def swap_figure(body: str, figure: str) -> str:
    """Repoint the first image in *body* at *figure* (a slides/-relative path)."""
    match = IMAGE_RE.search(body)
    if not match:
        return body  # check_fragment already reported the missing image
    return body[: match.start()] + match.group(0).replace(match.group(1), figure) + body[match.end() :]


def expand_builds(text: str) -> list[str]:
    """Expand a fragment's build markers into its audience slide sequence.

    The fragment is authored as the *final* slide; each `<!-- build -->` marker
    chops an earlier reveal out of it: a slide holding only the content above
    the marker, with the figure swapped when the marker names one, and with
    presenter notes stripped (they belong to the final slide alone). The final
    slide — the full fragment, markers removed — comes last. Every slide (the
    final one included) gets the theme's top-anchoring `build` class, so a
    reveal adds ink below what is already on screen instead of re-centring the
    column between pages. A fragment with no markers returns itself.

    Page numbers and letters are *not* set here: they belong to the fragment's
    whole numbering group, which `assemble` knows about and one fragment does
    not — a fragment shown six times over is six pages of one slide.
    """
    # The frames directive steers the speaker build only, and the bookmark one
    # the PDF's navigation; Marp would read either as a presenter note, so
    # neither reaches an emitted deck.
    lines = [line for line in text.splitlines() if not (FRAMES_RE.match(line) or BOOKMARK_RE.match(line))]
    markers = [(i, m.group(1)) for i, m in ((i, BUILD_RE.match(line)) for i, line in enumerate(lines)) if m]
    if not markers:
        return ["\n".join(lines)]

    # Appended last so it wins over any `_class` the fragment sets itself,
    # which is why it must also carry those classes forward.
    fragment_class = CLASS_RE.search(text)
    build_class = f"<!-- _class: {fragment_class.group(1)} build -->" if fragment_class else "<!-- _class: build -->"

    slides: list[str] = []
    for count, (cut, figure) in enumerate(markers):
        kept = [line for line in lines[:cut] if not BUILD_RE.match(line)]
        body = strip_notes("\n".join(kept)).strip("\n")
        if figure:
            body = swap_figure(body, figure)
        slides.append(f"{body}\n\n{build_class}")
    final = "\n".join(line for line in lines if not BUILD_RE.match(line)).strip("\n")
    slides.append(f"{final}\n\n{build_class}")
    return slides


def fragment_frame_style(text: str) -> str:
    """Which overview shape a fragment's frames get. See `frame_overview`."""
    for line in text.splitlines():
        match = FRAMES_RE.match(line)
        if match:
            return match.group(1)
    return "build"


def page_count(text: str) -> int:
    """How many audience pages one *use* of a fragment renders as."""
    return len([line for line in text.splitlines() if BUILD_RE.match(line)]) + 1


#: Speaker-page geometry, in CSS px at 1280x720. Every number here mirrors a
#: rule in the theme's `section.speaker` block: they are one layout described
#: twice, once to draw it and once to decide what fits in it, so a change to
#: either half is a change to both.
SPEAKER_PAD_X, SPEAKER_PAD_Y = 42, 36
SPEAKER_W = 1280 - 2 * SPEAKER_PAD_X
SPEAKER_H = 720 - 2 * SPEAKER_PAD_Y
#: The visual column — the miniature and the frame overview — floats left at
#: this share of the page, and the notes wrap around it and then *under* it.
#: That reflow is what buys a wordy slide its one page: a note that starts
#: beside a 478px column finishes across the full 1196.
VISUAL_FRACTION = 0.40
#: An equal-weight overview gets a wider column, because it is carrying the
#: whole slide rather than a hero plus footnotes: at 40% its frames would be
#: half the size of the hero they replaced, which is the opposite of the point.
#: The notes lose a little width beside it and get it all back underneath.
VISUAL_FRACTION_EQUAL = 0.52
#: Two equal frames stack, one above the other, rather than sitting side by
#: side: side by side in the 52% column each came out a quarter of the page
#: across, smaller than a build's hero, so a two-screen slide read as "two
#: tiny but no large" (owner, #5171). Stacked, the pair is bound by the page's
#: height instead of the column's width, and this is the widest column whose
#: two frames and the gap between them still fit SPEAKER_H.
VISUAL_FRACTION_STACK = 0.47
VISUAL_W = VISUAL_FRACTION * SPEAKER_W
VISUAL_GUTTER = 34
FRAME_GAP = 10
FRAME_BORDER = 2
#: Gap between the strip of earlier frames and the hero miniature under it.
STRIP_TOP = 18
SLIDE_ASPECT = 9 / 16

#: Presenter notes are 20px, the deck's own floor. They were 18px while the
#: longest slides' narration ran to a page of prose; notes are now a sentence or
#: three a page (STYLE.md, *Presenter notes are what you say*), and the type came
#: back up to match (owner, #4884).
NOTES_FONT_PX = 20
NOTES_LINE_HEIGHT = 1.38
NOTES_LINE_PX = NOTES_FONT_PX * NOTES_LINE_HEIGHT
#: Average glyph width of the notes face. Measured against the theme: 20px
#: Liberation Sans in a 636px column fits about 67 characters, i.e. 9.5px each, and
#: the face scales linearly. Deliberately a touch wide — overestimating the
#: width fails a deck that would in fact have fitted, which costs an edit,
#: while underestimating it clips a sentence the presenter cannot read.
NOTES_PX_PER_CHAR = 9.5 * NOTES_FONT_PX / 20
NOTES_LINES = int(SPEAKER_H // NOTES_LINE_PX)
#: A paragraph's bottom margin, in lines.
NOTES_PARAGRAPH_GAP = 0.4


def frame_columns(count: int, style: str) -> int:
    """How many frames a row of the overview holds.

    The two styles want different things from the grid. An **equal-weight**
    overview *is* the slide — every frame carries its own content — so its
    frames are as big as the column lets them be, and it never shrinks itself
    to buy room for prose: a pair stacks (see `VISUAL_FRACTION_STACK`), three
    and four go in a 2x2 (owner, #5171: three in a row made each a sixth of
    the page across), and five or more go three to a row.

    A **build-up** puts its earlier frames first, in letter order, in the
    smallest square grid that holds them, and its last frame under them as the
    hero, so the column reads a, b, c … and ends on the slide (owner, #4884:
    the hero on top made the order e, a, b, c, d). One column for
    one earlier frame, so a two-frame build shows both frames at one size; two
    up to four; three up to nine; four up to sixteen (owner, #4884: "don't take
    4x4 until you need it"). The presenter has to recognise those frames, not
    only count them, and a strip sized to save the notes a few lines of full
    width made a short build's frames a quarter of the column across. A square
    grid holds the strip's height nearly constant however long the build — a
    3x3 of 152px frames stands as tall as a 2x2 of 234px ones — so it is the
    frames that shrink with the build, and only as far as the build forces.
    """
    if style == "equal":
        return 1 if count <= 2 else (2 if count <= 4 else 3)
    return max(1, math.ceil(math.sqrt(count)))


def _grid_height(count: int, cols: int, width: float = VISUAL_W) -> float:
    rows = math.ceil(count / cols)
    cell = (width - (cols - 1) * FRAME_GAP) / cols
    return rows * _cell_height(cell) + (rows - 1) * FRAME_GAP


def visual_shape(frames: int, style: str) -> str:
    """The visual column's CSS modifier: `build`, `equal`, or `stack` for an equal pair."""
    return "stack" if style == "equal" and frames == 2 else style


VISUAL_FRACTIONS = {"build": VISUAL_FRACTION, "equal": VISUAL_FRACTION_EQUAL, "stack": VISUAL_FRACTION_STACK}


def visual_width(style: str, frames: int = 0) -> float:
    """How wide the floated visual column stands, in px. See `frame_overview`."""
    return VISUAL_FRACTIONS[visual_shape(frames, style)] * SPEAKER_W


def _cell_height(width: float) -> float:
    return width * SLIDE_ASPECT + FRAME_BORDER


def speaker_visual_height(frames: int, style: str) -> float:
    """How tall the floated visual column stands, in px.

    This is what decides how much of the notes column is narrow (beside the
    pictures) and how much is full width (below them), so it has to agree with
    the theme to the pixel rather than approximately.
    """
    width = visual_width(style, frames)
    if frames < 2:
        return _cell_height(width)
    if style == "equal":
        return _grid_height(frames, frame_columns(frames, style), width)
    return _cell_height(width) + STRIP_TOP + _grid_height(frames - 1, frame_columns(frames - 1, style))


def notes_lines_used(notes: list[str], visual_height: float, visual_width_px: float = VISUAL_W) -> float:
    """Estimate how many lines *notes* occupy beside and below the visual column.

    Lines above the float's bottom edge are narrow; everything after it runs
    the full width of the page. The estimate walks a paragraph line by line so
    one that *starts* beside the pictures and finishes under them is costed at
    both widths, which is the common case and the whole reason the float is
    worth having.
    """
    beside = math.ceil(visual_height / NOTES_LINE_PX)
    narrow = SPEAKER_W - visual_width_px - VISUAL_GUTTER
    line = 0.0
    for index, note in enumerate(notes):
        if index:
            line += NOTES_PARAGRAPH_GAP
        remaining = len(note)
        while True:
            width = narrow if line < beside else SPEAKER_W
            remaining -= max(1, int(width / NOTES_PX_PER_CHAR))
            line += 1
            if remaining <= 0:
                break
    return line


def notes_overflow(notes: list[str], frames: int, style: str) -> float:
    """Lines by which *notes* miss fitting one speaker page; 0.0 when they fit."""
    used = notes_lines_used(notes, speaker_visual_height(frames, style), visual_width(style, frames))
    return max(0.0, used - NOTES_LINES)


def _frame_cell(deck: str, page: int, letter: str) -> str:
    return f'<figure><img src="_build/imgs/{deck}.{page:03d}.png"><figcaption>{letter}</figcaption></figure>'


def distinct_frames(showings: list[Showing]) -> dict[str, list[list[int]]]:
    """Each fragment's numbering group as the distinct pictures it shows, each with every page that shows it.

    A fragment shown twice the same way shows the same pictures twice: Lost &
    Found again before Vision is pages a and b once more, as c and d. Drawn
    as four frames on the speaker page, the pair the slide is about came out a
    quarter of the size of a hero, two of them repeats (owner, #5171). So a
    page is the same picture as an earlier one when it is the same stage of a
    showing with the same extra classes, and the overview draws it once,
    captioned with all its letters. The outline's showings differ in the line
    each marks (`+atN`), so they stay sixteen pictures.
    """
    frames: dict[str, list[list[int]]] = {}
    seen: dict[tuple[str, tuple[str, ...], int], list[int]] = {}
    for name, extras, _stages, pages in showings:
        for stage, page in enumerate(pages):
            key = (name, tuple(extras), stage)
            if key in seen:
                seen[key].append(page)
            else:
                seen[key] = [page]
                frames.setdefault(name, []).append(seen[key])
    return frames


def frame_overview(deck: str, pages: list[int], group: list[int], style: str, frames: list[list[int]]) -> str:
    """The floated visual column: this showing's slide, and its sibling frames.

    Two shapes, because a group's frames are not all the same kind of thing.

    A **build-up** — the default, and what a `<!-- build -->` marker usually
    means — reveals one picture in stages, so only the last frame holds all of
    it. That frame is the hero, drawn big under the rest, which sit above it
    in letter order: the presenter needs to *read* the slide they are on and
    only needs to *recognise* the steps that got there, and the column reads in
    the order the room sees it.

    An **equal-weight** group has no such last frame. Its reveals are different
    pictures of equal standing — three screens of a click-through, six votes in
    a row — so a hero would be an arbitrary one of them blown up while the ones
    that carry the argument stay thumbnails. Every frame is drawn the same size
    instead, which is also *bigger*, because the hero's space is shared out.

    A fragment that renders as one page has no overview at all; it is the hero
    and nothing else.

    *frames* is the group as distinct pictures (`distinct_frames`): a picture
    the deck shows more than once is drawn once, captioned with every letter
    it carries.
    """
    hero = pages[-1]
    if len(frames) < 2:
        return f'<figure class="speaker-hero"><img src="_build/imgs/{deck}.{hero:03d}.png"></figure>\n'
    letters = {page: stage_letter(index) for index, page in enumerate(group)}

    def caption(frame: list[int]) -> str:
        return ", ".join(letters[page] for page in frame)

    if style == "equal":
        shown, tail = frames, ""
    else:
        # Every frame but the one drawn big — "earlier" for a real build, "the
        # other showings" for a fragment the deck comes back to — and the big
        # one after them, so the column reads in letter order.
        big = next(frame for frame in frames if hero in frame)
        shown = [frame for frame in frames if frame is not big]
        tail = (
            f'<figure class="speaker-hero"><img src="_build/imgs/{deck}.{hero:03d}.png">'
            f"<figcaption>{caption(big)}</figcaption></figure>\n"
        )
    cols = frame_columns(len(shown), style)
    cells = "\n".join(_frame_cell(deck, frame[0], caption(frame)) for frame in shown)
    return f'<div class="speaker-frames speaker-frames--c{cols}">\n{cells}\n</div>\n{tail}'


def notes_for_showing(notes: list[str], letters: set[str], first: bool) -> list[str]:
    """The notes belonging to one *showing* of a fragment shown several times.

    A fragment used once narrates all of itself on its one speaker page. A
    fragment used six times — the outline, coming back before each section —
    does not: the presenter reaching section 3 wants the line about section 3,
    not the four paragraphs they read at section 1 for the third time (#3265).

    So a note that names a letter goes to the showing that prints that letter,
    and a note that names none is general to the slide and goes to its first
    showing only.
    """
    kept = []
    for note in notes:
        named = set(NOTE_LETTER_RE.findall(note))
        if named & letters or (not named and first):
            kept.append(note)
    return kept


def showing_notes(text: str, pages: list[int], group: list[int]) -> list[str]:
    """The notes one showing of a fragment narrates.

    A fragment shown only once still goes through `notes_for_showing`, with
    every letter it prints: that keeps all its notes, except those naming only
    pages a *different* deck prints. A talk cut from the master deck can show a
    slide fewer times than the master does (`vision-find`, twice there, once in
    `search-and-research`), and the lines written for the showings it dropped
    are not this deck's to read.
    """
    letters = {stage_letter(group.index(page)) for page in pages}
    return notes_for_showing(fragment_notes(text), letters, first=pages[0] == group[0])


def speaker_label(number: int | None, pages: list[int], group: list[int]) -> str:
    """The slide's address as the speaker page prints it, large, bottom right.

    The miniatures are rendered from the *unnumbered* cut of the deck: a 20px
    number shrunk to a 40% thumbnail is too small to read, and it repeats on
    every frame of the contact sheet. So the page prints the number once, at a
    size a presenter can find at a glance, and it is the same number the room
    sees. A fragment shown more than once adds this showing's letters (the
    outline before section 3 is `1d`), because its speaker pages are otherwise
    the same picture; a build's page covers every letter, which the contact
    sheet already labels, so it prints the number alone.
    """
    if number is None:
        return ""
    if pages == group:
        return str(number)
    return f"{number}{''.join(stage_letter(group.index(page)) for page in pages)}"


def speaker_page(
    deck: str,
    pages: list[int],
    group: list[int],
    text: str,
    number: int | None = None,
    home: int | None = None,
    frames: list[list[int]] | None = None,
) -> str:
    """One showing of a fragment as one speaker page: pictures beside notes.

    The miniature is the per-slide PNG of the audience deck (rendered by
    render.sh into _build/imgs/ before this runs), so the speaker sees what the
    audience sees, pixel for pixel, except the page number: the images are the
    unnumbered cut, and the page prints the number itself, large, in its
    bottom-right corner (`speaker_label`). When the fragment renders as more
    than one page, `frame_overview` draws the rest of the group with it, in
    whichever of the two shapes the fragment declares.

    *pages* is this showing's audience pages; *group* is every page the
    fragment renders as across the deck. They differ only for a fragment shown
    more than once, where the overview still shows the whole slide and the
    notes are narrowed to this showing.

    *home* is the speaker page of the outline that opened this slide's section,
    which the printed number links back to (`section_homes`); None prints it
    plain.

    Always exactly one page. Notes that would not fit are a deck error raised
    by `check_speaker_fit`, not a continuation page: a presenter mid-sentence
    does not turn over, so notes split across two pages are notes half read.
    """
    style = fragment_frame_style(text)
    frames = frames if frames is not None else [[page] for page in group]
    visual = frame_overview(deck, pages, group, style, frames)
    notes = showing_notes(text, pages, group) or ["*(no presenter notes on this slide)*"]
    label = speaker_label(number, pages, group)
    if label and home is not None:
        label = HOME_LINK.format(home, label)
    folio = f'\n\n<div class="speaker-pageno">{label}</div>' if label else ""
    return (
        "<!-- _class: speaker -->\n<!-- _paginate: false -->\n\n"
        f'<div class="speaker-page">\n<div class="speaker-visual speaker-visual--{visual_shape(len(frames), style)}">\n'
        f"{visual}"
        '</div>\n<div class="speaker-notes">\n\n' + "\n\n".join(notes) + "\n\n</div>\n</div>" + folio
    )


def check_build_markers(name: str, text: str, problems: list[str]) -> None:
    """Preflight a fragment's build markers: syntax, stage figures, swappability."""
    saw_image = False
    for lineno, line in enumerate(text.splitlines(), 1):
        saw_image = saw_image or bool(IMAGE_RE.search(line))
        marker = BUILD_RE.match(line)
        if marker is None:
            if line.strip().startswith("<!-- build"):
                problems.append(
                    f"fragments/{name}.md:{lineno}: malformed build marker — expected "
                    f"`<!-- build -->` or `<!-- build: figs/x.webp -->` alone on its line"
                )
            continue
        figure = marker.group(1)
        if figure is None:
            continue
        if not (ROOT / figure).exists():
            problems.append(f"fragments/{name}.md:{lineno}: build figure not found: {figure}")
        if not saw_image:
            problems.append(
                f"fragments/{name}.md:{lineno}: build marker names a figure, but no image appears above it to swap"
            )


# A page letter as a presenter note refers to it: `**c** — the same cut, ...`.
NOTE_LETTER_RE = re.compile(r"\*\*([a-z])\*\*")


def check_note_letters(name: str, text: str, pages: int, problems: list[str], printed: int = 0) -> None:
    """Preflight that a numbering group's notes name every page of it.

    The audience deck prints a letter on every page of a group (5a, 5b, 5c) and
    the speaker build labels every frame of its contact sheet with the same
    letter, so a presenter reads the notes *against* those letters — which only
    works if there is a note for each. A frame nobody wrote a line for is the
    failure this catches, and it is the kind that is invisible until you are
    standing in front of a room (#3246).

    *pages* is the group's size across the whole deck, not the fragment's own
    reveal count, so a fragment shown six times owes six lettered notes even
    though it carries no build markers — and gets one note per showing rather
    than the same four paragraphs six times over.

    A single note may name several letters (`**a**, **b** — recapitulation`);
    what is checked is coverage, not one note per page.

    The stray-letter half runs on a one-page slide too: notes naming **b**
    onward on a slide with one page are the trace of build markers that went
    missing, which would otherwise pass as a plain one-page slide. It measures
    against *printed*, the most pages any deck renders the fragment as
    (`pages_in_any_deck`), not this deck's *pages*: a talk cut from the master
    may show a slide fewer times, and the notes for the showings it dropped are
    still owed to the master (`showing_notes` leaves them off this deck's
    speaker pages). Missing build markers shrink the slide in every deck, so the
    half still fires on them.
    """
    named = {m.group(1) for comment in COMMENT_RE.finditer(text) for m in NOTE_LETTER_RE.finditer(comment.group(1))}
    missing = [stage_letter(i) for i in range(pages) if stage_letter(i) not in named] if pages >= 2 else []
    if missing:
        problems.append(
            f"fragments/{name}.md: this slide is {pages} pages, but its presenter notes "
            f"never mention page {', '.join(missing)} — write a note per reveal, named by "
            f"the letter the deck prints on it (`**{missing[0]}** — ...`)"
        )
    stray = sorted(letter for letter in named if letter not in {stage_letter(i) for i in range(max(pages, printed))})
    if stray:
        problems.append(
            f"fragments/{name}.md: presenter notes name page {', '.join(stray)}, but this "
            f"slide is only {pages} pages (a-{stage_letter(pages - 1)})"
        )


def check_headline(name: str, text: str, problems: list[str]) -> None:
    """A headline may break once, and only once.

    The half of `slides/STYLE.md`'s *A title is two lines at most* that can be
    seen from the markdown. **Where** a two-line headline breaks is a fact about
    rendered pixels and belongs to `balance-titles.mjs`, which needs a browser
    and so cannot run in this gate — but two `<br>`s are three lines however
    they measure, and that is worth catching here rather than in a render
    somebody has to look at.
    """
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.startswith("## "):
            continue
        breaks = len(BR_RE.findall(line))
        if breaks > 1:
            problems.append(
                f"fragments/{name}.md:{lineno}: headline breaks {breaks} times, so it is "
                f"{breaks + 1} lines; a title is two lines at most (slides/STYLE.md). "
                f"Use fewer words, not a third line"
            )


def check_frames_directive(name: str, text: str, problems: list[str]) -> None:
    """Preflight a fragment's `<!-- frames: ... -->` declaration."""
    seen = []
    for lineno, line in enumerate(text.splitlines(), 1):
        match = FRAMES_RE.match(line)
        if match:
            seen.append((lineno, match.group(1)))
        elif line.strip().startswith("<!-- frames"):
            problems.append(
                f"fragments/{name}.md:{lineno}: malformed frames directive — expected "
                f"`<!-- frames: build -->` or `<!-- frames: equal -->` alone on its line"
            )
    for lineno, style in seen:
        if style not in FRAME_STYLES:
            problems.append(
                f"fragments/{name}.md:{lineno}: unknown frame style {style!r} — "
                f"expected one of {', '.join(FRAME_STYLES)}"
            )
    if len(seen) > 1:
        lines = ", ".join(str(lineno) for lineno, _ in seen)
        problems.append(f"fragments/{name}.md: more than one frames directive (lines {lines})")


def check_bookmark_directive(name: str, text: str, problems: list[str]) -> None:
    """Preflight a fragment's `<!-- bookmark: ... -->` declaration."""
    seen = []
    for lineno, line in enumerate(text.splitlines(), 1):
        match = BOOKMARK_RE.match(line)
        if match:
            seen.append(lineno)
            if not match.group(1):
                problems.append(f"fragments/{name}.md:{lineno}: empty bookmark directive — name the slide or delete it")
        elif line.strip().startswith("<!-- bookmark"):
            problems.append(
                f"fragments/{name}.md:{lineno}: malformed bookmark directive — expected "
                f"`<!-- bookmark: <title> -->` alone on its line"
            )
    if len(seen) > 1:
        problems.append(f"fragments/{name}.md: more than one bookmark directive (lines {', '.join(map(str, seen))})")


def check_speaker_fit(
    showings: list[Showing], texts: dict[str, str], group: dict[str, list[int]], problems: list[str]
) -> None:
    """Preflight that every showing's notes fit on its one speaker page.

    Run on every build, the audience one included, because the fit is a
    property of the fragment and not of the deck you happen to be rendering. A
    slide whose narration only fits across two pages is one nobody can present
    from — the presenter turns over mid-sentence, or more often does not notice
    the second page at all — and discovering that at `--speaker` time means
    discovering it the evening before the talk.
    """
    frames = distinct_frames(showings)
    for name, _extras, _stages, pages in showings:
        style = fragment_frame_style(texts[name])
        notes = showing_notes(texts[name], pages, group[name])
        over = notes_overflow(notes, len(frames[name]), style)
        if not over:
            continue
        characters = math.ceil(over * SPEAKER_W / NOTES_PX_PER_CHAR)
        letters = "".join(stage_letter(group[name].index(page)) for page in pages)
        where = f" (showing {letters})" if pages != group[name] else ""
        problems.append(
            f"fragments/{name}.md{where}: presenter notes overflow the speaker page by about "
            f"{over:.0f} of {NOTES_LINES} lines — trim roughly {characters} characters. A speaker "
            f"page never continues onto a second one; see slides/README.md, and slides/STYLE.md "
            f"on what a note is for."
        )


#: The most lines an outline holds, the closing line included: the theme sizes
#: the list to its length (`--outline-lines` in `themes/vtsearch.css`, which
#: counts this far and no further), and at sixteen its type is at 22px, one step
#: above the deck's floor. Keep the two in step.
OUTLINE_MAX_LINES = 16


def check_outline_length(name: str, text: str, problems: list[str]) -> None:
    """Preflight that an outline fits the slot the theme sizes it into.

    Past the ceiling the theme stops shrinking the type and the list runs off
    the slide: the first and last sections are the ones cut, which is the
    failure #4598 met at the old fixed spacing.
    """
    items = outline_items(text)
    if len(items) > OUTLINE_MAX_LINES:
        problems.append(
            f"fragments/{name}.md: the outline has {len(items)} lines, and the theme fits at most "
            f"{OUTLINE_MAX_LINES} (the closing line included) — merge sections, or cut the talk's own outline"
        )


#: A presenter note's letter marker, `**c** —` or `**a**, **b** —`. The speaker
#: build reads it, so the dash in it is markup rather than prose, and it is the
#: one em dash a fragment may hold.
NOTE_MARKER_RE = re.compile(r"\*\*[a-z]\*\*(?:\s*,\s*\*\*[a-z]\*\*)*\s*—")


def check_em_dash(name: str, text: str, problems: list[str]) -> None:
    """Preflight STYLE.md's *Write it like a person*: no em dash on a slide or in its notes.

    The slide's own text and the presenter notes alike: the notes are what the
    speaker says, and a sentence that needs an em dash reads like a sentence
    nobody said (owner, #5203). Figures are held to the same rule by
    `slide_figure.save`.
    """
    for lineno, line in enumerate(NOTE_MARKER_RE.sub("", text).splitlines(), 1):
        if "—" in line:
            problems.append(
                f"fragments/{name}.md:{lineno}: em dash in {line.strip()[:60]!r}; reword it "
                f"(a colon, a comma, two sentences) rather than swapping in another dash"
            )


def check_fragment(name: str, text: str, problems: list[str]) -> None:
    for lineno, line in enumerate(text.splitlines(), 1):
        if RULE_RE.match(line):
            problems.append(
                f"fragments/{name}.md:{lineno}: bare `---` splits this fragment into two "
                f"slides; use `***` for a horizontal rule"
            )
    check_em_dash(name, text, problems)
    check_headline(name, text, problems)
    check_outline_length(name, text, problems)
    check_build_markers(name, text, problems)
    check_frames_directive(name, text, problems)
    check_bookmark_directive(name, text, problems)
    for match in IMAGE_RE.finditer(text):
        target = match.group(1)
        if target.startswith(("http://", "https://", "data:")):
            continue
        if not (ROOT / target).exists():
            line = text[: match.start()].count("\n") + 1
            problems.append(f"fragments/{name}.md:{line}: figure not found: {target}")


#: One showing of a fragment: its name, that use's extra classes, the audience
#: slides it renders as, and the audience page numbers they occupy.
Showing = tuple[str, list[str], list[str], list[int]]


def lay_out(
    deck: str, names: list[tuple[str, list[str]]], problems: list[str]
) -> tuple[list[Showing], dict[str, str], dict[str, list[int]]]:
    """Read every fragment and lay out the deck's audience pages.

    Returns the showings in manifest order, each fragment's text, and each
    fragment's whole numbering *group* — every page it renders as across the
    deck. The group is what a fragment cannot know about itself: shown more
    than once, it is one slide shown several ways, and its number and letters
    belong to all its showings together.
    """
    showings: list[Showing] = []
    texts: dict[str, str] = {}
    group: dict[str, list[int]] = {}
    page = 0  # audience-deck page count, builds included
    for name, extras in names:
        fragment = SLIDES / f"{name}.md"
        if not fragment.exists():
            problems.append(f"{deck}.deck: missing fragment: fragments/{name}.md")
            continue
        text = texts.setdefault(name, fragment.read_text().strip("\n"))
        check_fragment(name, text, problems)
        stages = [with_extra_classes(stage, extras) for stage in expand_builds(text)]
        pages = list(range(page + 1, page + 1 + len(stages)))
        page += len(stages)
        group.setdefault(name, []).extend(pages)
        showings.append((name, extras, stages, pages))
    return showings, texts, group


def pages_in_any_deck() -> dict[str, int]:
    """Each fragment's most audience pages in any one deck, builds and repeat showings included.

    What `check_note_letters` measures stray note letters against. A manifest
    that will not parse is skipped here: its own preflight reports it.
    """
    most: dict[str, int] = {}
    for deck in all_decks():
        try:
            _, names = parse_manifest(DECKS / f"{deck}.deck")
        except DeckError:
            continue
        here: dict[str, int] = {}
        for name, _extras in names:
            fragment = SLIDES / f"{name}.md"
            if fragment.exists():
                here[name] = here.get(name, 0) + page_count(fragment.read_text().strip("\n"))
        for name, pages in here.items():
            most[name] = max(most.get(name, 0), pages)
    return most


def slide_numbers(showings: list[Showing], texts: dict[str, str]) -> dict[str, int]:
    """Each numbered fragment's slide number, in order of first showing.

    A slide's number is claimed by its fragment's first showing and reused by
    the rest; a fragment marked `_paginate: false` — the title slide — takes no
    number and does not consume one, so the first real slide is 1 rather than 2.
    """
    numbers: dict[str, int] = {}
    for name, _extras, _stages, _pages in showings:
        if name not in numbers and not UNPAGINATED_RE.search(texts[name]):
            numbers[name] = len(numbers) + 1
    return numbers


# Navigation: what a PDF reader can do with a deck besides turn its pages.
#
# - The outline's numerals are links, each to the page its section starts on
#   (`link_outline`), and every slide's page number links back to that page
#   (`section_homes`). Chromium turns a `#<page>` link into an internal PDF
#   link unaided, so these are plain markup, and the HTML export follows them.
# - Bookmarks: the sections, and the slides in each (`bookmarks`).
# - Page labels: the viewer's page box reads `5c`, the address printed on the
#   page, rather than the page's position in the file (`audience_labels`).
# - Click to advance: the middle of every page, audience or speaker, is a link
#   to the next page, so a viewer with no slideshow mode is one anyway
#   (`advance_pages`); on the outline it is carved around the numerals' links.
#
# Chromium writes none of the last three, so `assemble` puts them in
# `_build/<deck>[...].nav.json` beside the markdown and pdf_nav.py writes them
# into the rendered PDF. They are worked out here because they are facts about
# fragments and showings, which nothing downstream of this script can see.

#: The outline's closing line, by its class: what `+end` marks.
CLOSING_RE = re.compile(r'class="[^"]*\bclosing\b')


def plain_text(markdown: str) -> str:
    """Inline *markdown* as a bookmark shows it: no tags, line breaks or emphasis."""
    text = re.sub(r"<[^>]+>", "", BR_RE.sub(" ", markdown))
    return " ".join(html.unescape(re.sub(r"[*`]", "", text)).split())


def bookmark_title(name: str, text: str) -> str:
    """A fragment's bookmark: its `bookmark:` directive, else its headline."""
    for line in text.splitlines():
        match = BOOKMARK_RE.match(line)
        if match:
            return match.group(1)
    headline = HEADLINE_RE.search(COMMENT_RE.sub("", text))
    return plain_text(headline.group(1)) if headline else name


def outline_items(text: str) -> list[str]:
    """An outline fragment's lines, in the order `+atN` counts them; [] for any other fragment."""
    own = CLASS_RE.findall(text)
    if not own or "outline" not in own[-1].split():
        return []
    return [m.group(2) for m in map(OUTLINE_ITEM_RE.match, COMMENT_RE.sub("", text).splitlines()) if m]


def marked_item(extras: list[str], items: list[str]) -> int | None:
    """Which outline line a showing marks — `+at3` the third, `+end` the closing one.

    A showing that marks a line is where that line's section starts, so it is
    both the page the line links to and the section's bookmark. None when the
    showing marks nothing; an index past the end when it marks a line the
    outline does not have, which `check_outline_marks` reports.
    """
    if not items:
        return None
    for extra in extras:
        at = re.fullmatch(r"at(\d+)", extra)
        if at:
            return int(at.group(1)) - 1
        if extra == "end":
            return next((i for i, item in enumerate(items) if CLOSING_RE.search(item)), len(items))
    return None


def section_pages(showings: list[Showing], texts: dict[str, str], firsts: list[int]) -> dict[str, dict[int, int]]:
    """Where each outline line's section starts: fragment -> line -> page.

    *firsts* is each showing's first page in the deck being built — the
    audience deck's, or the speaker deck's one page per showing — which is all
    that tunes the links to one cut or the other. A line marked twice links to
    its first showing.
    """
    targets: dict[str, dict[int, int]] = {}
    for (name, extras, _stages, _pages), page in zip(showings, firsts):
        item = marked_item(extras, outline_items(texts[name]))
        if item is not None:
            targets.setdefault(name, {}).setdefault(item, page)
    return targets


def section_homes(showings: list[Showing], texts: dict[str, str], firsts: list[int]) -> list[int | None]:
    """The page each showing's number links back to: the outline that opened its section.

    *firsts* is as for `section_pages`. None for a showing that opens a section
    — it already is the outline — and for the slides before the first section,
    which have no section to return to.
    """
    homes: list[int | None] = []
    home = None
    for (name, extras, _stages, _pages), page in zip(showings, firsts):
        if marked_item(extras, outline_items(texts[name])) is not None:
            home = page
            homes.append(None)
        else:
            homes.append(home)
    return homes


def link_outline(text: str, targets: dict[int, int], href: str) -> str:
    """Make each outline line's numeral in *text* a link to the page its section starts on.

    Only the numeral, not the line (#4618): the rest of the slide is the
    click-to-advance area every other slide has, so a presenter clicking
    through the deck moves on from an outline like from anything else, and
    jumps only by aiming at a section's number. The link is `SECTION_LINK`,
    an empty anchor the theme lays over the numeral, so a reader who never
    clicks sees the same slide.

    *href* formats the page: `#{}` in a deck, which Chromium resolves to the
    page itself because Marpit gives every slide its page number as its `id`,
    and `vtsnav:{}` in the probe (`probe_bodies`). A line the theme hides — the
    closing line, on every showing but the last — is not drawn, so Chromium
    writes no link for it.
    """
    item = -1

    def link(line: str) -> str:
        nonlocal item
        match = OUTLINE_ITEM_RE.match(line)
        if not match:
            return line
        item += 1
        if item not in targets:
            return line
        return f"{match.group(1)}{SECTION_LINK.format(href.format(targets[item]))}{match.group(2)}"

    pieces = re.split(r"(<!--.*?-->)", text, flags=re.DOTALL)
    return "".join(piece if piece.startswith("<!--") else "\n".join(map(link, piece.split("\n"))) for piece in pieces)


#: The outline numbers its sections in Roman numerals (`upper-roman` in the
#: theme), so the deck's pages, all Arabic, are never mistaken for sections.
ROMAN = ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))


def roman(number: int) -> str:
    """*number* as the outline's list prints it: `4` -> `IV`. Enough for any outline (under 40 lines)."""
    out = ""
    for value, numeral in ROMAN:
        count, number = divmod(number, value)
        out += numeral * count
    return out


def bookmarks(showings: list[Showing], texts: dict[str, str], firsts: list[int]) -> list[list[int | str]]:
    """The PDF's bookmarks, in the shape PyMuPDF's `set_toc` takes: `[level, title, page]`.

    A showing that marks an outline line opens a section, titled by that line
    as the slide numbers it — `IV. Inclination`, in the Roman numerals the
    theme prints sections in — and every slide after it sits one level under
    it until the next; a slide before the first section — the title, the
    opening outline — is top-level. A slide's entry leads with its page number
    the same way, `17. The Cutting Room`, so the sidebar names a slide by the
    address the room and the presenter use for it; the title slide has none.
    One entry per showing, never per page: a build's reveals are one slide,
    and its entry lands on the first of them.
    """
    numbers = slide_numbers(showings, texts)
    toc: list[list[int | str]] = []
    nested = False
    for (name, extras, _stages, _pages), page in zip(showings, firsts):
        items = outline_items(texts[name])
        item = marked_item(extras, items)
        if item is None:
            title = bookmark_title(name, texts[name])
            number = numbers.get(name)
            toc.append([2 if nested else 1, f"{number}. {title}" if number else title, page])
            continue
        toc.append([1, f"{roman(item + 1)}. {plain_text(items[item])}", page])
        nested = True
    return toc


def advance_pages(count: int) -> list[int]:
    """The pages, of a deck *count* pages long, whose middle is a link to the next page (#4563).

    Every page but the last, which has nowhere to go. It is what makes a PDF
    viewer with no slideshow mode into one: click the slide, get the next.
    The speaker deck is no exception (#4634): a presenter rehearsing from it
    turns its pages the same way, and its next page is the next slide's. Nor
    is the outline (#4618): its numerals are links of their own, each to its
    section — on a speaker page, laid over the miniature — and pdf_nav.py
    carves the area around them, so the rest of the page advances like any
    other. The rectangle itself is pdf_nav.py's (`ADVANCE_INSET`), since it is
    a fact about the page's size rather than about fragments.
    """
    return list(range(1, count))


def page_address(number: int | None, page: int, group: list[int]) -> tuple[str, str]:
    """A page's number and letter as the deck prints them: `("5", "c")`, `("12", "")`.

    `("", "")` for a page that takes no number.
    """
    if number is None:
        return "", ""
    return str(number), stage_letter(group.index(page)) if len(group) > 1 else ""


def audience_labels(showings: list[Showing], texts: dict[str, str], group: dict[str, list[int]]) -> list[str]:
    """Every audience page's label: the address the page prints, `5c`.

    So a viewer's page box agrees with the corner of the slide, and a reader
    told "look at 17c" can type exactly that. Computed whether or not the
    numbers are drawn, for the same reason the numbering is: a page's address
    is the same in the handover cut as in the one being presented.
    """
    numbers = slide_numbers(showings, texts)
    return [
        "".join(page_address(numbers.get(name), page, group[name])) or UNNUMBERED_LABEL
        for name, _extras, _stages, pages in showings
        for page in pages
    ]


def speaker_labels(showings: list[Showing], texts: dict[str, str], group: dict[str, list[int]]) -> list[str]:
    """Every speaker page's label: the address it prints in its own corner."""
    numbers = slide_numbers(showings, texts)
    return [
        speaker_label(numbers.get(name), pages, group[name]) or UNNUMBERED_LABEL
        for name, _extras, _stages, pages in showings
    ]


def probe_bodies(showings: list[Showing], texts: dict[str, str]) -> tuple[list[str], list[int]]:
    """The outline-link probe: each outline showing alone, and its speaker page.

    On a speaker page the outline is a picture — a PNG of the audience slide —
    so its lines can only be clickable once something has measured where they
    are. The probe is the measurement: those slides as the PNGs drew them (the
    unnumbered cut, the same classes), each line linking to its section's
    *speaker* page through `PROBE_SCHEME`. render.sh renders it to PDF and
    pdf_nav.py lays its link rectangles over the miniatures. A `#<page>` link
    could not carry the page: Chromium drops a link to a slide the document
    does not have, and a deck of outline slides alone has almost none of them.
    """
    firsts = list(range(1, len(showings) + 1))
    targets = section_pages(showings, texts, firsts)
    bodies: list[str] = []
    pages: list[int] = []
    for (name, _extras, stages, _pages), page in zip(showings, firsts):
        if name in targets:
            bodies.append(link_outline(stages[-1], targets[name], PROBE_SCHEME + "{}"))
            pages.append(page)
    return bodies, pages


def check_outline_marks(deck: str, showings: list[Showing], texts: dict[str, str], problems: list[str]) -> None:
    """Preflight that every `+atN` / `+end` on an outline names a line it has.

    The theme would quietly mark nothing, and the links and bookmarks would
    have no line to hang the section on.
    """
    for name, extras, _stages, _pages in showings:
        items = outline_items(texts[name])
        item = marked_item(extras, items)
        if item is None or item < len(items):
            continue
        mark = next(extra for extra in extras if extra == "end" or re.fullmatch(r"at\d+", extra))
        lacks = 'a `<span class="closing">` line' if mark == "end" else f"only {len(items)} lines"
        problems.append(f"{deck}.deck: `{name} +{mark}` marks a line fragments/{name}.md lacks — it has {lacks}")


def check_bookmarks(deck: str, showings: list[Showing], texts: dict[str, str], problems: list[str]) -> None:
    """Preflight that no two slides share a bookmark.

    The bookmarks exist to tell pages apart, and two entries reading the same
    cannot. A fragment shown twice is one slide and may repeat its own; two
    fragments whose headlines match — the "Data, Set" cards — need a
    `<!-- bookmark: ... -->` line to say which is which.
    """
    owners: dict[str, str] = {}
    for (name, *_), (_level, title, _page) in zip(showings, bookmarks(showings, texts, [0] * len(showings))):
        first = owners.setdefault(str(title), name)
        if first != name:
            problems.append(
                f"{deck}.deck: fragments/{first}.md and fragments/{name}.md would both be bookmarked "
                f"{title!r} — add a `<!-- bookmark: ... -->` line to one of them saying which is which"
            )


def audience_bodies(
    showings: list[Showing],
    texts: dict[str, str],
    group: dict[str, list[int]],
    pageno: bool = True,
    links: bool = True,
) -> list[str]:
    """The audience deck's slides, each carrying its page number and letter.

    The numbers are `slide_numbers`'. `pageno=False` draws neither, for a deck being handed over rather than
    presented. The numbers are earned — they are how a question from the room
    names a slide, and how this repo's own review comments do — so this is an
    export option and not a style choice: nothing else about the deck changes,
    and the numbering is still computed, so a page's *address* is the same
    whether or not it is printed on it.

    `links=False` leaves the outline's numerals and the page numbers unlinked,
    for the editable PowerPoint cut, where a link to "page 31" of a PDF that no
    longer exists would mean nothing. The handover cut has no numbers, so it
    has no way back to the outline either; its outline links still work.
    """
    numbers = slide_numbers(showings, texts)
    firsts = [pages[0] for *_, pages in showings]
    targets = section_pages(showings, texts, firsts) if links else {}
    homes = section_homes(showings, texts, firsts) if links else [None] * len(showings)
    bodies: list[str] = []
    for (name, _extras, stages, pages), home in zip(showings, homes):
        for stage, page in zip(stages, pages):
            if name in targets:
                stage = link_outline(stage, targets[name], "#{}")
            number, letter = page_address(numbers.get(name), page, group[name])
            if home is not None:
                number, letter = (HOME_LINK.format(home, mark) if mark else "" for mark in (number, letter))
            marks = ""
            if number and pageno:
                marks = "\n\n" + PAGENO_DIV.format(number)
                if letter:
                    marks += "\n\n" + LETTER_DIV.format(letter)
            bodies.append(stage + marks)
    return bodies


def speaker_bodies(
    deck: str,
    showings: list[Showing],
    texts: dict[str, str],
    group: dict[str, list[int]],
    write: bool,
    problems: list[str],
) -> list[str]:
    """The speaker deck's pages: exactly one per showing.

    The miniature is the *final* stage of the audience build, which is the page
    the fragment's notes narrate, and `frame_overview` draws the rest of the
    numbering group beside or beneath it. Notes that would not fit one page are
    a deck error (`check_speaker_fit`), so this never emits two pages for one
    slide.
    """
    numbers = slide_numbers(showings, texts)
    homes = section_homes(showings, texts, list(range(1, len(showings) + 1)))
    frames = distinct_frames(showings)
    bodies: list[str] = []
    for (name, _extras, _stages, pages), home in zip(showings, homes):
        for number in pages if write else []:
            if not (BUILD / "imgs" / f"{deck}.{number:03d}.png").exists():
                problems.append(
                    f"{deck}.deck: missing slide image _build/imgs/{deck}.{number:03d}.png — "
                    f"the speaker build needs the audience deck rendered to per-slide PNGs "
                    f"first; use `./render.sh {deck} pdf --speaker`, which does both"
                )
        bodies.append(speaker_page(deck, pages, group[name], texts[name], numbers.get(name), home, frames[name]))
    return bodies


def front_matter(front: dict[str, str], *, speaker: bool, editable: bool) -> str:
    """The assembled deck's front matter: the defaults, the manifest's keys, and what the cut adds."""
    merged = dict(DEFAULT_FRONTMATTER)
    merged.update({k: v for k, v in front.items() if k not in MANIFEST_ONLY_KEYS})
    if speaker and merged.get("title"):
        # The two cuts side by side in a PDF viewer should not read alike, and
        # an OS truncates a long title from the end, so the difference leads.
        merged["title"] = f"Presenter: {merged['title']}"
    if editable:
        merged["style"] = EDITABLE_STYLE
    return "\n".join(f"{k}: {yaml_scalar(v)}" for k, v in merged.items())


def assemble(deck: str, write: bool, speaker: bool = False, pageno: bool = True, editable: bool = False) -> list[str]:
    """Preflight one deck; write _build/<deck>[.speaker|.editable|.unnumbered].md unless write=False.

    Returns the list of problems found (empty means the deck is clean).
    """
    manifest = DECKS / f"{deck}.deck"
    if not manifest.exists():
        raise DeckError(f"no such deck: {manifest.relative_to(ROOT)}")

    front, names = parse_manifest(manifest)
    problems: list[str] = []
    if front.get("publish", "true") not in ("true", "false"):
        problems.append(f"{deck}.deck: `publish:` is `true` or `false`, got {front['publish']!r}")
    showings, texts, group = lay_out(deck, names, problems)

    printed = pages_in_any_deck()
    for name, text in texts.items():
        check_note_letters(name, text, len(group[name]), problems, printed.get(name, 0))
    check_speaker_fit(showings, texts, group, problems)
    check_outline_marks(deck, showings, texts, problems)
    check_bookmarks(deck, showings, texts, problems)
    if problems:
        return problems  # the navigation below indexes the outline lines those checks vouch for

    if speaker:
        bodies = speaker_bodies(deck, showings, texts, group, write, problems)
        firsts = list(range(1, len(showings) + 1))
        labels = speaker_labels(showings, texts, group)
        probe, probe_pages = probe_bodies(showings, texts)
    else:
        bodies = audience_bodies(showings, texts, group, pageno, links=not editable)
        firsts = [pages[0] for *_, pages in showings]
        labels = audience_labels(showings, texts, group)
        probe, probe_pages = [], []
    nav = {
        "toc": bookmarks(showings, texts, firsts),
        "labels": labels,
        "probe": probe_pages,
        "advance": advance_pages(len(labels)),
    }

    if problems or not write:
        return problems

    header = front_matter(front, speaker=speaker, editable=editable)

    BUILD.mkdir(exist_ok=True)
    parts = [""] if speaker else [p for p, on in ((".editable", editable), (".unnumbered", not pageno)) if on]
    suffix = ".speaker" if speaker else "".join(parts)
    out = BUILD / f"{deck}{suffix}.md"
    body = rewrite_images("\n\n---\n\n".join(bodies))
    out.write_text(f"---\n{header}\n---\n\n{body}\n")

    # Verify against the emitted file, not the sources: the paths that matter
    # are the ones Marp will resolve, from _build/.
    problems += [f"{deck}.deck: unresolvable from _build/: {target}" for target in unresolvable_images(body)]
    if problems:
        out.unlink()
        return problems

    # What pdf_nav.py writes into the rendered PDF; see "Navigation" above.
    out.with_suffix(".nav.json").write_text(json.dumps(nav, ensure_ascii=False, indent=1) + "\n")
    if speaker:
        probe_out = BUILD / f"{deck}.probe.md"
        if probe:
            probe_body = rewrite_images("\n\n---\n\n".join(probe))
            probe_out.write_text(f"---\n{header}\n---\n\n{probe_body}\n")
        else:
            probe_out.unlink(missing_ok=True)

    print(f"built {out.relative_to(ROOT)}  ({len(bodies)} slides)")
    return []


def unresolvable_images(body: str) -> list[str]:
    """Local image paths in an assembled deck body that don't resolve from _build/."""
    missing: list[str] = []
    for pattern in (IMAGE_RE, SRC_RE):
        for match in pattern.finditer(body):
            target = match.group(1)
            if target.startswith(("http://", "https://", "data:")):
                continue
            if not (BUILD / target).exists():
                missing.append(target)
    return missing


def all_decks() -> list[str]:
    return sorted(p.stem for p in DECKS.glob("*.deck"))


def cmd_list() -> None:
    used: set[str] = set()
    for deck in all_decks():
        try:
            front, names = parse_manifest(DECKS / f"{deck}.deck")
        except DeckError as exc:
            print(f"  {deck:<24} !! {exc}")
            continue
        used.update(name for name, _ in names)
        pages = 0
        for name, _ in names:
            fragment = SLIDES / f"{name}.md"
            pages += page_count(fragment.read_text().strip("\n")) if fragment.exists() else 1
        builds = f"  ({pages} pages with builds)" if pages != len(names) else ""
        unpublished = "  [not published]" if front.get("publish") == "false" else ""
        print(f"  {deck:<24} {len(names):>2} slides{builds}{unpublished}")

    orphans = sorted(p.stem for p in SLIDES.glob("*.md") if p.stem not in used)
    if orphans:
        print("\nfragments in no deck (fine — a library holds spares):")
        for name in orphans:
            print(f"  fragments/{name}.md")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("deck", nargs="?", help="deck name (without .deck)")
    parser.add_argument(
        "--speaker",
        action="store_true",
        help="render presenter notes visibly; writes _build/<deck>.speaker.md",
    )
    parser.add_argument(
        "--editable",
        action="store_true",
        help="build the cut Marp's --pptx-editable imports cleanly; writes _build/<deck>.editable.md",
    )
    parser.add_argument(
        "--no-pageno",
        dest="pageno",
        action="store_false",
        help="draw no page numbers; writes _build/<deck>.unnumbered.md",
    )
    parser.add_argument("--all", action="store_true", help="build every deck")
    parser.add_argument("--check", action="store_true", help="preflight only")
    parser.add_argument("--list", action="store_true", help="show decks and orphans")
    args = parser.parse_args()

    if args.list:
        cmd_list()
        return 0

    if args.speaker and args.editable:
        parser.error("--editable and --speaker are mutually exclusive: the speaker view is a PDF, not a deck to edit")

    if args.speaker and not args.pageno:
        parser.error(
            "--no-pageno and --speaker are mutually exclusive: the speaker view is "
            "navigated by those numbers — its contact sheet labels every frame with "
            "the letter the audience deck prints beside them."
        )

    targets = all_decks() if (args.all or args.check) else [args.deck] if args.deck else []
    if not targets:
        parser.error("give a deck name, --all, --check, or --list")

    problems: list[str] = []
    for deck in targets:
        try:
            problems += assemble(
                deck, write=not args.check, speaker=args.speaker, pageno=args.pageno, editable=args.editable
            )
        except DeckError as exc:
            problems.append(str(exc))

    # A fragment shared by several decks reports once per deck; dedupe so the
    # count reflects things to fix, not decks affected.
    unique = list(dict.fromkeys(problems))
    if unique:
        print(f"\n{len(unique)} problem(s):", file=sys.stderr)
        for problem in unique:
            print(f"  {problem}", file=sys.stderr)
        return 1

    if args.check:
        print(f"{len(targets)} deck(s) OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
