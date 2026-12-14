#!/usr/bin/env python3
"""Static SCSS (and template) audit for the VTSearch frontend.

Scans `frontend/src/**/*.scss` - and, for the one template rule (§3.6, a
disabled button says why), `frontend/src/**/*.html` - for violations of the
rules in `docs/style-guide.md`, and prints findings grouped by rule, with
file:line and a one-line explanation per hit.

Two modes:

- **Report** (the default, what the `/style-check` skill runs): every rule,
  every unmarked hit, and any marker problems. Exits 0 - it is for curating.
- **`--check`** (the `run-tests.sh` gate): silent but for a one-line summary
  when the tree is clean; otherwise prints what is wrong and exits 1. Clean
  means no unmarked hit and no broken marker.

A deliberate exception is marked in the source, beside the code it excuses:

    padding: var(--space-xs) 0.625rem;  // style-ok(raw-length): 10px kept exact

    // style-ok(column-gap): a fill layout; the body below takes the rest
    flex-direction: column;

    <!-- style-ok(disabled-reason): its label reads "Importing…" while disabled -->
    <button [disabled]="importing()">…</button>

A marker that shares its line with code covers that line; a marker on a line
of its own covers the line directly below it. It names one rule by its key
(the `[key]` in the report) and must give a reason. A marker that suppresses
no hit, names no rule, names a rule that takes no exceptions, or gives no
reason fails `--check`, so the markers cannot outlive the code they excuse.

Run from the repo root or via the skill.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "frontend" / "src"

# Files where raw values are legitimate (token source-of-truth), relative to
# the source root.
EXCLUDE_FILES = {
    "scss/_variables.scss",
}

# Files where shared utility classes are the source-of-truth (allowed
# to define `.info-text`, `.form-label`, etc.), relative to the source root.
SHARED_UTILITY_FILES = {
    "scss/_components.scss",
    "scss/_picker-shared.scss",
    "scss/_data-table.scss",
    "scss/_layout.scss",
}


@dataclass
class Finding:
    key: str
    rule: str
    description: str
    hits: list[tuple[Path, int, str]] = field(default_factory=list)
    # Hits a `style-ok(<key>)` marker excuses, each with the marker's reason.
    marked: list[tuple[Path, int, str, str]] = field(default_factory=list)
    # False for the rules with no legitimate hits: a marker naming one fails.
    markable: bool = True


def _is_under(path: Path, src_dir: Path, names: set[str]) -> bool:
    try:
        return path.relative_to(src_dir).as_posix() in names
    except ValueError:
        return False


def scss_files(src_dir: Path) -> list[Path]:
    return [f for f in all_scss_files(src_dir) if not _is_under(f, src_dir, EXCLUDE_FILES)]


def all_scss_files(src_dir: Path) -> list[Path]:
    """Every SCSS file, including the token source-of-truth (_variables.scss).

    The token-resolution checks below validate the token file's own internal
    `var()` references too, so they intentionally do not exclude it.
    """
    return sorted(src_dir.rglob("*.scss"))


def html_files(src_dir: Path) -> list[Path]:
    return sorted(src_dir.rglob("*.html"))


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------------------
# Exception markers: `// style-ok(<rule-key>): <reason>`
# ---------------------------------------------------------------------------
# Opened by `//` or `/*` in SCSS and by `<!--` in a template, and runs to the
# end of its line.
MARKER_RE = re.compile(r"(?P<open>//|/\*|<!--)\s*style-ok\((?P<key>[^)]*)\)(?P<rest>.*)$")
MARKER_CLOSERS = {"/*": "*/", "<!--": "-->"}


@dataclass
class Marker:
    path: Path
    line: int  # where the marker is written
    target: int  # the line it covers
    key: str
    reason: str
    used: bool = False


def _parse_markers(path: Path) -> list[Marker]:
    markers: list[Marker] = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        m = MARKER_RE.search(line)
        if not m:
            continue
        rest = m.group("rest").strip()
        closer = MARKER_CLOSERS.get(m.group("open"))
        if closer and rest.endswith(closer):
            rest = rest[: -len(closer)].rstrip()
        reason = rest[1:].strip() if rest.startswith(":") else ""
        on_own_line = not line[: m.start()].strip()
        markers.append(
            Marker(
                path=path,
                line=lineno,
                target=lineno + 1 if on_own_line else lineno,
                key=m.group("key").strip(),
                reason=reason,
            )
        )
    return markers


@cache
def _source(path: Path) -> str:
    """The file's text with every exception marker blanked out.

    The checks read this rather than the raw file, so a marker's own words (a
    reason that quotes `opacity: 0.7`, an issue number that reads as a hex
    color) can never raise a hit of their own. Blanking keeps every offset and
    line number, so hits still point at the real source.
    """
    lines = path.read_text().split("\n")
    for i, line in enumerate(lines):
        m = MARKER_RE.search(line)
        if m:
            lines[i] = line[: m.start()] + " " * (len(line) - m.start())
    return "\n".join(lines)


def _lines(path: Path) -> list[str]:
    return _source(path).splitlines()


# ---------------------------------------------------------------------------
# §5.1-2 Hardcoded px/rem in spacing or font-size properties
# ---------------------------------------------------------------------------
SPACING_PROP = re.compile(
    r"\b(padding|padding-(?:top|right|bottom|left)|margin|margin-(?:top|right|bottom|left)|"
    r"gap|row-gap|column-gap|font-size)\s*:\s*([^;}\n]+)"
)
RAW_LENGTH = re.compile(r"(?<![\w\.\-])(\d+(?:\.\d+)?)(px|rem)\b")
# Values that are conventionally OK even though they're raw:
#   0 of any unit, 1px borders, hairline offsets in skeletons.
RAW_OK_VALUES = {"0px", "0rem", "1px"}


def check_raw_lengths(files: list[Path]) -> Finding:
    f = Finding(
        key="raw-length",
        rule="§5.1-2 Hardcoded px/rem in spacing/font-size",
        description=(
            "Use --space-* / --font-* tokens. Raw values in padding | margin | gap | font-size bypass the token system."
        ),
    )
    for path in files:
        for lineno, line in enumerate(_lines(path), 1):
            stripped = line.strip()
            if stripped.startswith("//"):
                continue
            for m in SPACING_PROP.finditer(line):
                value = m.group(2)
                # Skip if the value is fully a token: `var(--space-md)` etc.
                if "var(--" in value and not RAW_LENGTH.search(re.sub(r"var\([^)]+\)", "", value)):
                    continue
                for length_match in RAW_LENGTH.finditer(value):
                    raw = length_match.group(0)
                    if raw in RAW_OK_VALUES:
                        continue
                    # Allow 1px borders inside `border:` declarations - we
                    # already filter by SPACING_PROP, so they wouldn't reach
                    # here, but skip any leftover.
                    f.hits.append((path, lineno, line.rstrip()))
                    break
    return f


# ---------------------------------------------------------------------------
# §5.3 Hex colors in component SCSS
# ---------------------------------------------------------------------------
HEX_COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b")


def check_hex_colors(files: list[Path]) -> Finding:
    f = Finding(
        key="hex-color",
        rule="§5.3 Hex colors in component SCSS",
        description=(
            "Theme variables only. Component-local hex literals don't respond "
            "to theme changes - add a token to _variables.scss instead."
        ),
    )
    for path in files:
        for lineno, line in enumerate(_lines(path), 1):
            stripped = line.strip()
            if stripped.startswith("//"):
                continue
            # Skip URL-like sequences.
            sanitized = re.sub(r"url\([^)]+\)", "", line)
            for _m in HEX_COLOR.finditer(sanitized):
                f.hits.append((path, lineno, line.rstrip()))
                break
    return f


# ---------------------------------------------------------------------------
# §5.6 font-weight: 700 / bold
# ---------------------------------------------------------------------------
BOLD_RE = re.compile(r"font-weight\s*:\s*(700|bold)\b")


def check_bold_weight(files: list[Path]) -> Finding:
    f = Finding(
        key="bold-weight",
        rule="§5.6 font-weight: 700 / bold",
        description="Use --weight-semibold (600). <strong> is fine; raw 700 is not.",
    )
    for path in files:
        for lineno, line in enumerate(_lines(path), 1):
            if BOLD_RE.search(line) and not line.strip().startswith("//"):
                f.hits.append((path, lineno, line.rstrip()))
    return f


# ---------------------------------------------------------------------------
# §5.7 Heading tags restyled in component SCSS
# ---------------------------------------------------------------------------
HEADING_RULE_RE = re.compile(r"^\s*h[1-6]\s*\{")


def check_heading_restyling(files: list[Path], src_dir: Path) -> Finding:
    f = Finding(
        key="heading-restyle",
        rule="§5.7 Heading tags visually restyled in component SCSS",
        description=(
            "Use the right tag; let the global rule style it. Margin-only "
            "scoping (`h3 { margin: 0 0 var(--space-md); }`) is fine - it "
            "positions the heading without changing its identity. This flags "
            "blocks that override `font-size` or `font-weight`, which is the "
            "actual 'make a smaller tag look like a bigger one' anti-pattern."
        ),
    )
    for path in files:
        if _is_under(path, src_dir, SHARED_UTILITY_FILES):
            continue
        lines = _lines(path)
        i = 0
        while i < len(lines):
            if HEADING_RULE_RE.match(lines[i]):
                # Walk the block until the opening `{` is matched, then
                # inspect the body for visual restyling.
                rule_line = i + 1
                start = i
                stripped = re.sub(r"//.*$", "", lines[i])
                opens = stripped.count("{")
                closes = stripped.count("}")
                depth = opens - closes
                j = i + 1
                while j < len(lines) and depth > 0:
                    stripped = re.sub(r"//.*$", "", lines[j])
                    depth += stripped.count("{") - stripped.count("}")
                    j += 1
                # `body` includes the opening line so single-line rules
                # (`h1 { margin: 0; }`) are inspected correctly.
                body = "\n".join(lines[start:j])
                if re.search(r"\bfont-size\b", body) or re.search(r"\bfont-weight\b", body):
                    f.hits.append((path, rule_line, lines[i].rstrip()))
                i = j
            else:
                i += 1
    return f


# ---------------------------------------------------------------------------
# §5.10 transition: all <custom-duration>
# ---------------------------------------------------------------------------
TRANSITION_ALL_RE = re.compile(r"transition\s*:\s*all\s+0?\.\d+s")


def check_transition_all(files: list[Path]) -> Finding:
    f = Finding(
        key="transition-all",
        rule="§5.10 transition: all <custom-duration>",
        description=(
            "Use var(--transition-base) (or a specific property). `transition: "
            "all 0.2s` couples every animatable property to a one-off duration."
        ),
    )
    for path in files:
        for lineno, line in enumerate(_lines(path), 1):
            if TRANSITION_ALL_RE.search(line) and "var(--transition" not in line:
                f.hits.append((path, lineno, line.rstrip()))
    return f


# ---------------------------------------------------------------------------
# §1.8 Raw z-index (must resolve through a --z-* token)
# ---------------------------------------------------------------------------
RAW_ZINDEX_RE = re.compile(r"\bz-index\s*:\s*(-?\d+)\b")


def check_raw_zindex(files: list[Path]) -> Finding:
    f = Finding(
        key="raw-zindex",
        rule="§1.8 Raw z-index (bypasses the --z-* scale)",
        description=(
            "Never use a raw z-index. Resolve stacking through a --z-* token "
            "(global layers like --z-modal / --z-toast, or the canvas-overlay "
            "scale --z-canvas-base/overlay/top). If you need a new layer, add a "
            "token to _variables.scss instead of a bare integer."
        ),
    )
    for path in files:
        for lineno, line in enumerate(_lines(path), 1):
            stripped = line.strip()
            if stripped.startswith("//"):
                continue
            if "var(--" in line:
                continue
            if RAW_ZINDEX_RE.search(line):
                f.hits.append((path, lineno, line.rstrip()))
    return f


# ---------------------------------------------------------------------------
# §1.10 Raw decorative-dim opacity (should be var(--opacity-dim))
# ---------------------------------------------------------------------------
# The canonical decorative-dim value. A raw `opacity: 0.7` on a decorative or
# secondary element (dimmed icon, chevron, accent divider, hint/note text,
# locked row) should resolve through --opacity-dim so the "recede this
# decoration" value stays consolidated - the same intent as flagging raw
# --space-* / --font-* values. Kept in sync with _variables.scss.
DIM_OPACITY_VALUE = "0.7"
RAW_OPACITY_RE = re.compile(r"\bopacity\s*:\s*(0?\.\d+|1(?:\.0+)?|0)\b")


def check_raw_dim_opacity(files: list[Path]) -> Finding:
    f = Finding(
        key="dim-opacity",
        rule="§1.10 Raw decorative-dim opacity",
        description=(
            f"A raw `opacity: {DIM_OPACITY_VALUE}` on a decorative/secondary "
            "element should use var(--opacity-dim). Legitimate exceptions: "
            "animation keyframes (0<->1 fades), hover-brighten rest states, and "
            "the two-tier done/future progression dims carry their own values - "
            "curate before fixing."
        ),
    )
    for path in files:
        for lineno, line in enumerate(_lines(path), 1):
            stripped = line.strip()
            if stripped.startswith("//"):
                continue
            if "var(--opacity" in line:
                continue
            m = RAW_OPACITY_RE.search(line)
            if m and m.group(1) == DIM_OPACITY_VALUE:
                f.hits.append((path, lineno, line.rstrip()))
    return f


# ---------------------------------------------------------------------------
# Bespoke accent-tinted selection fill (must use --accent-highlight-bg)
# ---------------------------------------------------------------------------
# The canonical selected/highlight tint is --accent-highlight-bg. A hand-rolled
# `color-mix(in srgb, var(--accent) N%, transparent)` reinvents it with a
# slightly-off alpha (a static audit found a stray 18% mix). Matches only the
# bare `var(--accent)` form, so the legitimate decorative tint that carries a
# fallback (`var(--accent, var(--text-primary))`, e.g. keyboard keys) is not
# flagged.
ACCENT_MIX_RE = re.compile(r"color-mix\(\s*in\s+srgb\s*,\s*var\(--accent\)\s+\d", re.IGNORECASE)


def check_bespoke_accent_tint(files: list[Path]) -> Finding:
    f = Finding(
        key="accent-tint",
        rule="Bespoke accent selection tint (use --accent-highlight-bg)",
        description=(
            "The selected/highlight tint has one canonical token, "
            "--accent-highlight-bg. Don't hand-roll `color-mix(in srgb, "
            "var(--accent) N%, transparent)` for a selected item/tile fill - it "
            "drifts the alpha per component. Reach for var(--accent-highlight-bg)."
        ),
    )
    for path in files:
        for lineno, line in enumerate(_lines(path), 1):
            if line.strip().startswith("//"):
                continue
            if ACCENT_MIX_RE.search(line):
                f.hits.append((path, lineno, line.rstrip()))
    return f


# ---------------------------------------------------------------------------
# §5.13 `font: inherit` on form-input/form-select aliases
# ---------------------------------------------------------------------------
def check_font_inherit_trap(files: list[Path]) -> Finding:
    f = Finding(
        key="font-inherit",
        rule="§5.13 `font: inherit` may silently override .form-select",
        description=(
            "Angular view encapsulation gives component-scoped rules higher "
            "specificity than the global .form-input/.form-select. `font: "
            "inherit` in a component class then wins, dropping --font-md and "
            "rendering the page-root 1rem. Use explicit `font-family: inherit; "
            "font-size: var(--font-md);` or set the size that actually applies."
        ),
    )
    for path in files:
        for lineno, line in enumerate(_lines(path), 1):
            if re.search(r"\bfont\s*:\s*inherit\b", line) and not line.strip().startswith("//"):
                f.hits.append((path, lineno, line.rstrip()))
    return f


# ---------------------------------------------------------------------------
# §5.14 flex-direction: column rule blocks without an explicit `gap`
# ---------------------------------------------------------------------------
def check_flex_column_no_gap(files: list[Path]) -> Finding:
    f = Finding(
        key="column-gap",
        rule="§5.14 `flex-direction: column` block missing explicit `gap`",
        description=(
            "Stacked-column containers must own their inter-row spacing. "
            "Either set `gap: var(--space-*)` on the parent or rely on a "
            "child class (form-group, etc.) that has its own margins."
        ),
    )
    for path in files:
        text = _source(path)
        # Walk through SCSS, tracking brace depth and per-block flags.
        # When a block closes, if it set flex-direction: column without a
        # `gap` declaration anywhere in its OWN body, flag the line where
        # the column directive appeared.
        depth = 0
        stack: list[dict] = [{"has_col": False, "col_line": 0, "has_gap": False}]
        line_no = 0
        for line in text.splitlines():
            line_no += 1
            stripped = re.sub(r"//.*$", "", line)
            for ch in stripped:
                if ch == "{":
                    depth += 1
                    stack.append({"has_col": False, "col_line": 0, "has_gap": False})
                elif ch == "}":
                    if stack:
                        frame = stack.pop()
                        if frame["has_col"] and not frame["has_gap"]:
                            # Only flag rules that look like display:flex containers.
                            f.hits.append((path, frame["col_line"], _read_line(text, frame["col_line"])))
                    depth = max(0, depth - 1)
            if "flex-direction" in stripped and "column" in stripped and stack:
                stack[-1]["has_col"] = True
                stack[-1]["col_line"] = line_no
            if re.search(r"\bgap\s*:", stripped) and stack:
                stack[-1]["has_gap"] = True
    return f


def _read_line(text: str, line_no: int) -> str:
    lines = text.splitlines()
    if 1 <= line_no <= len(lines):
        return lines[line_no - 1].rstrip()
    return ""


# ---------------------------------------------------------------------------
# §5.15 Shared utility classes redeclared locally
# ---------------------------------------------------------------------------
SHARED_CLASSES = [
    "info-text",
    "error-text",
    "success-text",
    "status-text",
    "form-label",
    "form-input",
    "form-select",
    "form-hint",
    "form-group",
    "btn",
    "modal-content",
    "modal-header",
    "modal-body",
    "modal-footer",
    "form-actions",
    "modal-close",
    "modal-backdrop",
    "back-btn",
    "link-btn",
    "subhead",
]


def check_redeclared_utility(files: list[Path], src_dir: Path) -> Finding:
    f = Finding(
        key="redeclared-utility",
        rule="§5.15 Shared utility classes redeclared in component SCSS",
        description=(
            "The classes in _components.scss are the source of truth. "
            "Redeclaring `.info-text { ... }` etc. locally drifts styling "
            "across modals and defeats the shared baseline. Extend with a "
            "child selector (`.my-panel .info-text { ... }`) if a scoped "
            "tweak is genuinely needed."
        ),
    )
    # End of the class name must be a non-class-character - not `-` or
    # `\w` - so `.btn-good` and `.form-group--section` (which are new
    # classes, not redeclarations of `.btn` or `.form-group`) don't match.
    pattern = re.compile(r"^\.(" + "|".join(re.escape(c) for c in SHARED_CLASSES) + r")(?![-\w])[^{]*\{")
    for path in files:
        if _is_under(path, src_dir, SHARED_UTILITY_FILES):
            continue
        depth = 0
        for lineno, line in enumerate(_lines(path), 1):
            stripped = re.sub(r"//.*$", "", line)
            # Only flag declarations at top level (depth 0). Nested
            # `.parent { .form-input { ... } }` is a scoped override,
            # not a redeclaration.
            if depth == 0 and pattern.match(line):
                f.hits.append((path, lineno, line.rstrip()))
            depth += stripped.count("{") - stripped.count("}")
            depth = max(depth, 0)
    return f


# ---------------------------------------------------------------------------
# Token resolution: broken var() references + deleted-alias usage
# ---------------------------------------------------------------------------
# Aliases removed in the "Consolidate design tokens" pass. Each mapped to a
# canonical token; component SCSS was codemodded onto the canonical name and
# the alias definitions deleted from _variables.scss. Listing them here (with
# their canonical replacement) lets the scanner catch a resurrection - even one
# hidden behind a var() fallback, which the generic broken-var check below
# would let through - without needing a browser to notice the missing color.
DELETED_ALIASES = {
    "--border-color": "--border",
    "--bg-secondary": "--bg-subtle",
    "--bg-primary": "--bg-panel",
    "--accent-color": "--accent",
    "--color-accent": "--accent",
    "--error": "--color-bad",
}

# Custom-property NAME token. Deliberately excludes a trailing `-`/word char so
# `--bg-secondary` does not swallow `--bg-secondary-btn`.
CUSTOM_PROP = re.compile(r"--[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*")
PROP_DEF = re.compile(r"^\s*(--[a-zA-Z0-9-]+)\s*:")
# Custom properties set from Angular templates / TS (consumed by `var()` in
# SCSS): `[style.--x]`, `style="--x: ..."`, `setProperty('--x', ...)`.
TEMPLATE_PROP = re.compile(
    r"\[style\.(--[a-zA-Z0-9-]+)|setProperty\(\s*['\"`](--[a-zA-Z0-9-]+)|style\s*=\s*\"[^\"]*?(--[a-zA-Z0-9-]+)\s*:"
)


def _strip_comments(text: str) -> str:
    """Blank out `//` line comments and `/* */` block comments, preserving
    every character offset and newline (comment bytes become spaces) so line
    numbers computed against the result still match the original source.

    Doc comments in _components.scss reference tokens as prose (`var(--space-*)`);
    without this, the broken-var check would flag the wildcard `--space`.
    """
    out = list(text)
    n = len(text)
    i = 0
    while i < n:
        two = text[i : i + 2]
        if two == "//":
            j = i
            while j < n and text[j] != "\n":
                out[j] = " "
                j += 1
            i = j
        elif two == "/*":
            j = i
            while j < n and text[j : j + 2] != "*/":
                if text[j] != "\n":
                    out[j] = " "
                j += 1
            # blank the closing */ too (if present)
            for k in range(j, min(j + 2, n)):
                if text[k] != "\n":
                    out[k] = " "
            i = j + 2
        else:
            i += 1
    return "".join(out)


def _var_refs(text: str):
    """Yield (name, has_fallback, offset) for every `var(...)` in *text*.

    Handles nested parens so a `var(--x, var(--y))` fallback is parsed
    correctly: the fallback comma is the first top-level comma inside the
    outer `var(`.
    """
    i = 0
    n = len(text)
    while True:
        start = text.find("var(", i)
        if start == -1:
            return
        j = start + 4
        depth = 1
        comma = -1
        while j < n and depth > 0:
            c = text[j]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c == "," and depth == 1 and comma == -1:
                comma = j
            j += 1
        inner_end = j - 1  # index of the matching ')'
        name_part = text[start + 4 : (comma if comma != -1 else inner_end)]
        m = CUSTOM_PROP.search(name_part)
        if m:
            yield m.group(0), comma != -1, start
        i = j


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _defined_props(src_dir: Path) -> set[str]:
    """All custom properties that resolve at runtime: every `--x:` definition
    across the SCSS tree plus properties set from templates/TS style bindings.
    """
    defined: set[str] = set()
    for path in all_scss_files(src_dir):
        for line in _lines(path):
            m = PROP_DEF.match(line)
            if m:
                defined.add(m.group(1))
    for path in sorted(src_dir.rglob("*.ts")) + html_files(src_dir):
        for m in TEMPLATE_PROP.finditer(path.read_text()):
            defined.add(next(g for g in m.groups() if g))
    return defined


def check_broken_var(files: list[Path], src_dir: Path) -> Finding:
    f = Finding(
        key="broken-var",
        rule="Broken var(): custom property resolves to nothing",
        description=(
            "A `var(--x)` with no fallback whose `--x` is not defined anywhere "
            "(no `--x:` in the SCSS tree, no template/TS style binding) renders "
            "as an invalid/empty value - a real bug the Angular build won't "
            "catch. Add the token to _variables.scss, fix the name, or give it "
            "a fallback: `var(--x, <fallback>)`."
        ),
        markable=False,
    )
    defined = _defined_props(src_dir)
    for path in files:
        text = _source(path)
        for name, has_fallback, offset in _var_refs(_strip_comments(text)):
            if has_fallback or name in defined:
                continue
            f.hits.append((path, _line_of(text, offset), _read_line(text, _line_of(text, offset))))
    return f


def check_deleted_alias(files: list[Path]) -> Finding:
    f = Finding(
        key="deleted-alias",
        rule="Deleted design-token alias in use",
        description=(
            "These alias tokens were removed in the token-consolidation pass; "
            "each has a canonical replacement. Referencing one (even behind a "
            "var() fallback) resurrects a token that no longer exists. Swap to "
            "the canonical name: " + ", ".join(f"{a} -> {c}" for a, c in sorted(DELETED_ALIASES.items())) + "."
        ),
        markable=False,
    )
    for path in files:
        text = _source(path)
        for name, _has_fallback, offset in _var_refs(_strip_comments(text)):
            if name in DELETED_ALIASES:
                f.hits.append((path, _line_of(text, offset), _read_line(text, _line_of(text, offset))))
    return f


# ---------------------------------------------------------------------------
# §5.18 / §3.6 A disabled button that doesn't say why (templates)
# ---------------------------------------------------------------------------
BUTTON_TAG = re.compile(r"<button\b([^>]*)>", re.S)
DISABLED_BINDING = re.compile(r'\[disabled\]="([^"]*)"')
BOUND_TITLE = re.compile(r"\[(?:attr\.)?title\]=")
# A button disabled only while its own work is in flight has a label that says
# so (`Importing…`), the one exemption §3.6 allows.
BUSY_NAME = re.compile(r"(?i)submitting|loading|busy|saving|exporting|retrying|adding")


def check_disabled_without_reason(files: list[Path]) -> Finding:
    f = Finding(
        key="disabled-reason",
        rule="§5.18 Disabled button with no reason on hover (templates)",
        description=(
            "A <button> whose [disabled] is bound must say why while disabled: "
            "a bound [title] naming the next step that enables it (§3.6). Hits "
            "have a static or missing title. A button disabled only while its "
            "own label reads `Importing…` is exempt and is skipped when its "
            "[disabled] names nothing but in-flight flags."
        ),
    )
    for path in files:
        text = _source(path)
        for m in BUTTON_TAG.finditer(text):
            attrs = m.group(1)
            disabled = DISABLED_BINDING.search(attrs)
            if not disabled or BOUND_TITLE.search(attrs):
                continue
            operands = [o for o in disabled.group(1).split("||") if o.strip()]
            if operands and all(BUSY_NAME.search(o) for o in operands):
                continue
            f.hits.append((path, _line_of(text, m.start()), disabled.group(0)))
    return f


# ---------------------------------------------------------------------------
# Running every rule and applying the markers
# ---------------------------------------------------------------------------
@dataclass
class Audit:
    findings: list[Finding]
    # (path, line, message) for every marker that fails the gate.
    marker_problems: list[tuple[Path, int, str]]

    @property
    def unmarked(self) -> int:
        return sum(len(f.hits) for f in self.findings)

    @property
    def marked(self) -> int:
        return sum(len(f.marked) for f in self.findings)

    @property
    def clean(self) -> bool:
        return self.unmarked == 0 and not self.marker_problems


def run_checks(src_dir: Path) -> list[Finding]:
    files = scss_files(src_dir)
    all_files = all_scss_files(src_dir)
    return [
        # Objective token-resolution bugs first (these have no legitimate hits).
        check_broken_var(all_files, src_dir),
        check_deleted_alias(all_files),
        check_raw_lengths(files),
        check_hex_colors(files),
        check_bold_weight(files),
        check_heading_restyling(files, src_dir),
        check_transition_all(files),
        check_raw_zindex(files),
        check_raw_dim_opacity(files),
        check_bespoke_accent_tint(files),
        check_font_inherit_trap(files),
        check_flex_column_no_gap(files),
        check_redeclared_utility(files, src_dir),
        check_disabled_without_reason(html_files(src_dir)),
    ]


def audit(src_dir: Path = SRC_DIR) -> Audit:
    """Run every rule over *src_dir*, then let the markers excuse what they cover."""
    _source.cache_clear()
    findings = run_checks(src_dir)
    by_key = {f.key: f for f in findings}
    markers = [m for p in all_scss_files(src_dir) + html_files(src_dir) for m in _parse_markers(p)]
    problems: list[tuple[Path, int, str]] = []

    usable: dict[tuple[Path, int, str], Marker] = {}
    for m in markers:
        finding = by_key.get(m.key)
        if finding is None:
            problems.append((m.path, m.line, f"style-ok({m.key}) names no rule; the keys are: {', '.join(by_key)}"))
        elif not finding.markable:
            problems.append(
                (m.path, m.line, f"style-ok({m.key}): this rule has no legitimate hits and takes no exceptions; fix it")
            )
        elif not m.reason:
            problems.append((m.path, m.line, f"style-ok({m.key}) gives no reason; write `style-ok({m.key}): <why>`"))
        else:
            usable[(m.path.resolve(), m.target, m.key)] = m

    for finding in findings:
        kept = []
        for path, lineno, snippet in finding.hits:
            m = usable.get((path.resolve(), lineno, finding.key))
            if m is None:
                kept.append((path, lineno, snippet))
            else:
                m.used = True
                finding.marked.append((path, lineno, snippet, m.reason))
        finding.hits = kept

    for m in usable.values():
        if not m.used:
            where = "its own line" if m.target == m.line else "the line below it"
            problems.append(
                (m.path, m.line, f"style-ok({m.key}) is stale: no {m.key} hit on {where} (line {m.target}) to excuse")
            )
    problems.sort(key=lambda p: (rel(p[0]), p[1]))
    return Audit(findings, problems)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
MARKER_HINT = (
    "Fix the hit, or - if it is deliberate - mark it beside the code: "
    "`// style-ok(<key>): <why>` on its line or the line above "
    "(`<!-- ... -->` in a template). See .claude/skills/style-check/SKILL.md."
)


def print_report(result: Audit, show_marked: bool) -> int:
    color = sys.stdout.isatty()
    bold = "\033[1m" if color else ""
    reset = "\033[0m" if color else ""
    dim = "\033[2m" if color else ""
    yellow = "\033[33m" if color else ""
    for finding in result.findings:
        count = len(finding.hits)
        marked = f", {len(finding.marked)} marked deliberate" if finding.marked else ""
        header = (
            f"{bold}── {finding.rule} [{finding.key}] ──{reset}  "
            f"{yellow}{count} hit{'s' if count != 1 else ''}{marked}{reset}"
        )
        print()
        print(header)
        print(f"{dim}{finding.description}{reset}")
        if not finding.hits and not (show_marked and finding.marked):
            print("  (clean)")
            continue
        for path, lineno, snippet in finding.hits:
            print(f"  {rel(path)}:{lineno}: {snippet.strip()}")
        if show_marked:
            for path, lineno, snippet, reason in finding.marked:
                print(f"  {dim}marked {rel(path)}:{lineno}: {snippet.strip()}  -- {reason}{reset}")
    if result.marker_problems:
        print()
        print(f"{bold}── Broken style-ok markers ──{reset}  {yellow}{len(result.marker_problems)}{reset}")
        for path, lineno, message in result.marker_problems:
            print(f"  {rel(path)}:{lineno}: {message}")
    print()
    print(
        f"{bold}Total findings: {result.unmarked}{reset} ({result.marked} marked deliberate; --show-marked lists them)"
    )
    print(
        "Findings are informational - review and curate before fixing; "
        "some hits (e.g. a column-header button intentionally inheriting "
        "its parent's small uppercase font) are legitimate. " + MARKER_HINT
    )
    return 0


def print_check(result: Audit) -> int:
    if result.clean:
        rules = sum(1 for f in result.findings if f.marked)
        print(
            f"style audit OK: no unmarked findings ({result.marked} deliberate exceptions marked, across {rules} rules)"
        )
        return 0
    for finding in result.findings:
        if not finding.hits:
            continue
        print(f"{finding.rule} [{finding.key}]: {len(finding.hits)} hit(s)")
        print(f"  {finding.description}")
        for path, lineno, snippet in finding.hits:
            print(f"  {rel(path)}:{lineno}: {snippet.strip()}")
        print()
    if result.marker_problems:
        print(f"Broken style-ok markers: {len(result.marker_problems)}")
        for path, lineno, message in result.marker_problems:
            print(f"  {rel(path)}:{lineno}: {message}")
        print()
    print(MARKER_HINT)
    print(f"style audit FAILED: {result.unmarked} unmarked finding(s), {len(result.marker_problems)} broken marker(s)")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="gate mode: exit 1 on any unmarked finding or broken marker (what run-tests.sh runs)",
    )
    parser.add_argument("--show-marked", action="store_true", help="also list the hits a marker excuses")
    parser.add_argument("--src", type=Path, default=SRC_DIR, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    result = audit(args.src)
    return print_check(result) if args.check else print_report(result, args.show_marked)


if __name__ == "__main__":
    sys.exit(main())
