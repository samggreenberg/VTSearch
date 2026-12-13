---
name: style-check
description: Run a systematic frontend style audit. Use when the user asks for a "style check", "style sweep", or wants to find SCSS violations of the rules in docs/style-guide.md across the codebase. Also use when the run-tests.sh "frontend style audit" gate fails. Static-only - does not render the app.
---

# Frontend style check

Static audit of `frontend/src/**/*.scss` against the rules in
`docs/style-guide.md`: the mistakes behind "spacing looks off / fonts
inconsistent" bugs. One rule (§5.18) reads the templates instead: a
disabled button that doesn't say why.

## How to run it

```
python3 .claude/scripts/style-check.py                 # the curating report
python3 .claude/scripts/style-check.py --show-marked   # ... plus the marked exceptions
python3 .claude/scripts/style-check.py --check         # the gate
```

The report prints findings grouped by rule, each rule with its key in
brackets (`[column-gap]`), `file:line: snippet` for each hit, and a
one-line "why" per rule. It exits 0 whatever it finds.

`--check` is the **frontend style audit** gate in `./run-tests.sh`. It
exits 1 when any hit is unmarked or any marker is broken (see below), and
otherwise prints one line. The tree is kept at zero unmarked hits, so a
gate failure is always about the change in front of you: fix the new hit,
or mark it if it is deliberate.

## What it checks

| Rule | Key | What | How |
|---|---|---|---|
| Broken `var()` | `broken-var` | `var(--x)` with no fallback whose `--x` is defined nowhere (SCSS tree or template/TS style binding) — an invalid/empty render the Angular build won't catch | Paren-aware `var()` parser vs. the set of all defined custom properties |
| Deleted alias | `deleted-alias` | Use of a design-token alias removed in the consolidation pass (`--border-color`, `--bg-secondary`, `--bg-primary`, `--accent-color`, `--color-accent`, `--error`), even behind a `var()` fallback | Alias→canonical map |
| §5.1-2 | `raw-length` | Hardcoded `px`/`rem` in `padding`/`margin`/`gap`/`font-size` | Regex on the property list |
| §5.3   | `hex-color` | Hex color literals in component SCSS | `#xxxxxx` outside `_variables.scss` |
| §5.6   | `bold-weight` | `font-weight: 700` / `bold` | Regex |
| §5.7   | `heading-restyle` | Heading tags (`h1`–`h6`) restyled in component SCSS | Top-level `hN {` rule blocks |
| §5.10  | `transition-all` | `transition: all <custom-duration>` | Regex, ignores tokenised durations |
| §1.8   | `raw-zindex` | Raw `z-index` integers that bypass the `--z-*` scale | Regex, skips lines already resolving through a `var(--…)` |
| §1.10  | `dim-opacity` | Raw `opacity: 0.7` where `var(--opacity-dim)` is the token | Regex on the canonical dim value only |
| Bespoke accent tint | `accent-tint` | Hand-rolled `color-mix(in srgb, var(--accent) N%, transparent)` instead of `--accent-highlight-bg` | Regex on the bare `var(--accent)` form, so the fallback-carrying decorative tint isn't flagged |
| §5.13  | `font-inherit` | `font: inherit` inside component SCSS (specificity trap) | Regex |
| §5.14  | `column-gap` | `flex-direction: column` blocks without an explicit `gap` | Brace-depth aware SCSS parser |
| §5.15  | `redeclared-utility` | Shared utility classes redeclared locally | Top-level `.{class} {` outside shared files |
| §5.18  | `disabled-reason` | A `<button>` with a bound `[disabled]` and no bound `[title]` to say why (§3.6) | Template scan of `frontend/src/**/*.html`; skips a button disabled only by in-flight flags (`submitting()`, `loading()`, …), whose label already says so |

## Marking a deliberate exception

A hit the rule's own text allows (see "Curating findings" below) is
marked in the source, beside the code it excuses, with the rule's key and
the reason:

```scss
opacity: 0.7;  // style-ok(dim-opacity): a hover-brighten rest state (1 on hover)

// style-ok(column-gap): a fill layout; the body below takes the rest of the height
flex-direction: column;
```

```html
<!-- style-ok(disabled-reason): its label reads "Importing…" while disabled -->
<button [disabled]="importing()">…</button>
```

- A marker that shares its line with code covers that line; a marker on
  a line of its own covers the line directly below it. For a hit that
  spans lines (a §5.18 `<button>`), the hit's line is the one the report
  names.
- One rule per marker. A line that trips two rules takes one marker on
  the line and one above it.
- The reason is for the next reader: say *which* exception this is
  (hover-brighten rest state, fill layout, alignment offset), not just
  "intentional".
- `broken-var` and `deleted-alias` take no exceptions: a marker naming
  either fails.
- The gate also fails a marker that excuses nothing (the hit moved or
  was fixed), names no rule, or gives no reason. When you fix a marked
  hit, delete its marker in the same edit.

Prefer fixing to marking. A marker is for a hit the style guide itself
allows; one that only quiets the gate is a violation with a comment on it.

## Curating findings

The scanner is intentionally inclusive - it will flag legitimate
patterns alongside real bugs. Apply judgement before fixing, and mark
what turns out to be legitimate:

- **§5.13 `font: inherit`** is sometimes intentional - e.g. a button
  that is itself nested inside an explicitly-styled small-font header
  (the `.vfb-col` rule in `folder-browser.component.scss` inherits its parent's
  `--font-2xs` uppercase header style on purpose), or an element that
  never combines with `.form-input` / `.form-select`. Check the parent
  chain and the template before marking.
- **§5.14 `flex-direction: column` without `gap`** is fine when each
  child element carries its own `margin` or `padding` - the rule
  allows either pattern. Top-level layout panels (`.left-panel`,
  `.center-panel`, `.app-shell`, etc.), fill layouts whose one child
  takes the remaining height, menus whose rows pad themselves and
  thumbnail cells usually fall in this bucket. A hit is real when
  stacked siblings look like form rows / labelled sections
  (`.form-group`, `<label>`, `.section-title`, `<p>`).
- **§5.18 disabled button with no reason** is real unless the button's
  own label turns into its progress (`Importing…`) under a flag the
  scanner doesn't recognise as in-flight. A bound `[title]` that only
  describes the action still passes the scan, so a reviewer reads the
  disabled branch too.
- **§5.15 redeclared utility class** is almost always real drift -
  the redeclared `.info-text`/`.error-text` blocks across modals are
  near-identical copies. Consolidate rather than mark.
- **§1.10 raw `opacity: 0.7`** has legitimate hits: animation keyframes
  that fade `0`↔`1`, hover-brighten rest states, and the two-tier
  done/future progression dims all carry their own values. It is real
  when the element is decorative or secondary *at rest*.
- **§1.8 raw `z-index`** is, like the two token-resolution checks, close
  to objective: a hit means the component reinvented a `--z-*` layer.
  Adding a new layer means adding a `--z-*` token to `_variables.scss`,
  not a bare integer.
- **The bespoke accent tint** is real on a selected/highlighted item's
  fill, where `--accent-highlight-bg` is the token. A tint that marks no
  selection (a spinner's track ring, a progress band) is an exception.
- **§5.1-2 raw `px`/`rem`** is sometimes a deliberate off-scale value
  (e.g. `padding: var(--space-xs) 0.625rem;`, a 10px horizontal kept
  exact) or an alignment offset rather than a spacing step. Those are
  marked; an unexplained raw value is not an exception.

When in doubt, read the file context (a few lines above and below the
hit) before deciding it's a violation.

## How to report

When invoked by the user, run the script, then:

1. **Summarise total findings** (e.g. "83 hits across 10 rules", plus
   how many are marked).
2. **Highlight the clear bugs first** - the two token-resolution checks
   (**Broken `var()`** and **Deleted alias**) are objective: they have no
   legitimate hits, so treat every one as a bug to fix. After those,
   anything in §5.13 or §5.15 is usually genuine; §5.6 (`font-weight:
   700`) and §5.10 (`transition: all`) are almost always real.
3. **Group §5.14 hits by likely category** (real form/section
   containers vs. top-level layout panels) before listing.
4. **Offer to fix categories one at a time** rather than dumping a
   single mega-diff. The user can pick which categories matter for
   this sweep.

Keep the response scannable - file paths, line numbers, a one-line
"why". Don't paste the script's raw output verbatim if it's hundreds
of lines; curate first.

To re-audit the exceptions themselves, run with `--show-marked`: each
marked hit prints with its reason.

## Extending it

When a new style-guide rule lands (or a new specificity trap is
discovered the way `font: inherit` was), add a check function in
`.claude/scripts/style-check.py` with a new `key`, add it to
`run_checks`, and add a row to the table above. Keep each check small
and focused - a check that flags multiple unrelated patterns becomes
hard to curate.

A new check lands with the tree clean, because the gate fails
otherwise: fix or mark every hit it finds in the same PR. A check whose
hits are all bugs (like `broken-var`) is built with `markable=False`.

The scanner is static-only. A visual sweep (render key modals,
screenshot, look for layout drift) is a useful follow-up but lives
outside this skill.
