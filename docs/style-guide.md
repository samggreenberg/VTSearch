# VTSearch Frontend Style Guide

This is the canonical reference for visual styling in the Angular frontend. **All component SCSS must use the tokens and classes defined here** - raw `px`/`rem` values for padding, margins, gaps, font sizes, border radii, and transition durations are not allowed. Hex color literals are not allowed. The shared classes in `frontend/src/scss/_components.scss` are the source of truth for buttons, form fields, modals, and typography; one-off restyling of these elements is not allowed.

The frontend is **desktop-only**. There are no responsive breakpoints, touch-targeted controls, or mobile layouts to design for.

---

## 1. Design tokens

Tokens live in `frontend/src/scss/_variables.scss` as CSS custom properties on `:root` (with overrides on `[data-theme="light"]` and `[data-theme="highviz"]`). Reference them with `var(--name)`. **Never hardcode a value that has a token.**

### 1.1 Spacing - `--space-*`

Use the spacing scale for `padding`, `margin`, `gap`, and similar layout offsets. The scale is sized so each step roughly doubles, giving clear visual rhythm without dozens of arbitrary increments.

| Token         | Value     | When to use |
|---------------|-----------|-------------|
| `--space-2xs` | 0.125rem (2px) | Badge inner padding, hairline offsets |
| `--space-xs`  | 0.25rem (4px)  | Tight icon/text gaps, list-item gaps |
| `--space-sm`  | 0.375rem (6px) | Default button gap, small padding |
| `--space-md`  | 0.5rem (8px)   | Standard toolbar/header gap, default control padding |
| `--space-lg`  | 0.75rem (12px) | Card padding, table cell padding |
| `--space-xl`  | 1rem (16px)    | Section padding, modal-body bottom margin |
| `--space-2xl` | 1.5rem (24px)  | Modal-content padding, page-section spacing |

**Rounding rule:** any hardcoded `5px`/`7px`/`10px`/`14px`/`20px` value not produced by a token is a smell. Round to the nearest token; tiny visual shifts (1–3px) are acceptable in exchange for a consistent rhythm.

### 1.2 Font sizes - `--font-*`

| Token         | Value           | When to use |
|---------------|-----------------|-------------|
| `--font-2xs`  | 0.6875rem (11px) | Badges, tiny meta text |
| `--font-xs`   | 0.75rem (12px)   | Table headers, captions, subtitle rows |
| `--font-sm`   | 0.8125rem (13px) | Form labels, secondary helper text |
| `--font-md`   | 0.875rem (14px)  | **Default** for body UI text, buttons, inputs, tables |
| `--font-lg`   | 1rem (16px)      | Card titles, prominent secondary headings |
| `--font-xl`   | 1.125rem (18px)  | `<h3>`, section headers |
| `--font-2xl`  | 1.25rem (20px)   | `<h2>`, modal titles |
| `--font-3xl`  | 1.5rem (24px)    | `<h1>`, page-level header, modal-close glyph |

The scale steps 1px at a time through the small sizes (11-14px, where a step
must stay subtle) and widens to a ~1.12-1.2 ratio from `--font-lg` up, so
adjacent sizes read as genuinely different. Every step lands on a whole pixel
at the default 16px root.

There are no other font sizes. `0.78rem`, `0.83rem`, `0.95rem`, `12px`, `13px`, etc. are all violations - they collapse into the table above.

**Monospace:** `--font-mono` is the one monospace stack (`ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`). Reach for it whenever a face needs to be fixed-width (`.form-hint`, code-ish values); never write a bare `monospace` or a hand-rolled font stack.

### 1.3 Font weights - `--weight-*`

Use these named weights, not raw numbers. The semantic mapping is enforced so a casual reader can tell *what role* an element has just from its weight.

| Token              | Value | When to use |
|--------------------|-------|-------------|
| `--weight-regular` | 400   | Body copy, table cells, descriptions, info text |
| `--weight-medium`  | 500   | Form labels, table headers, subtitles |
| `--weight-semibold`| 600   | Card titles, active tab labels, names in lists, anything that should "pop" without screaming |

There is no `--weight-bold` (700). If you find yourself wanting `font-weight: 700`, you're either reaching for size (use a larger heading) or you're styling around the layout (fix the layout). The one exception is the `<strong>` tag itself, which the browser styles bold by default.

### 1.4 Border radius - `--radius-*`

| Token          | Value  | When to use |
|----------------|--------|-------------|
| `--radius-sm`  | 3px    | Badges, scroll thumbs, small chips |
| `--radius-md`  | 4px    | **Default** for buttons, inputs, panels |
| `--radius-lg`  | 6px    | Cards, importer/exporter tiles |
| `--radius-xl`  | 8px    | Modals, prominent surfaces |
| `--radius-pill`| 999px  | Pill-shaped progress tracks, status pills |

`50%` is fine for circular avatars. Anything else (`2px`, `10px`, `1px`) is a violation.

### 1.5 Colors

All colors are theme-aware CSS variables defined in `_variables.scss`. There are three token blocks: dark (the `:root` base), light, and high-contrast (`highviz`); the default `system` theme setting picks dark or light from the OS (`ThemeService`). **Hex literals in component SCSS are not allowed** - using one means the component will not respond to theme changes, which is a bug.

Canonical roles:

- **Text:** `--text-primary` (default), `--text-secondary` (subtitles), `--text-muted` (hints), `--text-dim`, `--text-placeholder`
- **Surface:** `--bg-body`, `--bg-surface` (cards, modal), `--bg-panel` (side panels), `--bg-subtle` (input bg, recessed sections), `--bg-hover`
- **Borders:** `--border` (default), `--border-secondary` (emphasis), `--border-subtle` (table row dividers)
- **Accent:** `--accent` (primary), `--accent-hover`, `--accent-light`, `--accent-highlight-bg`, `--accent-highlight-border`
- **Status:** `--color-good` (success/green), `--color-bad` (error/red), `--text-warning`, `--badge-embedding`
- **Status surfaces:** `--good-bg`, `--bad-bg`, `--warning-bg` / `--warning-border` (amber chips: license notices, type-mismatch rows)
- **Status rows (red/yellow/green sets):** `--status-{color}-{border|dot|label|sub}`
- **Faces outlined on a photo, by whose they are:** `--photo-outline-primary` (the person in focus), `--photo-outline-secondary` (the person they appear with), `--photo-outline-other` (everyone else, drawn dimmed). `vt-image-viewer`'s `outlineBoxes` draws them. The orange/blue pair is a categorical one, validated per theme for colorblind separation, and never a status color: a face outlined in it is not a vote. Each box also names its role in its hover title and differs in stroke weight, so color is not the only cue.
- **Chart series:** `--chart-verified` (what the user checked by hand). Validated per theme for 3:1 on `--bg-surface`; a new series gets its own token, validated against it for colorblind separation. Not a status color, so never reuse `--color-good` / `--color-bad` for a series that isn't Good/Bad.
- **Text on a filled surface:** `--btn-primary-text` (on `--accent` buttons), `--btn-filled-text` (on any other `--accent`, `--color-good` or `--color-bad` fill, badges included), `--toggle-active-text` (on an active segmented-toggle button), `--badge-text-dark` (on the amber `--badge-embedding` badge). The first three flip per theme with the fills: dark ink on the dark theme's light fills (they double as text on dark panels, so they can't be darkened), white on the light theme's deep ones, black on highviz. `--badge-text-dark` is one dark ink in all three, because the amber stays bright in every theme. Never hardcode `#fff` on a fill. A hover on a filled button shades toward `--text-primary`, not `--bg-body`: `--text-primary` is the opposite of the fill's ink in every theme, so the hover raises contrast instead of eroding it.

If you need a color that does not exist, add it to all three theme blocks in `_variables.scss` - don't introduce a hex literal "just this once."

### 1.6 Transitions - `--transition-*`

| Token               | Value  | When to use |
|---------------------|--------|-------------|
| `--transition-fast` | 0.1s   | Hover backgrounds where the cursor moves quickly |
| `--transition-base` | 0.15s  | **Default** for color/border/background changes |
| `--transition-slow` | 0.3s   | Progress fills, width animations, opacity reveals |

`0.2s`, `0.4s`, and other ad-hoc durations should be rounded to one of these. `prefers-reduced-motion` overrides all three globally (see `styles.scss`), as does the app's own "Show animations: Hide" setting (`html.animations-off`).

**Easings.** Two shared curves so new motion doesn't hand-roll a `cubic-bezier` per rule:

| Token          | Curve                          | When to use |
|----------------|--------------------------------|-------------|
| `--ease-out`   | `cubic-bezier(0.16, 1, 0.3, 1)` | Things arriving / settling (panel reveal, drawer enter) - fast start, gentle deceleration |
| `--ease-in-out`| `cubic-bezier(0.65, 0, 0.35, 1)`| Symmetric moves where both ends should feel eased (drawer leave) |

### 1.7 Shadows - `--shadow-*`

| Token         | When to use |
|---------------|-------------|
| `--shadow-sm` | Subtle lift (tooltip, popover) |
| `--shadow-md` | Toasts, floating buttons |
| `--shadow-lg` | Modals |

All three resolve through `--shadow-dropdown` so they auto-tint per theme.

### 1.8 Z-index - `--z-*`

| Token                | Value  | Used by |
|----------------------|--------|---------|
| `--z-base`           | 1      | Normal in-flow content |
| `--z-elevated`       | 10     | Sticky table headers, raised tiles |
| `--z-sticky`         | 100    | App header, sticky toolbars |
| `--z-modal-backdrop` | 1000   | Modal overlay |
| `--z-modal`          | 1001   | Modal content |
| `--z-tooltip`        | 1500   | Hover previews / tooltips that must clear a modal |
| `--z-burger-menu`    | 2000   | Dropdown menus that must clear modals |
| `--z-offline-banner` | 4500   | Offline / connection-lost banner |
| `--z-toast`          | 5000   | Toast notifications |
| `--z-login`          | 9999   | Login gate |

Never use a raw z-index. If you need a new layer, add a token.

**Canvas-overlay scale (`--z-canvas-*`).** The affordances painted over the VTSBrowse UMAP canvas live inside the `.browse-content` / `.browse-main` stacking contexts, so they need their own low integers rather than a slot on the global scale: `--z-canvas-base` (1, lift a hovered/active control just past its siblings), `--z-canvas-overlay` (2, the tool clusters floating over the canvas), `--z-canvas-top` (3, the pre-reveal cover). Use these inside that view rather than raw `1`/`2`/`3`.

### 1.9 Disabled state - `--opacity-disabled`

| Token                | Value | When to use |
|----------------------|-------|-------------|
| `--opacity-disabled` | 0.5   | The `opacity` value on every `:disabled` / `.disabled` button or interactive element styled via opacity. |

There is only one disabled opacity. Don't write `opacity: 0.35` or `opacity: 0.4` because it "looks right" - ad-hoc values drift apart and can drop text below readable contrast.

**Don't use opacity to disable text on a saturated background.** Opacity dims the rendered pixels toward the background, so 50% white on the accent-blue header collapses to a mid-blue that fails contrast. For buttons sitting on `--header-bg` (or any saturated surface), shift `color` to a theme-aware dimmed token (e.g. `--header-text-dim`) and keep the cursor change - skip `opacity` entirely.

### 1.10 Decorative-dim state - `--opacity-dim`

| Token          | Value | When to use |
|----------------|-------|-------------|
| `--opacity-dim` | 0.7   | A *decorative or secondary* element intentionally shown muted at rest: a dimmed type/status icon, a dropdown chevron, a faint accent divider line, a hint/note paragraph, a locked achievement row. |

Distinct from `--opacity-disabled`: that one is reserved for interactive `:disabled` / `.disabled` states, this one is about visual hierarchy. Like the disabled value, there is only one decorative-dim value - don't hand-pick 0.55/0.6/0.75 for the same "recede this decoration" job. **Not** for animation keyframes (0↔1 fades), hover-brighten rest states, or the two-tier done/future progression dims; those carry their own values by design.

### 1.11 Letter-spacing - `--tracking-wide`

| Token             | Value  | When to use |
|-------------------|--------|-------------|
| `--tracking-wide` | 0.05em | The uppercase micro-labels that pepper the UI: table headers, section micro-headings, tier chips. |

One canonical "wide" value, em-based so it tracks the label's font size. Uppercase text without tracking is the only other legal option - don't invent a third value.

### 1.12 Modal widths - `--modal-w-*`

Documented with the modal pattern in §2.4.

---

## 2. Shared component classes

These live in the global stylesheets - `_components.scss` (general), `_picker-shared.scss` (picker/tab domain), `_data-table.scss` (tables), `_layout.scss` (the 3-panel grid) - and are unencapsulated, so a component template pulls them in just by writing `class="..."`. Each subsection below names the file its classes come from. **Do not redeclare these styles in component SCSS** - extend with a child selector if needed (e.g. `.progress-row .btn--cancel { ... }` to scope a specific layout).

### 2.1 Typography

Use the right tag for the role; the global rules will style it correctly.

```html
<h1>Page header</h1>          <!-- --font-3xl semibold -->
<h2>Modal / section title</h2><!-- --font-2xl semibold -->
<h3>Sub-section</h3>          <!-- --font-xl  semibold -->
<h4>Minor group label</h4>    <!-- --font-lg  medium -->
```

Headings have `margin: 0`. Add spacing via the parent's flex `gap` or `margin-bottom` on the heading using a `--space-*` token. **Do not set `font-size`/`font-weight` to make a smaller tag look like a bigger one.**

Two heading helpers:

- **`.section-title`** - asymmetric margins (`--space-2xl` top, `--space-sm` bottom, first child resets its top) so a title adheres to the content *below* it. Use it on the headings of a panel that stacks several sections; see §3.0.
- **`.subhead`** - styles a heading tag (typically `<h4>`) as a small muted sub-section label inside a larger panel. Carries identity only (font-size, color); vertical rhythm stays scoped to the component that uses it.

Text utility classes (use directly on `<p>` / `<span>`):

| Class           | What it is |
|-----------------|------------|
| `.info-text`    | Body helper text - muted color (`--text-muted`), `--font-md` |
| `.error-text`   | Red error message |
| `.success-text` | Green success message |
| `.status-text`  | Inline status / secondary message (`--text-secondary`) |
| `.empty-state`  | Centered "no items" placeholder, padded (see below) |

All four `<p>`-based utilities explicitly zero the UA `<p>` margin so the surrounding layout's flex `gap` owns inter-row spacing (§5, anti-pattern 15).

**`.name-list`** (on a `<ul>`) sets names out one per line, bulleted: the datasets a bulk delete is about to remove, the detectors a run skipped. Use it wherever text would otherwise enumerate things the user named (datasets, detectors) as a comma-joined row, which is hard to scan and splits a name that has a comma in it (#5532). It inherits colour and size from the text it sits under, and drops its bottom margin when it ends its container. A short run of fixed labels ("Image, Document") can stay a comma list. A list inside a confirmation goes through `confirmDestructive()`'s `items` rather than the question string; the dialog host renders it with this class.

**`.empty-state`** is the canonical placeholder shown wherever a list, table, or panel has no content yet. The common case is a bare `<p class="empty-state">No datasets yet.</p>`; the richer form stacks an optional icon, the message, and an optional action:

```html
<div class="empty-state">
  <span class="empty-state__icon"><vt-icon type="…" /></span>
  <p class="empty-state__message">Nothing here yet.</p>
  <button class="empty-state__action btn btn--secondary">Add One</button>
</div>
```

Modifiers: `.empty-state--fill` stretches to fill a flex-column parent and centers vertically (the dashboard list panels); `.empty-state--inline` (in `_picker-shared.scss`) collapses it back to a compact, left-aligned, italic inline notice under a tab bar.

### 2.2 Buttons

The full taxonomy is `.btn` plus optional variant + optional size. Always start with `.btn`:

```html
<button class="btn">Default outline</button>
<button class="btn btn--primary">Commit / Save</button>
<button class="btn btn--secondary">Secondary action</button>
<button class="btn btn--danger">Delete</button>
<button class="btn btn--cancel">Cancel</button>
<button class="btn btn--toolbar">Import Labels</button>
<button class="btn btn--sm">Compact</button>
<button class="btn btn--primary btn--sm">Compact primary</button>
<button class="btn btn--primary btn--lg">Lead action</button>
```

Rules:

- **Default size** for prominent actions (modal footers, top-of-panel actions).
- **`.btn--sm`** for inline actions inside cards and rows.
- **`.btn--lg`** for the one action a dialog leads with, set apart in its body rather than among the footer's buttons (the Find Results dialog's **Browse**): `--space-md` / `--space-2xl` padding and `--font-xl`, the size of the Dashboard's Train / Tune / Find. At most one per dialog.
- **`.btn--cancel`** for low-weight cancel/close affordances next to progress bars.
- **`.btn--toolbar`** for compact outline buttons in toolbars and panel action rows (the right-panel Import Labels / Add Corrections / Export cluster, the image-view-controls strip): tighter padding, `--font-xs`, a muted resting color, `white-space: nowrap`, and a hover that promotes the border to `--accent`.
- **This list is the whole taxonomy.** There is no `--xs`, `--ghost`, or `--icon-square`; if you need a size or treatment that isn't here, add it to `_components.scss` (and to this list) rather than inventing a class name that no rule matches.
- **Do not write per-component `padding` / `font-size` / `border-radius` on a button.**

A borderless icon button inside a card row or action cluster is **not** a `.btn` variant - use `.card-icon-btn` (§2.11).

Nor is a muted, link-like text button - a secondary affordance that sits beside real controls without competing with them (the **Advanced ▾** disclosures in the New Detector and Add Dataset footers, the **Details ▸** openers on Add Dataset's Include media rows). Use `.link-btn`: no border or fill, `--font-sm`, `--text-muted` at rest, underlined `--text-primary` on hover. It has no box, so it takes no size modifier. Class names like `advanced-toggle` that ride alongside it are unstyled hooks for specs and the screenshot manifest; add a class of your own only for placement (e.g. `.ssp-details-toggle`'s grid column).

### 2.3 Forms

```html
<div class="form-group">
  <label class="form-label">Dataset name: <span class="required">*</span></label>
  <input class="form-input" required />
  <p class="form-hint">JSON, CSV, or NPZ accepted.</p>
</div>
<select class="form-select">...</select>
```

- `.form-group` is the label+control wrapper: a flex column with `gap: var(--space-xs)`. It owns the spacing *inside* one field; the surrounding form (`.importer-form`, §2.5) owns the spacing between fields. `.form-group--section` adds `margin-top: var(--space-xl)` above a grouped block inside an importer form (the local-folder drop zone in `<vt-source-picker>`).
- **Every stacked field belongs to a form container, including projected ones.** A run of `.form-group`s that are a *component's own* root children get no rhythm from the `.importer-form` two components up - `gap` only reaches direct children, so the fields land flush against each other while the projected component as a whole sits `--space-lg` from its neighbours: a large gap above the block and none inside it. Either wrap the component's fields in their own `.importer-form`, or give its `:host` the same `flex-direction: column; gap: var(--space-lg)` - never rely on an ancestor's `gap` crossing a component boundary.
- `.form-input` and `.form-select` share padding, border, focus state. They sit on `--bg-subtle` so they read as "input wells."
- `.form-select--compact` is the toolbar-sized select: sized to its content rather than full width, tighter padding, `--font-xs`, on `--bg-surface`. Use it in dense bars (label sort, browse selection panel), not in forms.
- `.form-label` is `--font-md`, `--weight-medium`, `--text-primary` - sized to match `.form-input` so the header is never visually smaller than the value the user types/picks underneath it. Custom `<button>`-based dropdown triggers that play the role of `.form-select` (e.g. icon-bearing media-type pickers) must set `font-size: var(--font-md)` explicitly: `<button>` doesn't inherit page font by default, and component-scoped overrides (`font: inherit`, etc.) silently win over the global `.form-select` because Angular view encapsulation raises their specificity. If the trigger text ever renders larger than the label above it, that rule is the regression.
- **A field label ends in a colon**: `Media type:`, `Threshold:`. The colon follows the text and comes before the required `*` and any hint icon (`Example: *`). A label with a hint icon also carries a short `title` of its own (§3.5). A checkbox's caption takes none: the text beside a box names the option, it doesn't head a field below it. Labels rendered from plugin field specs add the colon in the template, so a plugin author's `label` stays bare.
- `.form-hint` (used for plugin-field `hint` strings) is muted `--font-mono` at `--font-sm`, and preserves newlines (`white-space: pre-wrap`) so a multi-line schema hint keeps its shape.
- **Required fields are marked twice: on the question and on the answer.** `.required` puts a `--color-bad` `*` after the label; the control itself carries `required` (`[required]="!!field.required"` on a plugin field), and `.form-input` / `.form-select` then give an unanswered required field a red well (`--color-bad` border over a `--bad-bg` tint) via `:required:invalid`. The well clears the moment the field has a value, yields to the accent border while focused, and never shows on a disabled control. A star without `required` on its control is the regression this rule exists to stop. Mark only what the *user* has to supply: a field the app fills in for them is not required of the user, even when submit needs a value, so it gets neither the star nor `required`. New Detector's **Detector name** is the example: it is derived from the example, and a name left blank falls back to that default on Create, so an empty form must not flag it. Required answers that aren't native controls opt in explicitly: `<vt-file-browser [required]>` forwards it to its path input, and `<vt-drop-zone [missing]>` takes the parent's "nothing picked yet" flag (the zone forgets each pick once emitted, so it can't tell on its own).
- **`.browse-row` + `.browse-panel`** are the canonical "type a path, or pick one" field. `.browse-row` lays a `.form-input` and its `Browse` `.btn` on one line (the input flexes, the button hugs its label) so the pair reads as a single control rather than two stacked fields; `.browse-panel` frames the `<vt-folder-browser>` that the button reveals below it as a recessed sub-surface. Both `<vt-file-browser>` (pick a file) and the Add Dataset server-folder field (pick a folder) use them - a new "browse the server" field should too, rather than stacking a bare button under an input.

Focus state is provided globally by `:focus-visible { outline: 2px solid var(--accent); }`. Inputs additionally swap their border to `--accent` on focus. **Do not override focus styling per component.**

### 2.4 Modals - always `<vt-modal>`

**Every dialog is a `<vt-modal>`** (`frontend/src/app/components/modal/`). It owns the backdrop/header/body/footer markup; the only file in the app that writes `class="modal-backdrop"` by hand is the modal component's own template. Do not copy that markup into a new component - see the a11y note below.

```html
<vt-modal title="Import Labels" [open]="true" (closed)="close()">
  <!-- default slot → .modal-body -->
  <p class="info-text">Pick a file to import labels from.</p>

  <div class="form-actions" modal-footer>
    <button class="btn btn--secondary" (click)="close()">Cancel</button>
    <button class="btn btn--primary" (click)="submit()">Import</button>
  </div>
</vt-modal>
```

| API | What it does |
|-----|--------------|
| `title` (input) | Renders as the header `<h2>` **and** the dialog's `aria-label`. Title Case (§4.1). |
| `open` (input) | Whether the dialog is mounted. Most call sites are already inside an `@if` and pass `[open]="true"`. |
| `showCloseButton` (input, default `true`) | Renders the header `×`. See "Close-less dialogs" below. |
| `initialFocus` (input, default `'first-control'`) | Where focus lands on open: the first focusable control (a control with `autofocus` comes first), or `'dialog'` for the dialog box itself, so no answer looks preselected. Use `'dialog'` for a dialog that interrupts a keyboard-driven task to ask a choice (the Autopilot resort prompt): a focused button there draws the focus ring, reads as the recommended answer, and takes the next Enter or Space. The box draws no ring of its own; Tab steps into the controls. |
| `box` (signal) | The dialog box element (`.modal-content`), for projected content that places itself against the box rather than inside it, as the resort prompt's Toasty hint does below it. |
| `closed` (output) | Fired by the `×`, a backdrop click, and Escape. Wire it to whatever tears the dialog down. |
| default `<ng-content>` | Projected into `.modal-body` (the only scrollable region). |
| `[modal-footer]` slot | Projected into `.modal-footer`. Put the action buttons in a `<div class="form-actions" modal-footer>`. The wrapper must be a direct child of `<vt-modal>`, or the one root of a direct-child `@if`: projection only looks at top-level content, so a `[modal-footer]` nested inside a form `<div>` is never projected and renders in the scrolling body instead. |
| `[modal-footer-start]` slot | Projected at the left end of the footer row, with the actions still on the right. For one secondary affordance that would otherwise sit alone on a half-empty line just above the buttons: the **Advanced ▾** disclosure in New Detector and Add Dataset. The block it opens stays at the foot of the body. Put the attribute on the element itself (one root per `@if`), not on a wrapper. |

**Why the component and not the markup.** `vt-modal` is a native `<dialog>` opened with `showModal()`, and it supplies focus handling, the inert page behind, the top layer, the `aria-label`, backdrop-click dismissal, and an Escape that closes **only the topmost** modal ([FRONTEND.md § Modals](FRONTEND.md#modals) has the mechanics). Hand-copied markup silently drops every one of those - it is an accessibility regression, not a styling shortcut. Something that must float over an open dialog from outside it (the toast stack, the offline banner) takes `vtAboveDialogs`; a z-index cannot lift it out from under the top layer.

Spacing inside modals (the shared classes already do this - do not redo it in your content):
- `.modal-content` already has `padding: var(--space-2xl)` - **do not** wrap your projected content in a padding div.
- `.modal-header` and `.modal-body` already have `margin-bottom: var(--space-xl)` - **do not** add it again.
- `.modal-footer` is a right-aligned, vertically centred flex row with `gap: var(--space-md)`, and a `[modal-footer-start]` element is pushed to the left end by an auto margin. That row lays out the projected wrapper, not the buttons inside it, so the wrapper takes the shared `.form-actions` class (`_components.scss`), which gives its buttons the same right-aligned `gap: var(--space-md)`. Do not redeclare `.form-actions` in a component, and give the wrapper no top margin: it would push the buttons off-centre from a start-slot item beside them.
- `.modal-content` uses `--shadow-lg` and `--radius-xl`, and is a flex column so the body is the only scrolling region - the header and footer stay pinned when content overflows.

**Width scale.** A dialog that needs a fixed width picks one of the three
tokens instead of hand-rolling a `px` value; a dialog that sizes to its content
sets none:

| Token          | Width | Use |
|----------------|-------|-----|
| `--modal-w-sm` | 480px | Single-column forms: label importer, combine detectors, the blank new-detector form. |
| `--modal-w-md` | 720px | Picker / table / settings dialogs: export, settings, keyboard help. |
| `--modal-w-lg` | 900px | Wide views that need room for the demo-dataset table or a folder browser: Add Dataset, and the new-detector media-picker view. |

Set the width on `.modal-content` (via `::ng-deep`, since the element belongs to
`vt-modal`), not on an inner wrapper, so inner content can `width: 100%` and fill
the dialog rather than leaving side gutters. A raw `px`/`rem` width on a
`.modal-content` is a violation.

```scss
:host ::ng-deep .modal-content {
  width: var(--modal-w-md);
}
```

**Footer buttons.** Cancel/back on the left, the primary action on the far
right. **"Close" is never `.btn--primary`.** A Close button dismisses the
dialog - it commits nothing - so styling it as the primary (accent-fill) action
misreads as "save". Dismiss buttons are `.btn--secondary`. When a dialog
auto-saves (e.g. Settings) the dismiss verb is **"Done"**, not "Close", so it
doesn't imply the changes were pending a commit.

**Close-less dialogs.** A handful of modals set `[showCloseButton]="false"` and
render no header `×`, on purpose: they are decision points that must be resolved
by an explicit action (or a `← Back`) rather than dismissed ambiguously.
These are the new-detector modal, the clipper-chooser, combine-detectors,
resort-prompt, and dialog-host. Every *other* modal keeps the header `×`. Do not
add `[showCloseButton]="false"` to a new modal without a comparable reason.

#### Back vs Cancel

This pattern is **mandatory** for any modal with an outer→inner view (importer picker → importer form, exporter picker → exporter form, new-detector → media picker, etc.). See CLAUDE.md for the canonical writeup. Short version:

- **`← Back`** (top-left of inner view, `.back-btn`) - navigates to the previous view without committing the step. Use it any time the user is "going back" to a parent view, including from a child modal.
- **`Cancel`** (footer, `.btn`) - abandons the whole dialog. Use it only at the leaves of a flow.

The canonical back-button markup:

```html
<button class="btn btn--secondary btn--sm back-btn" (click)="back()" title="Return to ...">
  &larr; Back
</button>
```

### 2.5 Picker cards (`.picker-card`)

`.picker-card` (`_components.scss`) is the one selectable option card - icon + title + description - for every picker that lists choices: the settings import/export pickers, label import, the New Detector "Trained" tab, and the load-sort / resort-prompt source pickers. It carries the shared padding, gap, border, radius, and accent hover, plus a `.selected` state for pickers that keep a persistent choice.

```html
<button class="picker-card" (click)="select(src)">
  <span class="picker-card__title">
    <span class="picker-card__icon"><vt-icon [icon]="src.icon" /></span>{{ src.display_name }}
  </span>
  <span class="picker-card__desc">{{ src.description }}</span>
</button>
```

| Class                 | Role |
|-----------------------|------|
| `.picker-card`        | The card itself (a `<button>`). Add `.selected` for a persistent choice. |
| `.picker-card__icon`  | Inline icon wrapper inside the title. |
| `.picker-card__title` | `--font-lg`, `--weight-semibold`. The one canonical title size - don't restyle it. |
| `.picker-card__desc`  | `--font-sm`, `--text-secondary`. |

**The list wrapper is shared too.** `.importer-picker` / `.exporter-picker` (`_components.scss`) stack the cards in a flex column at `gap: var(--space-md)`, so a new picker modal gets the same layout as the settings and label pickers just by applying the class. Don't redeclare `display` or `flex-direction` on it in component SCSS: component-scoped rules beat the global one (Angular's encapsulation specificity bump), so a local copy silently forks the layout. Local spacing and sizing tweaks are fine (`vt-source-picker` sets `gap: 0` because it wraps tab bars rather than cards; the label importer caps its width). A picker that genuinely wants a grid should opt in through a modifier class on the shared rule.

The form half of a picker modal uses `.importer-form` (flex column, `gap: var(--space-lg)`) wrapping `.form-group` fields (§2.3), with `.back-btn` at the top of the inner view (§2.4 → Back vs Cancel).

### 2.6 Tabs

Three shared tab primitives, each with a different shape. Pick by orientation and by whether the tab flows into a panel.

**Horizontal strip - `.tab-bar` / `.tab`** (`_picker-shared.scss`). The default, drawn as folder tabs: a full-width bar with a 1px bottom border, and every tab an outlined box with rounded top corners, so an inactive tab looks clickable at rest rather than only on hover. Inactive tabs are filled `--bg-subtle` in `--text-secondary`; the active one takes `--bg-surface` and drops its bottom edge, so it opens into the content below, goes `--text-primary` at `--weight-medium`, and gains an `--accent` edge along its top (wiped in via a `scaleX` pseudo-element). The text itself is never accent-coloured, so a nested strip can't outshout the label above it. **The active class is the bare `.active`**, not a BEM modifier.

```html
<div class="tab-bar" role="tablist">
  <button class="tab" [class.active]="active() === 'audio'">Audio</button>
</div>
```

Subclasses extend the base via SCSS `@extend`, so they inherit every rule and add only their delta:

| Class | Extends | Delta |
|-------|---------|-------|
| `.importer-subtab-bar` / `.importer-subtab` | `.tab-bar` / `.tab` | Adds a `.disabled` / `:disabled` treatment. `.importer-subtab-icon` wraps its inline icon. |
| `.demo-tab-bar` / `.demo-tab` | `.tab-bar` / `.tab` | None - a semantic alias for the demo media-type strip. |

`.tab-bar-hint` is the italic muted line shown below a bar before the user has picked a tab ("Select what type of dataset to add."); `.empty-state--inline` is the matching "this category is empty" notice.

**Vertical rail - `.side-tab-bar` / `.side-tab`** (`_components.scss`). A fixed-width (140px) column of tabs down the left edge of a modal, with a 3px left-border active indicator instead of an underline. The Settings modal's rail is its only consumer today; it's the extract-and-fold target for any other vertical rail. Active class: `.side-tab--active`. An `<hr class="side-tab-bar__divider">` between two tabs sets the ones after it apart as a group (Settings puts HuggingFace and Server below it).

**Paneled tabs - `.view-tabs` / `.view-tab` / `.view-tab-content`** (`_components.scss`). The same folder tabs, smaller, over a bordered content box: the active tab's background matches `.view-tab-content` and it drops its bottom edge, so it opens into the box, with the accent edge along its top. Inactive tabs are `--bg-hover`, and hover lights their text and edge (`--border-secondary`) but leaves the fill, since a step toward the panel would look like the active tab. The strip's bottom border is the box's top edge; with no strip, the box keeps its own. Use when the tabs sit *inside* a panel and own a bordered content box (the AutoFind and Import-Defaults settings sections). Active class: `.view-tab--active`. `.view-tab-content` deliberately omits `display` - pick `flex` or `grid` for your inner layout.

**The left panel's strip - `.left-tabs` / `.left-tab`** (`left-panel.component.scss`) is the one horizontal strip that isn't a shared primitive: Train's **Manual** / **Autopilot** and Tune's **Autopilot** / **Review**, kept local because it swaps in short labels under the panel's `left-panel` container query. It is drawn as the same folder tabs, splitting the panel's width equally. It sits on the panel rather than on a surface, so it takes `.view-tab`'s fills and hover: inactive tabs `--bg-hover`, and the active one `--bg-panel`, so it opens into the tab panel below. Active class: `.active`.

Note the state-class inconsistency: `.tab` and `.left-tab` take `.active`, while `.side-tab` and `.view-tab` take `--active` modifiers. Match the primitive you're using.

### 2.7 Tables

Every table opts onto the base **`.data-table`** core (`_data-table.scss`): full width, collapsed borders, cell padding, cell bottom-borders. The per-table knobs are CSS custom properties, so a variant retunes them without redeclaring the core:

| Knob | Default | What it sets |
|------|---------|--------------|
| `--dt-cell-pad-y` | `var(--space-sm)` | Vertical cell padding |
| `--dt-cell-pad-x` | `var(--space-md)` | Horizontal cell padding |
| `--dt-border-color` | `var(--border-subtle)` | Row divider color |

**`.data-table--grid`** is the interactive modifier: sortable / draggable / resizable columns, a sticky uppercase `--font-xs` header (tracked with `--tracking-wide`), `--font-md` body cells, ellipsis truncation, and row hover. Add it to any grid the user can sort or reorder.

Variants layer only their own deltas on top:

- **`.dash-table`** - dashboard grids: pinned select/actions columns and a selected-row state.
- **`.demo-table`** (`_picker-shared.scss`) - the importer demo picker: wider body cells and a disabled-row treatment.
- **`.stats-table`** - read-only key/value tables in the stats modals: semibold secondary header, no grid behavior.
- **`.table-fixed`** - a `table-layout: fixed` helper, combined with any of the above when columns are width-driven.

Compose them in the template, base first:

```html
<table class="data-table data-table--grid dash-table" [class.table-fixed]="cols.tableFixed">
```

**Do not invent a new table class** - start from `.data-table` (plus `--grid` if it's interactive) and add a row state or a padding knob.

**Wrap unbounded body text in `.cell-clamp`.** A `.data-table--grid` stays in auto layout until the user drags a divider, and there a `nowrap` cell's narrowest width is its whole text: one long name holds its column at full length, pushes the table past its container, and the container's `overflow-x: hidden` cuts off the right-hand columns (#5731). Text with no natural bound (a name, a list of readers, a sentence under a name) goes in an element inside the `<td>` with `.cell-clamp` (`_data-table.scss`). That text can break anywhere, so the table takes any shortfall from it alone and every other column keeps its content's width. It still shows as one line ending in an ellipsis. Leave bounded values (dates, counts, a media type) as plain `nowrap` cells. Don't put `white-space`, `display`, `overflow` or `text-overflow` on a `.cell-clamp` element in component SCSS: the encapsulated rule wins and undoes the clamp.

### 2.8 Badges

Use the shared `.badge-ready` / `.badge-embedding` / `.badge-download` / `.badge-warning` classes (`_picker-shared.scss`) for status badges. They share padding, font-size, and radius. If you need a new badge variant, add it next to those rules and reuse the same dimensions.

### 2.9 Layout

The 3-panel grid lives in `_layout.scss`: `.layout` is a three-column grid (`minmax(280px, 20%) 1fr minmax(280px, 20%)`, so the side panels track the viewport instead of pinning at a fixed width), with `.panel-left` / `.panel-center` / `.panel-right` carrying `padding: var(--space-xl)`, `--bg-panel`, and theme-aware dividing borders. Inside a panel, prefer flex with a `--space-md` or `--space-lg` gap.

### 2.10 Segmented toggle

A connected row of buttons acting as one single-select control (the View/Focus pickers in Settings, the size/focus toggles in the center-panel view toolbar). Buttons share a border via a negative left margin, the group's outer corners are rounded, and the selected button fills with `--accent` plus an inset shadow.

```html
<div class="segmented-toggle segmented-toggle--stretch">
  <button class="segmented-toggle__btn" [class.segmented-toggle__btn--active]="mode() === 'grid'">Grid</button>
  <button class="segmented-toggle__btn" [class.segmented-toggle__btn--active]="mode() === 'list'">List</button>
</div>
```

Variants: `.segmented-toggle--stretch` makes the buttons equal-width and fill the row (labelled toggles); `.segmented-toggle--compact` makes them dense, with a muted resting colour and a border-highlight hover instead of a fill (toolbars, and short labelled rows such as Find Results' Good/Bad/Both). Use this rather than a row of `.btn`s whenever the buttons are mutually exclusive states of one setting.

A variant recolours its resting buttons by setting `--seg-ink`, never `color`. `.segmented-toggle--compact .segmented-toggle__btn` is two classes against `--active`'s one, so a `color` set there wins over `--toggle-active-text` and puts the variant's ink on the accent fill.

### 2.11 Entity cards and card actions

The dashboard's dataset/detector rows (`vt-dataset-card`, `vt-detector-card`) render as `<tr>`s inside a `.dash-table` and share three primitives:

| Class | What it is |
|-------|------------|
| `.entity-card` | The row itself: pointer cursor, hover tint, `.selected` (accent-highlight fill) and `.dimmed` (faded, pointer-events off) states. Applied via the component's `host` metadata, not the template. |
| `.card-actions` | The right-aligned inline action cluster in the row's Actions cell. |
| `.card-icon-btn` | The compact borderless icon button inside that cluster (edit, load, delete, overflow) - also used by the right-panel goods-action cluster. `.card-icon-btn--danger` reddens on hover for destructive actions. |

### 2.12 Pane divider

`.pane-divider` is the draggable rule between resizable layout panes (Tune, Label, and VTSBrowse views): an 8px hit target with a 4px visible line centered inside - the same wider-hit-zone pattern as `.col-resize-handle`, because the thin line alone is hard to grab. The line tracks `--border` at rest and switches to `--accent` on hover; the drag handlers add `.dragging` to keep the accent lit through the drag. Don't hand-roll a divider; use this and bind `.dragging`.

### 2.13 Motion and misc utilities

Global classes that any component can apply. All animations here are silenced by the reduce-motion rules in `styles.scss` (§1.6).

| Class | What it is |
|-------|------------|
| `.drawer-enter-left` / `.drawer-leave-left` / `.drawer-enter-right` / `.drawer-leave-right` | Slide-from-edge transitions for side panels, bound via Angular's `animate.enter` / `animate.leave`. |
| `.swipe-left` / `.swipe-right` | The vote fling that throws the current media off-screen (bad / good). |
| `.icon-waggle` | 2s rotate-and-hold loop signalling "a slow job kicked off by this control is running" (Train/Tune buttons, in-flight import/export submits). |
| `.vt-blurred` | A blurred image, with the hover-to-peek: one second of hover fades the blur out, leaving snaps it back. Put on by the `vtBlur` directive, never by hand ([`FRONTEND.md`](FRONTEND.md#blurred-images)). Its fade honors reduced motion; its one-second delay does not, by design. |
| `.waveform-mask` | Paints `--accent` through an audio waveform's alpha mask so thumbnails tint per theme. The `mask-image` URL is set per instance via a style binding. |
| `.sr-only` | Visually hidden, screen-reader-visible text. |

Keyframes are global even under Angular's emulated encapsulation, so these live in `_components.scss` on purpose - two component-local copies of a `@keyframes` name are a collision waiting to drift.

---

## 3. Patterns and conventions

### 3.0 Vertical rhythm - titles belong to the content BELOW them

When a panel or modal stacks multiple labelled sections, the gap between a section's title and its content must be **smaller** than the gap between that content and the next section's title. Equal-spaced gaps make titles look like they belong to the section above:

```
WRONG                            RIGHT
Section A                        Section A
[24px gap - equal]               [8px gap - small]
content A content A              content A content A
[24px gap - equal]               [24px gap - LARGER]
Section B                        Section B
[24px gap - equal]               [8px gap - small]
content B content B              content B content B
```

How to achieve the right rhythm:

- **Asymmetric heading margins.** Inside a section container, give the section title (h3/h4 or a `.section-title` element) `margin-top: var(--space-2xl)` and `margin-bottom: var(--space-sm)`, with `:first-child { margin-top: 0 }`. The shared `.section-title` utility class in `_components.scss` does exactly this - use it when you have a panel that stacks sections (no extra flex gap needed).
- **Or use container padding + flex gap.** If each section lives in its own bordered panel (like the dashboard sections or `.vote-section` in the label list), the panel padding plus container `gap` already produces the right rhythm; no heading margin needed.
- **Do not** use a flex container's `gap` to do all the spacing and leave headings with `margin: 0`. That produces equal gaps everywhere and breaks the hierarchy.

If you're authoring a settings-style modal with several h3 sub-sections inside one panel, the canonical pattern is:

```scss
.panel {
  display: flex;
  flex-direction: column;
  gap: var(--space-md);          // in-section rhythm

  h3 {
    margin: var(--space-xl) 0 0; // larger top, no bottom (flex gap handles below)
    &:first-child { margin-top: 0; }
  }
}
```

### 3.1 Flex gaps

Pick the gap from the spacing scale that matches the visual density:

- **Tight inline rows** (icon + label, related controls): `gap: var(--space-xs)` or `var(--space-sm)`
- **Standard toolbars / button groups**: `gap: var(--space-md)`
- **Card-to-card / section-to-section**: `gap: var(--space-lg)` or `var(--space-xl)`

Within one feature, **use the same gap for the same visual pattern**. If a header has `gap: var(--space-md)` between title and actions, every similar header should use the same value.

### 3.2 Alignment

`align-items: center` is the default in horizontal flex rows. Justify-content choices:

- `justify-content: flex-end` - button rows, modal footers, action columns.
- `justify-content: space-between` - title + close/action header pairs.
- `justify-content: center` - empty states, single-item centered layouts.

### 3.3 Focus and disabled states

Don't write per-component focus / disabled CSS. The base classes handle both:

- `:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }` (global)
- `.btn:disabled { opacity: var(--opacity-disabled); cursor: not-allowed; }` (`.btn--primary` swaps to a neutral fill + dimmed text instead, since opacity can't hold contrast over the accent)
- `.form-input:focus { border-color: var(--accent); }`

A disabled button also has to say *why* it is disabled; see §3.6.

### 3.4 Theme overrides inside a component

Avoid them. The right answer is almost always "use a theme variable." If a component genuinely needs a per-theme tweak (rare), wrap the override in `[data-theme="light"]` or `[data-theme="highviz"]` and add a comment explaining why a token-based solution didn't work.

### 3.5 Tooltips: the text answers too, not only its (?)

A `<vt-field-hint-icon>` (the (?)) explains the label or heading it follows. **The text it explains carries a `title` of its own as well.** A user points at the words before they point at the (?), so a tooltip only on the (?) means the words show nothing.

```html
<span class="balance-label" title="Where to draw the line: more matches, or surer ones">Threshold:</span>
<vt-field-hint-icon hint="Where to draw the line. Toward False Positives returns more, with more wrong ones in it; toward False Negatives returns only the surest, and misses more." />
```

- **Short on the text, long on the (?).** The text's `title` is a phrase that says what the field or section is for. The (?)'s `hint` is the full explanation: what each choice does, the caveats, the edge cases. Putting the same text on both is the fallback, not the pattern; there is almost always a shorter version to write.
- **Put the `title` on the element that holds the words**: the `<label>`, the heading, the `<p>`, or the label's own `<span>` when the row also holds other controls (Threshold's `.balance-label`). A native tooltip is inherited, so a `title` on a row would also show over every control in it that has none of its own.
- **Hovering the (?) shows only the long version.** The icon sets `title=""`, which stops it inheriting the label's `title`, so the two tooltips never show at once. Don't remove it.
- `tests_lib/meta/test_hint_icon_titles.py` checks every template: each (?) needs a titled holder (its block, or an inline element between) or a titled element just before it.

### 3.6 Disabled buttons say why

A greyed-out button with no explanation leaves the user hunting through the dialog for what they missed. So **every button that can be disabled carries a tooltip, while it is disabled, naming the next step that would enable it** (#5533).

- **Name one step, the first one still owed.** When A, B and C are all required and none is done, say `A is required`, not all three; the tooltip changes as the user works through them. A required form field reads `<Field label> is required` (`Folder to import is required`); anything else is an imperative (`Select a demo dataset from the list`, `Tick at least one column to copy`, `Wait for the current load to finish`). When nothing can enable it right now, say what holds it (`Already the smallest thumbnails`, `No Good items yet`).
- **Sentence case, no trailing period**, like every tooltip (§4.1).
- **One getter drives both bindings**, so the state and its reason cannot drift apart: a `…Blocker` getter (or `computed`) returns `''` when the action can run and the reason when it cannot, and the template reads it twice.

  ```html
  <button class="btn btn--primary" (click)="submit()"
    [disabled]="submitting() || !!submitBlocker"
    [title]="submitBlocker || 'Combine the selected detectors into a new one'">
  ```

  When the button has no tooltip of its own while enabled, bind the blocker alone (`[title]="submitBlocker"`): an empty `title` shows nothing. A `can…` boolean the component already exposes becomes `!this.…Blocker`, so it keeps its callers.
- **A shared component that is disabled by its host takes the reason from its host.** `vt-clipboard-copy` has a `disabledReason` input beside `disabled`; a host that sets one sets the other.
- **The one exemption: an in-progress label.** A button whose own label has turned into its progress (`Importing…`, `Loading…`, `Logging in…`) already says why it is disabled, so it needs no tooltip for that state. A *sibling* disabled by the same work does not get the exemption: Cancel beside `Combining…` says `Wait for the combine to finish`.

This covers anything that looks clickable and isn't: a `.disabled` context-menu item (its `title`), a disabled demo row, a locked segmented toggle, a disabled tab.

**Finding the ones that don't.** `.claude/scripts/style-check.py` lists every `<button>` in a template whose `[disabled]` is bound but whose `title` is missing or static (§5 item 18), and `./run-tests.sh` fails on each one. It cannot tell a reason from a description, so read each hit; the in-progress-label exemption above is the usual false positive, and is marked with `<!-- style-ok(disabled-reason): <why> -->` on the line above the `<button>`.

### 3.7 Truncated text shows the rest on hover

Text cut off with an ellipsis (`text-overflow: ellipsis`, or a `-webkit-line-clamp` block) shows its full text as a tooltip when the pointer rests on it (#5725). **You do not write that tooltip**: `provideOverflowTitles()` (`frontend/src/app/utils/overflow-title.ts`) does it app-wide, for whatever is actually cut off at the moment of hovering, and leaves text that fits without one.

- **Don't add a `title` that only repeats the visible text.** It shows even when nothing is cut off, telling the user what they just read, and it takes the place of the automatic one. Give an ellipsized element a `title` of its own only when it says *more* than its text: `vt-job-progress` puts a summary of the whole job there (what is running, what the step does, the full count, the time left).
- **A `title` the template sets wins**, so an element that needs the automatic tooltip must not carry an echo. An empty `title=""` (§3.5) does not count as one: a truncated element with it still gets its full text.
- **A `title` on an ancestor does not protect an ellipsized child.** The automatic tooltip goes on the element that ellipsizes, so it shows over an inherited one. To keep an ancestor's richer text, repeat it on the ellipsized element, as `vt-job-progress` does on its header and detail.

---

## 4. Copy style (voice, casing, vocabulary)

Microcopy is styling too. Visible UI text - button labels, headings, form
labels, placeholders, hints, empty states, tooltips - follows the same
"one rule, applied everywhere" discipline as the tokens. The rules below are
not machine-enforced (casing can't be reliably linted), so they live here and
are applied by hand during review.

### 4.1 Casing: Title Case for chrome, sentence case for content

Two buckets, one rule each:

- **Title Case** - the framing "chrome" of the UI: **modal titles** (`vt-modal
  title="…"`), **section headings** (`<h1>`–`<h4>`, `.section-title`,
  `.dashboard-section-title`), and **button labels** (`.btn`, toolbar/icon
  buttons with a text label, radio-pill labels). These name a surface or an
  action, so they read as a title.
- **sentence case** - everything the user *reads or fills in*: **form field
  labels** (`.form-label`), **placeholders**, **hints**
  (`.form-hint`, `.info-text`), **empty-state messages** (`.empty-state`),
  **tooltips** (`title="…"`), **aria-labels**, and any inline description or
  status sentence. Capitalize only the first word and proper nouns.

**Title Case rule.** Capitalize the first and last word and every "major"
word. Keep these lowercase unless they're first or last: articles (`a`, `an`,
`the`), coordinating conjunctions (`and`, `but`, `or`, `nor`, `for`, `so`,
`yet`), and short prepositions (`to`, `of`, `in`, `on`, `at`, `by`, `for`,
`with`, `from`, …). So it's `Add Media to Bad`, `Sort by Detector`, `Copy to
Clipboard` (not `Copy To Clipboard`), `Add Corrections to Detector`.

| Surface | Case | Example |
|---------|------|---------|
| Modal title | Title Case | `Combine Datasets`, `Crop Example`, `Use This Example?` |
| Section heading (`h2`–`h4`, `.section-title`) | Title Case | `Detector Accuracy`, `What You'll Get` |
| Button label | Title Case | `Import Labels`, `Rebuild Map`, `Download Bundle` |
| Form field label | sentence case | `Detector name`, `Conflict policy`, `Cell size` |
| Placeholder | sentence case | `Combined dataset name`, `Describe what you're looking for` |
| Hint / info / empty-state | sentence case | `No detectors yet. Click + to add one.` |
| Tooltip (`title=`) / aria-label | sentence case | `Order labeled items by time, name, or detector confidence` |

Proper nouns keep their own casing everywhere (`HuggingFace`, `VTSearch`,
`UMAP`), as do the canonical capitalized buckets **Good** / **Bad** when they
name the two vote piles (`Add Media to Good`, `Mark this media as a Bad
example`).

### 4.2 Ellipsis: the `…` character only

Use the single Unicode ellipsis character **`…` (U+2026)**. Never the three-dot
ASCII `...`, and never the HTML entity `&hellip;`. This holds for both templates
and any user-facing string literal in a `.ts` file (`signal('Loading…')`,
status messages, fallback labels).

- **In-progress button/status labels** end in `…`: `Creating…`, `Importing…`,
  `Combining…`, `Saving…`, `Scoring with example media…`.
- **Truncation** markers use `…` too (`… 12 more rows`, `text.slice(0, 300) +
  '…'`).
- **Placeholders do *not* end in `…`** (see §4.3).

### 4.3 Placeholder format

- **Sentence case**, no trailing ellipsis, no trailing period.
- **The placeholder is the field's instruction**, not a faint example value:
  say what to type (`Describe what this detector should find`). Don't also
  write the instruction as a line under the field; guidance beyond that goes
  in a Toasty hint.
- For "leave blank to get a default" inputs, state that: `Leave blank to use a
  default name`, `Enter a new name or leave blank`.
- For a server/file path, use the shared hint `path/to/file` (or
  `/absolute/server/path/to/file` when an absolute path is required) - don't
  invent a new spelling.

### 4.4 Canonical product vocabulary

One concept, one word. The product noun for the trained ranker is
**detector** - **never** "model" in user-facing text. ("Model" is correct only
when it genuinely means a HuggingFace **AI model** / embedder, e.g. the gated-model
download copy in Settings.) Internal identifiers (`ngModel`, `trainMode.model`,
CSS classes) are exempt - this rule is about *visible* strings only.

| Concept | Canonical word | Don't write |
|---------|----------------|-------------|
| The trained ranker (the product's core object) | **detector** | model |
| Making a detector by voting good/bad | **Train** (verb) / **Learned** (the sort mode) | — |
| Testing a detector's line on a dataset it never trained on, and correcting it there | **Tune** (the Dashboard button and its view); the measurement inside it is *the test* | Test (as the button or view) |
| Running detectors across datasets to collect their matches | **Find** (the Dashboard button) / **AutoFind** (the detector tab, and the runs it starts on every import and from the CLI) / **AutoFind** (the settings tab for where those results go) | — |
| The two vote piles | **Good** / **Bad** | positives/negatives (in general UI; the ML terms are fine inside a stats table) |
| The mascot | **King Toasty** ("Toasty" in running text) | Searchy, or any other name |

**Toasty is always drawn searching.** Every picture of him (the header and
login logo, `/logo.svg`, the favicons, and the hint and toast faces in
`utils/toasty-faces.ts`) is the crowned toast holding the magnifying glass. A new
face or pose is a variant of that drawing, never a different one.

`Train`, `Tune` and `Find` are the three flow verbs surfaced to users; keep
them stable. The Tune view's code is still named `find` (#4525, #5098), as the Train
view's is `label`; that is an internal identifier and exempt. Meaning-bearing
distinctions are *not* drift and stay as-is: `Verified Good` vs. `Good` (a
real Tune-view state), and `Positives`/`Negatives` inside the
detector-stats table (standard ML terminology in that context).

---

## 5. Anti-patterns (do not do these)

1. **Hardcoded `px` / `rem` for padding, margin, gap.** Pick a `--space-*` token.
2. **Hardcoded font sizes.** Pick a `--font-*` token. `0.78rem`, `0.95rem`, `13px` are all violations.
3. **Hex colors in component SCSS.** Pick a theme variable; add one to all three theme blocks if it doesn't exist yet.
4. **Per-component button styles.** Use `.btn` + variant + size modifier. Never restyle a `.btn`'s padding/font-size/radius from a component.
5. **Custom focus / disabled / hover styling that overrides the base.** Extend the base, don't replace it.
6. **`font-weight: 700` / `bold`.** Use `--weight-semibold` (600) or rethink the layout.
7. **Restyling an `<h1>`/`<h2>` to look like a different heading.** Use the right tag.
8. **Wrapping a modal's body in a div with extra padding.** `.modal-content` already pads.
9. **Inventing a new table class.** Start from `.data-table` (+ `.data-table--grid` when interactive) and layer a delta, as `.dash-table` / `.demo-table` / `.stats-table` do.
10. **`transition: all <duration>` with a custom duration.** Use `var(--transition-base)`.
11. **Cancel as a Back button (or vice versa).** See §2.4.
12. **Designing for mobile.** Desktop only.
13. **`font: inherit` on a class that combines with `.form-input` / `.form-select`** (or any shared element class whose font-size is set globally). Angular's view-encapsulated component selectors get an attribute-selector specificity bump that beats the global `.form-input` rule, so a component-scoped `font: inherit` silently drops `var(--font-md)` and renders the page-root `1rem` instead - which is why a custom dropdown trigger can render its content larger than the `.form-label` above it. If you need the button to inherit something from the parent, be explicit: `font-family: inherit; font-size: var(--font-md);`. The same trap applies to any shorthand that sets `font-size` (raw `font: 14px ...`, `font: bold 1rem`, etc.) under a component-scoped selector.
14. **`flex-direction: column` without an explicit `gap`** (and no per-child margins). A stacked-column container has to own its inter-row spacing - either set `gap: var(--space-*)` on the parent, or commit to a child class (`.form-group`, `.section-title`) that carries its own margins. Mixing the two ad-hoc produces uneven rhythms like "no space between drop zone and the input below it, but huge space between the section header and its description." Pick one mechanism per container.
15. **Redeclaring shared utility classes locally.** `.info-text`, `.error-text`, `.success-text`, `.status-text`, `.form-label`, `.form-input`, `.form-select`, `.form-group`, `.btn`, `.link-btn`, `.modal-*`, `.back-btn` live in `_components.scss` as the single source of truth. Copying their bodies into a component SCSS file - even with the same property values - causes drift the moment someone tunes the global rule. Need a scoped tweak? Extend with a descendant selector (`.my-panel .info-text { ... }`) instead of redeclaring. As a corollary, **shared `<p>`-based utility classes (`.info-text` etc.) must reset `margin: 0`** so the surrounding layout's flex `gap` owns inter-row spacing - UA `<p>` margins inject ~1em above and below and break the §3.0 rhythm.
16. **Hand-writing modal markup instead of using `<vt-modal>`.** Copying `.modal-backdrop` / `.modal-content` / `.modal-header` into a component drops the modal `<dialog>` (focus handling, the inert page behind, the top layer), the Escape stack, and backdrop dismissal. See §2.4.
17. **A (?) beside text with no tooltip of its own.** The label or heading takes a short `title`; the (?) keeps the long version. See §3.5.
18. **A disabled button that doesn't say why.** Its tooltip, while disabled, names the next step that enables it. See §3.6.
19. **A `title` that only repeats its own text.** Truncated text gets its full text on hover without one, and text that fits needs none. See §3.7.

> A static scan for items 1-3, 6-7, 10, 13-15 and 18 lives at
> `.claude/scripts/style-check.py`. It also checks the token-level rules
> that aren't anti-pattern items: raw `z-index` (§1.8), raw
> decorative-dim opacity (§1.10), hand-rolled accent tints, unresolvable
> `var()`s, and deleted token aliases. `./run-tests.sh` runs it as the
> *frontend style audit* gate, which fails on any hit not marked as a
> deliberate exception beside its code:
>
> ```scss
> opacity: 0.7;  // style-ok(dim-opacity): a hover-brighten rest state (1 on hover)
> ```
>
> The marker names the rule by its key and says why; one on a line of
> its own covers the line below it (`<!-- style-ok(...): ... -->` in a
> template). A marker that excuses nothing fails the gate too. Mark a hit
> only when the rule's own text above allows the exception; otherwise fix
> it. The `/style-check` skill runs the same scan as a curating report.

---

## 6. Adding new shared styles

When you have a pattern that recurs (the third time you copy similar SCSS from one component to another), promote it to `_components.scss` (general shared) or `_picker-shared.scss` (importer/exporter/picker domain) or `_data-table.scss` (tables). Don't let the same "kind of thing" diverge across components - that's how the codebase ends up with three "small buttons" that all look slightly different.

When you add a new token:
- Add it under the matching scale in `_variables.scss` (all three theme blocks if it's color-bearing).
- Document it here.
- Use it everywhere it applies.

---

## 7. References

- `frontend/src/scss/_variables.scss` - every design token.
- `frontend/src/scss/_components.scss` - buttons (including `.link-btn`), forms, modal chrome, headings, picker cards, segmented toggle, side/view tabs, entity cards, pane divider, info/error/success text, motion utilities.
- `frontend/src/scss/_picker-shared.scss` - the horizontal tab strip and its subclasses, picker table deltas, badges.
- `frontend/src/scss/_data-table.scss` - the `.data-table` core, the interactive grid modifier, and the dashboard/stats variants.
- `frontend/src/scss/_layout.scss` - 3-panel grid.
- `frontend/src/styles.scss` - global resets, reduce-motion rules.
- `frontend/src/app/components/modal/` - the `<vt-modal>` component every dialog uses (§2.4).
- `docs/FRONTEND.md` - SPA architecture: feature areas, service layer, zoneless change detection, component conventions.
- `CLAUDE.md` - Back vs Cancel rules, desktop-only scope.
- `.claude/scripts/style-check.py` - static SCSS audit: the `/style-check` skill's report, and the `./run-tests.sh` *frontend style audit* gate (`--check`).
