# Design: Co-face Browse — the people in a Face dataset, and who shares a photo

A view on a Face dataset that shows its **people** (face crops merged into
discrete person designators) and, for each person, **who they appear with**:
the other people whose faces were cut from the same photos of the Image
dataset the import made beside the faces. Nothing here trains, votes or
scores; it is a browser over two derived structures, both ids-only, both
rebuilt from the dataset's own vectors and origins.

## Background

Shipped: the people partition (#5586, `vtscore.datasets.people`), the photo
index (#5587, `vtscore.datasets.co_occurrence`), the people routes (#5589) and
the People view (#5590, `/people/:datasetId`); the cut was measured in #5591
([report](../experiments/2026-11-06-people-cut-5591/REPORT.md)). The library
side is documented in
[`vtscore/docs/packages/datasets.md` § People](../../vtscore/docs/packages/datasets.md#people),
the view in [`docs/FRONTEND.md` § People view](../FRONTEND.md#people-view-componentspeople-view).

Design rules from the shipped slices that still bind the open work:

- **The cut is the app's own** (the face ball's beta 1 floor), so there is no
  strictness slider: a slider would invite a partition that disagrees with Find.
- **Prefer a split to a merge.** A person shown as two is visible and
  recoverable; two people shown as one hides someone.
- **An uncalibrated compat tag gets no partition**, and the view says so in the
  ball's wording (the owner's call, 2026-11-05), so nothing plausible-but-wrong
  is shown.
- **People are presentation over faces.** No votes, detectors or labels read a
  person, every existing count stays a count of faces, and only ids are
  persisted. People are numbered by rank (`Person 1`), and the number is not
  stable across a rebuild.
- **A separate view, not a Browse layer or a modal** (the owner's call,
  2026-11-05): co-occurrence is a graph over people, which a list-and-detail
  layout reads and the Browse canvas cannot.

## Open work

<!-- item-sep -->

<!-- item-sep -->

<!-- item-sep -->

<!-- item-sep -->

<!-- item-sep -->

<!-- item-sep -->

<!-- item-sep -->

- **Sibling highlighting on the map, revived** — with the photo index
  served, Browse can highlight the bins holding the other faces of the
  hovered face's photo. `vtsbrowse.md` cut this item for want of exactly
  that plumbing, so reviving it is the owner's call, and it is not filed.
  *Recommended Claude model: Sonnet.*

<!-- item-sep -->

- **Naming a person** — persisted by the representative's origin and
  re-attached after a rebuild by member overlap. Not filed.

<!-- item-sep -->

- **Merge/split corrections by hand** — the data model (ids per person) can
  carry an override list without changing shape. Not filed.

<!-- item-sep -->

- **A *Show person* action from Train's face list** — not filed; worth
  revisiting now that the view has shipped.

<!-- item-sep -->
