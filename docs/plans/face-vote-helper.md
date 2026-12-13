# Design: Face vote helper — what is still owed

The Face compare layout has shipped. It shows a reference face beside the
face being voted on, sized and placed to match it and zooming with it, a
checklist of what to compare, and the two photos evened out. How it is built,
and the limits the facial-comparison standards set on it, are in
[`docs/FRONTEND.md`](../FRONTEND.md#face-compare-layout-componentscenter-panelface-).
This plan holds what is left. Nothing here changes training, scoring or what
a vote means.

## Background

Three sources bear on the open work below. The others the design follows are
linked from `docs/FRONTEND.md`.

- [Bindemann et al. 2013](https://doi.org/10.1002/acp.2970) matched pixelated
  faces against sharp ones. Showing both at a quarter of their size raised
  accuracy by 13 points on same-person pairs and 12 on different-person pairs.
- [Merino et al. 2025](https://arxiv.org/abs/2503.20108) paired a sharp
  reference with a low-resolution probe. At 10 and 5 pixels between the
  pupils, accuracy was 50.7% and 35.9%, at or below chance, while the
  participants' certainty stayed at 77% and 70.7%.
- The [ENFSI manual](https://www.mvr.bg/upload/19089/enfsi-bpm-di-01.pdf)
  (5.3.2) says the two images should ideally "be captured at a similar camera
  angle", "show the subject in a similar pose and expression" and "be captured
  under similar lighting conditions". It cites "reduced accuracy in facial
  comparison tasks when these conditions are not met". The UK Forensic Science
  Regulator's [guidance (Issue 2, 2016, archived
  2020)](https://assets.publishing.service.gov.uk/media/5f47da99d3bf7f5d7d18a5f0/Image_Comparison_and_Interpretation_Guidance_Issue_2.pdf)
  says the same of angle (5.1.4).

## Open decisions

This is the owner's; the recommendation comes first.

- **Does voting need an "I can't tell" answer?** Recommended: not in this
  work. The ENFSI manual wants an inconclusive level on any scale of
  conclusions, and the fitness notice makes hard pairs more visible, which is
  where users would reach for one. But votes are good or bad today. A graded
  vote (say -2 to 2, with 0 for "can't tell") makes the label a number, so the
  detector becomes a regression and needs a new kind of detector, not a change
  to this UI. That is its own design.

## Open work

None of this is filed yet. Each item becomes an issue, with a pointer here,
when it is picked up.

<!-- item-sep -->

- **Registering under Wider** — Under **Wider** the panes show the unlevelled
  photos. The landmarks were measured on the levelled crop, so they do not land
  on the photos, and the two panes zoom on their own. Registering there needs
  the angle `image2face` turned the crop by (`align="roll"`), which it does not
  keep yet.

<!-- item-sep -->

- **Detail notice** — When the two faces' native pixels between the eyes are
  far apart, say so in the checklist's fitness notice. Detail is the native
  distance between the eyes: the image's natural size times the landmark
  fractions, the scale Merino 2025 measured on.

<!-- item-sep -->

- **Softening the sharper face** — After the notice, try softening the sharper
  face toward the other's level of detail, or showing the pair smaller
  (Bindemann 2013). Softening is not on FISWG's list of techniques, but it
  removes detail rather than adding it.

<!-- item-sep -->

- **Lighting and expression in the reference choice** — If choosing the
  reference by head turn works, the same choice can weigh exposure, then mouth
  width against eye distance (a smile widens the mouth), after the turn
  (ENFSI 5.3.2).

<!-- item-sep -->

- **Mirroring, by hand** — Not planned for now. Only for a selfie the phone
  saved mirrored, only by hand, and with a **Mirrored** badge on the pane
  (FISWG 5.1.8). Never automatically, to make two turned faces face the same
  way: that compares one face's left ear with the other's right, and moves
  every mark to the other side.

<!-- item-sep -->

<!-- item-sep -->

<!-- item-sep -->

<!-- item-sep -->

<!-- item-sep -->
