# #5769: a voted Good / Bad button is filled again

Since #5578 a voted button in the centre's vote row showed no fill (white on
white in the light theme); it is filled with its colour again. Any shot with an
already-voted item in the centre moves.

- `step-vote` — the vote row under the item
- `autopilot-vote` — Autopilot's vote row
- `three-panel` — the centre's vote row
- `region-voting` — a Good vote with a box
- `correct-verify` — Tune's verify votes on the same row
- `slides:train-loop` — the Train view's vote row
