# #5742: Browse draws pictures at XL in every screenshot; the Vision frames lose their signposts

Both harnesses now set Browse's thumbnail size for images to XL for the run,
where the docs shots used the default M and the slides used L. The slides'
`browse` group also no longer waits for signposts, which an image map stopped
carrying in #5741, so it can be re-shot again.

- `browse-view` — the drawings map at XL
- `browse-toolbar` — the same map behind the toolbar
- `browse-bin` — the map beside the opened tile, at XL
- `browse-find` — Tune's matches as a map, at XL
- `slides:browse` — the Vision frames, unlettered and at XL
