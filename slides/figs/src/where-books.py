#!/usr/bin/env python
"""Where the books landed on the Vision pile's Browse map, for the zoomed frames to close in on.

    python slides/figs/src/where-books.py <container.pkl>

`shoot-ui-figs.mjs`'s `browse` group runs it on the container the app saved `photos-all` and its map
into, once the map is built, and centres the two zoomed frames of Zoom with a View on what it prints:
one line of JSON, the spot in the map's own coordinates and how many book photos are around it.

The spot is the thickest knot of book photos (the corpus files a photo under `book/` when COCO's
largest box in it is a book): the book whose ``KNOT`` nearest fellow books sit closest, and the mean of
it and them. Books spread across the map, since in COCO a book is as often a shelf in a living room as
a book in somebody's hands, so a plain mean of every book would land between knots, on none of them.

Nothing here is a layout of its own: the coordinates are the ones the app saved with its map.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure the repo root is importable no matter the cwd: ``python
# slides/figs/src/x.py`` only puts the script's own dir on sys.path.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402

from vtscore.datasets.container import read_container, read_projection  # noqa: E402

#: How many fellow books a knot is measured by.
KNOT = 8


def books_spot(names: list[str], coords: np.ndarray, knot: int = KNOT) -> dict:
    """The thickest knot of ``book/`` photos among *names*, placed at *coords* (one row per name)."""
    books = coords[[name.startswith("book/") for name in names]]
    if len(books) == 0:
        raise SystemExit("no photo on the map is filed under book/")
    k = min(knot, len(books) - 1)
    if k == 0:
        x, y = books[0]
        return {"x": float(x), "y": float(y), "books": 1}
    gaps = np.linalg.norm(books[:, None, :] - books[None, :, :], axis=2)
    nearest = np.argsort(gaps, axis=1)[:, : k + 1]
    reach = gaps[np.arange(len(books)), nearest[:, k]]
    knot_rows = nearest[int(np.argmin(reach))]
    x, y = books[knot_rows].mean(axis=0)
    return {"x": float(x), "y": float(y), "books": int(knot_rows.size)}


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: where-books.py <dataset container .pkl>")
    pkl = Path(sys.argv[1])
    found = read_projection(pkl, "square") or read_projection(pkl, "hex")
    if found is None:
        raise SystemExit(f"{pkl.name}: no Browse map saved in it; open it in Browse (or build one) and re-run")
    proj = found[0]
    data, _meta = read_container(pkl)
    medias = data["medias"]
    names = [str(medias[int(i)].get("filename") or "") for i in proj.ids]
    print(json.dumps(books_spot(names, np.asarray(proj.coords, dtype=np.float64))))


if __name__ == "__main__":
    main()
