"""Compress a VTSBrowse layout onto a grid, one item per cell.

UMAP lays clusters out faithfully but leaves wide empty "oceans" between the
islands, so after zoom-to-fit most of the canvas is dead water.  The rigid
packer in :mod:`vtscore.projection.compaction` closes the gaps *between*
islands; this module goes further and fills the frame.  Every item is moved to
its own cell of a near-rectangular lattice, choosing the assignment that moves
the items as little as possible (least total squared displacement), so each
item stays close to where UMAP put it and the map keeps its large-scale
arrangement.

How full the frame gets is the grid's *room*, its cells per item, which the
operator picks as a Compress level (:data:`COMPRESS_ROOM`):

- ``"fully"`` (room 1): exactly as many cells as items, a solid block with no
  gaps at all.
- ``"mostly"`` (room 1.4): 40% more cells than items, and the assignment picks
  which cells stay empty.  The spare cells collect where UMAP had space, so
  the clusters keep thin seams of empty cells between them and every item
  moves less than on a solid grid.

The assignment is solved by `ShuffleSnap <https://arxiv.org/abs/2612.06808>`_
(Kyle McDonald, 2026; the ``shufflesnap`` package): a local search that runs
exact small assignments in strided windows, Shellsort-style, from coarse
strides down to adjacent cells.  It lands within a fraction of a percent of the
exact optimum on real UMAP embeddings and takes seconds at 10^5 points, where a
dense exact solver would need the full N x N cost matrix.

**The lattice is the bin lattice.**  The browse canvas tiles a layout with the
pyramid's bins (:mod:`vtscore.projection.pyramid`): squares for media with
thumbnails, hexagons for text.  A grid that does not line up with those bins
aliases against them (stripes of empty bins at the deepest zoom, a density
moiré above it), so the grid is built in the bins' own geometry.  The
counts below are for a solid grid; with room to spare a bin holds at most
that many, fewer where it covers empty cells:

- ``"square"``: unit cells, item centres at ``(col + 0.5, row + 0.5)``.  At
  cell side 1 every square bin holds exactly one item, and since the square
  bins nest as a quadtree, each coarser bin holds an aligned ``2^k x 2^k``
  block.
- ``"hex"``: the pointy-top hex lattice of column spacing 1 (hex radius
  ``1/√3``, row spacing ``√3/2``, odd rows shifted half a column right), the
  centres :func:`~vtscore.projection.hexbin.hex_center` places at that radius.
  Hex bins do not nest the way squares do, but each doubling of the radius
  keeps every other centre of the level below (a sublattice of index 4), so a
  coarse hex holds exactly ``4^k`` items as long as no item sits on a bin
  edge.  Items at the exact centres sit on the coarse edges, so every item is
  nudged by the same hair (:data:`_HEX_NUDGE`, about 1% of a cell): ties then
  break the same way everywhere and the density stays even, where exact
  centres would let a coarse hex hold anywhere from 3 to 5 items at one level
  up.  The nudge never moves an item out of its own cell, and the canvas
  draws a bin at its centre, so it is invisible on screen.

Both put the deepest useful bin at radius :data:`GRID_UNIT_RADIUS`, which is
what :func:`~vtscore.projection.pyramid.build_pyramid` keys off when it sizes
the levels of a compressed layout (see :func:`grid_base_radius`).

``shufflesnap`` is imported lazily, so importing this package never loads its
compiled kernel until a layout is actually compressed.
"""

from __future__ import annotations

import math

import numpy as np

from vtscore.projection.hexbin import SQRT3

#: The lattices a layout can be compressed onto: the bin shapes the pyramid
#: tiles with (:data:`~vtscore.projection.pyramid.BIN_SHAPES`).
GRID_SHAPES: tuple[str, ...] = ("hex", "square")

#: The Compress levels (the ``projection_compress`` setting), each with its
#: grid's room in cells per item, or ``None`` for ``"off"`` (the layout stays
#: where UMAP put it).  See the module docstring.
COMPRESS_ROOM: dict[str, float | None] = {"off": None, "mostly": 1.4, "fully": 1.0}

#: The Compress level names, mildest first.
COMPRESS_LEVELS: tuple[str, ...] = tuple(COMPRESS_ROOM)

#: The pyramid radius whose bins are exactly one grid cell: the square side and
#: the hex column spacing are both ``radius·√3`` (see
#: :mod:`vtscore.projection.squarebin`), and both lattices here have a cell
#: pitch of 1.
GRID_UNIT_RADIUS = 1.0 / SQRT3

#: Row spacing of the hex lattice at column spacing 1 (``1.5·radius`` at
#: radius ``1/√3``).
_HEX_ROW_PITCH = SQRT3 / 2.0

#: The offset every hex-lattice item takes off its cell centre, so no item lies
#: on the edge of a coarser hex bin (see the module docstring).  Any small
#: offset off the bin edges' directions works; this one is well inside a cell
#: (whose inradius is 0.5) and well clear of float noise.
_HEX_NUDGE = (0.013, 0.007)

#: The seed for ShuffleSnap's random starting assignment.  Fixed so the same
#: UMAP coordinates always compress to the same grid; the UMAP fit itself is
#: what carries (or drops) the layout's randomness.
_SEED = 0


def compress_room(level: str) -> float | None:
    """The room (cells per item) of Compress *level*; ``None`` for ``"off"``.

    Raises :class:`ValueError` for a name that is not in
    :data:`COMPRESS_LEVELS`.
    """
    if level not in COMPRESS_LEVELS:
        raise ValueError(f"compress level must be one of {COMPRESS_LEVELS}, got {level!r}")
    return COMPRESS_ROOM[level]


def snap_to_grid(coords: np.ndarray, shape: str = "square", *, room: float = 1.0) -> np.ndarray:
    """Return *coords* compressed onto a grid of *shape*, one item per cell.

    *coords* is an ``(N, 2)`` layout.  The grid has about ``room · N`` cells,
    with its width-to-height ratio matched to the layout's bounding box so the
    map keeps its overall proportions.  At ``room=1`` (the default) it has
    exactly ``N`` cells, a solid block whose last row, if only partly filled,
    is centred; above 1 it is a full rectangle whose spare cells the
    assignment leaves empty wherever moving the items least puts them.
    Returns an ``(N, 2)`` float32 array of cell centres, row ``i`` being item
    ``i``'s cell, in the lattice described in the module docstring.

    Degenerate layouts are handled without a solve: an empty layout comes back
    empty, a single item sits at the first cell's centre, and a layout with no
    extent on one axis still spreads its items into a grid.
    """
    if shape not in GRID_SHAPES:
        raise ValueError(f"grid shape must be one of {GRID_SHAPES}, got {shape!r}")
    if not (math.isfinite(room) and room >= 1.0):
        raise ValueError(f"room must be a finite number of cells per item, at least 1, got {room!r}")
    pts = np.ascontiguousarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"coords must be (N, 2), got shape {pts.shape}")
    if not np.isfinite(pts).all():
        raise ValueError("coords contain NaN or infinite values")
    n = pts.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=np.float32)

    import shufflesnap as ss  # noqa: PLC0415 - compiled kernel, loaded on first use

    pitch_y = 1.0 if shape == "square" else _HEX_ROW_PITCH
    n_cells = max(n, math.ceil(n * room))
    grid = ss.Grid.for_count(
        n_cells,
        aspect=_cell_aspect(pts, pitch_y),
        partial="center" if n_cells == n else "free",
        pitch=(1.0, pitch_y),
    )
    if n == 1:
        cells = grid.lattice[:1]
    else:
        cells = ss.assign(pts, grid, seed=_SEED).xy
    return _cell_centres(cells, shape)


def _cell_aspect(pts: np.ndarray, pitch_y: float) -> float:
    """The grid's width/height in *cells* that matches the layout's proportions.

    A cell is ``1 x pitch_y`` in layout units, so a layout ``w`` wide and ``h``
    tall wants ``w / (h / pitch_y)`` columns per row.  A layout flat on one
    axis (or all one point) asks for a square-ish grid; the ratio is clamped so
    a nearly flat layout still gets a grid of a few rows rather than one row
    thousands of cells long.
    """
    span = pts.max(axis=0) - pts.min(axis=0)
    if span[0] <= 0 or span[1] <= 0:
        return 1.0
    aspect = float(span[0] / span[1]) * pitch_y
    return min(max(aspect, 1.0 / 16.0), 16.0)


def _cell_centres(cells: np.ndarray, shape: str) -> np.ndarray:
    """Layout coordinates of the ``(col, row)`` integer *cells* under *shape*."""
    col = cells[:, 0].astype(np.float64)
    row = cells[:, 1].astype(np.float64)
    if shape == "square":
        out = np.stack([col + 0.5, row + 0.5], axis=1)
    else:
        odd = (cells[:, 1].astype(np.int64) & 1) == 1
        out = np.stack([col + np.where(odd, 0.5, 0.0), row * _HEX_ROW_PITCH], axis=1) + np.array(_HEX_NUDGE)
    return np.ascontiguousarray(out, dtype=np.float32)


def grid_base_radius(bounds: tuple[float, float, float, float], base_cols: float) -> float:
    """The pyramid's level-0 radius for a layout compressed by :func:`snap_to_grid`.

    A power-of-two multiple of :data:`GRID_UNIT_RADIUS`, so that halving it
    level by level lands exactly on one-cell bins: the bins then line up with
    the grid instead of aliasing against it.  The multiple is the smallest that
    makes level 0 at least as coarse as the ``base_cols``-columns-across sizing
    of an uncompressed layout, so the map opens on a familiar number of bins.
    """
    xmin, ymin, xmax, ymax = bounds
    extent = max(xmax - xmin, ymax - ymin)
    if extent <= 0 or base_cols <= 0:
        return GRID_UNIT_RADIUS
    level0 = max(0, math.ceil(math.log2(extent / base_cols)))
    return GRID_UNIT_RADIUS * (2.0**level0)


__all__ = [
    "COMPRESS_LEVELS",
    "COMPRESS_ROOM",
    "GRID_SHAPES",
    "GRID_UNIT_RADIUS",
    "compress_room",
    "grid_base_radius",
    "snap_to_grid",
]
