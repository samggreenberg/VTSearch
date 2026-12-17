"""Tests for Browse "Compress" (``vtscore.projection.gridsnap``).

``snap_to_grid`` moves every item of a layout to its own cell of a grid
(ShuffleSnap), in the geometry of the bins the pyramid tiles it with: a solid
grid at ``room=1`` (Compress "fully"), one with spare cells above it ("mostly").
The guarantees: one item per cell, items stay near where the layout put them,
and the pyramid's bins line up with the grid, so each bin of a compressed map
holds an even share of items at every zoom level instead of a moiré of over-
and under-full bins.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vtscore.projection import Projection, build_pyramid, snap_to_grid
from vtscore.projection.gridsnap import (
    COMPRESS_LEVELS,
    COMPRESS_ROOM,
    GRID_UNIT_RADIUS,
    compress_room,
    grid_base_radius,
)
from vtscore.projection.hexbin import hexbin_assign
from vtscore.projection.squarebin import squarebin_assign

SQRT3 = math.sqrt(3.0)


def _blobs(per: int = 200, seed: int = 0) -> np.ndarray:
    """Four well-separated Gaussian blobs, the oceans a UMAP layout leaves."""
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 8.0], [9.0, 9.0]])
    return np.concatenate([c + 0.4 * rng.standard_normal((per, 2)) for c in centres]).astype(np.float32)


def _cells(coords: np.ndarray, shape: str) -> np.ndarray:
    """Each item's bin at the one-cell radius, as an ``(N, 2)`` int key array."""
    assign = squarebin_assign if shape == "square" else hexbin_assign
    q, r = assign(coords, GRID_UNIT_RADIUS)
    return np.stack([q, r], axis=1)


@pytest.mark.parametrize("room", [1.0, 1.4])
@pytest.mark.parametrize("shape", ["square", "hex"])
def test_every_item_gets_its_own_cell(shape, room):
    coords = _blobs()
    out = snap_to_grid(coords, shape, room=room)
    assert out.shape == coords.shape
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert len(np.unique(_cells(out, shape), axis=0)) == len(coords)


def test_square_items_sit_at_unit_cell_centres():
    out = snap_to_grid(_blobs(), "square")
    np.testing.assert_allclose(out - np.floor(out), 0.5)
    assert out.min() == 0.5


def test_hex_items_sit_on_the_hex_lattice_a_hair_off_centre():
    out = snap_to_grid(_blobs(), "hex").astype(np.float64)
    nudge = out[np.argmin(out.sum(axis=1))]  # the first cell's centre is the origin
    rows = np.round((out[:, 1] - nudge[1]) / (SQRT3 / 2)).astype(np.int64)
    np.testing.assert_allclose(out[:, 1] - nudge[1], rows * SQRT3 / 2, atol=1e-4)
    cols = out[:, 0] - nudge[0] - 0.5 * (rows & 1)
    np.testing.assert_allclose(cols, np.round(cols), atol=1e-4)
    # The nudge is small: far inside the cell (inradius 0.5).
    assert 0 < float(np.hypot(*nudge)) < 0.05


def test_the_grid_is_solid_and_keeps_the_layouts_proportions():
    # A layout twice as wide as tall gives a grid about twice as wide as tall,
    # with every row but the last full.
    rng = np.random.default_rng(1)
    coords = rng.uniform([0.0, 0.0], [20.0, 10.0], size=(800, 2)).astype(np.float32)
    out = snap_to_grid(coords, "square")
    width = out[:, 0].max() - out[:, 0].min() + 1
    height = out[:, 1].max() - out[:, 1].min() + 1
    assert width * (height - 1) < len(coords) <= width * height
    assert 1.6 < width / height < 2.5


def test_room_spreads_the_items_over_a_bigger_grid_with_empty_cells():
    # At 1.4 cells per item the grid's rectangle has about 40% more cells than
    # items, and the items still use most of it (the empty cells are spread
    # through the map, not piled up past one edge).
    rng = np.random.default_rng(1)
    coords = rng.uniform([0.0, 0.0], [20.0, 10.0], size=(800, 2)).astype(np.float32)
    out = snap_to_grid(coords, "square", room=1.4)
    width = out[:, 0].max() - out[:, 0].min() + 1
    height = out[:, 1].max() - out[:, 1].min() + 1
    assert 1.25 * len(coords) < width * height <= math.ceil(1.4 * len(coords)) + width
    assert 1.6 < width / height < 2.5


def test_room_keeps_the_gaps_between_clusters():
    # With spare cells, the empty cells collect in the oceans between blobs:
    # the cells in the gap column between the two blobs stay mostly empty.
    rng = np.random.default_rng(2)
    left = rng.normal([0.0, 0.0], 0.5, size=(300, 2))
    right = rng.normal([10.0, 0.0], 0.5, size=(300, 2))
    coords = np.concatenate([left, right]).astype(np.float32)
    full = snap_to_grid(coords, "square")
    roomy = snap_to_grid(coords, "square", room=1.4)
    assert len(np.unique(roomy, axis=0)) == len(coords)

    def gap_fill(out: np.ndarray) -> float:
        """Share of the cells in the column between the blobs that hold an item."""
        cols = np.floor(out[:, 0]).astype(int)
        split = (cols[:300].max() + cols[300:].min()) // 2
        rows = np.floor(out[:, 1]).astype(int)
        height = rows.max() - rows.min() + 1
        return float((cols == split).sum()) / height

    assert gap_fill(roomy) < gap_fill(full)


@pytest.mark.parametrize("room", [0.5, 0.99, math.inf, math.nan])
def test_rejects_less_than_one_cell_per_item(room):
    with pytest.raises(ValueError, match="room"):
        snap_to_grid(_blobs(), "square", room=room)


def test_compress_levels_map_to_their_room():
    assert COMPRESS_LEVELS == ("off", "mostly", "fully")
    assert compress_room("off") is None
    assert compress_room("fully") == 1.0
    mostly = compress_room("mostly")
    assert mostly == COMPRESS_ROOM["mostly"]
    assert mostly is not None and mostly > 1.0
    for bad in ("Fully", "on", "", True, None):
        with pytest.raises(ValueError, match="compress level"):
            compress_room(bad)  # type: ignore[arg-type]


def test_items_stay_near_where_the_layout_put_them():
    # The left blob fills the left of the grid and the right blob the right:
    # compressing closes the gap between them without swapping their sides.
    rng = np.random.default_rng(2)
    left = rng.normal([0.0, 0.0], 0.5, size=(300, 2))
    right = rng.normal([10.0, 0.0], 0.5, size=(300, 2))
    out = snap_to_grid(np.concatenate([left, right]).astype(np.float32), "square")
    mid = np.median(out[:, 0])
    assert (out[:300, 0] < mid).mean() > 0.95
    assert (out[300:, 0] > mid).mean() > 0.95


def test_compression_is_deterministic():
    coords = _blobs(seed=3)
    np.testing.assert_array_equal(snap_to_grid(coords, "hex"), snap_to_grid(coords, "hex"))


def test_input_is_left_untouched():
    coords = _blobs(seed=4)
    before = coords.copy()
    snap_to_grid(coords, "square")
    np.testing.assert_array_equal(coords, before)


@pytest.mark.parametrize("room", [1.0, 1.4])
@pytest.mark.parametrize("shape", ["square", "hex"])
def test_degenerate_layouts(shape, room):
    assert snap_to_grid(np.empty((0, 2), dtype=np.float32), shape, room=room).shape == (0, 2)
    assert snap_to_grid(np.array([[3.0, 4.0]], dtype=np.float32), shape, room=room).shape == (1, 2)
    # All items at one point, and all items on one line, still spread out.
    for coords in (np.zeros((25, 2), dtype=np.float32), np.stack([np.arange(25.0), np.zeros(25)], axis=1)):
        out = snap_to_grid(coords, shape, room=room)
        assert len(np.unique(_cells(out, shape), axis=0)) == 25
        span = out.max(axis=0) - out.min(axis=0)
        assert span[1] > 0  # more than one row


def test_rejects_an_unknown_shape_and_non_finite_coords():
    with pytest.raises(ValueError, match="grid shape"):
        snap_to_grid(_blobs(), "triangle")
    bad = _blobs()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        snap_to_grid(bad, "square")
    with pytest.raises(ValueError, match="must be"):
        snap_to_grid(np.zeros((4, 3), dtype=np.float32), "square")


def test_grid_base_radius_is_a_power_of_two_of_the_cell():
    for extent in (1.0, 5.0, 6.0, 7.0, 47.0, 200.0):
        r0 = grid_base_radius((0.0, 0.0, extent, extent / 2), 6.0)
        k = math.log2(r0 / GRID_UNIT_RADIUS)
        assert k == round(k) and k >= 0
        # Level 0 is at most base_cols across (side = r0·√3)...
        assert extent / (r0 * SQRT3) <= 6.0 + 1e-9
        # ...and the next level down would be more than that, unless it is the cell.
        assert k == 0 or extent / (r0 * SQRT3 / 2) > 6.0
    assert grid_base_radius((0.0, 0.0, 0.0, 0.0), 6.0) == GRID_UNIT_RADIUS


def _interior_counts(pyr, level: int, coords: np.ndarray) -> np.ndarray:
    """Item counts of the level's bins whose centres sit well inside the grid."""
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    margin = 2.0 * pyr.level_radius(level) * SQRT3
    counts = []
    for (lvl, _, _), tile in pyr.tiles.items():
        if lvl != level:
            continue
        for c in tile.cells:
            if lo[0] + margin < c.cx < hi[0] - margin and lo[1] + margin < c.cy < hi[1] - margin:
                counts.append(c.count)
    return np.array(counts)


@pytest.mark.parametrize("shape", ["square", "hex"])
def test_the_pyramid_lines_its_bins_up_with_the_grid(shape):
    coords = snap_to_grid(_blobs(per=1500, seed=5), shape)
    proj = Projection("p", list(range(len(coords))), coords, "umap", 10, 0.05, False, None, shape)
    pyr = build_pyramid(proj, bin_shape=shape)

    # The deepest level is the grid itself: one item per bin, one bin per item.
    deepest = pyr.levels[-1]
    assert deepest.radius == pytest.approx(GRID_UNIT_RADIUS)
    assert deepest.n_cells == len(coords)
    # Every bin above it, away from the map's edge, holds the same 4^k items.
    for k, lm in enumerate(reversed(pyr.levels[:-1]), start=1):
        counts = _interior_counts(pyr, lm.level, coords)
        if counts.size:
            assert set(counts.tolist()) == {4**k}, (lm.level, np.unique(counts))


@pytest.mark.parametrize("shape", ["square", "hex"])
def test_a_grid_with_room_is_still_aligned(shape):
    # Spare cells only leave some bins short: no bin at any level holds more
    # than its share of cells, and the deepest level is still one item a bin.
    coords = snap_to_grid(_blobs(per=1500, seed=5), shape, room=1.4)
    proj = Projection("p", list(range(len(coords))), coords, "umap", 10, 0.05, False, None, shape, 1.4)
    pyr = build_pyramid(proj, bin_shape=shape)
    deepest = pyr.levels[-1]
    assert deepest.radius == pytest.approx(GRID_UNIT_RADIUS)
    assert deepest.n_cells == len(coords)
    for k, lm in enumerate(reversed(pyr.levels[:-1]), start=1):
        counts = _interior_counts(pyr, lm.level, coords)
        if counts.size:
            assert counts.max() <= 4**k, (lm.level, np.unique(counts))


def test_an_uncompressed_layout_keeps_the_usual_sizing():
    coords = snap_to_grid(_blobs(seed=6), "square")
    plain = Projection("p", list(range(len(coords))), coords, "umap")
    other = Projection("p", list(range(len(coords))), coords, "umap", 10, 0.05, False, None, "hex")
    same = Projection("p", list(range(len(coords))), coords, "umap", 10, 0.05, False, None, "square")
    usual = build_pyramid(plain, bin_shape="square").base_radius
    # A grid snapped for another shape is tiled as an ordinary layout...
    assert build_pyramid(other, bin_shape="square").base_radius == usual
    # ...while one snapped for this shape gets the grid-aligned sizing.
    aligned = build_pyramid(same, bin_shape="square").base_radius
    assert aligned != usual
    assert math.log2(aligned / GRID_UNIT_RADIUS).is_integer()
