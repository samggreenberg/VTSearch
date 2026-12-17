"""Tests for projection persistence via the ZIP container."""

from __future__ import annotations

import numpy as np

from vtscore.datasets.container import (
    append_projection,
    read_container,
    read_projection,
    remove_projections,
    write_container,
)
from vtscore.projection.pyramid import build_pyramid
from vtscore.projection.umap_projection import Projection

import pickle


def _make_container(tmp_path, n: int = 50):
    path = tmp_path / "dataset.pkl"
    medias = {i: {"id": i, "embedding": [0.1] * 8} for i in range(n)}
    pkl_bytes = pickle.dumps({"medias": medias})
    meta = {"format_version": 1, "embedder": "test", "clipper": "", "media_type": "audio"}
    write_container(path, pkl_bytes, meta)
    return path


def _make_projection(n: int = 50, seed: int = 42, pid: str = "test-pid-abc") -> Projection:
    rng = np.random.default_rng(seed)
    coords = rng.standard_normal((n, 2)).astype(np.float32)
    ids = list(range(n))
    return Projection(pid, ids, coords, "test")


def test_round_trip(tmp_path):
    """Append then read recovers identical projection + pyramid."""
    path = _make_container(tmp_path)

    proj = _make_projection()
    pyr = build_pyramid(proj, n_levels=4)

    append_projection(path, proj, pyr)

    loaded = read_projection(path)
    assert loaded is not None
    proj2, pyr2 = loaded

    assert proj2.projection_id == proj.projection_id
    assert proj2.method == proj.method
    assert proj2.ids == proj.ids
    np.testing.assert_array_equal(proj2.coords, proj.coords)

    assert pyr2.bin_shape == pyr.bin_shape == "hex"
    assert pyr2.projection_id == pyr.projection_id
    assert pyr2.base_radius == pyr.base_radius
    assert pyr2.tile_span == pyr.tile_span
    assert pyr2.point_count == pyr.point_count
    assert len(pyr2.levels) == len(pyr.levels)
    for lm1, lm2 in zip(pyr.levels, pyr2.levels):
        assert lm1.level == lm2.level
        assert lm1.radius == lm2.radius
        assert lm1.n_cells == lm2.n_cells

    assert set(pyr2.tiles.keys()) == set(pyr.tiles.keys())
    for key in pyr.tiles:
        t1 = pyr.tiles[key]
        t2 = pyr2.tiles[key]
        assert t1.level == t2.level
        assert len(t1.cells) == len(t2.cells)


def test_hex_and_square_coexist_in_one_container(tmp_path):
    """Both bin shapes persist to their own entry and read back independently."""
    path = _make_container(tmp_path)

    proj = _make_projection(pid="shared-pid")
    hex_pyr = build_pyramid(proj, bin_shape="hex", n_levels=3)
    sq_pyr = build_pyramid(proj, bin_shape="square", n_levels=3)

    append_projection(path, proj, hex_pyr)
    append_projection(path, proj, sq_pyr)

    hex_loaded = read_projection(path, "hex")
    sq_loaded = read_projection(path, "square")
    assert hex_loaded is not None
    assert sq_loaded is not None
    assert hex_loaded[1].bin_shape == "hex"
    assert sq_loaded[1].bin_shape == "square"
    # Appending one shape leaves the other's entry intact.
    assert set(hex_loaded[1].tiles.keys()) == set(hex_pyr.tiles.keys())
    assert set(sq_loaded[1].tiles.keys()) == set(sq_pyr.tiles.keys())
    # Default read targets hex.
    default_loaded = read_projection(path)
    assert default_loaded is not None
    assert default_loaded[1].bin_shape == "hex"


def test_square_only_container_has_no_hex_entry(tmp_path):
    """A container with only a square projection returns None for hex."""
    path = _make_container(tmp_path)
    proj = _make_projection()
    sq_pyr = build_pyramid(proj, bin_shape="square", n_levels=2)
    append_projection(path, proj, sq_pyr)

    assert read_projection(path, "hex") is None
    assert read_projection(path, "square") is not None


def test_missing_projection_returns_none(tmp_path):
    path = _make_container(tmp_path)
    assert read_projection(path) is None


def test_empty_projection(tmp_path):
    """Edge case: zero-point projection round-trips."""
    path = _make_container(tmp_path, n=0)

    proj = Projection("empty-pid", [], np.empty((0, 2), dtype=np.float32), "trivial")
    pyr = build_pyramid(proj, n_levels=2)
    append_projection(path, proj, pyr)

    loaded = read_projection(path)
    assert loaded is not None
    proj2, pyr2 = loaded
    assert proj2.ids == []
    assert proj2.coords.shape == (0, 2)
    assert pyr2.point_count == 0


def test_negative_tile_indices(tmp_path):
    """Projections with negative tile indices round-trip correctly."""
    path = _make_container(tmp_path, n=200)

    rng = np.random.default_rng(99)
    coords = (rng.standard_normal((200, 2)) * 20).astype(np.float32)
    proj = Projection("neg-pid", list(range(200)), coords, "test")
    pyr = build_pyramid(proj, n_levels=3)

    has_negative = any(k[1] < 0 or k[2] < 0 for k in pyr.tiles)
    assert has_negative, "test data should produce negative tile indices"

    append_projection(path, proj, pyr)
    loaded = read_projection(path)
    assert loaded is not None
    _, pyr2 = loaded
    assert set(pyr2.tiles.keys()) == set(pyr.tiles.keys())


def test_overwrite_existing(tmp_path):
    """A second append overwrites the previous projection."""
    path = _make_container(tmp_path)

    proj1 = _make_projection(pid="first")
    pyr1 = build_pyramid(proj1, n_levels=2)
    append_projection(path, proj1, pyr1)

    proj2 = _make_projection(seed=99, pid="second")
    pyr2 = build_pyramid(proj2, n_levels=2)
    append_projection(path, proj2, pyr2)

    loaded = read_projection(path)
    assert loaded is not None
    assert loaded[0].projection_id == "second"


def test_remove_projections_clears_all_shapes(tmp_path):
    """``remove_projections`` drops every bin shape's entry (for a forced re-fit)."""
    path = _make_container(tmp_path)
    proj = _make_projection(pid="to-remove")
    append_projection(path, proj, build_pyramid(proj, bin_shape="hex", n_levels=2))
    append_projection(path, proj, build_pyramid(proj, bin_shape="square", n_levels=2))
    assert read_projection(path, "hex") is not None
    assert read_projection(path, "square") is not None

    remove_projections(path)

    assert read_projection(path, "hex") is None
    assert read_projection(path, "square") is None
    # The medias payload survives — only the projection entries are dropped.
    _, meta = read_container(path)
    assert meta["format_version"] == 1


def test_remove_projections_no_entries_is_noop(tmp_path):
    """Removing projections from a container that has none is a harmless no-op."""
    path = _make_container(tmp_path)
    remove_projections(path)  # must not raise
    assert read_projection(path) is None


def test_umap_params_round_trip(tmp_path):
    """A UMAP projection's stamped n_neighbors / min_dist / compact / seed survive persistence."""
    path = _make_container(tmp_path)
    base = _make_projection()
    proj = Projection(base.projection_id, base.ids, base.coords, "umap", 30, 0.25, False, 7)
    append_projection(path, proj, build_pyramid(proj, n_levels=3))
    loaded = read_projection(path)
    assert loaded is not None
    proj2, _ = loaded
    assert proj2.method == "umap"
    assert proj2.n_neighbors == 30
    assert proj2.min_dist == 0.25
    assert proj2.compact is False
    assert proj2.random_state == 7


def test_compact_true_round_trips_distinctly_from_unstamped(tmp_path):
    """``compact=True`` persists as True, not as the unstamped ``None``.

    The freshness check reads an unstamped ``compact`` as "compacted", so the
    two are equivalent *there* — but they must stay distinguishable on disk,
    or a deliberately compacted layout is indistinguishable from a legacy one.
    """
    path = _make_container(tmp_path)
    base = _make_projection()
    proj = Projection(base.projection_id, base.ids, base.coords, "umap", 15, 0.1, True)
    append_projection(path, proj, build_pyramid(proj, n_levels=3))
    loaded = read_projection(path)
    assert loaded is not None
    assert loaded[0].compact is True


def test_grid_stamp_round_trips(tmp_path):
    """A compressed layout's ``grid`` and room survive persistence, so the freshness check can read them."""
    path = _make_container(tmp_path)
    base = _make_projection()
    proj = Projection(base.projection_id, base.ids, base.coords, "umap", 15, 0.1, False, None, "hex", 1.4)
    append_projection(path, proj, build_pyramid(proj, bin_shape="hex", n_levels=3))
    loaded = read_projection(path, "hex")
    assert loaded is not None
    assert loaded[0].grid == "hex"
    assert loaded[0].grid_room == 1.4


def test_projection_without_params_reads_back_none(tmp_path):
    """A layout stored with no stamped knobs (PCA fallback / legacy) reads None."""
    path = _make_container(tmp_path)
    proj = _make_projection()  # n_neighbors / min_dist / compact default to None
    append_projection(path, proj, build_pyramid(proj, n_levels=3))
    loaded = read_projection(path)
    assert loaded is not None
    assert loaded[0].n_neighbors is None
    assert loaded[0].min_dist is None
    assert loaded[0].compact is None
    assert loaded[0].random_state is None
    assert loaded[0].grid is None
    assert loaded[0].grid_room is None
