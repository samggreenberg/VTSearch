"""Tests for Stage-1 projection (``vtscore.projection.umap_projection``)."""

from __future__ import annotations

import threading

import numpy as np
import pytest

import vtscore.projection.umap_projection as up
from vtscore.config import PROJECTION_COMPACT_DEFAULT, PROJECTION_COMPRESS_DEFAULT
from vtscore.projection.umap_projection import Projection, fit_projection

# Several tests below run *real* umap-learn fits (tiny matrices, but the first
# fit numba-JIT-compiles UMAP's kernels: ~30s of one-off CPU per process, and
# umap-learn's njit kernels are not disk-cacheable).  Pin this module to a
# single xdist worker via `--dist loadgroup` (see run-tests.sh) so the whole
# run pays the JIT cost once instead of once per worker that happens to pick
# up a UMAP test.  Add any other real umap-learn fit to this module or to this
# group; test_gpu_backends.py stubs umap-learn out instead (#5051).
pytestmark = pytest.mark.xdist_group("numba-umap-jit")


def _matrix(n: int, d: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)).astype(np.float32)


def test_empty_dataset():
    proj = fit_projection(np.empty((0, 8), dtype=np.float32), [])
    assert isinstance(proj, Projection)
    assert proj.coords.shape == (0, 2)
    assert proj.method == "trivial"
    assert proj.ids == []
    assert proj.bounds == (0.0, 0.0, 0.0, 0.0)
    assert proj.projection_id  # minted regardless


def test_single_point_is_trivial_at_origin():
    proj = fit_projection(_matrix(1, 8), [5])
    assert proj.coords.shape == (1, 2)
    assert proj.method == "trivial"
    assert proj.ids == [5]
    np.testing.assert_array_equal(proj.coords, np.zeros((1, 2), dtype=np.float32))


def test_two_points_trivial():
    proj = fit_projection(_matrix(2, 8), [1, 2])
    assert proj.coords.shape == (2, 2)
    assert proj.method == "trivial"


def test_small_n_uses_pca_fallback():
    proj = fit_projection(_matrix(6, 8, seed=3), [10, 11, 12, 13, 14, 15], min_n_for_umap=10)
    assert proj.method == "pca"
    assert proj.coords.shape == (6, 2)
    assert np.isfinite(proj.coords).all()
    # PCA is deterministic: a second fit on the same matrix gives the same layout.
    proj2 = fit_projection(_matrix(6, 8, seed=3), [10, 11, 12, 13, 14, 15], min_n_for_umap=10)
    np.testing.assert_allclose(proj.coords, proj2.coords, atol=1e-5)


def test_scalar_embeddings_fall_back_to_trivial():
    # d < 2 can't support PCA-2; trivial layout instead of crashing.
    proj = fit_projection(_matrix(20, 1), list(range(20)))
    assert proj.method == "trivial"
    assert proj.coords.shape == (20, 2)


def test_ids_length_mismatch_raises():
    with pytest.raises(ValueError):
        fit_projection(_matrix(5, 8), [1, 2, 3])


def test_accepts_read_only_matrix():
    """S1's embedding-matrix sidecar (docs/plans/scalability.md) hands
    ``fit_projection`` a read-only mmap array; it must be copied internally
    rather than crashing or silently trying to write through it."""
    matrix = _matrix(6, 8, seed=3)
    matrix.setflags(write=False)
    proj = fit_projection(matrix, [10, 11, 12, 13, 14, 15], min_n_for_umap=10)
    assert proj.method == "pca"
    assert np.isfinite(proj.coords).all()


def test_umap_fit_shape_and_metadata():
    # A real (seeded, reproducible) UMAP fit on a small synthetic set.
    n, d = 60, 12
    proj = fit_projection(_matrix(n, d, seed=11), list(range(n)), n_neighbors=10, random_state=7)
    assert proj.method == "umap"
    assert proj.coords.shape == (n, 2)
    assert proj.coords.dtype == np.float32
    assert np.isfinite(proj.coords).all()
    assert len(proj.ids) == n
    xmin, ymin, xmax, ymax = proj.bounds
    assert xmax >= xmin and ymax >= ymin


def test_n_neighbors_clamped_below_n():
    # n_neighbors larger than N-1 must not blow up: it's clamped.
    n, d = 15, 8
    proj = fit_projection(_matrix(n, d, seed=2), list(range(n)), n_neighbors=100, random_state=1)
    assert proj.method == "umap"
    assert proj.coords.shape == (n, 2)


def _clustered_matrix(per: int = 40, d: int = 12, seed: int = 0) -> np.ndarray:
    """Three well-separated high-dim Gaussian clusters so UMAP yields distinct
    islands and compaction has oceans to close."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((3, d)).astype(np.float32) * 12.0
    return np.concatenate([c + rng.standard_normal((per, d)).astype(np.float32) for c in centres])


def test_compaction_moves_clusters_together():
    mat = _clustered_matrix(seed=5)
    ids = list(range(mat.shape[0]))
    packed = fit_projection(mat, ids, n_neighbors=10, random_state=3, compact=True)
    loose = fit_projection(mat, ids, n_neighbors=10, random_state=3, compact=False)
    assert packed.method == "umap" and loose.method == "umap"
    assert packed.coords.shape == loose.coords.shape

    # Compaction must actually change the layout (close the oceans): the packed
    # bbox is no larger than the raw UMAP bbox.
    def _area(c):
        span = c.max(axis=0) - c.min(axis=0)
        return float(span[0] * span[1])

    assert not np.allclose(packed.coords, loose.coords)
    assert _area(packed.coords) <= _area(loose.coords) + 1e-3


def test_compaction_defaults_to_the_shipped_default():
    """``fit_projection``'s own default is ``PROJECTION_COMPACT_DEFAULT``.

    The signature used to hardcode ``True`` while the app shipped ``False``, so
    a caller that passed nothing (the ingest-time pre-build) got a layout
    nobody configured — see issue #3056.
    """
    mat = _clustered_matrix(seed=5)
    ids = list(range(mat.shape[0]))
    implicit = fit_projection(mat, ids, n_neighbors=10, random_state=3)
    explicit = fit_projection(mat, ids, n_neighbors=10, random_state=3, compact=PROJECTION_COMPACT_DEFAULT)
    assert implicit.compact is PROJECTION_COMPACT_DEFAULT
    assert np.allclose(implicit.coords, explicit.coords)


def test_compaction_preserves_finiteness_and_dtype():
    mat = _clustered_matrix(seed=6)
    proj = fit_projection(mat, list(range(mat.shape[0])), n_neighbors=10, random_state=2, compact=True)
    assert proj.coords.dtype == np.float32
    assert np.isfinite(proj.coords).all()


@pytest.mark.parametrize(("level", "room"), [("fully", 1.0), ("mostly", 1.4)])
def test_compress_snaps_the_umap_layout_onto_a_grid(level, room):
    """``compress`` puts every item in its own cell of a grid of *grid_shape* bins."""
    mat = _clustered_matrix(seed=5)
    ids = list(range(mat.shape[0]))
    proj = fit_projection(mat, ids, n_neighbors=10, random_state=3, compress=level, grid_shape="square")
    assert proj.method == "umap"
    assert proj.grid == "square"
    assert proj.grid_room == room
    assert proj.coords.dtype == np.float32
    np.testing.assert_allclose(proj.coords - np.floor(proj.coords), 0.5)
    assert len(np.unique(np.floor(proj.coords), axis=0)) == len(ids)


def test_mostly_leaves_room_that_fully_fills():
    """``"mostly"`` spreads the same items over a bigger grid than ``"fully"``."""
    mat = _clustered_matrix(seed=5)
    ids = list(range(mat.shape[0]))
    kw = {"n_neighbors": 10, "random_state": 3, "grid_shape": "square"}
    area = {
        level: float(np.prod(np.ptp(fit_projection(mat, ids, compress=level, **kw).coords, axis=0) + 1))
        for level in ("fully", "mostly")
    }
    assert area["fully"] < len(ids) * 1.2
    assert area["mostly"] > len(ids) * 1.25


def test_compress_defaults_to_the_shipped_default():
    """A caller that passes nothing gets ``PROJECTION_COMPRESS_DEFAULT`` (off)."""
    mat = _clustered_matrix(seed=5)
    proj = fit_projection(mat, list(range(mat.shape[0])), n_neighbors=10, random_state=3)
    assert PROJECTION_COMPRESS_DEFAULT == "off"
    assert proj.grid is None
    assert proj.grid_room is None


def test_unknown_compress_level_fails_before_the_fit():
    """A misspelt level raises at once, rather than after a long UMAP fit."""
    with pytest.raises(ValueError, match="compress level"):
        fit_projection(_clustered_matrix(seed=5), list(range(120)), compress="full")


def test_progress_callback_invoked():
    seen: list[tuple[str, str, int, int]] = []
    fit_projection(
        _matrix(6, 8),
        list(range(6)),
        min_n_for_umap=10,
        on_progress=lambda s, m, c, t: seen.append((s, m, c, t)),
    )
    assert seen  # at least one milestone reported
    assert all(evt[0] == "projecting" for evt in seen)


def test_umap_fit_emits_elapsed_heartbeats(monkeypatch):
    """While the (blocking) UMAP fit runs, fit_projection ticks elapsed-seconds
    heartbeats so the browse view never shows dead airtime.

    Synchronization is event-based (not sleep-based): a fake reducer blocks
    until the test has observed at least one heartbeat, then releases.
    """
    import umap

    release = threading.Event()  # lets the fake fit finish
    saw_heartbeat = threading.Event()

    class _FakeReducer:
        def __init__(self, **_kwargs):
            pass

        def fit_transform(self, mat):
            release.wait(timeout=5)
            return np.zeros((mat.shape[0], 2), dtype=np.float32)

    monkeypatch.setattr(umap, "UMAP", _FakeReducer)
    monkeypatch.setattr(up, "_HEARTBEAT_SECONDS", 0.02)

    seen: list[tuple[str, str, int, int]] = []

    def _on_progress(status, message, current, total):
        seen.append((status, message, current, total))
        if "elapsed" in message:
            saw_heartbeat.set()

    n, d = 12, 8
    result: list[Projection] = []

    def _run():
        result.append(fit_projection(_matrix(n, d), list(range(n)), on_progress=_on_progress))

    worker = threading.Thread(target=_run, name="fit-under-test")
    worker.start()
    try:
        assert saw_heartbeat.wait(timeout=5), "expected at least one elapsed heartbeat"
    finally:
        release.set()
    worker.join(timeout=5)
    assert not worker.is_alive()

    proj = result[0]
    assert proj.method == "umap"
    assert proj.coords.shape == (n, 2)
    # Heartbeats are indeterminate (total == 0) so the frontend bar animates
    # instead of freezing at 0/N for the whole fit.
    heartbeats = [evt for evt in seen if "elapsed" in evt[1]]
    assert heartbeats
    assert all(total == 0 for *_rest, total in heartbeats)


def test_umap_fit_stamps_params():
    """A UMAP fit records the knobs it used on the returned projection."""
    proj = fit_projection(
        _matrix(30, 16, seed=5), list(range(30)), n_neighbors=12, min_dist=0.3, random_state=1, compact=True
    )
    assert proj.method == "umap"
    assert proj.n_neighbors == 12
    assert proj.min_dist == 0.3
    # Compaction is stamped too, or a layout packed under an old default is
    # indistinguishable from one fit under the current one (issue #3056).
    assert proj.compact is True
    # ...and so is the seed, so a harness that asks for a seeded map can tell
    # a layout fit under its seed from one fit under any other (issue #4296).
    assert proj.random_state == 1
    # Left where UMAP put it: no grid.
    assert proj.grid is None
    assert proj.grid_room is None


def test_pca_fallback_leaves_params_none():
    """The small-N PCA fallback ignores the knobs, so it stamps none of them."""
    proj = fit_projection(_matrix(6, 8, seed=3), list(range(6)), min_n_for_umap=10, compact=True, compress="fully")
    assert proj.method == "pca"
    assert proj.n_neighbors is None
    assert proj.min_dist is None
    assert proj.compact is None
    assert proj.random_state is None
    assert proj.grid is None
    assert proj.grid_room is None


def test_remove_ids_preserves_stamped_params():
    """Culling ids keeps the layout's stamped UMAP knobs (no re-fit)."""
    from vtscore.projection.umap_projection import remove_ids

    coords = _matrix(5, 2, seed=1)
    proj = Projection("pid", [0, 1, 2, 3, 4], coords, "umap", 20, 0.2, False, 9, "hex", 1.4)
    culled = remove_ids(proj, [1, 3])
    assert culled.n_neighbors == 20
    assert culled.min_dist == 0.2
    assert culled.compact is False
    assert culled.random_state == 9
    assert culled.grid == "hex"
    assert culled.grid_room == 1.4
    assert culled.ids == [0, 2, 4]
