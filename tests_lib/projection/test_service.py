"""The Browse layout lifecycle, driven directly (``vtscore.projection.service``).

Every case here used to need a Flask test client: the build/re-bin/reset/
subset state machine lived inside ``vtsearch/routes/projection.py`` and could
only be reached through an HTTP request.  It is library code now, so these
exercise it as what it is — functions over an explicit ``DatasetContext``.

The UMAP fit is faked throughout (a seeded random layout): what is under test
is *which* of the four sources answers a build and what it leaves on the
context, not the arrangement itself.
"""

from __future__ import annotations

import threading
import time
import uuid
from unittest.mock import patch

import numpy as np
import pytest

from vtscore.concurrency import progress as progress_mod
from vtscore.concurrency.async_jobs import AsyncJob, projection_jobs
from vtscore.projection import Projection, build_pyramid
from vtscore.projection import service as svc
from vtscore.state.core import DatasetContext, register_context


def _fake_fit(matrix, ids, **kwargs):
    """Cheap stand-in for UMAP: a seeded random 2-D layout with a fresh id."""
    rng = np.random.default_rng(len(ids))
    coords = rng.standard_normal((len(ids), 2)).astype(np.float32)
    return Projection(uuid.uuid4().hex, list(ids), coords, "fake")


def _faked_fit():
    return patch("vtscore.projection.fit_projection", side_effect=_fake_fit)


def _ctx(name: str = "svc", n: int = 6, media_type: str = "text") -> DatasetContext:
    """A loaded dataset of *n* embedded medias.

    Registered, because a projection job whose dataset is not loaded fails
    without running (#4976).
    """
    ctx = DatasetContext(name)
    rng = np.random.default_rng(0)
    for cid in range(1, n + 1):
        ctx.medias[cid] = {
            "id": cid,
            "media_type": media_type,
            "embedder": "clap",
            "embeddings": {"clap": rng.standard_normal(8).astype(np.float32)},
        }
    register_context(ctx)
    return ctx


def _layout(ctx: DatasetContext, bin_shape: str = "hex", pid: str = "pid"):
    """A projection + pyramid over *ctx*'s ids, built without any fit."""
    ids = sorted(ctx.medias.keys())
    rng = np.random.default_rng(1)
    coords = rng.standard_normal((len(ids), 2)).astype(np.float32)
    proj = Projection(pid, ids, coords, "fake")
    return proj, build_pyramid(proj, bin_shape=bin_shape, n_levels=2)


def _await_build(timeout: float = 30.0) -> None:
    """Block until the projection runner is idle."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = projection_jobs.current()
        if job is None:
            return
        if job.status in ("running", "pending"):
            job.done_event.wait(timeout=0.05)
            continue
        return
    raise TimeoutError("projection job did not finish")


class TestShapeFor:
    """The bin shape is read off the dataset, never off a request."""

    def test_text_tiles_as_hexes_and_audio_as_squares(self):
        assert svc.shape_for(_ctx(media_type="text")) == "hex"
        # Audio has a browsable waveform thumbnail, so it packs as squares.
        assert svc.shape_for(_ctx(media_type="audio")) == "square"

    def test_empty_dataset_falls_back_to_hex(self):
        assert svc.media_type_for(DatasetContext("empty")) == ""
        assert svc.shape_for(DatasetContext("empty")) == "hex"

    def test_a_media_without_a_declared_type_reads_as_audio(self):
        """Which is what the ingest pre-build must agree with.

        The stage used to read a bare ``.get("media_type")`` (``None`` → hex)
        while the serve path defaulted to audio (→ square), so such a dataset
        was pre-built under a shape the serve path would never ask for.
        """
        ctx = DatasetContext("untyped")
        ctx.medias[1] = {"id": 1}
        assert svc.media_type_for(ctx) == "audio"


class TestBuildLayoutShortCircuits:
    def test_a_cached_pyramid_answers_without_a_fit(self):
        ctx = _ctx()
        proj, pyr = _layout(ctx)
        svc.install_layout(ctx, proj, pyr)

        with _faked_fit() as fit:
            assert svc.build_layout(ctx) == {"status": "ready", "projection_id": "pid"}
        fit.assert_not_called()

    def test_an_empty_dataset_has_nothing_to_project(self):
        with pytest.raises(svc.NothingToProject, match="Dataset is empty"):
            svc.build_layout(DatasetContext("empty"))

    def test_a_dataset_without_embeddings_has_nothing_to_project(self):
        ctx = DatasetContext("no-vectors")
        ctx.medias[1] = {"id": 1, "media_type": "text"}
        with pytest.raises(ValueError):
            svc.build_layout(ctx)

    def test_nothing_to_project_is_a_value_error(self):
        """So one ``except ValueError`` at the HTTP edge covers both it and the
        embedding-matrix builder's own signal."""
        assert issubclass(svc.NothingToProject, ValueError)


class TestBuildLayoutFits:
    def test_first_build_starts_a_job_and_installs_the_result(self):
        ctx = _ctx("svc-first")
        with _faked_fit():
            started = svc.build_layout(ctx)
            assert started["status"] == "building"
            assert ctx._full_job_id == started["job_id"]
            _await_build()

        assert ctx._projection is not None
        assert ctx._pyramids.get("hex") is not None
        assert svc.layout_meta(ctx, "hex", subset=False)["status"] == "ready"

    def test_the_fit_runs_under_the_configured_seed(self, monkeypatch):
        """``VTSEARCH_PROJECTION_SEED`` reaches the fit, full and subset alike (#4296)."""
        monkeypatch.setattr("vtscore.projection.params.PROJECTION_SEED", 7)
        ctx = _ctx("svc-seed")
        with _faked_fit() as fit:
            svc.build_layout(ctx)
            _await_build()
            svc.build_layout(ctx, ids=[1, 2, 3])
            _await_build()
        assert [c.kwargs["random_state"] for c in fit.call_args_list] == [7, 7]

    def test_the_other_shape_re_bins_the_frozen_layout_without_re_fitting(self):
        """The hex/square toggle costs a re-bin, never a second UMAP fit."""
        ctx = _ctx("svc-rebin")
        proj, pyr = _layout(ctx, "hex")
        svc.install_layout(ctx, proj, pyr)

        with _faked_fit() as fit:
            ready = svc.rebin_from_existing_layout(ctx, sorted(ctx.medias), "square")
        fit.assert_not_called()
        assert ready == {"status": "ready", "projection_id": "pid"}
        # Same coordinates, both binnings cached side by side.
        assert ctx._pyramids["square"].projection_id == "pid"
        assert ctx._pyramids["hex"] is pyr

    def test_a_stale_id_set_is_not_re_binned(self):
        """A layout fit over different items can't be re-tiled for these ones."""
        ctx = _ctx("svc-stale")
        proj, pyr = _layout(ctx, "hex")
        svc.install_layout(ctx, proj, pyr)
        assert svc.rebin_from_existing_layout(ctx, [*sorted(ctx.medias), 999], "square") is None

    def test_force_drops_the_frozen_layout_and_re_fits(self):
        ctx = _ctx("svc-force")
        proj, pyr = _layout(ctx, "hex")
        svc.install_layout(ctx, proj, pyr)

        with _faked_fit() as fit:
            assert svc.build_layout(ctx, force=True)["status"] == "building"
            _await_build()
        assert fit.call_count == 1
        assert ctx._projection.projection_id != "pid"

    def test_reset_drops_the_layout_its_pyramids_and_its_signs(self):
        ctx = _ctx("svc-reset")
        proj, pyr = _layout(ctx, "hex")
        svc.install_layout(ctx, proj, pyr)
        ctx._region_labels = object()
        ctx._full_job_id = "stale-job"

        svc.reset_full_projection(ctx)

        assert ctx._projection is None
        assert ctx._pyramids == {}
        assert ctx._region_labels is None
        assert ctx._full_job_id is None

    def test_reset_leaves_the_subset_layout_standing(self):
        """It is an independent fit the user may still be browsing."""
        ctx = _ctx("svc-reset-subset")
        proj, pyr = _layout(ctx, "hex")
        svc.install_layout(ctx, proj, pyr, subset=True)

        svc.reset_full_projection(ctx)
        assert ctx._subset_projection is proj
        assert ctx._subset_pyramids["hex"] is pyr


class TestNamingPhase:
    """The build's third phase (naming regions) runs only where something can letter (#5741).

    Images have their signposts switched off, so a build over them walks two
    phases and reports two steps, instead of announcing a naming step that
    does nothing.  Driven as a subset fit so nothing is persisted.
    """

    @staticmethod
    def _fit(ctx: DatasetContext) -> tuple[list[int], list]:
        phases: list[int] = []
        ids = sorted(ctx.medias)
        matrix = np.stack([ctx.medias[i]["embeddings"]["clap"] for i in ids])
        with _faked_fit(), patch.object(svc, "prep_signposts_best_effort") as prep:
            svc.fit_and_install_layout(
                ctx, ids, matrix, "square", subset=True, on_phase=lambda step, _msg: phases.append(step)
            )
        return phases, prep.call_args_list

    def test_an_image_build_skips_naming_regions(self):
        phases, prep_calls = self._fit(_ctx("svc-phase-image", media_type="image"))
        assert phases == [1, 2]
        assert prep_calls == []

    def test_an_audio_build_still_names_its_regions(self):
        phases, prep_calls = self._fit(_ctx("svc-phase-audio", media_type="audio"))
        assert phases == [1, 2, 3]
        assert len(prep_calls) == 1

    def test_the_step_count_matches_the_phases_walked(self):
        assert svc._build_steps(_ctx("svc-steps-image", media_type="image")) == svc.BUILD_STEPS - 1
        assert svc._build_steps(_ctx("svc-steps-audio", media_type="audio")) == svc.BUILD_STEPS
        assert svc._build_steps(_ctx("svc-steps-text", media_type="text")) == svc.BUILD_STEPS

    def test_an_image_build_job_reports_two_steps(self, monkeypatch):
        seen: list[tuple[int, int]] = []
        real_set_phase = AsyncJob.set_phase

        def _record(job, step, total_steps, message=""):
            seen.append((step, total_steps))
            real_set_phase(job, step, total_steps, message)

        monkeypatch.setattr(AsyncJob, "set_phase", _record)
        ctx = _ctx("svc-job-image", media_type="image")
        with _faked_fit():
            svc.build_layout(ctx)
            _await_build()
        assert seen == [(1, 2), (2, 2)]
        assert ctx._pyramids.get("square") is not None


class TestSubsetLayout:
    def test_an_empty_selection_has_nothing_to_project(self):
        with pytest.raises(svc.NothingToProject, match="No items selected"):
            svc.build_layout(_ctx(), ids=[])

    def test_a_selection_against_an_empty_dataset_has_nothing_to_project(self):
        with pytest.raises(svc.NothingToProject, match="Dataset is empty"):
            svc.build_layout(DatasetContext("empty"), ids=[1, 2])

    def test_the_subset_fit_lands_in_the_subset_slots_only(self):
        ctx = _ctx("svc-sub")
        with _faked_fit():
            assert svc.build_layout(ctx, ids=[1, 2, 3])["status"] == "building"
            _await_build()

        assert ctx._subset_projection is not None
        assert sorted(ctx._subset_projection.ids) == [1, 2, 3]
        assert ctx._subset_pyramids.get("hex") is not None
        # The full-dataset layout is untouched by a subset browse.
        assert ctx._projection is None
        assert ctx._pyramids == {}

    def test_the_same_subset_re_bins_instead_of_re_fitting(self):
        ctx = _ctx("svc-sub-same")
        proj, pyr = _layout(ctx, "hex", pid="sub-pid")
        ctx._subset_projection = proj
        ctx._subset_pyramids = {"hex": pyr}
        ctx._subset_ids = list(proj.ids)

        with _faked_fit() as fit:
            same = svc.build_layout(ctx, ids=list(reversed(proj.ids)))
            other = svc.build_subset_layout(ctx, list(proj.ids), "square")
        fit.assert_not_called()
        assert same == {"status": "ready", "projection_id": "sub-pid"}
        assert other == {"status": "ready", "projection_id": "sub-pid"}

    def test_a_different_subset_drops_the_stale_layout_before_fitting(self):
        ctx = _ctx("svc-sub-diff")
        proj, pyr = _layout(ctx, "hex", pid="sub-pid")
        ctx._subset_projection = proj
        ctx._subset_pyramids = {"hex": pyr}
        ctx._subset_ids = list(proj.ids)
        ctx._subset_content_version = 4
        ctx._subset_region_labels = object()

        with _faked_fit():
            assert svc.build_layout(ctx, ids=[1, 2])["status"] == "building"
            # The old layout is gone the moment the new fit is dispatched — the
            # tile token resets and the signs anchored in it are dropped.
            assert ctx._subset_content_version == 0
            assert ctx._subset_region_labels is None
            _await_build()

        assert sorted(ctx._subset_projection.ids) == [1, 2]


class TestPrepSubsetLayout:
    """The speculative subset build behind the Find Results dialog (#4683).

    It must leave exactly the layout Browse's own build asks for, and it must
    never start a fit on a server with other work in flight.
    """

    @staticmethod
    def _busy():
        """Make the server busy the way a dataset load does."""
        return progress_mod.loading_tasks.create_task("busy-load", "Loading")

    @staticmethod
    def _held_fit(release, started):
        """A fake fit that blocks until *release*, so a build stays in flight."""

        def fit(matrix, ids, **kwargs):
            started.set()
            assert release.wait(timeout=10)
            return _fake_fit(matrix, ids, **kwargs)

        return patch("vtscore.projection.fit_projection", side_effect=fit)

    def test_an_idle_server_starts_the_fit_browse_would(self):
        ctx = _ctx("svc-prep")
        with _faked_fit() as fit:
            answer = svc.prep_subset_layout(ctx, [3, 1, 2, 1])
            assert answer["status"] == "building"
            _await_build()
            # Browse's own build then finds the map ready: no second fit.
            assert svc.build_layout(ctx, ids=[1, 2, 3])["status"] == "ready"
        assert fit.call_count == 1
        assert sorted(ctx._subset_projection.ids) == [1, 2, 3]

    def test_a_busy_server_starts_nothing_and_leaves_the_current_subset_standing(self):
        ctx = _ctx("svc-prep-busy")
        proj, pyr = _layout(ctx, "hex", pid="being-browsed")
        svc.install_layout(ctx, proj, pyr, subset=True)
        ctx._subset_ids = list(proj.ids)
        self._busy()

        with _faked_fit() as fit:
            answer = svc.prep_subset_layout(ctx, [1, 2])
        fit.assert_not_called()
        assert answer == {"status": "busy", "reason": "a dataset task is running"}
        assert ctx._subset_projection is proj
        assert ctx._subset_ids == list(proj.ids)

    def test_a_layout_already_built_for_the_ids_is_ready_however_busy(self):
        ctx = _ctx("svc-prep-built")
        proj, pyr = _layout(ctx, "hex", pid="sub-pid")
        svc.install_layout(ctx, proj, pyr, subset=True)
        ctx._subset_ids = list(proj.ids)
        self._busy()

        with _faked_fit() as fit:
            answer = svc.prep_subset_layout(ctx, list(reversed(proj.ids)))
        fit.assert_not_called()
        assert answer == {"status": "ready", "projection_id": "sub-pid"}

    def test_browse_attaches_to_the_fit_the_prep_started(self):
        ctx = _ctx("svc-prep-attach")
        release, started = threading.Event(), threading.Event()
        with self._held_fit(release, started) as fit:
            first = svc.prep_subset_layout(ctx, [1, 2, 3])
            assert started.wait(timeout=10)
            # The fit in flight makes the server busy, but it is *this* fit:
            # asking again, or pressing Browse, joins it rather than queueing.
            again = svc.prep_subset_layout(ctx, [1, 2, 3])
            browse = svc.build_layout(ctx, ids=[1, 2, 3])
            release.set()
            _await_build()
        assert first["status"] == again["status"] == browse["status"] == "building"
        assert first["job_id"] == again["job_id"] == browse["job_id"]
        assert fit.call_count == 1

    def test_another_subsets_fit_in_flight_is_busy(self):
        ctx = _ctx("svc-prep-other")
        release, started = threading.Event(), threading.Event()
        with self._held_fit(release, started) as fit:
            svc.build_layout(ctx, ids=[4, 5, 6])
            assert started.wait(timeout=10)
            answer = svc.prep_subset_layout(ctx, [1, 2, 3])
            release.set()
            _await_build()
        assert answer == {"status": "busy", "reason": "a projection job is running"}
        assert fit.call_count == 1
        assert ctx._subset_ids == [4, 5, 6]

    def test_nothing_to_lay_out_is_refused_as_the_build_would(self):
        with pytest.raises(svc.NothingToProject, match="No items selected"):
            svc.prep_subset_layout(_ctx(), [])
        self._busy()
        with pytest.raises(svc.NothingToProject):
            svc.prep_subset_layout(_ctx(), [404])


class TestRemoveFromSubset:
    def _built_subset(self, ctx, shapes=("hex",)):
        ids = sorted(ctx.medias.keys())
        rng = np.random.default_rng(2)
        coords = rng.standard_normal((len(ids), 2)).astype(np.float32)
        proj = Projection("cull-pid", ids, coords, "fake")
        ctx._subset_projection = proj
        ctx._subset_ids = list(ids)
        ctx._subset_pyramids = {s: build_pyramid(proj, bin_shape=s, n_levels=2) for s in shapes}
        return proj

    def test_the_cull_preserves_layout_identity_and_busts_the_tile_cache(self):
        ctx = _ctx("svc-cull")
        self._built_subset(ctx)

        svc.remove_subset_ids(ctx, [1, 2])

        assert ctx._subset_ids == [3, 4, 5, 6]
        # Same layout — the canvas keeps its viewport — but a new tile token.
        assert ctx._subset_pyramids["hex"].projection_id == "cull-pid"
        assert ctx._subset_content_version == 1
        assert svc.layout_meta(ctx, "hex", subset=True)["content_version"] == 1

    def test_every_built_shape_is_re_binned(self):
        ctx = _ctx("svc-cull-shapes")
        self._built_subset(ctx, shapes=("hex", "square"))
        svc.remove_subset_ids(ctx, [1])
        for shape, pyr in ctx._subset_pyramids.items():
            assert pyr.bin_shape == shape
            assert pyr.point_count == 5

    def test_the_bounds_shrink_to_the_survivors(self):
        """So the canvas re-frames to what is left instead of keeping dead space."""
        ctx = _ctx("svc-cull-bounds")
        self._built_subset(ctx)
        svc.remove_subset_ids(ctx, [1, 2, 3])
        assert ctx._subset_pyramids["hex"].bounds == ctx._subset_projection.bounds

    def test_a_cull_without_a_subset_is_a_refusal(self):
        with pytest.raises(svc.NothingToProject, match="build it first"):
            svc.remove_subset_ids(_ctx("svc-cull-none"), [1])


class TestLayoutMeta:
    def test_idle_without_a_layout_or_a_job(self):
        ctx = _ctx("svc-meta-idle")
        assert svc.layout_meta(ctx, "hex", subset=False) == {"status": "idle"}
        assert svc.layout_meta(ctx, "hex", subset=True) == {"status": "idle"}

    def test_ready_reports_the_shape_the_media_type_resolved_to(self):
        ctx = _ctx("svc-meta-ready", media_type="audio")
        proj, pyr = _layout(ctx, "square")
        svc.install_layout(ctx, proj, pyr)

        meta = svc.layout_meta(ctx, "square", subset=False)
        assert meta["status"] == "ready"
        assert meta["bin_shape"] == "square"
        assert meta["media_type"] == "audio"
        assert meta["method"] == "fake"
        # Full-dataset layouts are never edited in place.
        assert meta["content_version"] == 0

    def test_an_errored_job_is_reported_rather_than_read_as_idle(self):
        ctx = _ctx("svc-meta-err")

        def _boom(job):
            raise RuntimeError("umap exploded")

        job = projection_jobs.start(("svc-meta-err", "hex"), _boom, dataset_id=ctx.dataset_id)
        ctx._full_job_id = job.job_id
        job.done_event.wait(timeout=10)

        meta = svc.layout_meta(ctx, "hex", subset=False)
        assert meta["status"] == "error"
        assert "umap exploded" in meta["error"]

    def test_a_job_id_pointing_at_nothing_reads_as_idle(self):
        """The runner is app-wide and its history is bounded, so a stale id is
        expected rather than exceptional."""
        ctx = _ctx("svc-meta-stale")
        ctx._full_job_id = "no-such-job"
        assert svc.layout_meta(ctx, "hex", subset=False) == {"status": "idle"}


class TestBuildProgress:
    """The build payload is a read of the job's tracker, not a second derivation.

    Every field here — including the ``overall`` pair this used to stitch by
    hand — is computed once inside
    :class:`~vtscore.concurrency.progress.ProgressTracker`, so the payload
    builder cannot drift from the bar the dataset loads draw.
    """

    @staticmethod
    def _job(step, total_steps, current, total, message="arranging items"):
        job = AsyncJob(job_id="j", status="running")
        if step:
            job.set_phase(step, total_steps, message)
        job.update_progress(current, total, message)
        return job

    def test_stitches_within_phase_counts_into_a_whole_job_fraction(self):
        body = svc.build_progress(self._job(2, 3, 1, 4))
        # Phase 2 of 3, a quarter of the way in: (2 - 1 + 0.25) / 3.
        assert body["overall"] == pytest.approx(1.25 / 3)
        assert body["overall_step_end"] == pytest.approx(2 / 3)
        assert (body["step"], body["total_steps"]) == (2, 3)
        assert (body["current"], body["total"]) == (1, 4)
        assert body["message"] == "arranging items"

    def test_an_uncountable_phase_parks_at_its_slice_start(self):
        """The UMAP fit reports no fraction, so the bar must not invent one."""
        body = svc.build_progress(self._job(1, 3, 0, 0))
        assert body["overall"] == pytest.approx(0.0)
        assert body["overall_step_end"] == pytest.approx(1 / 3)

    def test_a_phaseless_job_reports_no_overall(self):
        body = svc.build_progress(self._job(0, 0, 3, 10))
        assert body["overall"] is None
        assert body["overall_step_end"] is None
        assert (body["step"], body["total_steps"]) == (None, None)

    def test_eta_is_absent_until_the_build_has_run_long_enough(self):
        """An estimate from two samples milliseconds apart is noise, not signal."""
        assert svc.build_progress(self._job(2, 3, 1, 4))["eta_seconds"] is None

    def test_a_sustained_build_publishes_a_remaining_time_estimate(self, monkeypatch):
        """The estimate the tracker earns reaches the client.

        This is what the hand-rolled payload could not do: an ETA needs the
        rate history the tracker keeps across updates, which a builder that
        only sees the current counts has no way to reconstruct.
        """
        clock = {"t": 1000.0}
        monkeypatch.setattr(time, "monotonic", lambda: clock["t"])

        job = AsyncJob(job_id="j", status="running")
        job.set_phase(1, 2, "arranging items")
        clock["t"] += 60.0  # a minute of real work...
        job.update_progress(1, 4, "arranging items")  # ...bought an eighth of the job

        # An eighth in 60 s extrapolates to ~7 min left, snapped to the ladder.
        assert svc.build_progress(job)["eta_seconds"] == pytest.approx(450.0)


class TestTilePayload:
    def test_an_unbuilt_layout_has_no_tile(self):
        assert svc.tile_payload(_ctx("svc-tile-none"), "hex", 0, 0, 0, subset=False) is None

    def test_a_tile_off_the_grid_is_empty_rather_than_missing(self):
        ctx = _ctx("svc-tile-off")
        proj, pyr = _layout(ctx, "hex")
        svc.install_layout(ctx, proj, pyr)
        payload = svc.tile_payload(ctx, "hex", 0, 9999, 9999, subset=False)
        assert payload == {"level": 0, "tx": 9999, "ty": 9999, "cells": []}

    def test_cells_carry_their_member_ids(self):
        """Re-derived from the frozen layout; the pyramid stores only counts."""
        ctx = _ctx("svc-tile-members")
        proj, pyr = _layout(ctx, "hex")
        svc.install_layout(ctx, proj, pyr)

        seen: list[int] = []
        for level, tx, ty in pyr.tiles:
            payload = svc.tile_payload(ctx, "hex", level, tx, ty, subset=False)
            assert payload is not None
            if level == 0:
                for cell in payload["cells"]:
                    assert "member_ids" in cell
                    assert len(cell["member_ids"]) == cell["count"]
                    seen.extend(cell["member_ids"])
        assert sorted(seen) == sorted(ctx.medias)
