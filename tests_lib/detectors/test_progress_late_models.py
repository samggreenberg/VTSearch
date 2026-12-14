"""A learned sort that lands after its step was built still gives that step its model (#5773).

The ``/api/labeling-status`` worker builds a step as soon as its vote is in the
history and looks the step's model up then; the learned sort that vote set off
is a background job, and the 2 s poll does not wait for it.  A sort that
outlived the poll - a big labelset, or a detector carried over from another
dataset - parked its model after the step was built, and nothing looked again.
Every step stayed modelless, so Smart and Stable never had a point and
Autopilot never left Refine Boundary.
"""

from __future__ import annotations

import numpy as np

import vtscore.detectors.labeling_progress as lp
from vtscore.embedding.media_vectors import EMBEDDINGS_KEY
from vtscore.state.core import DetectorContext, set_thread_detector_context


def _clips(n: int = 120, dim: int = 8, seed: int = 0) -> dict[int, dict]:
    rng = np.random.default_rng(seed)
    return {
        cid: {EMBEDDINGS_KEY: {"test": rng.standard_normal(dim).astype(np.float32)}, "embedder": "test"}
        for cid in range(n)
    }


def _linear_model(seed: int, dim: int = 8):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(dim, 1))


def _history(n_votes: int) -> list[tuple[int, str, float]]:
    return [(k, "good" if k % 2 == 0 else "bad", float(k)) for k in range(n_votes)]


def _votes_after(history, t: int) -> tuple[dict[int, None], dict[int, None]]:
    """The votes after event *t*: what the sort that event set off trains on, and keys its model by."""
    good: dict[int, None] = {}
    bad: dict[int, None] = {}
    for mid, label, _ in history[: t + 1]:
        (good if label == "good" else bad)[mid] = None
    return good, bad


def _activate() -> None:
    set_thread_detector_context(DetectorContext("det_5773"))
    lp.clear_progress_cache()


def _poll(clips, history) -> None:
    """Advance the cache over *history*, as the status worker does on a poll."""
    lp.calculate_prediction_stability_over_time(clips, history)


def _sort(history, t: int) -> None:
    lp.inject_live_model(*_votes_after(history, t), _linear_model(t), 0.5)


def _model_steps() -> list[int]:
    with lp._progress_lock:
        return lp._model_step_indices(lp._active_cache())


def _session(clips, history, *, poll_first: bool) -> list[dict]:
    """One vote at a time, each followed by its sort; *poll_first* builds the step before the sort lands."""
    _activate()
    for t in range(len(history)):
        if poll_first:
            _poll(clips, history[: t + 1])
            _sort(history, t)
        else:
            _sort(history, t)
            _poll(clips, history[: t + 1])
    return lp.calculate_prediction_stability_over_time(clips, history)


class TestASortThatLandsLate:
    def test_its_step_gets_the_model(self):
        clips, history = _clips(), _history(8)
        _session(clips, history, poll_first=True)
        good, bad = _votes_after(history, len(history) - 1)

        smart = lp.calculate_fbeta_over_time(clips, history, good, bad)

        assert [p["time_index"] for p in smart] == list(range(8))

    def test_stable_comes_out_as_if_it_had_landed_in_time(self):
        """Only modelless steps are replayed, so the baseline each model is compared against is unchanged."""
        clips, history = _clips(), _history(8)

        late = _session(clips, history, poll_first=True)
        in_time = _session(clips, history, poll_first=False)

        assert len(late) == 7
        assert late == in_time

    def test_the_cache_reads_as_behind_until_the_step_is_replayed(self):
        """The status route computes inline only on a fresh cache, so a late model must send it to the worker."""
        clips, history = _clips(), _history(3)
        _activate()
        _poll(clips, history)
        assert lp.is_status_cache_fresh(history)

        _sort(history, 2)

        assert not lp.is_status_cache_fresh(history)
        _poll(clips, history)
        assert lp.is_status_cache_fresh(history)
        assert _model_steps() == [2]

    def test_a_sort_coalesced_over_several_votes_fills_only_its_own_step(self):
        """Votes outrun the sorts: the two that ran were keyed by the votes after events 1 and 4."""
        clips, history = _clips(), _history(6)
        _activate()
        _poll(clips, history)

        _sort(history, 1)
        _poll(clips, history)
        _sort(history, 4)
        _poll(clips, history)

        assert _model_steps() == [1, 4]
        stable = lp.calculate_prediction_stability_over_time(clips, history)
        assert [e["time_index"] for e in stable] == [4]

    def test_the_coverage_replay_matches_a_cache_that_never_rewound(self):
        clips, history = _clips(), _history(6)
        _session(clips, history, poll_first=True)
        late = lp.calculate_diversity_level_over_time(clips, history)

        _session(clips, history, poll_first=False)

        assert late == lp.calculate_diversity_level_over_time(clips, history)


class TestAGapBehindAModel:
    def test_stays_a_gap(self):
        """A model for a step that a later model has already been compared past is not replayed."""
        clips, history = _clips(), _history(4)
        _activate()
        _poll(clips, history)
        _sort(history, 3)
        _poll(clips, history)
        with lp._progress_lock:
            before = list(lp._active_cache().steps)

        _sort(history, 1)

        assert lp.is_status_cache_fresh(history)
        with lp._progress_lock:
            assert lp._active_cache().steps == before
        assert _model_steps() == [3]
