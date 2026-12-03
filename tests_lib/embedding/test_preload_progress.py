"""Tests for console progress output during embedding model preloading.

Verifies that ``preload_predicted_embedders`` prints intermediate status
messages and download progress bars to stdout so the user can see what is
happening during the (potentially long) startup phase.

Also tests ``intercept_weight_loading_progress`` which tracks tensor-level
progress during model weight loading via ``set_module_tensor_to_device``
and ``load_state_dict``.

Also tests ``load_pretrained_local_first`` which avoids network hangs by
preferring locally cached model files.
"""

import re
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

from tests_lib.helpers import wire_mock_progress_scope
from vtscore.media.load_progress import (
    _hub_metadata_preflight,
    hf_token,
    intercept_weight_loading_progress,
    load_pretrained_local_first,
    timed_progress,
)
from vtscore.embedding.loader import (
    _ANSI_RESET,
    _make_console_progress,
    initialize_models,
    predict_embedder_for_dataset,
    predict_embedder_for_entry,
    predict_embedders_to_preload,
    preload_predicted_embedders,
    smart_preload_in_background,
)


class TestMakeConsoleProgress:
    """Unit tests for the _make_console_progress wrapper."""

    def test_forwards_to_original_callback(self):
        """Every call should be forwarded to the original callback."""
        calls = []

        def original(status, message="", current=0, total=0):
            calls.append((status, message, current, total))

        cb = _make_console_progress(original)

        cb("loading", "Loading model...", 0, 0)
        cb("loading", "weights.bin", 50, 100)

        assert len(calls) == 2
        assert calls[0] == ("loading", "Loading model...", 0, 0)
        assert calls[1] == ("loading", "weights.bin", 50, 100)

    def test_prints_phase_messages(self, capsys):
        """Phase messages (total=0) should be printed on their own lines."""
        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "Loading CLAP model weights...", 0, 0)
        cb("loading", "Loading CLAP processor...", 0, 0)

        captured = capsys.readouterr()
        assert "Loading CLAP model weights..." in captured.out
        assert "Loading CLAP processor..." in captured.out

    def test_deduplicates_repeated_phase_messages(self, capsys):
        """The same phase message repeated should only be printed once."""
        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "Loading model...", 0, 0)
        cb("loading", "Loading model...", 0, 0)
        cb("loading", "Loading model...", 0, 0)

        captured = capsys.readouterr()
        assert captured.out.count("Loading model...") == 1

    def test_prints_progress_bar_for_measurable_progress(self, capsys):
        """Calls with total > 0 should render an ASCII progress bar."""
        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "model.safetensors", 50, 100)

        captured = capsys.readouterr()
        assert "model.safetensors" in captured.out
        assert "50%" in captured.out
        assert "[" in captured.out
        assert "]" in captured.out

    def test_progress_bar_completes_with_newline(self, capsys):
        """A completed bar should be terminated with a newline when flushed
        or when a different message arrives; but not auto-finalized at 100%
        (so timed_progress ticker updates can keep overwriting in place).
        """
        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "model.safetensors", 0, 100)
        cb("loading", "model.safetensors", 100, 100)
        cb.flush()

        captured = capsys.readouterr()
        assert "100%" in captured.out
        # After flush, output should end with a newline
        lines = captured.out.split("\n")
        assert len(lines) >= 2

    def test_ticker_updates_overwrite_same_line(self, capsys):
        """Successive messages sharing a base (timed_progress (Ns) suffix)
        should render on the same console line, not stack."""
        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "Importing transformers…", 2, 2)
        cb("loading", "Importing transformers… (1s)", 2, 2)
        cb("loading", "Importing transformers… (2s)", 2, 2)

        captured = capsys.readouterr()
        # No newline should have been auto-emitted between the ticker updates;
        # all three renders share one logical line, separated by \r overwrites.
        assert "\n" not in captured.out
        assert "(2s)" in captured.out

    def test_progress_bar_percentage_capped_at_100(self, capsys):
        """Overshoot (current > total) should cap at 100%."""
        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "weights", 150, 100)

        captured = capsys.readouterr()
        assert "100%" in captured.out

    def test_bars_align_across_different_labels(self, capsys):
        """Bars for labels of different lengths should start at the same column."""
        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "Importing torch…", 1, 2)
        cb("loading", "Importing transformers…", 2, 2)
        cb("loading", "Loading weights", 5, 10)
        cb.flush()

        captured = capsys.readouterr()
        # Each \r-overwrite is a separate render; the bar's open-bracket column
        # must be identical for every label so the bars line up vertically.
        renders = [seg for seg in captured.out.replace("\033[K", "").split("\r") if "[" in seg]
        cols = {seg.index("[") for seg in renders}
        assert len(cols) == 1, f"bars not aligned: columns were {cols}"

    def test_long_labels_are_truncated_to_keep_bars_aligned(self, capsys):
        """A label longer than _LABEL_WIDTH must not push its bar right: it is
        truncated with an ellipsis so every bar's open bracket stays aligned."""
        from vtscore.embedding.loader import _LABEL_WIDTH

        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "Importing torch…", 1, 2)  # short, gets padded
        # 40 chars, well over the 32-char width; must be truncated, not overflow.
        cb("loading", "Warming up CLAP General: resampling JIT…", 2, 3)
        cb.flush()

        captured = capsys.readouterr()
        renders = [seg for seg in captured.out.replace("\033[K", "").split("\r") if "[" in seg]
        cols = {seg.index("[") for seg in renders}
        assert len(cols) == 1, f"long label shifted the bar: columns were {cols}"
        # The long label was truncated with a trailing ellipsis before the bar.
        long_renders = [seg for seg in renders if "Warming up CLAP General" in seg]
        assert long_renders
        for seg in long_renders:
            label = seg[: seg.index("[")].strip()
            assert len(label) == _LABEL_WIDTH
            assert label.endswith("…")

    def test_elapsed_suffix_does_not_shift_bar(self, capsys):
        """A growing elapsed-time suffix ('1s' -> '10s') must not move the bar."""
        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "Importing torch… (1s)", 1, 2)
        cb("loading", "Importing torch… (10s)", 1, 2)
        cb("loading", "Importing torch… (100s)", 1, 2)

        captured = capsys.readouterr()
        renders = [seg for seg in captured.out.replace("\033[K", "").split("\r") if "[" in seg]
        cols = {seg.index("[") for seg in renders}
        assert len(cols) == 1, f"bar shifted while suffix grew: columns were {cols}"
        # The suffix is rendered after the percentage, not before the bar.
        for seg in renders:
            assert seg.index("s)") > seg.index("%")

    def test_bar_fill_uses_a_truecolor_gradient(self, capsys):
        """The fill is colored with a 24-bit RGB escape, not a fixed 16-color code."""
        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "model.safetensors", 30, 100)

        out = capsys.readouterr().out
        assert "\033[38;2;" in out

    def test_bar_color_is_reddest_at_zero_percent(self):
        from vtscore.embedding.loader import _bar_rgb, _RGB_RED

        assert _bar_rgb(0) == _RGB_RED

    def test_bar_color_is_yellowest_at_fifty_percent(self):
        from vtscore.embedding.loader import _bar_rgb, _RGB_YELLOW

        assert _bar_rgb(50) == _RGB_YELLOW

    def test_bar_color_is_greenest_at_hundred_percent(self):
        from vtscore.embedding.loader import _bar_rgb, _RGB_GREEN

        assert _bar_rgb(100) == _RGB_GREEN

    def test_bar_color_interpolates_continuously(self):
        """Every percentage should get a distinct shade, not a three-step palette."""
        from vtscore.embedding.loader import _bar_rgb

        rgbs = [_bar_rgb(pct) for pct in range(0, 101, 5)]
        # No two consecutive 5%-apart samples should be identical: proves the
        # color is a continuous function of percentage rather than a step function.
        assert len(set(rgbs)) == len(rgbs)

    def test_only_filled_chars_are_colored_not_empty_dots(self, capsys):
        """Only the '#' fill is colored; the '.' remainder stays default-colored."""
        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "model.safetensors", 30, 100)

        out = capsys.readouterr().out
        bar_start = out.index("[")
        bar_end = out.index("]", bar_start)
        bar_content = out[bar_start + 1 : bar_end]

        match = re.match(r"\033\[38;2;\d+;\d+;\d+m", bar_content)
        assert match
        rest = bar_content[match.end() :]
        reset_idx = rest.index(_ANSI_RESET)
        filled_part = rest[:reset_idx]
        dots_part = rest[reset_idx + len(_ANSI_RESET) :]

        assert filled_part == "#" * 9  # 30% of 30 columns
        assert dots_part == "." * 21

    def test_completed_bar_via_flush_is_greenest(self, capsys):
        """The flush-finalized bar (snap to 100%) colors its fill the greenest shade."""
        from vtscore.embedding.loader import _bar_color

        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "model.safetensors", 40, 100)
        cb.flush()

        out = capsys.readouterr().out
        # The final overwrite is the full bar colored with the 100% (greenest) shade.
        assert "[" + _bar_color(100) + "#" * 30 + _ANSI_RESET + "] 100%" in out

    def test_color_codes_do_not_shift_bar_alignment(self, capsys):
        """ANSI color codes live *inside* the brackets, so the open-bracket
        column (and thus vertical alignment) is unaffected."""
        cb = _make_console_progress(lambda *a, **kw: None)

        cb("loading", "Importing torch…", 10, 100)
        cb("loading", "Importing transformers…", 90, 100)
        cb.flush()

        out = capsys.readouterr().out
        renders = [seg for seg in out.replace("\033[K", "").split("\r") if "[" in seg]
        # The first "[" in each render is the bar's open bracket, not a code.
        cols = {seg.index("[") for seg in renders}
        assert len(cols) == 1, f"color codes shifted bars: columns were {cols}"

    def test_phase_after_progress_starts_new_line(self, capsys):
        """A phase message arriving mid-progress-bar should start a new line."""
        cb = _make_console_progress(lambda *a, **kw: None)

        # Start a progress bar (mid-way, not completed)
        cb("loading", "model.safetensors", 30, 100)
        # Now a phase message arrives
        cb("loading", "Warming up pipeline...", 0, 0)

        captured = capsys.readouterr()
        # The phase message should appear on its own line
        assert "Warming up pipeline..." in captured.out


class TestPreloadConsoleOutput:
    """Integration-style tests for console output during preload_predicted_embedders."""

    @patch("vtscore.embedding.loader.predict_embedders_to_preload", return_value=["clap"])
    @patch("vtscore.media.get_embedder")
    def test_prints_preloading_banner_and_progress(self, mock_get_embedder, _mock_predict, capsys):
        """preload_predicted_embedders should print the banner and forward progress to console."""
        mock_emb = MagicMock()
        mock_emb.name = "clap"
        mock_emb._on_progress = lambda *a, **kw: None
        wire_mock_progress_scope(mock_emb)

        def fake_load_models():
            mock_emb._on_progress("loading", "Loading CLAP model weights...", 0, 0)
            mock_emb._on_progress("loading", "model.safetensors", 50, 100)
            mock_emb._on_progress("loading", "model.safetensors", 100, 100)
            mock_emb._on_progress("loading", "Warming up CLAP: importing libs…", 1, 4)
            mock_emb._on_progress("loading", "Warming up CLAP: resampling JIT…", 2, 4)
            mock_emb._on_progress("loading", "Warming up CLAP: preprocessing…", 3, 4)
            mock_emb._on_progress("loading", "Warming up CLAP: running model…", 4, 4)

        mock_emb.load_models = fake_load_models
        mock_get_embedder.return_value = mock_emb

        result = preload_predicted_embedders()

        captured = capsys.readouterr()
        assert result == ["clap"]
        assert "Preloading clap embedder" in captured.out
        assert "Loading CLAP model weights..." in captured.out
        assert "model.safetensors" in captured.out
        assert "Warming up CLAP: importing libs…" in captured.out

    @patch("vtscore.embedding.loader.predict_embedders_to_preload", return_value=["clap"])
    @patch("vtscore.media.get_embedder")
    def test_restores_original_callback_after_load(self, mock_get_embedder, _mock_predict):
        """The original _on_progress callback should be restored after load_models."""
        original_cb = MagicMock()
        mock_emb = MagicMock()
        mock_emb.name = "clap"
        mock_emb._on_progress = original_cb
        mock_emb.load_models = MagicMock()
        mock_get_embedder.return_value = mock_emb

        preload_predicted_embedders()

        assert mock_emb._on_progress is original_cb

    @patch("vtscore.embedding.loader.predict_embedders_to_preload", return_value=["clap"])
    @patch("vtscore.media.get_embedder")
    def test_restores_callback_on_exception(self, mock_get_embedder, _mock_predict, capsys):
        """The original callback should be restored even when load_models raises."""
        original_cb = MagicMock()
        mock_emb = MagicMock()
        mock_emb.name = "clap"
        mock_emb._on_progress = original_cb
        mock_emb.load_models.side_effect = RuntimeError("boom")
        mock_get_embedder.return_value = mock_emb

        result = preload_predicted_embedders()

        assert mock_emb._on_progress is original_cb
        assert result == []
        captured = capsys.readouterr()
        assert "Warning" in captured.out

    @patch("vtscore.embedding.loader.predict_embedders_to_preload", return_value=[])
    def test_no_predicted_embedders_produces_no_output(self, _mock_predict, capsys):
        """When there are no predicted embedders, nothing should be printed."""
        result = preload_predicted_embedders()

        assert result == []
        captured = capsys.readouterr()
        assert captured.out == ""


class TestInitializeModelsProgress:
    """``initialize_models`` renders progress bars for its heavy library imports."""

    def test_no_callback_is_silent(self, capsys):
        """Without an ``on_progress`` callback (tests/eval CLI), nothing prints."""
        with (
            patch("vtscore.embedding.loader._warm_threadpool_controller"),
            patch("vtscore.embedding.loader._install_transformers_logging_bridge"),
        ):
            initialize_models()

        assert capsys.readouterr().out == ""

    def test_callback_receives_import_steps(self):
        """The callback is driven with one step per heavy import (sklearn, transformers)."""
        calls = []

        def cb(status, message="", current=0, total=0):
            calls.append((status, message, current, total))

        with (
            patch("vtscore.embedding.loader._warm_threadpool_controller"),
            patch("vtscore.embedding.loader._install_transformers_logging_bridge"),
        ):
            initialize_models(on_progress=cb)

        messages = [m for _, m, _, _ in calls]
        assert any("scikit-learn" in m for m in messages)
        assert any("transformers" in m for m in messages)

    def test_callback_renders_console_bars(self, capsys):
        """With a callback, both import steps render completed console bars."""
        with (
            patch("vtscore.embedding.loader._warm_threadpool_controller"),
            patch("vtscore.embedding.loader._install_transformers_logging_bridge"),
        ):
            initialize_models(on_progress=lambda *a, **kw: None)

        out = capsys.readouterr().out
        assert "Importing scikit-learn" in out
        assert "Importing transformers" in out
        # Both bars complete at 100% (the second via flush at the end).
        assert out.count("100%") >= 2


class TestPredictEmbeddersToPreload:
    """Smart-preload prediction derived from dataset + detector registries."""

    def test_empty_registries_predict_nothing(self):
        with (
            patch("vtscore.datasets.registry.list_datasets", return_value=[]),
            patch("vtscore.detectors.registry.list_detectors", return_value=[]),
        ):
            assert predict_embedders_to_preload() == []

    def test_dataset_with_explicit_embedder_is_preloaded(self):
        with (
            patch(
                "vtscore.datasets.registry.list_datasets", return_value=[{"media_type": "audio", "embedder": "clap"}]
            ),
            patch("vtscore.detectors.registry.list_detectors", return_value=[]),
        ):
            assert predict_embedders_to_preload() == ["clap"]

    def test_dataset_without_embedder_uses_media_type_default(self):
        fake_default = MagicMock()
        fake_default.name = "siglip"
        with (
            patch("vtscore.datasets.registry.list_datasets", return_value=[{"media_type": "image", "embedder": ""}]),
            patch("vtscore.detectors.registry.list_detectors", return_value=[]),
            patch("vtscore.media.embedders_for_type", return_value=[fake_default]),
        ):
            assert predict_embedders_to_preload() == ["siglip"]

    def test_unique_embedders_only_no_duplicates(self):
        with (
            patch(
                "vtscore.datasets.registry.list_datasets",
                return_value=[
                    {"media_type": "audio", "embedder": "clap"},
                    {"media_type": "audio", "embedder": "clap"},
                    {"media_type": "image", "embedder": "siglip"},
                ],
            ),
            patch("vtscore.detectors.registry.list_detectors", return_value=[]),
        ):
            assert predict_embedders_to_preload() == ["clap", "siglip"]

    def test_detectors_contribute_default_embedder(self):
        # Legacy detector entry without an ``embedder`` field falls back to
        # the media type's default.
        fake_default = MagicMock()
        fake_default.name = "e5"
        with (
            patch("vtscore.datasets.registry.list_datasets", return_value=[]),
            patch("vtscore.detectors.registry.list_detectors", return_value=[{"media_type": "text"}]),
            patch("vtscore.media.embedders_for_type", return_value=[fake_default]),
        ):
            assert predict_embedders_to_preload() == ["e5"]

    def test_detector_with_explicit_embedder_is_preloaded(self):
        # Detector entries can record the embedder their labels are
        # embedded against; preload should warm that one, not the media
        # type's default.
        with (
            patch("vtscore.datasets.registry.list_datasets", return_value=[]),
            patch(
                "vtscore.detectors.registry.list_detectors",
                return_value=[{"media_type": "image", "embedder": "face"}],
            ),
        ):
            assert predict_embedders_to_preload() == ["face"]

    def test_detector_with_unrecognised_embedder_falls_back_to_default(self):
        # When the recorded embedder is no longer registered (renamed,
        # removed, typo) fall back to the media type's default rather than
        # silently skipping; losing the optimisation entirely is worse
        # than warming the wrong embedder.
        fake_default = MagicMock()
        fake_default.name = "siglip"
        with (
            patch("vtscore.datasets.registry.list_datasets", return_value=[]),
            patch(
                "vtscore.detectors.registry.list_detectors",
                return_value=[{"media_type": "image", "embedder": "ghost"}],
            ),
            patch("vtscore.media.embedders_for_type", return_value=[fake_default]),
        ):
            assert predict_embedders_to_preload() == ["siglip"]

    def test_dataset_with_unrecognised_embedder_falls_back_to_default(self):
        # Same hardening on the dataset side: a set-but-invalid embedder
        # name (e.g. embedder removed between sessions) shouldn't silently
        # drop the preload; fall back to the media type's default.
        fake_default = MagicMock()
        fake_default.name = "clap"
        with (
            patch(
                "vtscore.datasets.registry.list_datasets",
                return_value=[{"media_type": "audio", "embedder": "ghost"}],
            ),
            patch("vtscore.detectors.registry.list_detectors", return_value=[]),
            patch("vtscore.media.embedders_for_type", return_value=[fake_default]),
        ):
            assert predict_embedders_to_preload() == ["clap"]


class TestPredictEmbedderForEntry:
    """The per-entry rule the registry sweep and the per-dataset prediction share."""

    def test_recorded_embedder_wins(self):
        assert predict_embedder_for_entry({"media_type": "audio", "embedder": "clap"}) == "clap"

    def test_blank_embedder_uses_media_type_default(self):
        from vtscore.media import embedders_for_type

        assert predict_embedder_for_entry({"media_type": "video"}) == embedders_for_type("video")[0].name

    def test_convert_out_type_resolves_to_its_target_default(self):
        from vtscore.media import embedders_for_type

        assert predict_embedder_for_entry({"media_type": "document"}) == embedders_for_type("image")[0].name

    def test_unknown_dataset_predicts_nothing(self):
        assert predict_embedder_for_dataset("no-such-dataset") == ""

    def test_dataset_prediction_is_the_entry_rule(self):
        from vtscore.media import embedders_for_type

        with patch("vtscore.datasets.registry.get_dataset", return_value={"media_type": "document", "embedder": ""}):
            assert predict_embedder_for_dataset("doc") == embedders_for_type("image")[0].name


class _InlineThread:
    """A ``threading.Thread`` stand-in that runs its target on ``start()``, so a test sees the warm-up finish."""

    started: list[str] = []

    def __init__(self, target, name=None, daemon=None):
        self._target = target
        _InlineThread.started.append(name or "")

    def start(self):
        self._target()


def _unloaded_embedders(*names: str) -> dict[str, MagicMock]:
    fakes = {}
    for name in names:
        fake = MagicMock()
        fake.name = name
        fake._model = None
        fakes[name] = fake
    return fakes


class TestSmartPreloadInBackground:
    """Which embedders the background warm-up loads (#5747)."""

    def test_named_embedders_warm_only_those(self):
        fakes = _unloaded_embedders("siglip", "xclip")
        with (
            patch("threading.Thread", _InlineThread),
            patch("vtscore.media.get_embedder", side_effect=fakes.__getitem__),
            patch("vtscore.embedding.loader.predict_embedders_to_preload", return_value=["siglip", "xclip"]) as predict,
        ):
            smart_preload_in_background(["siglip"])
        fakes["siglip"].load_models.assert_called_once_with()
        fakes["xclip"].load_models.assert_not_called()
        predict.assert_not_called()

    def test_no_names_warms_every_prediction(self):
        fakes = _unloaded_embedders("siglip", "xclip")
        with (
            patch("threading.Thread", _InlineThread),
            patch("vtscore.media.get_embedder", side_effect=fakes.__getitem__),
            patch("vtscore.embedding.loader.predict_embedders_to_preload", return_value=["siglip", "xclip"]),
        ):
            smart_preload_in_background()
        fakes["siglip"].load_models.assert_called_once_with()
        fakes["xclip"].load_models.assert_called_once_with()

    def test_nothing_named_starts_no_thread(self):
        _InlineThread.started.clear()
        with patch("threading.Thread", _InlineThread):
            smart_preload_in_background(["", ""])
        assert _InlineThread.started == []

    def test_registering_a_dataset_warms_its_embedder_alone(self):
        """Not the video model a video dataset elsewhere in the registry needs."""
        from vtscore.datasets.registry import register_dataset

        register_dataset(name="clips", media_type="video", num_items=1, pkl_path="clips.pkl")
        with patch("vtscore.embedding.loader.smart_preload_in_background") as warm:
            register_dataset(name="frames", media_type="image", num_items=6, pkl_path="frames.pkl", embedder="siglip")
        warm.assert_called_once_with(["siglip"])


class TestInterceptWeightLoadingProgress:
    """Unit tests for intercept_weight_loading_progress context manager."""

    def test_tracks_load_state_dict_progress(self):
        """load_state_dict should report per-tensor progress via callback."""
        calls = []

        def cb(status, message, current, total):
            calls.append((status, message, current, total))

        model = nn.Linear(4, 2)
        state_dict = model.state_dict()
        num_params = len(state_dict)

        # Create a fresh model and load the state dict inside the interceptor
        model2 = nn.Linear(4, 2)
        with intercept_weight_loading_progress(cb, "Loading test model…"):
            model2.load_state_dict(state_dict)

        # Should have received progress calls (at least one per unique key access)
        assert len(calls) > 0
        # All calls should use our label
        assert all(c[1] == "Loading test model…" for c in calls)
        # Final call should show current == total
        assert calls[-1][2] == calls[-1][3]
        # Total should match state dict size
        assert calls[-1][3] == num_params

    def test_tracks_safetensors_load_file_for_total(self):
        """load_file interception should set the total tensor count."""
        calls = []

        def cb(status, message, current, total):
            calls.append((status, message, current, total))

        # Simulate safetensors.torch.load_file by temporarily patching it
        import safetensors.torch as st

        original_load_file = st.load_file
        fake_result = {"weight": torch.zeros(2, 3), "bias": torch.zeros(2)}

        def mock_load_file(*a, **kw):
            return dict(fake_result)

        st.load_file = mock_load_file
        try:
            with intercept_weight_loading_progress(cb, "Test weights…"):
                # Call load_file (sets total) then load_state_dict (tracks progress)
                result = st.load_file("dummy.safetensors")
                model = nn.Linear(3, 2)
                model.load_state_dict(result)
        finally:
            st.load_file = original_load_file

        # Should have progress calls with total = 2 (from load_file)
        assert len(calls) > 0
        assert calls[-1][3] == 2

    def test_restores_patches_on_exit(self):
        """All monkey-patches should be removed when the context manager exits."""
        import torch.nn as _nn

        orig_lsd = _nn.Module.load_state_dict

        with intercept_weight_loading_progress(lambda *a: None, "test"):
            pass

        assert _nn.Module.load_state_dict is orig_lsd

    def test_restores_patches_on_exception(self):
        """Patches should be restored even if an exception occurs inside the block."""
        import torch.nn as _nn

        orig_lsd = _nn.Module.load_state_dict

        try:
            with intercept_weight_loading_progress(lambda *a: None, "test"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass

        assert _nn.Module.load_state_dict is orig_lsd

    def test_noop_when_no_loading_happens(self):
        """No callbacks should fire if no model loading occurs inside the block."""
        calls = []

        with intercept_weight_loading_progress(lambda *a: calls.append(a), "test"):
            x = torch.zeros(3, 3)  # noqa: F841  # no model loading, just tensor creation

        assert len(calls) == 0

    def test_current_never_exceeds_total(self):
        """Progress current should be capped at total."""
        calls = []

        def cb(status, message, current, total):
            calls.append((current, total))

        model = nn.Linear(4, 2)
        state_dict = model.state_dict()

        model2 = nn.Linear(4, 2)
        with intercept_weight_loading_progress(cb, "test"):
            model2.load_state_dict(state_dict)

        for current, total in calls:
            assert current <= total

    def test_progress_with_nested_module(self):
        """Progress should track all tensors in a multi-layer model."""
        calls = []

        def cb(status, message, current, total):
            calls.append((current, total))

        model = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
        state_dict = model.state_dict()
        num_params = len(state_dict)  # 4: two weight + two bias tensors

        model2 = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
        with intercept_weight_loading_progress(cb, "test"):
            model2.load_state_dict(state_dict)

        assert len(calls) > 0
        # Final call should show all params loaded
        assert calls[-1] == (num_params, num_params)

    def test_set_module_tensor_to_device_tracking(self):
        """set_module_tensor_to_device interception should count dispatched tensors."""
        # ``set_module_tensor_to_device`` is re-exported from ``accelerate`` at
        # runtime but isn't in the transformers stubs.
        try:
            import transformers.modeling_utils as tm

            orig = tm.set_module_tensor_to_device  # pyright: ignore[reportAttributeAccessIssue]
        except (ImportError, AttributeError):
            # accelerate not installed; patch it onto transformers.modeling_utils
            # so the interceptor can find it
            import transformers.modeling_utils as tm

            call_log: list[tuple] = []

            def fake_set_module(model, name, device, value=None, **kw):
                call_log.append((name, device))

            tm.set_module_tensor_to_device = fake_set_module  # pyright: ignore[reportAttributeAccessIssue]
            orig = None

        calls: list[tuple] = []

        def cb(status, message, current, total):
            calls.append((status, message, current, total))

        # Simulate: load_file sets total, then set_module_tensor_to_device is called per tensor
        import safetensors.torch as st

        original_lf = st.load_file
        fake_tensors = {f"layer.{i}.weight": torch.zeros(2) for i in range(5)}

        def mock_lf(*a, **kw):
            return dict(fake_tensors)

        st.load_file = mock_lf
        try:
            with intercept_weight_loading_progress(cb, "Loading weights…"):
                # Trigger load_file to set total
                st.load_file("dummy")
                # Simulate 5 tensor dispatches
                model = nn.Linear(2, 2)
                for i in range(5):
                    tm.set_module_tensor_to_device(model, "weight", "cpu", torch.zeros(2, 2))  # pyright: ignore[reportAttributeAccessIssue]
        finally:
            st.load_file = original_lf
            if orig is not None:
                tm.set_module_tensor_to_device = orig  # pyright: ignore[reportAttributeAccessIssue]
            else:
                delattr(tm, "set_module_tensor_to_device")

        # Should have 5 progress reports
        weight_calls = [c for c in calls if c[1] == "Loading weights…"]
        assert len(weight_calls) == 5
        assert weight_calls[-1][2] == 5
        assert weight_calls[-1][3] == 5


class TestLoadPretrainedLocalFirst:
    """Unit tests for load_pretrained_local_first."""

    def test_returns_result_from_local_only_when_available(self):
        """When local_files_only=True succeeds, the result is returned directly."""
        sentinel = object()

        def fake_load(*args, **kwargs):
            assert kwargs.get("local_files_only") is True
            return sentinel

        result = load_pretrained_local_first(fake_load, "model-id", cache_dir="/tmp")
        assert result is sentinel

    def test_falls_back_to_network_on_oserror(self):
        """When local_files_only=True raises OSError, retry without it."""
        call_count = [0]
        sentinel = object()

        def fake_load(*args, **kwargs):
            call_count[0] += 1
            if kwargs.get("local_files_only"):
                raise OSError("model not cached")
            return sentinel

        result = load_pretrained_local_first(fake_load, "model-id", cache_dir="/tmp")
        assert result is sentinel
        assert call_count[0] == 2

    def test_falls_back_on_file_not_found_error(self):
        """FileNotFoundError (subclass of OSError) should also trigger fallback."""
        call_count = [0]
        sentinel = object()

        def fake_load(*args, **kwargs):
            call_count[0] += 1
            if kwargs.get("local_files_only"):
                raise FileNotFoundError("No cached files")
            return sentinel

        result = load_pretrained_local_first(fake_load, "model-id")
        assert result is sentinel
        assert call_count[0] == 2

    def test_passes_through_all_args_and_kwargs(self):
        """Positional and keyword arguments should be forwarded to load_fn."""
        captured = {}

        def fake_load(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = {k: v for k, v in kwargs.items() if k != "local_files_only"}
            return "ok"

        load_pretrained_local_first(fake_load, "model-id", low_cpu_mem_usage=True, token=False)
        assert captured["args"] == ("model-id",)
        assert captured["kwargs"] == {"low_cpu_mem_usage": True, "token": False}

    def test_falls_back_on_type_error(self):
        """TypeError (e.g. sentencepiece gets None vocab_file) should trigger fallback."""
        call_count = [0]
        sentinel = object()

        def fake_load(*args, **kwargs):
            call_count[0] += 1
            if kwargs.get("local_files_only"):
                raise TypeError("not a string")
            return sentinel

        result = load_pretrained_local_first(fake_load, "model-id")
        assert result is sentinel
        assert call_count[0] == 2

    def test_falls_back_on_value_error(self):
        """ValueError from partial cache should trigger fallback."""
        call_count = [0]
        sentinel = object()

        def fake_load(*args, **kwargs):
            call_count[0] += 1
            if kwargs.get("local_files_only"):
                raise ValueError("invalid vocab path")
            return sentinel

        result = load_pretrained_local_first(fake_load, "model-id")
        assert result is sentinel
        assert call_count[0] == 2

    def test_non_oserror_exceptions_propagate(self):
        """Non-OSError exceptions (e.g. ImportError) should not be caught."""

        def fake_load(*args, **kwargs):
            raise ImportError("missing transformers")

        try:
            load_pretrained_local_first(fake_load, "model-id")
            assert False, "Should have raised ImportError"
        except ImportError:
            pass

    @patch("vtscore.media.load_progress.time.sleep")
    def test_network_fallback_error_propagates(self, mock_sleep):
        """If both local and network attempts fail, the network error propagates."""

        def fake_load(*args, **kwargs):
            if kwargs.get("local_files_only"):
                raise OSError("not cached")
            raise ConnectionError("network down")

        try:
            load_pretrained_local_first(fake_load, "model-id")
            assert False, "Should have raised ConnectionError"
        except ConnectionError:
            pass

    @patch("vtscore.media.load_progress.time.sleep")
    def test_retries_on_transient_hf_hub_error(self, mock_sleep):
        """Transient HfHubHTTPError (5xx) should be retried with backoff."""
        network_calls = [0]
        sentinel = object()

        # Simulate HfHubHTTPError by creating a class with the right name.
        class HfHubHTTPError(Exception):
            pass

        def fake_load(*args, **kwargs):
            if kwargs.get("local_files_only"):
                raise OSError("not cached")
            network_calls[0] += 1
            if network_calls[0] <= 2:
                raise HfHubHTTPError("Server error '504 Gateway Time-out' for url '...'")
            return sentinel

        result = load_pretrained_local_first(fake_load, "model-id")
        assert result is sentinel
        # 2 failed network + 1 successful network = 3
        assert network_calls[0] == 3
        # Should have slept twice (2s, 4s backoff).
        assert mock_sleep.call_count == 2
        assert mock_sleep.call_args_list[0][0][0] == 2
        assert mock_sleep.call_args_list[1][0][0] == 4

    @patch("vtscore.media.load_progress.time.sleep")
    def test_retries_exhausted_raises_last_error(self, mock_sleep):
        """When all retries are exhausted, the last transient error is raised."""
        errors = []

        class HfHubHTTPError(Exception):
            pass

        def fake_load(*args, **kwargs):
            if kwargs.get("local_files_only"):
                raise OSError("not cached")
            exc = HfHubHTTPError(f"502 Bad Gateway (attempt {len(errors) + 1})")
            errors.append(exc)
            raise exc

        try:
            load_pretrained_local_first(fake_load, "model-id")
            assert False, "Should have raised HfHubHTTPError"
        except Exception as exc:
            # Should be the last error raised.
            assert exc is errors[-1]
            assert "attempt 3" in str(exc)

    @patch("vtscore.media.load_progress.time.sleep")
    def test_non_transient_error_not_retried(self, mock_sleep):
        """Non-transient errors (e.g. 404) should not be retried."""

        class HfHubHTTPError(Exception):
            pass

        def fake_load(*args, **kwargs):
            if kwargs.get("local_files_only"):
                raise OSError("not cached")
            raise HfHubHTTPError("404 Not Found for url '...'")

        try:
            load_pretrained_local_first(fake_load, "model-id")
            assert False, "Should have raised HfHubHTTPError"
        except Exception:
            pass
        mock_sleep.assert_not_called()

    @patch("vtscore.media.load_progress.time.sleep")
    def test_retries_on_connection_error(self, mock_sleep):
        """ConnectionError should be retried as transient."""
        network_calls = [0]
        sentinel = object()

        def fake_load(*args, **kwargs):
            if kwargs.get("local_files_only"):
                raise OSError("not cached")
            network_calls[0] += 1
            if network_calls[0] <= 2:
                raise ConnectionError("connection reset by peer")
            return sentinel

        result = load_pretrained_local_first(fake_load, "model-id")
        assert result is sentinel
        assert mock_sleep.call_count == 2

    @patch("vtscore.media.load_progress.time.sleep")
    def test_retries_on_timeout_error(self, mock_sleep):
        """TimeoutError should be retried as transient."""
        network_calls = [0]
        sentinel = object()

        def fake_load(*args, **kwargs):
            if kwargs.get("local_files_only"):
                raise OSError("not cached")
            network_calls[0] += 1
            if network_calls[0] <= 2:
                raise TimeoutError("request timed out")
            return sentinel

        result = load_pretrained_local_first(fake_load, "model-id")
        assert result is sentinel
        assert mock_sleep.call_count == 2

    @patch("vtscore.media.load_progress._hub_metadata_preflight")
    def test_on_progress_consumed_and_preflight_runs(self, mock_preflight):
        """on_progress triggers the Hub preflight + ticker and is never forwarded to load_fn."""
        events = []
        forwarded = {}

        def fake_load(*args, **kwargs):
            if kwargs.get("local_files_only"):
                raise OSError("not cached")
            forwarded.update(kwargs)
            return "ok"

        result = load_pretrained_local_first(
            fake_load, "model-id", cache_dir="/tmp", on_progress=lambda *a: events.append(a)
        )
        assert result == "ok"
        assert "on_progress" not in forwarded
        mock_preflight.assert_called_once_with(("model-id",), {"cache_dir": "/tmp"})
        assert any("Contacting HuggingFace Hub" in e[1] for e in events)

    @patch("vtscore.media.load_progress._hub_metadata_preflight")
    def test_no_preflight_when_cached(self, mock_preflight):
        """A successful local_files_only load must not touch the network preflight."""
        events = []

        def fake_load(*args, **kwargs):
            assert kwargs.get("local_files_only") is True
            return "cached"

        result = load_pretrained_local_first(fake_load, "model-id", on_progress=lambda *a: events.append(a))
        assert result == "cached"
        mock_preflight.assert_not_called()
        assert events == []

    @patch("vtscore.media.load_progress._hub_metadata_preflight")
    def test_no_preflight_without_on_progress(self, mock_preflight):
        """Without on_progress there is no ticker, so the preflight is skipped."""

        def fake_load(*args, **kwargs):
            if kwargs.get("local_files_only"):
                raise OSError("not cached")
            return "ok"

        assert load_pretrained_local_first(fake_load, "model-id") == "ok"
        mock_preflight.assert_not_called()


class TestHubMetadataPreflight:
    """Tests for the best-effort config.json preflight."""

    def test_fetches_config_json_with_cache_and_token(self):
        with patch("huggingface_hub.hf_hub_download") as dl:
            _hub_metadata_preflight(("org/repo",), {"cache_dir": "/tmp/c", "token": "tok"})
        dl.assert_called_once_with("org/repo", "config.json", cache_dir="/tmp/c", token="tok")  # noqa: S106  # dummy token

    def test_supports_cache_folder_alias(self):
        """SentenceTransformer call sites pass cache_folder instead of cache_dir."""
        with patch("huggingface_hub.hf_hub_download") as dl:
            _hub_metadata_preflight(("org/repo",), {"cache_folder": "/tmp/c"})
        dl.assert_called_once_with("org/repo", "config.json", cache_dir="/tmp/c", token=None)

    def test_swallows_download_errors(self):
        with patch("huggingface_hub.hf_hub_download", side_effect=RuntimeError("hub down")):
            _hub_metadata_preflight(("org/repo",), {})  # must not raise

    def test_skips_without_string_repo_id(self):
        with patch("huggingface_hub.hf_hub_download") as dl:
            _hub_metadata_preflight((), {})
            _hub_metadata_preflight((object(),), {})
        dl.assert_not_called()


class TestHfToken:
    """Tests for the HF_TOKEN env passthrough."""

    def test_false_when_env_unset(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        assert hf_token() is False

    def test_returns_env_token(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        assert hf_token() == "hf_secret"

    def test_empty_env_is_false(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "")
        assert hf_token() is False


class TestTimedProgress:
    """Unit tests for the timed_progress context manager."""

    def test_sends_initial_progress_immediately(self):
        """The initial progress message should be sent before the block executes."""
        calls = []

        def cb(status, message, current, total):
            calls.append((status, message, current, total))

        with timed_progress(cb, "loading", "Importing torch…", 1, 2):
            pass  # fast; no tick fires

        assert len(calls) >= 1
        assert calls[0] == ("loading", "Importing torch…", 1, 2)

    def test_no_elapsed_suffix_for_fast_operations(self):
        """If the block completes in under 1 second, no elapsed suffix should appear."""
        calls = []

        def cb(status, message, current, total):
            calls.append((status, message, current, total))

        with timed_progress(cb, "loading", "Importing torch…", 1, 2):
            pass  # completes instantly

        # Only the initial call (no time suffix)
        assert all("(" not in c[1] for c in calls)

    def test_elapsed_time_updates_during_slow_operation(self):
        """A slow block should produce elapsed-time suffixed messages."""
        import re
        import threading

        calls = []
        ticked = threading.Event()

        def cb(status, message, current, total):
            calls.append((status, message, current, total))
            if "(" in message:
                ticked.set()

        with timed_progress(cb, "loading", "Importing torch…", 1, 2, tick_interval=0.05):
            # Block until the ticker has fired at least once (deterministic,
            # no fixed sleep).
            assert ticked.wait(timeout=5)

        # Should have the initial message plus at least one timed update
        timed_calls = [c for c in calls if "(" in c[1]]
        assert len(timed_calls) >= 1
        # Check format: "Importing torch… (Ns)"; possibly extended with
        # ", N modules" when sys.modules grew during the block.
        assert any(re.search(r"\(\d+s", c[1]) for c in timed_calls)
        # All calls should preserve status, current, total
        for c in calls:
            assert c[0] == "loading"
            assert c[2] == 1
            assert c[3] == 2

    def test_elapsed_suffix_includes_module_count_when_imports_happen(self):
        """If sys.modules grows during the block, the ticker suffix should
        include the count so the user sees a concrete 'still working' signal."""
        import sys
        import threading
        import types

        calls = []
        saw_modules = threading.Event()

        def cb(status, message, current, total):
            calls.append(message)
            if "modules" in message:
                saw_modules.set()

        fake_names = [f"_vtsearch_test_fake_mod_{i}" for i in range(5)]
        try:
            with timed_progress(cb, "loading", "Importing thing…", 0, 0, tick_interval=0.05):
                # Simulate new modules being registered (cheaper than a real import).
                for name in fake_names:
                    sys.modules[name] = types.ModuleType(name)
                # Block until a tick reported the module-count suffix.
                assert saw_modules.wait(timeout=5)
        finally:
            for name in fake_names:
                sys.modules.pop(name, None)

        timed_calls = [c for c in calls if "(" in c]
        assert len(timed_calls) >= 1
        assert any("modules" in c for c in timed_calls)

    def test_ticker_stops_after_block_exits(self):
        """The background ticker thread should stop once the with block exits."""
        import threading
        import time

        calls = []
        ticked = threading.Event()

        def cb(status, message, current, total):
            calls.append(time.monotonic())
            ticked.set()

        with timed_progress(cb, "loading", "test", 0, 1, tick_interval=0.05):
            assert ticked.wait(timeout=5)

        count_during = len(calls)
        # The context manager joins the ticker thread on exit, so no further
        # calls can arrive; a wait of a few tick intervals would catch a
        # regression where the ticker outlives the block.
        time.sleep(0.25)
        count_after = len(calls)

        # No new calls should arrive after the block exits
        assert count_after == count_during

    def test_exception_in_block_still_stops_ticker(self):
        """The ticker should be cleaned up even if the block raises."""
        import threading
        import time

        calls = []
        ticked = threading.Event()

        def cb(status, message, current, total):
            calls.append(message)
            ticked.set()

        try:
            with timed_progress(cb, "loading", "test", 0, 0, tick_interval=0.05):
                assert ticked.wait(timeout=5)
                raise RuntimeError("boom")
        except RuntimeError:
            pass

        count_during = len(calls)
        # A few tick intervals is enough to catch a leaked ticker.
        time.sleep(0.25)
        count_after = len(calls)

        assert count_after == count_during

    def test_works_with_console_progress_wrapper(self, capsys):
        """timed_progress should integrate with _make_console_progress."""
        import threading

        ticked = threading.Event()
        console = _make_console_progress(lambda *a, **kw: None)

        def cb(status, message, current, total):
            console(status, message, current, total)
            if "(" in message:
                ticked.set()

        with timed_progress(cb, "loading", "Importing torch…", 1, 2, tick_interval=0.05):
            assert ticked.wait(timeout=5)

        captured = capsys.readouterr()
        # Should see the initial message and at least one elapsed update
        assert "Importing torch…" in captured.out

    def test_est_modules_drives_bar_from_module_count(self):
        """With est_modules the bar starts at 0 and is driven by the live
        module-count delta, clamped one below the estimate so a running import
        can never report 100% (the snap to done is signalled externally)."""
        import sys
        import threading
        import types

        calls = []
        bar_moved = threading.Event()

        def cb(status, message, current, total):
            calls.append((current, total))
            if current > 0:
                bar_moved.set()

        fake = [f"_vt_est_fake_mod_{i}" for i in range(5)]
        try:
            with timed_progress(cb, "loading", "Importing thing…", est_modules=3, tick_interval=0.05):
                for name in fake:
                    sys.modules[name] = types.ModuleType(name)
                # Block until a tick moved the bar off zero.
                assert bar_moved.wait(timeout=5)
        finally:
            for name in fake:
                sys.modules.pop(name, None)

        # The bar starts empty (0 of the estimate), not at the estimate.
        assert calls[0] == (0, 3)
        # Every emit reports the estimate as the denominator…
        assert all(total == 3 for _, total in calls)
        # …and never reaches it while running, even though 5 (> est) modules
        # were registered — clamped to est - 1 = 2.
        assert all(current <= 2 for current, _ in calls)
        # The ticker did move the bar off zero once modules loaded.
        assert any(current > 0 for current, _ in calls)

    def test_est_modules_console_bar_never_full_while_running(self, capsys):
        """A running est_modules import renders a climbing console bar that
        never shows 100% (that only happens on completion, via the next phase
        message or cb.flush())."""
        import sys
        import threading
        import types

        ticked = threading.Event()
        console = _make_console_progress(lambda *a, **kw: None)

        def cb(status, message, current, total):
            console(status, message, current, total)
            if current > 0:
                ticked.set()

        fake = [f"_vt_est_con_mod_{i}" for i in range(8)]
        try:
            with timed_progress(cb, "loading", "Importing thing…", est_modules=4, tick_interval=0.05):
                for name in fake:
                    sys.modules[name] = types.ModuleType(name)
                # Block until a tick rendered the climbing bar.
                assert ticked.wait(timeout=5)
        finally:
            for name in fake:
                sys.modules.pop(name, None)

        out = capsys.readouterr().out
        assert "Importing thing…" in out
        # Bar climbs (8 modules clamped to 3/4 = 75%) but never completes here.
        assert "100%" not in out


class TestConcurrentWeightInterception:
    """Two embedders can load weights at once; the patches must survive that."""

    def test_interleaved_sessions_keep_counts_separate_and_restore(self):
        """Overlapping sessions must not leave torch permanently wrapped.

        Model loading is serialised per embedder *class*, so two embedders can
        be inside ``intercept_weight_loading_progress`` at the same time.  With
        naive save/patch/restore the second entrant saves the *patched*
        functions as its originals, and the ordering below (A enters, B enters,
        A exits, B exits) leaves ``nn.Module.load_state_dict`` permanently
        wrapped in A's dead counting closure.
        """
        import threading

        orig_lsd = nn.Module.load_state_dict

        a_calls: list[tuple] = []
        b_calls: list[tuple] = []
        errors: list[BaseException] = []

        # Generous on purpose.  These are a four-step handshake between two
        # threads, so every wait is bounded by how long the OTHER thread takes to
        # be scheduled - not by any work this test does.  On a shared cluster node
        # running ~80 other tasks that scheduling delay ran past 10s and failed
        # the run; the test does not get slower by raising the ceiling, because a
        # passing run never reaches it.  (The repo's flaky-test guide asks for
        # `threading.Event` over `sleep`, which this already does, *and* for
        # generous timeouts, which it did not.)
        _HANDSHAKE_TIMEOUT = 60.0

        a_entered = threading.Event()
        b_entered = threading.Event()
        a_load_done = threading.Event()
        b_load_done = threading.Event()
        a_exited = threading.Event()

        small = nn.Linear(4, 2)  # 2 tensors
        big = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))  # 4 tensors

        def thread_a() -> None:
            try:
                with intercept_weight_loading_progress(lambda *c: a_calls.append(c), "A"):
                    a_entered.set()
                    assert b_entered.wait(timeout=_HANDSHAKE_TIMEOUT)
                    nn.Linear(4, 2).load_state_dict(small.state_dict())
                    a_load_done.set()
                    assert b_load_done.wait(timeout=_HANDSHAKE_TIMEOUT)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                a_entered.set()
                a_load_done.set()
                a_exited.set()

        def thread_b() -> None:
            try:
                assert a_entered.wait(timeout=_HANDSHAKE_TIMEOUT)
                with intercept_weight_loading_progress(lambda *c: b_calls.append(c), "B"):
                    b_entered.set()
                    nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2)).load_state_dict(big.state_dict())
                    b_load_done.set()
                    assert a_exited.wait(timeout=_HANDSHAKE_TIMEOUT)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                b_entered.set()
                b_load_done.set()

        threads = [threading.Thread(target=thread_a), threading.Thread(target=thread_b)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
            assert not t.is_alive()
        assert errors == []

        # Each session counted only its own tensors, not the other thread's.
        assert a_calls and all(c[1] == "A" and c[3] == 2 for c in a_calls)
        assert b_calls and all(c[1] == "B" and c[3] == 4 for c in b_calls)

        # Both sessions are gone: torch must be fully unwrapped again.
        assert nn.Module.load_state_dict is orig_lsd
        before = (len(a_calls), len(b_calls))
        nn.Linear(4, 2).load_state_dict(small.state_dict())
        assert (len(a_calls), len(b_calls)) == before
