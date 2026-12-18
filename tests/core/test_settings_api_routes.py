"""Settings API route tests.

Covers Flask API routes: GET/PUT /api/settings,
including autofind_detectors persistence.
"""

from __future__ import annotations


import pytest


def _a_hook(event) -> None:
    """A stand-in ``--on-dataset-imported`` hook; never called here."""


# Flask API routes
# ---------------------------------------------------------------------------


class TestSettingsAPI:
    def test_get_settings(self, client):
        res = client.get("/api/settings")
        assert res.status_code == 200
        data = res.get_json()
        assert "volume" in data
        assert "autofind_detectors" in data

    def test_get_settings_tolerates_stale_scalar_dict_field(self, client, isolated_settings):
        """A stale scalar where a per-media-type dict is expected must not 500.

        Older settings files (or hand-edits) can carry e.g.
        ``browse_colormap: "auto"`` from before the field became a
        ``{media_type: value}`` dict. Marshmallow's ``Dict`` field calls
        ``.items()`` while dumping, so the bare string used to crash the
        whole endpoint with ``AttributeError: 'str' object has no attribute
        'items'`` → 500. The read path now coerces it to ``{}`` (equivalent
        to "never set") instead.
        """
        import json as _json

        from vtsearch import settings as settings_mod

        isolated_settings._user.parent.mkdir(parents=True, exist_ok=True)
        isolated_settings._user.write_text(_json.dumps({"browse_colormap": "auto"}) + "\n")
        settings_mod.reset()  # force the in-memory cache to re-read the corrupt file

        res = client.get("/api/settings")
        assert res.status_code == 200
        assert res.get_json()["browse_colormap"] == {}

    def test_pre_enum_boolean_show_animations_reads_as_default(self, client, isolated_settings):
        """A pre-enum boolean ``show_animations`` is dropped, not migrated.

        Until a3a37106 the setting was a boolean. A settings file carrying
        ``"True"`` used to leak verbatim out of GET /api/settings (blank
        pulldown in the UI) and then fail the ``OneOf`` validator when the
        frontend echoed the whole blob back into PUT - every settings save
        422ed until the file was hand-edited. That was fixed with a pair of
        coercion shims, which issue #3413 removed as a
        backwards-compatibility violation: the value is now dropped on load
        and the pydantic default applies, so GET is clean and the echo saves.
        """
        import json as _json

        from vtsearch import settings as settings_mod

        isolated_settings._user.parent.mkdir(parents=True, exist_ok=True)
        isolated_settings._user.write_text(_json.dumps({"show_animations": "True"}) + "\n")
        settings_mod.reset()  # re-read the unmigrated file

        res = client.get("/api/settings")
        assert res.status_code == 200
        assert res.get_json()["show_animations"] == "show"

        # The value the client echoes back is the sanitized one, so the save
        # round-trips rather than 422ing.
        res = client.put("/api/settings", json={"show_animations": "show"})
        assert res.status_code == 200
        assert settings_mod.get_show_animations() == "show"

    def test_pre_enum_boolean_show_animations_is_rejected_on_put(self, client):
        """The legacy shape is no longer accepted as *input* either.

        The schema's ``@pre_load`` coercion went with the model's validator
        (#3413), so a stale client sending the boolean gets a loud 422 rather
        than a silent rewrite.
        """
        res = client.put("/api/settings", json={"show_animations": "True"})
        assert res.status_code == 422

    def test_show_usage_bars_defaults_to_default(self, client):
        """The Dashboard RAM / Disk bars start in "default" mode (#4227)."""
        res = client.get("/api/settings")
        assert res.status_code == 200
        assert res.get_json()["show_usage_bars"] == "default"

    @pytest.mark.parametrize("mode", ["hide", "default", "view"])
    def test_update_show_usage_bars(self, client, mode):
        from vtsearch import settings as settings_mod

        res = client.put("/api/settings", json={"show_usage_bars": mode})
        assert res.status_code == 200
        assert res.get_json()["show_usage_bars"] == mode
        assert settings_mod.get_show_usage_bars() == mode

    def test_update_show_usage_bars_rejects_unknown_mode(self, client):
        res = client.put("/api/settings", json={"show_usage_bars": "show"})
        assert res.status_code == 422

    def test_update_volume(self, client):
        res = client.put(
            "/api/settings",
            json={"volume": 0.65},
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["volume"] == pytest.approx(0.65)

        # Verify it persisted
        res2 = client.get("/api/settings")
        assert res2.get_json()["volume"] == pytest.approx(0.65)

    def test_update_beta(self, client):
        res = client.put(
            "/api/settings",
            json={"beta": 2.0},
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["beta"] == pytest.approx(2.0)

        # Verify it persisted
        res2 = client.get("/api/settings")
        assert res2.get_json()["beta"] == pytest.approx(2.0)

    def test_update_beta_clamped(self, client):
        res = client.put("/api/settings", json={"beta": 5.0})
        assert res.status_code == 200
        assert res.get_json()["beta"] == pytest.approx(4.0)

    @pytest.mark.parametrize("bad", ["not a number", None])
    def test_update_beta_invalid(self, client, bad):
        """A non-number, or ``null``: every detector has a balance (#4413)."""
        res = client.put("/api/settings", json={"beta": bad})
        # SettingsUpdate schema catches the type mismatch → 422.
        assert res.status_code == 422

    def test_the_precision_floor_is_no_longer_a_setting(self, client):
        """The floor and the switch that chose it are retired (#4421).

        An older client echoing them back is not refused - unknown keys are
        dropped - but nothing stores them and nothing reports them.
        """
        res = client.put("/api/settings", json={"theme": "dark", "min_precision": 0.75, "line_preference": "floor"})
        assert res.status_code == 200
        for key in ("min_precision", "line_preference"):
            assert key not in res.get_json()
            assert key not in client.get("/api/settings").get_json()

    def test_inclusion_is_no_longer_a_setting(self, client):
        """Inclusion is retired as a user preference (#4269).

        An older client echoing ``inclusion`` back is not refused - unknown
        keys are dropped - but nothing stores it and nothing reports it.
        """
        res = client.put("/api/settings", json={"theme": "dark", "inclusion": 3})
        assert res.status_code == 200
        assert "inclusion" not in res.get_json()
        assert "inclusion" not in client.get("/api/settings").get_json()

    def test_update_beta_no_detector_browse_mode(self, client):
        """A bulk settings save without an identified detector must not 400.

        Reproduces the VTSBrowser theme-switch bug: the browser has a dataset
        loaded but no detector, so Angular's ``activeContextInterceptor``
        sends ``X-Dataset-Id`` but omits ``X-Detector-Id``. The settings-modal
        ``save()`` echoes the whole settings blob back on every change
        (including ``beta``, which routes to the active detector context).
        With no detector identified, the route resolves the frozen
        request-missing detector sentinel; applying the balance must not raise
        ``RequestMissingContextError`` → 400. The per-detector cache write is
        skipped when no detector is present (the value still persists to the
        per-user settings store).
        """
        from vtscore.state.core import set_thread_detector_context

        # Drop the thread-local detector context the conftest installs so the
        # resolver falls through to the request-missing sentinel, matching a
        # production Flask request thread with no detector.
        set_thread_detector_context(None)
        res = client.put(
            "/api/settings",
            json={"theme": "dark", "beta": 2.0},
            headers={"X-Detector-Id": ""},
        )
        assert res.status_code == 200
        assert res.get_json()["beta"] == pytest.approx(2.0)

        # The value still persisted to the per-user settings store.
        res2 = client.get("/api/settings")
        assert res2.get_json()["beta"] == pytest.approx(2.0)

    def test_update_volume_invalid(self, client):
        res = client.put(
            "/api/settings",
            json={"volume": "not a number"},
        )
        assert res.status_code == 422

    def test_update_calibrate_count(self, client):
        res = client.put("/api/settings", json={"calibrate_count": 5})
        assert res.status_code == 200
        data = res.get_json()
        assert data["calibrate_count"] == 5

        # Verify it persisted
        res2 = client.get("/api/settings")
        assert res2.get_json()["calibrate_count"] == 5

    def test_update_calibrate_count_clamped(self, client):
        res = client.put("/api/settings", json={"calibrate_count": 999})
        assert res.status_code == 200
        assert res.get_json()["calibrate_count"] == 100

    def test_update_calibrate_count_invalid(self, client):
        res = client.put("/api/settings", json={"calibrate_count": "not a number"})
        assert res.status_code == 422

    def test_update_empty_body(self, client):
        res = client.put(
            "/api/settings",
            data="",
            content_type="application/json",
        )
        # Empty body is a legitimate no-op PUT under the new schema;
        # every key is optional, so nothing to apply. Returns 200 with
        # the current settings dict.
        assert res.status_code == 200

    def test_update_autofind_detectors(self, client):
        res = client.put(
            "/api/settings",
            json={"autofind_detectors": ["model-a", "model-b"]},
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["autofind_detectors"] == ["model-a", "model-b"]

    def test_update_autofind_detectors_invalid(self, client):
        res = client.put(
            "/api/settings",
            json={"autofind_detectors": "not a list"},
        )
        # List-of-string validation runs in the schema → 422.
        assert res.status_code == 422

    def test_update_autofind_exporter_valid(self, client):
        res = client.put("/api/settings", json={"autofind_exporter": "server_json_file"})
        assert res.status_code == 200
        assert res.get_json()["autofind_exporter"] == "server_json_file"

    def test_update_autofind_exporter_empty_clears(self, client):
        client.put("/api/settings", json={"autofind_exporter": "server_json_file"})
        res = client.put("/api/settings", json={"autofind_exporter": ""})
        assert res.status_code == 200
        assert res.get_json()["autofind_exporter"] == ""

    def test_update_autofind_exporter_unknown_rejected(self, client):
        res = client.put("/api/settings", json={"autofind_exporter": "no_such_exporter"})
        assert res.status_code == 400

    def test_update_autofind_exporter_field_values(self, client):
        res = client.put(
            "/api/settings",
            json={
                "autofind_exporter_field_values": {
                    "server_json_file": {"filepath": "/tmp/out.json"},
                }
            },
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["autofind_exporter_field_values"]["server_json_file"]["filepath"] == "/tmp/out.json"

    def test_autofind_cli_delete_dataset_round_trip(self, client):
        """Off unless the user turns it on (#4674); a plain boolean PUT."""
        assert client.get("/api/settings").get_json()["autofind_cli_delete_dataset"] is False
        res = client.put("/api/settings", json={"autofind_cli_delete_dataset": True})
        assert res.status_code == 200
        assert res.get_json()["autofind_cli_delete_dataset"] is True
        assert client.get("/api/settings").get_json()["autofind_cli_delete_dataset"] is True

    @pytest.mark.parametrize("key", ["autofind_export_enabled", "import_alerts_enabled"])
    def test_alert_switches_round_trip(self, client, key):
        """On unless the user turns them off (#5170); plain boolean PUTs."""
        assert client.get("/api/settings").get_json()[key] is True
        res = client.put("/api/settings", json={key: False})
        assert res.status_code == 200
        assert res.get_json()[key] is False
        assert client.get("/api/settings").get_json()[key] is False

    def test_import_hooks_configured_is_published_read_only(self, client):
        """Whether the admin named hooks, never which (#5170); a PUT cannot set it."""
        from vtsearch.runtime import import_hooks

        assert client.get("/api/settings").get_json()["import_hooks_configured"] is False
        res = client.put("/api/settings", json={"import_hooks_configured": True})
        assert res.status_code == 200
        assert res.get_json()["import_hooks_configured"] is False

        import_hooks.configure([f"{__name__}:_a_hook"], source=import_hooks.FLAG)
        data = client.get("/api/settings").get_json()
        assert data["import_hooks_configured"] is True
        assert not any(__name__ in str(value) for value in data.values())

    def test_projection_compress_is_published_read_only(self, client, isolated_settings):
        """Browse Compress is the operator's call: GET reports the level, a PUT cannot change it."""
        from vtscore.config import get_setting
        from vtsearch import settings as settings_mod

        assert client.get("/api/settings").get_json()["projection_compress"] == "off"
        res = client.put("/api/settings", json={"projection_compress": "fully"})
        assert res.status_code == 200
        assert settings_mod.get_projection_compress() == "off"

        for level in ("mostly", "fully"):
            settings_mod.set_projection_compress(level)
            assert client.get("/api/settings").get_json()["projection_compress"] == level
            # ...and the library tier, which every map fit resolves it through, sees it.
            assert get_setting("projection_compress") == level

    def test_the_signpost_labeler_is_published_read_only(self, client, isolated_settings):
        """The labeler and its model are the operator's (#5797); the endpoint never leaves the server."""
        from vtscore.config import get_setting
        from vtsearch import settings as settings_mod

        data = client.get("/api/settings").get_json()
        assert (data["browse_labeler"], data["browse_llm_provider"], data["browse_llm_model"]) == (
            "keyphrase",
            "openai",
            "",
        )
        res = client.put("/api/settings", json={"browse_labeler": "llm", "browse_llm_model": "x"})
        assert res.status_code == 200
        assert settings_mod.get_browse_labeler() == "keyphrase"
        assert settings_mod.get_browse_llm_model() == ""

        settings_mod.set_browse_labeler("llm")
        settings_mod.set_browse_llm_provider("ollama")
        settings_mod.set_browse_llm_model("  llama3.2 ")
        settings_mod.set_browse_llm_base_url("http://gpu-box.internal:11434")
        data = client.get("/api/settings").get_json()
        assert (data["browse_labeler"], data["browse_llm_provider"], data["browse_llm_model"]) == (
            "llm",
            "ollama",
            "llama3.2",
        )
        assert "browse_llm_base_url" not in data
        assert not any("gpu-box" in str(value) for value in data.values())
        # ...and the library tier, which every signpost build reads, sees all four.
        assert get_setting("signpost_labeler") == "llm"
        assert get_setting("signpost_llm_provider") == "ollama"
        assert get_setting("signpost_llm_model") == "llama3.2"
        assert get_setting("signpost_llm_base_url") == "http://gpu-box.internal:11434"

    def test_the_signpost_labeler_takes_only_a_known_value(self, isolated_settings):
        from vtsearch import settings as settings_mod

        with pytest.raises(ValueError, match="browse_labeler"):
            settings_mod.set_browse_labeler("gpt")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="browse_llm_provider"):
            settings_mod.set_browse_llm_provider("anthropic")  # type: ignore[arg-type]
        assert settings_mod.get_browse_labeler() == "keyphrase"

    def test_projection_compress_takes_only_a_level(self, isolated_settings):
        """The settings file names a level; anything else is refused, never half-read."""
        from vtsearch import settings as settings_mod

        for bad in (True, "on", "Fully"):
            with pytest.raises(ValueError, match="projection_compress"):
                settings_mod.set_projection_compress(bad)  # type: ignore[arg-type]
        assert settings_mod.get_projection_compress() == "off"

    def test_projection_compress_levels_match_the_library(self):
        """The app's level list is the library's: a level added to one must reach the other."""
        from typing import get_args

        from vtscore.projection.gridsnap import COMPRESS_LEVELS
        from vtsearch.settings.models import VALID_PROJECTION_COMPRESS, ProjectionCompress

        assert VALID_PROJECTION_COMPRESS == COMPRESS_LEVELS == get_args(ProjectionCompress)

    def test_browse_labelers_and_providers_match_the_library(self):
        """The settings' labeler and provider lists are the namer module's (#5797)."""
        from typing import get_args

        from vtscore.projection.signpost_namers import LABELERS, LLM_PROVIDERS
        from vtsearch.settings.models import (
            VALID_BROWSE_LABELERS,
            VALID_BROWSE_LLM_PROVIDERS,
            BrowseLabeler,
            BrowseLlmProvider,
        )

        assert VALID_BROWSE_LABELERS == LABELERS == get_args(BrowseLabeler)
        assert VALID_BROWSE_LLM_PROVIDERS == LLM_PROVIDERS == get_args(BrowseLlmProvider)

    def test_autofind_exporter_excluded_from_defaults(self, client):
        res = client.get("/api/settings/defaults")
        assert res.status_code == 200
        data = res.get_json()
        assert "autofind_exporter" not in data
        assert "autofind_exporter_field_values" not in data

    def test_get_defaults(self, client):
        res = client.get("/api/settings/defaults")
        assert res.status_code == 200
        data = res.get_json()
        assert data["volume"] == 1.0
        # Theme defaults to ``"system"``; the frontend resolves this to
        # the OS ``prefers-color-scheme`` at render time.
        assert data["theme"] == "system"
        assert data["calibrate_count"] == 2
        # ``None`` = no explicit split; the per-embedder default applies (#3290).
        assert data["calibration_fraction"] is None
        assert isinstance(data["focus_mode_left"], dict)
        for v in data["focus_mode_left"].values():
            assert v == "click"
        assert isinstance(data["focus_mode_right"], dict)
        for v in data["focus_mode_right"].values():
            assert v == "click"
        assert "autofind_detectors" not in data
        assert "saved_datasets_dir" not in data
        assert "detectors_dir" not in data

    def test_update_import_defaults_by_media_type(self, client):
        # PUT round-trips the nested defaults dict through the JSON
        # schema, then GET sees the same value (proving the field
        # reaches the per-user JSON store).
        payload = {
            "import_defaults_by_media_type": {
                "image": {
                    "embedder": "siglip",
                    "clipper": "image_grid_clipper",
                    "clipper_params": {"rows": 2, "cols": 2},
                    "source_specs": [
                        {
                            "source_type": "video",
                            "converter": "video_to_image",
                            "params": {"n_clips": "3"},
                        },
                    ],
                },
            },
        }
        res = client.put("/api/settings", json=payload)
        assert res.status_code == 200
        assert res.get_json()["import_defaults_by_media_type"] == payload["import_defaults_by_media_type"]

        res2 = client.get("/api/settings")
        assert res2.get_json()["import_defaults_by_media_type"] == payload["import_defaults_by_media_type"]

    def test_get_defaults_import_defaults_empty(self, client):
        # Factory defaults: nothing saved means an empty dict, not a
        # missing key; the frontend reads ``settings.import_defaults...``
        # directly and shouldn't have to defend against ``undefined``.
        res = client.get("/api/settings/defaults")
        assert res.status_code == 200
        assert res.get_json().get("import_defaults_by_media_type") == {}

    def test_update_show_metadata(self, client):
        res = client.put("/api/settings", json={"show_metadata": False})
        assert res.status_code == 200
        assert res.get_json()["show_metadata"] is False

        # Verify it persisted
        res2 = client.get("/api/settings")
        assert res2.get_json()["show_metadata"] is False

    def test_update_show_metadata_true(self, client):
        client.put("/api/settings", json={"show_metadata": False})
        res = client.put("/api/settings", json={"show_metadata": True})
        assert res.status_code == 200
        assert res.get_json()["show_metadata"] is True

    def test_toasty_hints_start_shown(self, client):
        """No hint is hidden until the user hides it (#4680)."""
        data = client.get("/api/settings").get_json()
        assert data["hide_all_hints"] is False
        assert data["hidden_hints"] == []

    def test_hide_one_hint_then_show_all(self, client):
        res = client.put("/api/settings", json={"hidden_hints": ["add-dataset"]})
        assert res.status_code == 200
        assert res.get_json()["hidden_hints"] == ["add-dataset"]

        res = client.put("/api/settings", json={"hide_all_hints": True})
        assert res.get_json()["hide_all_hints"] is True
        assert res.get_json()["hidden_hints"] == ["add-dataset"]

        # Settings' Show All clears both in one write.
        res = client.put("/api/settings", json={"hide_all_hints": False, "hidden_hints": []})
        assert res.status_code == 200
        data = client.get("/api/settings").get_json()
        assert data["hide_all_hints"] is False
        assert data["hidden_hints"] == []

    def test_hidden_hints_must_be_a_list_of_strings(self, client):
        res = client.put("/api/settings", json={"hidden_hints": "add-dataset"})
        assert res.status_code == 422

    def test_used_features_start_empty_and_clear_with_show_all(self, client):
        """A feature's first use retires the hint that teaches it; Show All brings it back (#5360)."""
        assert client.get("/api/settings").get_json()["used_features"] == []

        res = client.put("/api/settings", json={"used_features": ["browse-pan-zoom"]})
        assert res.status_code == 200
        assert res.get_json()["used_features"] == ["browse-pan-zoom"]

        res = client.put("/api/settings", json={"hide_all_hints": False, "hidden_hints": [], "used_features": []})
        assert res.status_code == 200
        assert client.get("/api/settings").get_json()["used_features"] == []

    def test_used_features_must_be_a_list_of_strings(self, client):
        res = client.put("/api/settings", json={"used_features": "browse-pan-zoom"})
        assert res.status_code == 422

    def test_update_grid_icon_size_left_per_type(self, client):
        res = client.put("/api/settings", json={"grid_icon_size_left": {"audio": "XS", "image": "XL"}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["grid_icon_size_left"]["audio"] == "XS"
        assert data["grid_icon_size_left"]["image"] == "XL"

        res2 = client.get("/api/settings")
        assert res2.get_json()["grid_icon_size_left"]["audio"] == "XS"

    def test_update_grid_icon_size_left_scalar(self, client):
        res = client.put("/api/settings", json={"grid_icon_size_left": "L"})
        assert res.status_code == 200
        data = res.get_json()
        for v in data["grid_icon_size_left"].values():
            assert v == "L"

    def test_update_grid_icon_size_left_invalid(self, client):
        res = client.put("/api/settings", json={"grid_icon_size_left": {"audio": "HUGE"}})
        assert res.status_code == 400

    def test_update_grid_icon_size_left_invalid_scalar(self, client):
        res = client.put("/api/settings", json={"grid_icon_size_left": "invalid"})
        assert res.status_code == 400

    def test_update_grid_icon_size_right_per_type(self, client):
        res = client.put("/api/settings", json={"grid_icon_size_right": {"audio": "S", "video": "L"}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["grid_icon_size_right"]["audio"] == "S"
        assert data["grid_icon_size_right"]["video"] == "L"

        res2 = client.get("/api/settings")
        assert res2.get_json()["grid_icon_size_right"]["audio"] == "S"

    def test_update_grid_icon_size_right_invalid(self, client):
        res = client.put("/api/settings", json={"grid_icon_size_right": {"audio": "TINY"}})
        assert res.status_code == 400

    def test_get_settings_includes_grid_icon_size(self, client):
        res = client.get("/api/settings")
        assert res.status_code == 200
        data = res.get_json()
        assert "grid_icon_size_left" in data
        assert "grid_icon_size_right" in data

    def test_update_grid_icon_size_popup_per_type(self, client):
        res = client.put("/api/settings", json={"grid_icon_size_popup": {"audio": "S", "video": "L"}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["grid_icon_size_popup"]["audio"] == "S"
        assert data["grid_icon_size_popup"]["video"] == "L"

        res2 = client.get("/api/settings")
        assert res2.get_json()["grid_icon_size_popup"]["audio"] == "S"

    def test_update_grid_icon_size_popup_invalid(self, client):
        res = client.put("/api/settings", json={"grid_icon_size_popup": {"audio": "TINY"}})
        assert res.status_code == 400

    def test_update_grid_icon_size_picker_per_type(self, client):
        """New Detector's example picker sizes its grid apart from the panels and popup (#5465)."""
        res = client.put("/api/settings", json={"grid_icon_size_picker": {"face": "xl", "image": "S"}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["grid_icon_size_picker"] == {"face": "XL", "image": "S"}
        assert data["grid_icon_size_popup"].get("face") is None

        assert client.get("/api/settings").get_json()["grid_icon_size_picker"]["face"] == "XL"

    def test_update_grid_icon_size_results_per_type(self, client):
        """The Find Results list's own size buttons (#5464): no other grid moves."""
        res = client.put("/api/settings", json={"grid_icon_size_results": {"image": "l"}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["grid_icon_size_results"] == {"image": "L"}
        assert data["grid_icon_size_picker"].get("image") is None
        assert client.get("/api/settings").get_json()["grid_icon_size_results"]["image"] == "L"
        assert client.put("/api/settings", json={"grid_icon_size_results": {"image": "HUGE"}}).status_code == 400

    def test_update_grid_icon_size_picker_invalid(self, client):
        res = client.put("/api/settings", json={"grid_icon_size_picker": {"face": "HUGE"}})
        assert res.status_code == 400

    def test_update_popup_preview_size_per_type(self, client):
        res = client.put("/api/settings", json={"popup_preview_size": {"image": 320, "video": 480}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["popup_preview_size"]["image"] == 320
        assert data["popup_preview_size"]["video"] == 480

        res2 = client.get("/api/settings")
        assert res2.get_json()["popup_preview_size"]["image"] == 320

    def test_update_popup_preview_size_clamps_out_of_range(self, client):
        # Values outside POPUP_PREVIEW_SIZE_PX (96..720) clamp rather than reject.
        res = client.put("/api/settings", json={"popup_preview_size": {"image": 5000, "video": 1}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["popup_preview_size"]["image"] == 720
        assert data["popup_preview_size"]["video"] == 96

    def test_update_popup_metadata_shown_per_type(self, client):
        res = client.put("/api/settings", json={"popup_metadata_shown": {"image": False, "video": True}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["popup_metadata_shown"]["image"] is False
        assert data["popup_metadata_shown"]["video"] is True

        res2 = client.get("/api/settings")
        assert res2.get_json()["popup_metadata_shown"]["image"] is False

    def test_update_focus_mode_left_per_type(self, client):
        res = client.put("/api/settings", json={"focus_mode_left": {"audio": "hover", "image": "click"}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["focus_mode_left"]["audio"] == "hover"
        assert data["focus_mode_left"]["image"] == "click"

        # Verify it persisted
        res2 = client.get("/api/settings")
        assert res2.get_json()["focus_mode_left"]["audio"] == "hover"

    def test_update_focus_mode_left_legacy_scalar(self, client):
        res = client.put("/api/settings", json={"focus_mode_left": "hover"})
        assert res.status_code == 200
        data = res.get_json()
        # All types should now be "hover"
        for v in data["focus_mode_left"].values():
            assert v == "hover"

    def test_update_focus_mode_left_invalid(self, client):
        res = client.put("/api/settings", json={"focus_mode_left": {"audio": "invalid"}})
        assert res.status_code == 400

    def test_update_focus_mode_left_invalid_scalar(self, client):
        res = client.put("/api/settings", json={"focus_mode_left": "invalid"})
        assert res.status_code == 400

    def test_update_focus_mode_right_per_type(self, client):
        res = client.put("/api/settings", json={"focus_mode_right": {"audio": "hover", "video": "click"}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["focus_mode_right"]["audio"] == "hover"
        assert data["focus_mode_right"]["video"] == "click"

        # Verify it persisted
        res2 = client.get("/api/settings")
        assert res2.get_json()["focus_mode_right"]["audio"] == "hover"

    def test_update_focus_mode_right_legacy_scalar(self, client):
        res = client.put("/api/settings", json={"focus_mode_right": "hover"})
        assert res.status_code == 200
        data = res.get_json()
        for v in data["focus_mode_right"].values():
            assert v == "hover"

    def test_update_focus_mode_right_invalid(self, client):
        res = client.put("/api/settings", json={"focus_mode_right": {"audio": "invalid"}})
        assert res.status_code == 400

    def test_get_settings_includes_focus_modes(self, client):
        res = client.get("/api/settings")
        assert res.status_code == 200
        data = res.get_json()
        assert "focus_mode_left" in data
        assert isinstance(data["focus_mode_left"], dict)
        assert "focus_mode_right" in data
        assert isinstance(data["focus_mode_right"], dict)

    # --- Panel percentage API tests ---

    def test_update_panel_pct_left_per_type(self, client):
        res = client.put("/api/settings", json={"panel_pct_left": {"audio": 200, "image": 350}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["panel_pct_left"]["audio"] == 200
        assert data["panel_pct_left"]["image"] == 350

        res2 = client.get("/api/settings")
        assert res2.get_json()["panel_pct_left"]["audio"] == 200

    def test_update_panel_pct_right_per_type(self, client):
        res = client.put("/api/settings", json={"panel_pct_right": {"audio": 250, "video": 400}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["panel_pct_right"]["audio"] == 250
        assert data["panel_pct_right"]["video"] == 400

    def test_update_panel_pct_left_scalar(self, client):
        res = client.put("/api/settings", json={"panel_pct_left": 300})
        assert res.status_code == 200
        for v in res.get_json()["panel_pct_left"].values():
            assert v == 300

    def test_update_panel_pct_left_invalid(self, client):
        res = client.put("/api/settings", json={"panel_pct_left": {"audio": "invalid"}})
        assert res.status_code == 400

    def test_update_panel_pct_left_out_of_range(self, client):
        res = client.put("/api/settings", json={"panel_pct_left": 100})
        assert res.status_code == 400
        res = client.put("/api/settings", json={"panel_pct_left": 20000})
        assert res.status_code == 400

    def test_update_panel_pct_left_wide_panel(self, client):
        """Widths above the old 500px cap persist (frontend resize allows them)."""
        res = client.put("/api/settings", json={"panel_pct_left": {"image": 520}})
        assert res.status_code == 200
        assert res.get_json()["panel_pct_left"]["image"] == 520

    def test_get_settings_includes_panel_pct(self, client):
        res = client.get("/api/settings")
        assert res.status_code == 200
        data = res.get_json()
        assert "panel_pct_left" in data
        assert isinstance(data["panel_pct_left"], dict)
        assert "panel_pct_right" in data
        assert isinstance(data["panel_pct_right"], dict)

    def test_update_autopilot_top_greens(self, client):
        res = client.put("/api/settings", json={"autopilot_top_greens": 20})
        assert res.status_code == 200
        assert res.get_json()["autopilot_top_greens"] == 20

        res2 = client.get("/api/settings")
        assert res2.get_json()["autopilot_top_greens"] == 20

    def test_update_autopilot_top_greens_clamped(self, client):
        res = client.put("/api/settings", json={"autopilot_top_greens": 0})
        assert res.status_code == 200
        assert res.get_json()["autopilot_top_greens"] == 1

    def test_update_autopilot_top_greens_invalid(self, client):
        res = client.put("/api/settings", json={"autopilot_top_greens": "not a number"})
        assert res.status_code == 422

    def test_update_autopilot_hard_reds(self, client):
        res = client.put("/api/settings", json={"autopilot_hard_reds": 15})
        assert res.status_code == 200
        assert res.get_json()["autopilot_hard_reds"] == 15

        res2 = client.get("/api/settings")
        assert res2.get_json()["autopilot_hard_reds"] == 15

    def test_update_autopilot_hard_reds_clamped(self, client):
        res = client.put("/api/settings", json={"autopilot_hard_reds": 0})
        assert res.status_code == 200
        assert res.get_json()["autopilot_hard_reds"] == 1

    def test_update_autopilot_hard_reds_invalid(self, client):
        res = client.put("/api/settings", json={"autopilot_hard_reds": "not a number"})
        assert res.status_code == 422

    def test_update_autopilot_enabled(self, client):
        res = client.put("/api/settings", json={"autopilot_enabled": False})
        assert res.status_code == 200
        assert res.get_json()["autopilot_enabled"] is False

        res2 = client.get("/api/settings")
        assert res2.get_json()["autopilot_enabled"] is False

    def test_update_autopilot_enabled_true(self, client):
        client.put("/api/settings", json={"autopilot_enabled": False})
        res = client.put("/api/settings", json={"autopilot_enabled": True})
        assert res.status_code == 200
        assert res.get_json()["autopilot_enabled"] is True

    def test_side_panel_hides_round_trip(self, client):
        defaults = client.get("/api/settings/defaults").get_json()
        assert defaults["hide_left_panel"] is True
        assert defaults["hide_right_panel"] is True

        res = client.put("/api/settings", json={"hide_left_panel": False})
        assert res.status_code == 200
        data = client.get("/api/settings").get_json()
        assert data["hide_left_panel"] is False
        assert data["hide_right_panel"] is True

    def test_face_compare_round_trip(self, client):
        assert client.get("/api/settings/defaults").get_json()["face_compare"] is True

        res = client.put("/api/settings", json={"face_compare": False})
        assert res.status_code == 200
        assert client.get("/api/settings").get_json()["face_compare"] is False

    def test_face_even_out_round_trip(self, client):
        defaults = client.get("/api/settings/defaults").get_json()["face_even_out"]
        assert defaults["exposure"] is True and defaults["greyscale_both"] is False

        choices = {**defaults, "contrast": False, "greyscale_both": True}
        res = client.put("/api/settings", json={"face_even_out": choices})
        assert res.status_code == 200
        assert client.get("/api/settings").get_json()["face_even_out"] == choices

    def test_face_even_out_rejects_a_non_boolean(self, client):
        res = client.put("/api/settings", json={"face_even_out": {"exposure": "maybe"}})
        assert res.status_code == 422

    def test_update_autopilot_goal_diversity(self, client):
        res = client.put("/api/settings", json={"autopilot_goal_diversity": 60})
        assert res.status_code == 200
        assert res.get_json()["autopilot_goal_diversity"] == 60

        res2 = client.get("/api/settings")
        assert res2.get_json()["autopilot_goal_diversity"] == 60

    def test_update_autopilot_goal_diversity_clamped(self, client):
        res = client.put("/api/settings", json={"autopilot_goal_diversity": -3})
        assert res.status_code == 200
        assert res.get_json()["autopilot_goal_diversity"] == 0

    def test_update_autopilot_goal_diversity_invalid(self, client):
        res = client.put("/api/settings", json={"autopilot_goal_diversity": "not a number"})
        assert res.status_code == 422

    def test_get_settings_includes_autopilot(self, client):
        res = client.get("/api/settings")
        assert res.status_code == 200
        data = res.get_json()
        assert "autopilot_enabled" in data
        assert "autopilot_top_greens" in data
        assert "autopilot_hard_reds" in data
        assert "autopilot_goal_diversity" in data

    def test_get_defaults_includes_autopilot(self, client):
        res = client.get("/api/settings/defaults")
        assert res.status_code == 200
        data = res.get_json()
        assert data["autopilot_enabled"] is True
        assert data["autopilot_top_greens"] == 3
        assert data["autopilot_hard_reds"] == 4
        assert data["autopilot_goal_diversity"] == 0

    def test_get_defaults_excludes_directory_settings(self, client):
        res = client.get("/api/settings/defaults")
        assert res.status_code == 200
        data = res.get_json()
        assert "saved_datasets_dir" not in data
        assert "detectors_dir" not in data
        assert "detectors_dir" not in data


class TestServerSettingsReadOnly:
    """The read-only "Server" settings tab is fed by GET /api/settings.

    These assert the server-tier keys are exposed on read and ignored on
    write so the frontend can render them as immutable reference values.
    """

    def test_get_settings_includes_server_tier(self, client):
        data = client.get("/api/settings").get_json()
        for key in (
            "saved_datasets_dir",
            "detectors_dir",
            "max_concurrent_dataset_downloads",
            "max_concurrent_dataset_embeddings",
            "autofind_detectors",
            "hidden_plugins",
        ):
            assert key in data, key

    def test_hidden_plugins_reflects_persisted_setting(self, client):
        from vtsearch import settings as settings_mod

        settings_mod.set_cli_hidden_plugins(None)
        try:
            settings_mod.set_hidden_plugins({"converters": ["audio2image"]})
            data = client.get("/api/settings").get_json()
            assert data["hidden_plugins"] == {"converters": ["audio2image"]}
        finally:
            settings_mod.set_cli_hidden_plugins(None)

    def test_hidden_plugins_unions_cli_flags(self, client):
        from vtsearch import settings as settings_mod

        settings_mod.set_cli_hidden_plugins(None)
        try:
            settings_mod.set_hidden_plugins({"converters": ["audio2image"]})
            settings_mod.add_cli_hidden_plugin("converters", "video2image")
            settings_mod.add_cli_hidden_plugin("embedders", "clap")
            data = client.get("/api/settings").get_json()
            # Effective view: persisted ∪ CLI, names sorted within each family.
            assert data["hidden_plugins"]["converters"] == ["audio2image", "video2image"]
            assert data["hidden_plugins"]["embedders"] == ["clap"]
        finally:
            settings_mod.set_cli_hidden_plugins(None)

    def test_hidden_plugins_is_not_writable_via_api(self, client):
        from vtsearch import settings as settings_mod

        settings_mod.set_cli_hidden_plugins(None)
        try:
            res = client.put("/api/settings", json={"hidden_plugins": {"embedders": ["clap"]}})
            # Unknown-on-write key is silently dropped (schema excludes it).
            assert res.status_code == 200
            assert settings_mod.get_hidden_plugins() == {}
            assert res.get_json()["hidden_plugins"] == {}
        finally:
            settings_mod.set_cli_hidden_plugins(None)


class TestBrowserSettings:
    """Per-media-type VTSBrowse prefs: colormap and cell size.

    (Bin shape is *not* a stored preference — it is derived from the media
    type — so there is nothing to update here for it.)
    """

    def test_update_browse_colormap_per_type(self, client):
        res = client.put("/api/settings", json={"browse_colormap": {"audio": "ocean", "image": "heat"}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["browse_colormap"]["audio"] == "ocean"
        assert data["browse_colormap"]["image"] == "heat"
        assert client.get("/api/settings").get_json()["browse_colormap"]["audio"] == "ocean"

    def test_update_browse_colormap_invalid(self, client):
        res = client.put("/api/settings", json={"browse_colormap": {"audio": "rainbow"}})
        assert res.status_code == 400

    def test_update_browse_icon_size_per_type(self, client):
        res = client.put("/api/settings", json={"browse_icon_size": {"audio": "XL", "image": "XS"}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["browse_icon_size"]["audio"] == "XL"
        assert data["browse_icon_size"]["image"] == "XS"

    def test_update_browse_icon_size_is_uppercased(self, client):
        # Mirrors grid_icon_size: lowercase input is normalised to the enum.
        res = client.put("/api/settings", json={"browse_icon_size": {"audio": "l"}})
        assert res.status_code == 200
        assert res.get_json()["browse_icon_size"]["audio"] == "L"

    def test_update_browse_icon_size_invalid(self, client):
        res = client.put("/api/settings", json={"browse_icon_size": {"audio": "huge"}})
        assert res.status_code == 400

    def test_update_browse_icon_size_accepts_larger_levels(self, client):
        # The browse canvas walks nine zoom levels (XS..5XL), four beyond the
        # grid icon size's XS..XL; the backend must accept the larger labels the
        # bigger/smaller buttons persist.
        res = client.put("/api/settings", json={"browse_icon_size": {"audio": "2XL", "image": "5xl"}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["browse_icon_size"]["audio"] == "2XL"
        assert data["browse_icon_size"]["image"] == "5XL"

    def test_update_browse_thumbnail_border_per_type(self, client):
        res = client.put("/api/settings", json={"browse_thumbnail_border": {"image": 3, "video": 0}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["browse_thumbnail_border"]["image"] == 3
        assert data["browse_thumbnail_border"]["video"] == 0
        # The written value persists across a fresh read (the frontend sends the
        # full merged map; the backend stores it verbatim).
        assert client.get("/api/settings").get_json()["browse_thumbnail_border"]["image"] == 3

    def test_update_browse_thumbnail_border_clamped(self, client):
        # Out-of-range values are clamped into 0..8 rather than rejected.
        res = client.put("/api/settings", json={"browse_thumbnail_border": {"image": 100, "video": -5}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["browse_thumbnail_border"]["image"] == 8
        assert data["browse_thumbnail_border"]["video"] == 0

    def test_update_browse_signpost_captioner_per_type(self, client):
        res = client.put("/api/settings", json={"browse_signpost_captioner": {"image": True, "audio": False}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["browse_signpost_captioner"]["image"] is True
        assert data["browse_signpost_captioner"]["audio"] is False
        # Persists across a fresh read.
        assert client.get("/api/settings").get_json()["browse_signpost_captioner"]["image"] is True

    def test_update_browse_mouse_zooms_per_level_per_type(self, client):
        res = client.put("/api/settings", json={"browse_mouse_zooms_per_level": {"audio": 1, "image": 3}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["browse_mouse_zooms_per_level"]["audio"] == 1
        assert data["browse_mouse_zooms_per_level"]["image"] == 3
        # Persists across a fresh read.
        assert client.get("/api/settings").get_json()["browse_mouse_zooms_per_level"]["audio"] == 1

    def test_update_browse_mouse_zooms_per_level_clamped(self, client):
        # Out-of-range values are clamped into 1..3 rather than rejected.
        res = client.put("/api/settings", json={"browse_mouse_zooms_per_level": {"audio": 0, "image": 9}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["browse_mouse_zooms_per_level"]["audio"] == 1
        assert data["browse_mouse_zooms_per_level"]["image"] == 3

    def test_update_browse_signposts_per_type(self, client):
        res = client.put("/api/settings", json={"browse_signposts": {"audio": False, "image": True}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["browse_signposts"]["audio"] is False
        assert data["browse_signposts"]["image"] is True
        # Persists across a fresh read.
        assert client.get("/api/settings").get_json()["browse_signposts"]["audio"] is False

    def test_browse_graphics_defaults_to_auto(self, client):
        # A global scalar (not a per-media dict): it describes the client's
        # rendering capability, not anything about the data.
        assert client.get("/api/settings").get_json()["browse_graphics"] == "auto"
        assert client.get("/api/settings/defaults").get_json()["browse_graphics"] == "auto"

    @pytest.mark.parametrize("mode", ["auto", "full", "reduced"])
    def test_update_browse_graphics(self, client, mode):
        res = client.put("/api/settings", json={"browse_graphics": mode})
        assert res.status_code == 200
        assert res.get_json()["browse_graphics"] == mode
        # Persists across a fresh read.
        assert client.get("/api/settings").get_json()["browse_graphics"] == mode

    def test_update_browse_graphics_rejects_unknown_mode(self, client):
        res = client.put("/api/settings", json={"browse_graphics": "turbo"})
        assert res.status_code == 422
        # The rejected write leaves the stored value untouched.
        assert client.get("/api/settings").get_json()["browse_graphics"] == "auto"

    def test_update_bin_details_docked_per_type(self, client):
        res = client.put("/api/settings", json={"bin_details_docked": {"audio": True, "image": False}})
        assert res.status_code == 200
        data = res.get_json()
        assert data["bin_details_docked"]["audio"] is True
        assert data["bin_details_docked"]["image"] is False
        # Persists across a fresh read.
        assert client.get("/api/settings").get_json()["bin_details_docked"]["audio"] is True

    def test_update_browse_details_panel_width(self, client):
        res = client.put("/api/settings", json={"browse_details_panel_width": 420})
        assert res.status_code == 200
        assert res.get_json()["browse_details_panel_width"] == 420
        assert client.get("/api/settings").get_json()["browse_details_panel_width"] == 420

    def test_browse_details_panel_width_clamps_out_of_range(self, client):
        # Values outside the 220..800 clamp are pulled back into range.
        res = client.put("/api/settings", json={"browse_details_panel_width": 5000})
        assert res.status_code == 200
        assert res.get_json()["browse_details_panel_width"] == 800
        res2 = client.put("/api/settings", json={"browse_details_panel_width": 1})
        assert res2.status_code == 200
        assert res2.get_json()["browse_details_panel_width"] == 220

    def test_get_settings_includes_browser_prefs(self, client):
        data = client.get("/api/settings").get_json()
        # Present as (possibly empty) dicts so the frontend can index by type.
        for key in (
            "browse_colormap",
            "browse_icon_size",
            "browse_thumbnail_border",
            "browse_mouse_zooms_per_level",
            "browse_signposts",
            "bin_details_docked",
        ):
            assert key in data
            assert isinstance(data[key], dict)

    def test_defaults_have_empty_browser_prefs(self, client):
        data = client.get("/api/settings/defaults").get_json()
        for key in (
            "browse_colormap",
            "browse_icon_size",
            "browse_thumbnail_border",
            "browse_mouse_zooms_per_level",
            "browse_signposts",
            "bin_details_docked",
        ):
            assert data.get(key, {}) == {}


class TestSettingsUpdateAtomicity:
    """A rejected PUT must leave *every* key in the body unchanged.

    Each setter persists immediately, so applying keys as the body was
    iterated meant a 400 on a later key kept the earlier keys' writes --
    with JSON key order silently deciding which ones stuck, and the client
    (which reads a 400 as "nothing changed") left out of sync. The route
    now validates the whole body before writing any of it.
    """

    def test_custom_setter_400_rolls_back_nothing(self, client):
        from vtsearch import settings as settings_mod

        client.put("/api/settings", json={"volume": 0.25})
        # An unknown embedder aborts 400 from a custom setter; ``volume``
        # comes first in the body and must not have been committed.
        res = client.put(
            "/api/settings",
            json={"volume": 0.9, "solo_embedder_per_media_type": {"image": "no_such_embedder"}},
        )
        assert res.status_code == 400
        assert settings_mod.get_volume() == 0.25
        assert client.get("/api/settings").get_json()["volume"] == 0.25

    def test_scalar_setter_400_rolls_back_nothing(self, client):
        from vtsearch import settings as settings_mod

        client.put("/api/settings", json={"theme": "dark"})
        res = client.put("/api/settings", json={"theme": "light", "browse_colormap": {"audio": "rainbow"}})
        assert res.status_code == 400
        assert settings_mod.get_theme() == "dark"

    def test_key_order_does_not_change_the_outcome(self, client):
        """The failing key coming *first* must reject the same way."""
        from vtsearch import settings as settings_mod

        client.put("/api/settings", json={"volume": 0.25})
        res = client.put(
            "/api/settings",
            json={"solo_embedder_per_media_type": {"image": "no_such_embedder"}, "volume": 0.9},
        )
        assert res.status_code == 400
        assert settings_mod.get_volume() == 0.25

    def test_valid_multi_key_body_still_applies_every_key(self, client):
        res = client.put("/api/settings", json={"volume": 0.6, "theme": "dark", "show_metadata": True})
        assert res.status_code == 200
        data = client.get("/api/settings").get_json()
        assert data["volume"] == 0.6
        assert data["theme"] == "dark"
        assert data["show_metadata"] is True

    def test_unknown_exporter_400_leaves_earlier_keys_untouched(self, client):
        from vtsearch import settings as settings_mod

        client.put("/api/settings", json={"volume": 0.25})
        res = client.put("/api/settings", json={"volume": 0.9, "autofind_exporter": "no_such_exporter"})
        assert res.status_code == 400
        assert "Unknown exporter" in res.get_json()["message"]
        assert settings_mod.get_volume() == 0.25
