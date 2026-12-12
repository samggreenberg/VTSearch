"""Pytest conftest for the *library-only* test suite under ``tests_lib/``.

These tests exercise the ``vtscore`` candidate subpackages without booting
Flask and without importing ``vtsearch`` at all — see ``tests_lib/__init__.py``
for the two gates that hold that line.  Everything the two suites
share — the group-marker hook, the fake embedders, the tmp-path widener, the
example-media redirect, the embedder stub fixture, the bulk of the reset fixture
and the end-of-run summary printer — lives in ``tests_shared`` and is imported
by both conftests, so the two can no longer drift (issue #3424).  What stays
here is library-tier only: the Flask blocker, the native-thread caps, and the
library-only ``CoreConfig`` builder.  The app-tier fixtures (``client``,
``isolated_settings``, ``_set_login_provider``, app-tier registry resets) are
deliberately absent.

Seam 7 ("Test suite") of ``../vtscore/docs/architecture.md``.
"""

from __future__ import annotations

# Must run before ANY other import in this file: under ``-n auto`` the xdist
# workers are separate processes that inherit the environment but not the
# controller's ``sys.meta_path``, and this conftest is the first thing a
# worker imports.  Installing the Flask blocker here is what makes
# ``./run-tests.sh vtscore-clean`` actually cover the library code (the
# controller-side install in ``scripts/gates/check-vtscore-clean.py`` would
# otherwise only see this file's own imports).  No-op unless the gate set
# ``VTSEARCH_BLOCK_FLASK``.
from tests_lib.flask_blocker import install_if_requested as _install_flask_blocker

_install_flask_blocker()

# Cap native math threads BEFORE numpy/torch are imported.  The app tier sets
# the same default at the top of ``tests/conftest.py`` (before it imports
# ``app``); a ``tests_lib``-only run never loads that file, and the fallback
# (``ensure_torch_configured``) only fires from embedder paths the suite stubs
# out — so torch fell back to one intra-op thread *per core*.  Under ``-n auto``
# that is workers x cores native threads fighting over the same cores, and it
# is not a small effect: ``pytest tests_lib/detectors`` alone went 130s -> 51s
# on a 4-vCPU box when these were set.  Resolved the same way ``app.py`` does
# so an explicit ``VTSEARCH_TORCH_THREADS`` override still wins.
import os  # noqa: E402

_torch_threads = str(max(1, int(os.environ.get("VTSEARCH_TORCH_THREADS", "1"))))
# Publish it too: when both trees run together and this conftest loads first,
# ``tests/conftest.py`` then imports ``app``, whose prelude *overwrites* OMP/MKL
# with ``VTSEARCH_TORCH_THREADS`` or, if unset, the whole CPU allocation.
os.environ.setdefault("VTSEARCH_TORCH_THREADS", _torch_threads)
os.environ.setdefault("OMP_NUM_THREADS", _torch_threads)
os.environ.setdefault("MKL_NUM_THREADS", _torch_threads)

# Give the session its own VTSEARCH_DATA_DIR before ``vtscore.config`` below
# resolves DATA_DIR from it. The inherited value may be the live app's data
# (#4706); see tests_shared/data_dir.py.
from tests_shared.data_dir import isolate_data_dir  # noqa: E402

isolate_data_dir()

# Commit unsigned in the repos tests make: a signer that hiccups otherwise fails
# an unrelated test (see tests_shared/git_env.py).
from tests_shared.git_env import unsign_test_commits  # noqa: E402

unsign_test_commits()

from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

import vtscore.config as config  # noqa: E402
from tests_shared.embedding_stubs import (  # noqa: E402
    fake_embed_audio as _fake_embed_audio,
    make_stub_embedding_models_fixture,
)
from tests_shared.pass_cache import (  # noqa: E402
    configure_pass_cache,
    deselect_cached_passes,
    finish_pass_cache,
    note_worker_reused,
    record_pass_report,
)
from tests_shared.pytest_plumbing import LIB_GROUPS, add_group_markers, print_summary_and_exit  # noqa: E402
from tests_shared.xdist_plumbing import (  # noqa: E402
    make_crash_safe_scheduler,
    restore_xdist_group_suffix,
    set_worker_timeout_timer,
)
from tests_shared.state_reset import (  # noqa: E402
    TEST_TRAIN_EPOCHS,  # noqa: F401  (re-exported: tests_lib/config/test_training_budget_isolation.py)
    allow_test_tmp_paths as _allow_test_tmp_paths,  # noqa: F401  (autouse fixture)
    isolated_example_media_dir as _isolated_example_media_dir,  # noqa: F401  (autouse fixture)
    no_face_models as _no_face_models,  # noqa: F401  (autouse fixture)
    capture_startup_host_seams,
    freeze_collected_heap,
    freeze_startup_heap,
    install_startup_contexts,
    pin_training_budget,
    reset_shared_state,
)


def pytest_configure(config):
    """Derive the pass-cache tree key (controller) or read it (xdist worker); see ``tests_shared``."""
    configure_pass_cache(config)


def pytest_collection_modifyitems(items, config):
    """Auto-assign group markers, restore xdist's group suffix (#5356), then drop recorded passes."""
    add_group_markers(items, root_dir_name="tests_lib", groups=LIB_GROUPS)
    restore_xdist_group_suffix(config, items)
    deselect_cached_passes(config, items)


def pytest_collection_finish(session):
    """Freeze the heap collection built, so ``gc.collect()`` stops rescanning it."""
    freeze_collected_heap()


pin_training_budget()


# ---------------------------------------------------------------------------
# Library-only CoreConfig builder.
#
# Library code reads its knobs with ``vtscore.config.get_setting()`` (e.g.
# ``vtscore/datasets/registry.py:get_saved_datasets_dir()``), and a required
# knob with nothing behind it raises RuntimeError.  Outside the Flask app we
# install a stable default that points at the repo's ``data/`` tree and
# uses sensible literals for every knob, the way a library-only consumer
# would.  Tests that need a different value can monkey-patch
# ``vtscore.config.core_config._core_config_builder`` or call
# :func:`register_core_config_builder` themselves.
# ---------------------------------------------------------------------------


def _lib_default_core_config(_settings_path=None):
    data_dir = config.DATA_DIR
    return config.CoreConfig(
        saved_datasets_dir=data_dir / "saved_datasets",
        detectors_dir=data_dir / "detectors",
        max_concurrent_dataset_downloads=1,
        max_concurrent_dataset_embeddings=1,
        autofind_detectors=(),
        dataset_max_age_days=None,
        calibrate_count=10,
        calibration_fraction=0.1,
        enrich_descriptions=False,
        autopilot_goal_diversity=8,
        data_dir=data_dir,
    )


def _install_library_settings() -> None:
    """Answer every setting from the default builder alone, as a library-only consumer.

    When both trees collect in one process, ``app.py`` has already registered
    the app's per-knob getters, and a getter wins over a builder - so they are
    cleared, or library tests would read the app's settings and the CLI's
    ``--settings`` redirect would repoint them.
    """
    from vtscore.config import core_config

    core_config._setting_getters.clear()
    core_config._settings_path_redirect = None
    config.register_core_config_builder(_lib_default_core_config)


_install_library_settings()


# ---------------------------------------------------------------------------
# Stub heavy embedders BEFORE importing anything that touches the registry.
# ---------------------------------------------------------------------------

_EMBED_AUDIO_FILE_TARGET = "tests_lib.fixtures.medias.embed_audio_file"
_patch_embed_audio = patch(_EMBED_AUDIO_FILE_TARGET, side_effect=_fake_embed_audio)
_patch_embed_audio.start()

install_startup_contexts()

from vtscore.media.audio.audio_generator import GENERATOR_SAMPLE_RATE  # noqa: F401, E402
from vtscore.media.audio.audio_generator import generate_wav  # noqa: F401, E402
from vtscore.embedding import initialize_models  # noqa: E402
from vtscore.state.core import get_active_context  # noqa: E402

from tests_lib.fixtures.medias import NUM_MEDIAS, init_medias  # noqa: F401, E402


initialize_models()
init_medias()

_test_medias_snapshot = {k: dict(v) for k, v in get_active_context().medias.items()}

_patch_embed_audio.stop()

# Record the host seams this conftest has just wired, so the per-test reset can
# put them back after a test installs its own (see :mod:`vtscore.host.seams`).
capture_startup_host_seams()

freeze_startup_heap()

# Stub every registered media type and embedder for the whole session.
_stub_embedding_models = make_stub_embedding_models_fixture(_EMBED_AUDIO_FILE_TARGET)


@pytest.fixture(scope="session")
def aac_bytes():
    """A short AAC-in-MP4 (``.m4a``) clip, encoded once per session by ffmpeg.

    AAC is the codec ``libsndfile`` cannot parse at all, so anything decoding
    these bytes is exercising the ffmpeg arm of
    :func:`vtscore.media.audio.decode.decode_audio` — the one that replaced
    librosa's removed ``audioread`` fallback.
    """
    import subprocess

    from vtscore.media.audio.ffmpeg import get_ffmpeg_exe

    try:
        ffmpeg = get_ffmpeg_exe()
    except FileNotFoundError:
        pytest.skip("ffmpeg not available")
    result = subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-c:a",
            "aac",
            "-f",
            "mp4",
            "-movflags",
            "frag_keyframe+empty_moov",
            "pipe:1",
        ],
        input=generate_wav(440.0, 1.0),
        capture_output=True,
        timeout=60,
    )
    if result.returncode != 0 or not result.stdout:
        pytest.skip(f"ffmpeg has no AAC encoder: {result.stderr[:200].decode(errors='replace')}")
    return result.stdout


@pytest.fixture(autouse=True)
def reset_contexts(tmp_path, monkeypatch):
    """Reset all library-tier mutable global state before each test.

    The bulk of it lives in :func:`tests_shared.state_reset.reset_shared_state`,
    which the app-tier ``reset_state`` calls too.  Only the library-tier extras
    are spelled out here: no login provider, no app-tier registries, no settings
    file isolation (the library default ``CoreConfig`` builder above is stable
    for every test), and registry storage redirected to ``tmp_path`` so tests
    can't pollute the repo's ``data/`` tree.
    """
    from vtscore.datasets import registry as ds_reg_mod
    from vtscore.detectors import registry as det_reg_mod

    monkeypatch.setattr(ds_reg_mod, "REGISTRY_PATH", tmp_path / "dataset_registry.json")
    monkeypatch.setattr(det_reg_mod, "REGISTRY_PATH", tmp_path / "detector_registry.json")

    reset_shared_state(_test_medias_snapshot)

    # ``test_torch_config.py`` reloads ``vtscore.config`` to test env-var
    # behaviour, which wipes *every* module-level value this conftest installed
    # at import time.  That file restores its own snapshot now (issue #3101),
    # but re-assert the builder defensively, so any future reload - or any test
    # that writes to ``vtscore.config`` and forgets to restore - cannot silently
    # leave ``get_setting()`` raising for the rest of the session.  (The host
    # seam restore above also puts back any app getters captured at startup in a
    # combined run, so they are cleared again; ``reset_shared_state``
    # re-asserts the training budget for the same reason.)
    _install_library_settings()


@pytest.fixture
def no_balance():
    """No balance, so every line is the Inclusion 0 cut, with no set kept.

    The app always sets a balance (#4413); a library caller can still leave it
    aside (``CoreConfig(beta=None)``).  For tests whose subject is a line no
    preference decides.  ``reset_contexts`` re-registers the default builder
    before the next test, so nothing needs undoing.
    """
    import dataclasses

    config.register_core_config_builder(
        lambda path=None: dataclasses.replace(_lib_default_core_config(path), beta=None)
    )


@pytest.fixture
def schedule_only(monkeypatch):
    """The unchecked line at the balance's cap alone: the mixture's proposal (#4389, #4413) set aside.

    Before any check the line keeps the smaller of the cap and the mixture's
    F-beta argmax; on a fixture corpus of a few dozen synthetic items the
    argmax is whatever the fit says that day.  For tests whose subject is the
    cap, the walk or a carrier of the state, not the mixture - that rule is
    pinned in ``tests_lib/training/test_balance.py``.  Both seams: the package
    name the app's local imports read, and the harness's module binding.
    """
    import vtscore.eval.voting_iterations as harness
    import vtscore.training.thresholds as thresholds

    monkeypatch.setattr(thresholds, "fbeta_count", lambda *_a, **_k: None)
    monkeypatch.setattr(harness, "fbeta_count", lambda *_a, **_k: None)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config):
    """Print the run summary and force-exit (see ``tests_shared``).

    Only runs when ``tests_lib/`` is the *sole* pytest session.  When both
    ``tests/`` and ``tests_lib/`` collect together (a single pytest
    invocation), the app-tier conftest's ``pytest_unconfigure`` handles the
    force-exit and prints the summary; exactly one of the two must.  Detected
    by looking for the app conftest among the registered plugins — when this
    conftest is loaded standalone (``pytest tests_lib/``) the app one is never
    imported.
    """
    plugin_names = {getattr(p, "__name__", "") for p in config.pluginmanager.get_plugins()}
    if any("tests.conftest" in n for n in plugin_names):
        return

    print_summary_and_exit(config, getattr(config, "_vtsearch_lib_exitstatus", 0))


def pytest_runtest_logreport(report):
    """Record a passing phase for the pass cache (controller only; see ``tests_shared``)."""
    record_pass_report(report)


def pytest_sessionfinish(session, exitstatus):
    """Write the pass cache, then stash the exit status so pytest_unconfigure can use it.

    ``session.exitstatus`` rather than the hook's argument: the pass cache turns
    a "no tests collected" exit into 0 when every selected test was already
    recorded, and pytest reads the attribute back after this hook.
    """
    finish_pass_cache(session)
    session.config._vtsearch_lib_exitstatus = session.exitstatus


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    """Loadgroup that survives a dead worker (#4925; see ``tests_shared``)."""
    return make_crash_safe_scheduler(config, log)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """Take a finished xdist worker's pass-cache count (see ``tests_shared``)."""
    note_worker_reused(node)


@pytest.hookimpl(optionalhook=True)
def pytest_timeout_set_timer(item, settings):
    """In an xdist worker, the per-test timeout reports on stderr (#4925; see ``tests_shared``)."""
    return set_worker_timeout_timer(item, settings)
