"""Session bootstrap and per-test reset of ``vtscore``'s process-global state.

Both suites run thousands of tests in a handful of long-lived xdist worker
processes, so every module-level cache, registry and progress tracker in
``vtscore`` is shared between tests and has to be put back before each one.
The sequence below is the whole of that reset for the library tier; each
conftest wraps it with its own tier-specific extras (the app tier's AutoFind
runs, import hooks, login provider and settings isolation; the library tier's
``CoreConfig`` builder and temp registry paths).
"""

from __future__ import annotations

import pytest

from vtscore.host.seams import HostSeams, restore_host_seams

#: Training epochs for the whole test session (production default is 200; 30 is
#: enough for the tiny epoch-trained heads to converge on the small test fixtures).
#: Re-asserted per test by :func:`reset_shared_state` because
#: ``test_torch_config.py`` reloads ``vtscore.config``, which resets every
#: module-level constant to its import-time value — and a leaked 200 silently
#: retrains every later detector fixture on a different budget, which is what
#: made a fully seeded threshold fixture order-dependent (issue #3101).
TEST_TRAIN_EPOCHS = 30

#: Ids of the contexts :func:`reset_shared_state` installs for each test.
_TEST_DATASET_CONTEXT_ID = "_test_default"
_TEST_DETECTOR_CONTEXT_ID = "_test_default_det"


def pin_training_budget() -> None:
    """Pin ``TRAIN_EPOCHS`` to the test budget for the rest of the session.

    Written to the ``vtscore.config`` package *and* to the submodule that
    defines it: ``vtscore.training.mlp`` reads it off the package at call time,
    so the package write is the load-bearing one, but a reload re-executes the
    submodule and leaving the two disagreeing would be a trap for any future
    in-package reader.  Called once at each conftest's import time and again per
    test from :func:`reset_shared_state`.
    """
    import vtscore.config as config
    from vtscore.config import runtime as config_runtime

    config.TRAIN_EPOCHS = config_runtime.TRAIN_EPOCHS = TEST_TRAIN_EPOCHS


def install_startup_contexts() -> None:
    """Create the import-time dataset/detector contexts.

    ``init_medias()`` needs a dataset context to write into, and vote proxies
    need a detector context to delegate to, before the per-test fixture has run
    even once.
    """
    import vtscore.state.core as state_core

    startup_ctx = state_core.DatasetContext("_startup")
    state_core.register_context(startup_ctx)
    state_core.set_thread_dataset_context(startup_ctx)
    startup_det = state_core.DetectorContext("_startup_det")
    state_core.register_detector_context(startup_det)
    state_core.set_thread_detector_context(startup_det)


#: Host seams as the conftest left them at the end of its bootstrap.  Filled by
#: :func:`capture_startup_host_seams` and put back before every test by
#: :func:`reset_shared_state`.  ``None`` until captured, so a suite that never
#: calls the bootstrap simply skips the seam restore rather than wiping seams it
#: never recorded.
_startup_host_seams: HostSeams | None = None


def capture_startup_host_seams() -> None:
    """Record the host seams the conftest has just finished installing.

    Must run *after* the tier has wired its seams - for the app tier that means
    after ``import app`` has run its ``register_app_*`` calls, for the library
    tier after the conftest's ``register_core_config_builder``.  Both conftests
    call it beside :func:`freeze_startup_heap`, which is already at that point.

    Deliberately a snapshot rather than a reset: the app tier's tests run
    *against* the real ``vtsearch`` wiring, so resetting the slots to their
    library defaults before each test would strip the seams under test.
    """
    global _startup_host_seams

    from vtscore.host.seams import capture_host_seams

    _startup_host_seams = capture_host_seams()


def freeze_startup_heap() -> None:
    """Exclude the import-time heap from garbage-collection scans.

    Torch, the registries and the test medias all live for the whole session
    anyway.  Production code sprinkles ``gc.collect()`` through the dataset-load
    pipeline for memory hygiene on huge datasets; with the multi-hundred-MB
    startup heap unfrozen, each of those calls costs ~0.3s of pure scan time in
    tests that load several tiny datasets (combine, staging, promote).
    """
    import gc

    gc.collect()
    gc.freeze()


_collected_heap_frozen = False


def freeze_collected_heap() -> None:
    """Freeze again once collection is done; call from ``pytest_collection_finish``.

    :func:`freeze_startup_heap` runs at conftest import, *before* collection,
    so everything collection brings in stays in the scanned generations:
    the test modules and whatever they import (sklearn, scipy, pandas, the
    extension-doc AST index, ...) plus ~13k collected items.  All of it lives
    for the whole session, yet every production ``gc.collect()`` rescanned it,
    and that was about a quarter of the suite's test time (issue #4152).

    Both conftests define the hook, so it fires twice when both trees are
    collected; the flag keeps it to one full collection.
    """
    global _collected_heap_frozen
    if _collected_heap_frozen:
        return
    _collected_heap_frozen = True
    freeze_startup_heap()


def reset_shared_state(medias_snapshot) -> None:
    """Reset every ``vtscore`` global that leaks between tests.

    *medias_snapshot* is the deep copy of the generated test medias taken at
    each conftest's import time; it is passed in rather than imported because
    generating them is a tier-specific fixture concern.

    The live mapping to refill is **not** a parameter: it is the ``medias`` dict
    of the default context this function has just registered, so resolving it
    here is both simpler and safer than accepting one.  A caller can only pass a
    mapping it resolved *before* the reset - i.e. the previous test's context -
    unless it hands over a lazily-resolving proxy, and the only such proxy in the
    repo is app-tier (``vtsearch.state_proxies``), which ``tests_lib/`` may not
    import.
    """
    import vtscore.config as config
    import vtscore.state.core as core

    # Put the host seams back first: two of them (the dataset / detector context
    # resolvers) decide which context the rest of this reset - and the test that
    # follows - actually lands on, so a resolver leaked by the previous test
    # would misdirect the contexts registered just below.
    if _startup_host_seams is not None:
        restore_host_seams(_startup_host_seams)

    core.clear_all_contexts()
    default_ctx = core.DatasetContext(_TEST_DATASET_CONTEXT_ID)
    core.register_context(default_ctx)
    core.set_thread_dataset_context(default_ctx)

    core.clear_all_detector_contexts()
    default_det = core.DetectorContext(_TEST_DETECTOR_CONTEXT_ID)
    core.register_detector_context(default_det)
    core.set_thread_detector_context(default_det)

    default_ctx.medias.update({k: dict(v) for k, v in medias_snapshot.items()})

    from vtscore.security.hf_auth import clear_credential

    clear_credential()

    # Drain background jobs (joining any live worker) BEFORE clearing the
    # progress cache: a labeling-status refresh from the previous test writes
    # the status snapshot at the end of its run, so it must be stopped first or
    # its late write would survive the clear and leak into this test.
    from vtscore.concurrency.async_jobs import reset_all_async_jobs_for_tests

    reset_all_async_jobs_for_tests()

    from vtscore.state.sort_results_cache import sort_results_cache

    sort_results_cache.reset_for_tests()

    from vtscore.detectors.labeling_progress import clear_progress_cache

    clear_progress_cache()

    from vtscore.embedding.helpers import clear_text_query_cache

    clear_text_query_cache()

    # ``resolve_device`` is lru_cached for the life of the process.  A test that
    # resolves it under mocked CUDA (``test_torch_config.py``, which shares the
    # worker process) would otherwise leak a cached "cuda" into every later
    # ``train_model`` on a CPU-only box.  ``vtscore.embedding.loader`` binds the
    # function at import, and the ``importlib.reload`` in those tests can leave
    # it holding a *different* function object than the current module
    # attribute — clear both.
    import vtscore.embedding.loader as emb_loader

    config.resolve_device.cache_clear()
    emb_loader.resolve_device.cache_clear()

    # Same reload hazard, for a value that doesn't crash when it leaks.
    pin_training_budget()

    from vtscore.concurrency.progress import (
        clear_thread_progress,
        detector_loading_tasks,
        eval_progress,
        find_progress,
        loading_tasks,
        sort_progress,
    )

    # A test that bound a per-thread progress sink must not leak it into the
    # next one: with the global fallback gone, resolve_progress_callback() reads
    # this and nothing else.
    clear_thread_progress()
    find_progress.update("idle", "", 0, 0, step=None, total_steps=None, error=None)
    sort_progress.update("idle", "", 0, 0, step=None, total_steps=None, error=None)
    eval_progress.update("idle", "", 0, 0, step=None, total_steps=None, error=None)
    # Cancels each task and joins its worker before dropping the entry, so a
    # load still running at the end of the previous test is stopped rather than
    # orphaned.
    loading_tasks.reset_for_tests()
    detector_loading_tasks.reset_for_tests()

    # ...and hand this test fresh load gates regardless, so a worker that
    # outlived the join above holds a permit on a gate nothing will look at
    # again.  Without this the gates' counts are whatever the previous test in
    # the worker process left behind, which made the assertions in
    # ``TestLoadingGates`` a lottery over xdist scheduling (issue #3613).
    from vtscore.datasets.load_workers import reset_load_gates_for_tests

    reset_load_gates_for_tests()

    # Cancel any debounced labelset-source push left over from the previous test
    # so its captured contexts don't fire after this test's reset has dropped
    # them.
    from vtscore.labels.sync import reset_label_sync_for_tests

    reset_label_sync_for_tests()

    # Same for a blur-sidecar write a Blur / Unblur click left queued (#5692):
    # landing it in the next test would write into a tmp dir that test never
    # made, or into one it did.
    from vtscore.datasets.blur_state import reset_blur_writes_for_tests

    reset_blur_writes_for_tests()

    # A bad ``detector_sharing_source`` warns once per name; forget which were
    # warned about, so a test asserting that one warning is not order-dependent.
    from vtscore.labels.sharing import reset_sharing_warnings_for_tests

    reset_sharing_warnings_for_tests()

    # The Browse LLM namers built and the misconfigurations reported (#5797):
    # a stubbed namer cached by one test must not answer the next, and a
    # reason logged once must be logged again for a test that looks for it.
    from vtscore.projection.signpost_namers import reset_namers_for_tests

    reset_namers_for_tests()

    # Same for an Evidence baseline a learned sort left to be drawn (#5120).
    from vtscore.detectors.evidence_baseline import reset_baseline_draws_for_tests

    reset_baseline_draws_for_tests()

    # And the training-domain summaries built and anchors resolved (#5567).
    from vtscore.detectors.domain_summary import reset_domain_summary_caches_for_tests

    reset_domain_summary_caches_for_tests()

    # Drop the TTL-cached detector-file mtimes so a stale entry from a prior
    # test can't suppress a rehydrate in the next one.
    from vtscore.detectors.dataset_sync import reset_mtime_cache_for_tests

    reset_mtime_cache_for_tests()

    # Reset CLI progress format so a test that flips it to "json" can't leak the
    # choice into the next test.
    from vtscore.cli import progress as cli_progress

    cli_progress.set_format("text")

    # Drop notification subscribers: they are process-global, so a test that
    # subscribes a collector (or drives the CLI, which subscribes a printer)
    # would otherwise keep receiving every later test's notifications.
    from vtscore.concurrency.notifications import notifications

    notifications.clear_subscribers()

    from vtscore.datasets.registry import reset_for_tests as reset_dataset_registry
    from vtscore.detectors.registry import reset_for_tests as reset_detector_registry

    reset_dataset_registry()
    reset_detector_registry()

    # The imagekit face-provider registry is process-global too: a test that
    # registers a fake provider (or loads a fake entry point) must not leak it
    # into the next test's ``get_pipeline()``.
    from imagekit.face.pipeline import reset_for_tests as reset_face_providers

    reset_face_providers()

    # ...and the app's cached, initialised pipeline over that registry.
    from vtscore.media.face.imagekit_bridge import reset_for_tests as reset_face_bridge

    reset_face_bridge()

    # ...and the face ball's cached read of its file, and the spaces already warned about (#5497).
    from vtscore.media.face.face_ball import reset_for_tests as reset_face_ball

    reset_face_ball()


@pytest.fixture(autouse=True)
def allow_test_tmp_paths(monkeypatch):
    """Widen ``validate_server_filepath`` to also accept the system temp tree.

    With ``base_dir=None`` (single-user / no-auth mode) ``validate_server_filepath``
    is already unrestricted, so system temp paths pass unchanged.  This wrapper
    only matters for the ``base_dir=None`` path historically; when a specific
    ``base_dir`` is given (e.g. multi-user mode) the restriction is honoured.
    """
    import tempfile
    from pathlib import Path

    import vtscore.security.path_validation as paths_mod

    original = paths_mod.validate_server_filepath

    def _permissive(filepath_str, base_dir=None):
        try:
            return original(filepath_str, base_dir)
        except ValueError:
            # When a specific base_dir is given (multi-user mode) we must honour
            # that restriction; only widen for the unrestricted default case.
            if base_dir is not None:
                raise
            return original(filepath_str, Path(tempfile.gettempdir()))

    monkeypatch.setattr(paths_mod, "validate_server_filepath", _permissive)


@pytest.fixture(autouse=True)
def isolated_example_media_dir(tmp_path, monkeypatch):
    """Point single-user ``example_media_dir()`` at ``tmp_path`` (issue #4271).

    In single-user / no-auth mode the resolver answers ``DATA_DIR / "example_media"``,
    the checkout's real ``data/example_media/``.  Every exemplar a test uploaded,
    copied or wrote through the resolver used to land there and survive the run,
    and the app then listed it as server example media.

    Only the single-user branch is redirected.  Multi-user mode already resolves
    under the login provider's per-user dir, which its tests root at their own
    ``tmp_path``, so that branch still runs the real resolver.  Every caller
    imports ``example_media_dir`` inside the function that uses it, so patching
    the module attribute reaches all of them.
    """
    import vtscore.security.path_validation as paths_mod

    original = paths_mod.example_media_dir
    media_dir = tmp_path / "example_media"

    def _isolated():
        if paths_mod.get_file_access_base_dir() is None:
            return media_dir
        return original()

    monkeypatch.setattr(paths_mod, "example_media_dir", _isolated)


@pytest.fixture(autouse=True)
def no_face_models(tmp_path, monkeypatch):
    """Start every test on a server without face models, whatever this machine has (#5320).

    Face is on exactly when face models are on disk
    (:func:`vtscore.media.face.imagekit_bridge.face_models`): ``IMAGEKIT_FACE_CONFIG``,
    else ``imagekit/face.json`` in the models folder, which the session keeps
    pointing at a developer's real one (:mod:`tests_shared.data_dir`).  Either
    would turn Face on for one machine's run and not another's.  A test that
    wants Face on points ``IMAGEKIT_FACE_CONFIG`` at a config of its own, or
    installs a fake pipeline on the bridge.  No face space has a ball either.
    """
    from vtscore.media.face import imagekit_bridge

    monkeypatch.delenv(imagekit_bridge.CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv("IMAGEKIT_FACE_PROVIDER", raising=False)
    monkeypatch.delenv("IMAGEKIT_EXT_BACKEND", raising=False)
    absent = tmp_path / "no-face-models" / imagekit_bridge.DEFAULT_CONFIG_RELPATH
    monkeypatch.setattr(imagekit_bridge, "default_config_path", lambda: absent)
    # Nor the face ball's floors (#5497): their file sits beside the pipeline config in use
    # (:func:`vtscore.media.face.face_ball.face_ball_path`), so it is absent with it.  A test that
    # wants a space's ball writes one (:func:`tests_shared.face_ball.face_ball_space`).
    from vtscore.media.face import face_ball

    face_ball.reset_for_tests()
