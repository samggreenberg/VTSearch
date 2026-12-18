"""Library-tier tests for the Browse signpost labeler choice (#5797).

Covers ``vtscore.projection.signpost_namers``: reading the labeler and LLM
knobs, the cheap availability checks behind the projection meta, the
signature's namer part, building and probing the LLM namer (with the namer
construction stubbed, so no model or endpoint is involved), and the guard that
ends a fit whose model keeps failing.  The guard runs against toponymy's real
``LLMWrapper``; the real fit is the ``slow`` smoke test's job.
"""

from __future__ import annotations

import json
import logging
from collections import Counter

import pytest

from vtscore.config import core_config
from vtscore.projection import signpost_namers as sn


@pytest.fixture
def knobs(monkeypatch):
    """Set ``signpost_*`` knobs for the test: ``knobs(signpost_labeler="llm", ...)``."""
    monkeypatch.delenv(sn.API_KEY_ENV, raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def _set(**values):
        for name, value in values.items():
            monkeypatch.setitem(core_config._setting_getters, name, lambda value=value: value)

    return _set


@pytest.fixture
def packages(monkeypatch):
    """Pretend exactly the named client packages are installed."""

    def _set(*installed):
        real = sn.util.find_spec

        def find_spec(name, *args, **kwargs):
            if name in sn._PROVIDER_PACKAGES.values():
                return object() if name in installed else None
            return real(name, *args, **kwargs)

        monkeypatch.setattr(sn.util, "find_spec", find_spec)

    return _set


@pytest.fixture
def with_toponymy(monkeypatch):
    """Report toponymy as installed (the availability checks only probe for it)."""
    from vtscore.projection import signpost_build

    monkeypatch.setattr(signpost_build, "signposting_available", lambda: True)


class TestKnobs:
    def test_the_labeler_defaults_to_keyphrase(self):
        assert sn.configured_labeler() == "keyphrase"

    @pytest.mark.parametrize(
        ("value", "expected"), [("llm", "llm"), (" LLM ", "llm"), ("gpt", "keyphrase"), ("", "keyphrase")]
    )
    def test_the_labeler_reads_its_knob(self, knobs, value, expected):
        knobs(signpost_labeler=value)
        assert sn.configured_labeler() == expected

    def test_no_llm_is_configured_by_default(self):
        assert sn.configured_llm() is None

    def test_an_llm_needs_a_known_provider_and_a_model(self, knobs):
        knobs(signpost_llm_provider="openai", signpost_llm_model="")
        assert sn.configured_llm() is None
        knobs(signpost_llm_provider="claude", signpost_llm_model="m")
        assert sn.configured_llm() is None
        knobs(signpost_llm_provider=" Ollama ", signpost_llm_model=" llama3.2 ", signpost_llm_base_url=" http://h:1 ")
        assert sn.configured_llm() == sn.LlmSpec("ollama", "llama3.2", "http://h:1")

    def test_the_spec_signature_names_provider_model_and_prompt_version(self):
        spec = sn.LlmSpec("openai", "qwen2.5-7b", "http://gpu:8000/v1")
        assert spec.signature == f"llm:openai:qwen2.5-7b:v{sn.LLM_PROMPT_VERSION}"
        # The endpoint is not part of it: the same model elsewhere writes the same names.
        assert sn.LlmSpec("openai", "qwen2.5-7b").signature == spec.signature

    def test_the_settings_tier_offers_the_same_labelers_and_providers(self):
        from vtsearch.settings.models import VALID_BROWSE_LABELERS, VALID_BROWSE_LLM_PROVIDERS

        assert VALID_BROWSE_LABELERS == sn.LABELERS
        assert VALID_BROWSE_LLM_PROVIDERS == sn.LLM_PROVIDERS


class TestAvailability:
    def test_unconfigured(self):
        assert "no LLM is configured" in (sn.llm_unavailable_reason(None) or "")

    def test_a_missing_client_package_makes_the_llm_unavailable(self, packages):
        packages()
        reason = sn.llm_unavailable_reason(sn.LlmSpec("ollama", "llama3.2"))
        assert "'ollama' package" in (reason or "")

    def test_openai_itself_needs_a_key(self, knobs, packages, monkeypatch):
        packages("openai")
        spec = sn.LlmSpec("openai", "gpt-4o-mini")
        assert sn.API_KEY_ENV in (sn.llm_unavailable_reason(spec) or "")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        assert sn.llm_unavailable_reason(spec) is None

    def test_a_self_hosted_endpoint_needs_no_key(self, knobs, packages):
        packages("openai")
        assert sn.llm_unavailable_reason(sn.LlmSpec("openai", "qwen", "http://gpu:8000/v1")) is None

    def test_no_labeler_without_toponymy(self, monkeypatch):
        from vtscore.projection import signpost_build

        monkeypatch.setattr(signpost_build, "signposting_available", lambda: False)
        assert sn.available_labelers() == []

    def test_keyphrase_only_until_an_llm_is_usable(self, knobs, packages, with_toponymy):
        packages("openai")
        knobs(signpost_labeler="llm")
        assert sn.available_labelers() == ["keyphrase"]
        assert sn.active_labeler() == "keyphrase"
        assert sn.active_namer_signature() == "keyphrase"

        knobs(signpost_llm_provider="openai", signpost_llm_model="qwen", signpost_llm_base_url="http://gpu:8000/v1")
        assert sn.available_labelers() == ["keyphrase", "llm"]
        assert sn.active_labeler() == "llm"
        assert sn.active_namer_signature() == sn.LlmSpec("openai", "qwen").signature

    def test_a_usable_llm_is_listed_but_not_used_unless_chosen(self, knobs, packages, with_toponymy):
        packages("openai")
        knobs(signpost_llm_provider="openai", signpost_llm_model="qwen", signpost_llm_base_url="http://gpu:8000/v1")
        assert sn.available_labelers() == ["keyphrase", "llm"]
        assert sn.active_labeler() == "keyphrase"

    def test_namer_signature_for_a_built_set(self, knobs):
        knobs(signpost_llm_provider="openai", signpost_llm_model="qwen")
        assert sn.namer_signature("llm") == sn.LlmSpec("openai", "qwen").signature
        assert sn.namer_signature("keyphrase") == "keyphrase"
        assert sn.namer_signature("ground-truth") == "keyphrase"


class FakeNamer:
    """Stands in for a toponymy namer: answers the connectivity probe."""

    model = "fake-model"

    def __init__(self, ok: bool = True):
        self.ok = ok

    def connectivity_status(self):
        if self.ok:
            return {"success": True}
        return {"success": False, "error_type": "ConnectError", "error_message": "connection refused"}


@pytest.fixture
def llm_configured(knobs, packages):
    packages("openai")
    knobs(
        signpost_labeler="llm",
        signpost_llm_provider="openai",
        signpost_llm_model="qwen",
        signpost_llm_base_url="http://gpu:8000/v1",
    )


class TestBuildLlmForFit:
    def test_keyphrase_never_builds_a_namer(self, monkeypatch):
        monkeypatch.setattr(sn, "_construct_namer", lambda spec: pytest.fail("built a namer"))
        assert sn.build_llm_for_fit() is None

    def test_an_unavailable_llm_falls_back_and_says_so_once(self, knobs, packages, caplog, monkeypatch):
        packages()
        knobs(signpost_labeler="llm", signpost_llm_provider="ollama", signpost_llm_model="llama3.2")
        monkeypatch.setattr(sn, "_construct_namer", lambda spec: pytest.fail("built a namer"))
        caplog.set_level(logging.WARNING, logger=sn.__name__)
        assert sn.build_llm_for_fit() is None
        assert sn.build_llm_for_fit() is None
        messages = [r.getMessage() for r in caplog.records]
        assert len(messages) == 1
        assert "'ollama' package" in messages[0] and "keyphrases" in messages[0]

    def test_a_namer_that_cannot_be_built_falls_back(self, llm_configured, monkeypatch, caplog):
        def boom(spec):
            raise OSError("model not found")

        monkeypatch.setattr(sn, "_construct_namer", boom)
        caplog.set_level(logging.WARNING, logger=sn.__name__)
        assert sn.build_llm_for_fit() is None
        assert "model not found" in caplog.text

    def test_an_endpoint_that_does_not_answer_falls_back(self, llm_configured, monkeypatch, caplog):
        monkeypatch.setattr(sn, "_construct_namer", lambda spec: FakeNamer(ok=False))
        caplog.set_level(logging.WARNING, logger=sn.__name__)
        assert sn.build_llm_for_fit() is None
        assert "connection refused" in caplog.text

    def test_an_answering_endpoint_gives_its_namer_built_once(self, llm_configured, monkeypatch):
        built: list[sn.LlmSpec] = []

        def construct(spec):
            built.append(spec)
            return FakeNamer()

        monkeypatch.setattr(sn, "_construct_namer", construct)
        first = sn.build_llm_for_fit()
        assert isinstance(first, FakeNamer)
        assert sn.build_llm_for_fit() is first
        assert built == [sn.LlmSpec("openai", "qwen", "http://gpu:8000/v1")]


# --- the guard (toponymy's real LLMWrapper) ---------------------------------


@pytest.fixture
def toponymy_wrappers(monkeypatch):
    """toponymy's ``llm_wrappers``, with its retry backoff made instant.

    Skips inside a fixture, not at module level: only the worker that runs
    these pays for the import (see test_toponymy_smoke.py).  The backoff lives
    on the class-level retry decorator, so it is patched through
    ``monkeypatch`` and restored for every other test.
    """
    wrappers = pytest.importorskip("toponymy.llm_wrappers")
    for method in (wrappers.LLMWrapper.generate_topic_name, wrappers.LLMWrapper.generate_topic_cluster_names):
        monkeypatch.setattr(method.retry, "sleep", lambda seconds: None)
    return wrappers


_NAMING_PROMPT = "Keywords for this group include: dog bark, puppy\nRecall the output format: topic_name"
_DISAMBIGUATION = {
    "system": 'Respond as {"new_topic_name_mapping": {...}, "topic_specificities": [...]}',
    "user": '"1. dogs":\n- Keywords for this group include: dog\n"2. dogs":\n',
}


def _answer(name: str) -> str:
    return json.dumps({"topic_name": name, "topic_specificity": 0.8})


class ScriptedInner:
    """A toponymy-shaped namer whose answers (or exceptions) are scripted."""

    model = "scripted"
    supports_system_prompts = True
    FAIL_FAST_EXCEPTIONS: tuple = (PermissionError,)

    def __init__(self, *script):
        self.script = list(script)
        self.calls = 0

    def _next(self):
        self.calls += 1
        item = self.script.pop(0) if self.script else _answer("Barking Dogs")
        if isinstance(item, BaseException):
            raise item
        return item

    def _call_llm(self, prompt, temperature, max_tokens):
        return self._next()

    def _call_llm_with_system_prompt(self, system_prompt, user_prompt, temperature, max_tokens):
        return self._next()


class TestGuard:
    def test_answers_pass_through_and_are_counted(self, toponymy_wrappers):
        ticks: list[int] = []
        counts: Counter[str] = Counter()
        mapping = json.dumps(
            {
                "new_topic_name_mapping": {"1. dogs": "Big Dogs", "2. dogs": "Small Dogs"},
                "topic_specificities": [0.5, 0.5],
            }
        )
        inner = ScriptedInner(_answer("Barking Dogs"), mapping)
        guard = sn.guard_llm_namer(inner, lambda: ticks.append(1), counts)

        assert isinstance(guard, toponymy_wrappers.LLMWrapper)
        assert guard.generate_topic_name(_NAMING_PROMPT) == "Barking Dogs"
        assert (
            guard._call_llm_with_system_prompt(_DISAMBIGUATION["system"], _DISAMBIGUATION["user"], 0.4, 64) == mapping
        )
        assert ticks == [1]
        assert counts == Counter({"named": 1, "disambiguation": 1})

    def test_a_passing_failure_is_retried_by_toponymy(self, toponymy_wrappers):
        counts: Counter[str] = Counter()
        inner = ScriptedInner("not json at all", _answer("Rain"))
        guard = sn.guard_llm_namer(inner, None, counts)

        assert guard.generate_topic_name(_NAMING_PROMPT) == "Rain"
        assert counts["llm_failures"] == 1
        assert counts["named"] == 1

    def test_too_many_failures_in_a_row_end_the_fit(self, toponymy_wrappers):
        failures = [ConnectionError("refused")] * sn._MAX_CONSECUTIVE_FAILURES
        counts: Counter[str] = Counter()
        guard = sn.guard_llm_namer(ScriptedInner(*failures), None, counts)

        # Toponymy retries three times per topic, then gives the topic no name
        # (and says so); the fourth failure, on the next topic, trips the guard,
        # and toponymy does not retry that.
        with pytest.warns(UserWarning, match="All retries exhausted"):
            assert guard.generate_topic_name(_NAMING_PROMPT) == ""
        with pytest.raises(sn.LlmNamerTripped, match="refused"):
            guard.generate_topic_name(_NAMING_PROMPT)
        assert counts["llm_failures"] == sn._MAX_CONSECUTIVE_FAILURES

    def test_a_success_resets_the_count(self, toponymy_wrappers):
        script = [ConnectionError("x")] * (sn._MAX_CONSECUTIVE_FAILURES - 1) + [_answer("A")]
        script += [ConnectionError("y")] * (sn._MAX_CONSECUTIVE_FAILURES - 1) + [_answer("B")]
        guard = sn.guard_llm_namer(ScriptedInner(*script))
        names = []
        for _ in range(2):
            for _ in range(sn._MAX_CONSECUTIVE_FAILURES - 1):
                with pytest.raises(ConnectionError):
                    guard._call_llm(_NAMING_PROMPT, 0.4, 64)
            names.append(json.loads(guard._call_llm(_NAMING_PROMPT, 0.4, 64))["topic_name"])
        assert names == ["A", "B"]

    def test_a_fatal_error_ends_the_fit_at_once(self, toponymy_wrappers):
        inner = ScriptedInner(PermissionError("bad API key"))
        guard = sn.guard_llm_namer(inner)
        with pytest.raises(sn.LlmNamerTripped, match="bad API key"):
            guard.generate_topic_name(_NAMING_PROMPT)
        assert inner.calls == 1

    def test_system_prompts_follow_the_inner_namer_except_huggingface(self, toponymy_wrappers):
        assert sn.guard_llm_namer(ScriptedInner()).supports_system_prompts is True

        class HuggingFaceNamer(ScriptedInner):
            pass

        assert sn.guard_llm_namer(HuggingFaceNamer()).supports_system_prompts is False
