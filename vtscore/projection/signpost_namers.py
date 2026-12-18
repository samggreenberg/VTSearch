"""Which namer letters the Browse map, and the LLM one (#5797).

Toponymy names every topic it finds with an ``LLMWrapper``.  Two kinds can
letter a VTSBrowse map:

* ``keyphrase`` — the no-model namer
  (:func:`vtscore.projection.signpost_build.make_keyphrase_namer`): a topic's
  name is its top contrastive keyphrase.  Always available where ``toponymy``
  is, and the default.
* ``llm`` — one of toponymy's bundled namers, talking to a real language
  model: ``OpenAINamer`` (any OpenAI-compatible endpoint — OpenAI, vLLM,
  Ollama's ``/v1``, llama.cpp, LM Studio), ``OllamaNamer`` (Ollama's own
  client, when its package is installed) or ``HuggingFaceNamer`` (a local
  transformers model, run in-process).

The operator picks with the ``signpost_labeler`` knob and describes the model
with ``signpost_llm_provider`` / ``signpost_llm_model`` /
``signpost_llm_base_url`` (the app fills them from the server-tier
``browse_labeler`` / ``browse_llm_*`` settings).  The API key is never a knob:
:func:`_api_key` reads it from :data:`API_KEY_ENV` (or ``OPENAI_API_KEY``).

**Fallback, ``llm`` → ``keyphrase`` → none.**  The ``llm`` labeler gives way to
``keyphrase`` whenever the model cannot name the map: it is not configured, its
client package is missing, the namer cannot be built, the endpoint fails a
one-call connectivity probe before the fit, or it keeps failing during the fit
(:class:`LlmNamerTripped`, raised by the guard :func:`guard_llm_namer` puts
round it, after which :func:`vtscore.projection.signpost_build.build_region_labels`
names the map again with keyphrases).  ``keyphrase`` in turn gives way to no
signs at all when ``toponymy`` itself is missing.  A set is always named by one
labeler, never a mix: its labels' ``source`` says which, and the projection meta
reports it as ``labeler``.

Every namer and probe here is build-time only.  Cheap reads
(:func:`available_labelers`, :func:`active_labeler`,
:func:`active_namer_signature`) only look at settings and installed packages,
so the serve path can call them on every poll.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import Counter
from dataclasses import dataclass
from importlib import util
from typing import Any, Callable

logger = logging.getLogger(__name__)

#: The no-model namer: each topic is named by its top contrastive keyphrase.
LABELER_KEYPHRASE = "keyphrase"
#: A real language model names each topic (falling back to keyphrases).
LABELER_LLM = "llm"
#: Every labeler the ``signpost_labeler`` knob accepts.
LABELERS: tuple[str, ...] = (LABELER_KEYPHRASE, LABELER_LLM)

#: The clients the ``llm`` labeler can talk through, each one of toponymy's
#: bundled namers.
LLM_PROVIDERS: tuple[str, ...] = ("openai", "ollama", "huggingface")

#: The package each provider's toponymy namer needs.  Toponymy swaps a namer
#: whose package is missing for a stub that raises on construction, so the
#: cheap availability probe checks the package instead of building the namer.
_PROVIDER_PACKAGES = {"openai": "openai", "ollama": "ollama", "huggingface": "transformers"}

#: Where the API key comes from.  Never a setting, so it stays out of the
#: settings file and off ``GET /api/settings``.  The ``openai`` provider also
#: accepts ``OPENAI_API_KEY``, as the OpenAI client itself does.
API_KEY_ENV = "VTSEARCH_LLM_API_KEY"

#: A self-hosted OpenAI-compatible server (vLLM, Ollama's ``/v1``, llama.cpp)
#: needs no key, but the OpenAI client refuses to start without one; vLLM's
#: docs use this placeholder.
_PLACEHOLDER_API_KEY = "EMPTY"

#: Appended to every naming prompt (toponymy's ``llm_specific_instructions``).
#: Each line answers a failure the audio signpost study saw: Qwen answering in
#: Chinese (``日语学习指令`` on a speech cluster), topic-model-length names on
#: what is a map sign, and coarse layers collapsing to a filler like
#: ``Sounds``.  See ``docs/experiments/2026-07-12-toponymy-audio-signposts/``.
LLM_INSTRUCTIONS = (
    "Write every topic name in English, whatever language the information above is in. "
    "Each topic name labels a region of a map, so keep it to six words or fewer. "
    "Never use a filler name that would fit almost any group, such as 'Sounds', 'Audio', "
    "'Images', 'Items', 'Media', 'Miscellaneous' or 'Various'; "
    "name what sets this group apart."
)

#: Bumped whenever the prompting above (or anything else that changes what the
#: LLM writes for the same inputs) changes.  It is part of
#: :attr:`LlmSpec.signature`, so persisted signs named under older prompting
#: stop matching and are relabeled on their next Browse.
LLM_PROMPT_VERSION = 1

#: Seconds an OpenAI or Ollama request may take before it counts as failed.
#: The OpenAI client's own default is ten minutes, which would make one hung
#: endpoint stall a build for hours.
_LLM_TIMEOUT_SECONDS = 60.0

#: Failed LLM calls in a row (errors or unparseable answers) that make the
#: guard give up on the model for the rest of the fit.  Toponymy retries each
#: topic three times with a four-to-ten-second wait between tries, so this
#: lets one topic's retries run out and gives up early on the next topic.
_MAX_CONSECUTIVE_FAILURES = 4


@dataclass(frozen=True)
class LlmSpec:
    """The ``llm`` labeler's model: its client, model id and endpoint."""

    provider: str
    model: str
    base_url: str = ""

    @property
    def signature(self) -> str:
        """The namer part of a persisted set's ``labeler_signature``.

        The endpoint is left out: the same model served from another host
        writes the same names.  :data:`LLM_PROMPT_VERSION` is in, so a prompt
        change relabels persisted maps.
        """
        return f"{LABELER_LLM}:{self.provider}:{self.model}:v{LLM_PROMPT_VERSION}"


class LlmNamerTripped(RuntimeError):
    """The LLM namer failed too often during a fit, so the fit was abandoned."""


def _knob(name: str, default: Any) -> Any:
    """Read a :func:`vtscore.config.get_setting` knob; any failure reads as *default*."""
    try:
        from vtscore.config import get_setting  # noqa: PLC0415

        return get_setting(name)
    except Exception:
        return default


def configured_labeler() -> str:
    """The labeler the operator asked for (``"keyphrase"`` when unset or unknown)."""
    value = str(_knob("signpost_labeler", LABELER_KEYPHRASE) or "").strip().lower()
    return value if value in LABELERS else LABELER_KEYPHRASE


def configured_llm() -> LlmSpec | None:
    """The ``llm`` labeler's model as configured, or ``None`` when none is.

    ``None`` when the provider is not one of :data:`LLM_PROVIDERS` or no model
    id is set.  Says nothing about whether the model can actually be reached;
    see :func:`llm_unavailable_reason`.
    """
    provider = str(_knob("signpost_llm_provider", "") or "").strip().lower()
    model = str(_knob("signpost_llm_model", "") or "").strip()
    base_url = str(_knob("signpost_llm_base_url", "") or "").strip()
    if provider not in LLM_PROVIDERS or not model:
        return None
    return LlmSpec(provider=provider, model=model, base_url=base_url)


def _api_key(provider: str) -> str:
    """The API key for *provider*, from the environment (``""`` when none is set)."""
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key and provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
    return key


def llm_unavailable_reason(spec: LlmSpec | None) -> str | None:
    """Why the ``llm`` labeler cannot be used as configured, or ``None`` if it can.

    Cheap: looks only at the spec, the installed packages and the environment.
    Whether the endpoint answers is the build's connectivity probe's question.
    """
    if spec is None:
        return "no LLM is configured (browse_llm_provider and browse_llm_model)"
    package = _PROVIDER_PACKAGES[spec.provider]
    if util.find_spec(package) is None:
        return f"the {spec.provider!r} provider needs the {package!r} package, which is not installed"
    if spec.provider == "openai" and not spec.base_url and not _api_key("openai"):
        return f"the 'openai' provider needs an API key in {API_KEY_ENV} (or OPENAI_API_KEY)"
    return None


def _llm_usable() -> bool:
    return llm_unavailable_reason(configured_llm()) is None


def available_labelers() -> list[str]:
    """The labelers this server can letter maps with right now.

    ``[]`` without ``toponymy`` (no signs at all); otherwise ``"keyphrase"``,
    plus ``"llm"`` when a configured model passes :func:`llm_unavailable_reason`.
    """
    from vtscore.projection.signpost_build import signposting_available  # noqa: PLC0415

    if not signposting_available():
        return []
    return [LABELER_KEYPHRASE, LABELER_LLM] if _llm_usable() else [LABELER_KEYPHRASE]


def active_labeler() -> str:
    """The labeler a build would start with: the configured one if it is usable.

    ``"llm"`` only when the operator chose it and :func:`llm_unavailable_reason`
    finds nothing wrong; it can still fall back to ``"keyphrase"`` during the
    build, if the endpoint does not answer.  Whether ``toponymy`` is installed
    at all is the caller's question (no labeler works without it).
    """
    if configured_labeler() == LABELER_LLM and _llm_usable():
        return LABELER_LLM
    return LABELER_KEYPHRASE


def namer_signature(labeler: str) -> str:
    """The namer part of ``labeler_signature`` for a set named by *labeler*.

    ``"llm"`` signs carry the configured model (see :attr:`LlmSpec.signature`);
    every other source stamps as ``"keyphrase"``.
    """
    if labeler == LABELER_LLM:
        spec = configured_llm()
        if spec is not None:
            return spec.signature
    return LABELER_KEYPHRASE


def active_namer_signature() -> str:
    """The namer part of the signature a fresh build would stamp."""
    return namer_signature(active_labeler())


#: Reasons already logged by :func:`build_llm_for_fit`, so a misconfigured LLM
#: says so once per process rather than on every build.
_reported: set[str] = set()
_reported_lock = threading.Lock()


def _report_once(message: str, *args: Any) -> None:
    text = message % args if args else message
    with _reported_lock:
        if text in _reported:
            return
        _reported.add(text)
    logger.warning(text)


#: Built namers, kept for the life of the process: a ``huggingface`` namer
#: holds a whole local model, which must not be reloaded on every relabel.
#: Keyed by spec (and, for keyed providers, the key in force), so a settings
#: change builds a new one.
_namers: dict[tuple[LlmSpec, str], Any] = {}
_namers_lock = threading.Lock()


def _construct_namer(spec: LlmSpec) -> Any:
    """Build toponymy's namer for *spec*.  The model seam tests stub."""
    from toponymy import llm_wrappers  # noqa: PLC0415

    if spec.provider == "openai":
        import httpx  # noqa: PLC0415

        return llm_wrappers.OpenAINamer(
            api_key=_api_key("openai") or _PLACEHOLDER_API_KEY,
            model=spec.model,
            base_url=spec.base_url or None,
            http_client=httpx.Client(timeout=_LLM_TIMEOUT_SECONDS),
            llm_specific_instructions=LLM_INSTRUCTIONS,
        )
    if spec.provider == "ollama":
        kwargs: dict[str, Any] = {"model": spec.model, "llm_specific_instructions": LLM_INSTRUCTIONS}
        if spec.base_url:
            kwargs["host"] = spec.base_url
        # ``Any``: with ``ollama`` missing the name is toponymy's import stub,
        # which has no ``client``.
        namer: Any = llm_wrappers.OllamaNamer(**kwargs)
        # OllamaNamer builds its ``ollama.Client`` without a timeout; rebuild it
        # through the same class (``ollama`` is optional, so not imported here).
        namer.client = type(namer.client)(host=spec.base_url or None, timeout=_LLM_TIMEOUT_SECONDS)
        return namer
    from vtscore.config import resolve_device  # noqa: PLC0415

    return llm_wrappers.HuggingFaceNamer(
        model=spec.model,
        llm_specific_instructions=LLM_INSTRUCTIONS,
        device=resolve_device(),
        dtype="auto",
    )


def _namer_for(spec: LlmSpec) -> Any:
    """The process-wide namer for *spec*, building it on first use."""
    key = (spec, _api_key(spec.provider))
    with _namers_lock:
        namer = _namers.get(key)
        if namer is None:
            namer = _construct_namer(spec)
            _namers[key] = namer
        return namer


def build_llm_for_fit() -> Any | None:
    """The configured LLM namer, ready to name a map, or ``None`` to use keyphrases.

    ``None`` when the configured labeler is not ``llm``, when the LLM is
    unavailable (:func:`llm_unavailable_reason`), when its namer cannot be
    built, or when it fails a one-call connectivity probe — that last check is
    what keeps a dead endpoint from costing a whole fit's worth of retries.
    Each reason is logged once per process.
    """
    if configured_labeler() != LABELER_LLM:
        return None
    spec = configured_llm()
    reason = llm_unavailable_reason(spec)
    if reason is not None or spec is None:
        _report_once("browse_labeler is 'llm', but %s; naming map regions with keyphrases", reason)
        return None
    try:
        namer = _namer_for(spec)
    except Exception as exc:
        _report_once(
            "Could not start the %s LLM namer for %r (%s: %s); naming map regions with keyphrases",
            spec.provider,
            spec.model,
            type(exc).__name__,
            exc,
        )
        return None
    status = namer.connectivity_status()
    if not status.get("success"):
        logger.warning(
            "The %s LLM namer for %r did not answer (%s: %s); naming map regions with keyphrases",
            spec.provider,
            spec.model,
            status.get("error_type"),
            status.get("error_message"),
        )
        return None
    return namer


def reset_namers_for_tests() -> None:
    """Forget every built namer and every reason already logged."""
    with _namers_lock:
        _namers.clear()
    with _reported_lock:
        _reported.clear()


def _is_disambiguation(prompt: Any) -> bool:
    """Whether a naming prompt is a duplicate-name disambiguation pass."""
    if isinstance(prompt, dict):
        return any("new_topic_name_mapping" in str(part) for part in prompt.values())
    return "new_topic_name_mapping" in str(prompt)


def _parses(raw: Any, disambiguation: bool) -> bool:
    """Whether toponymy will be able to read *raw* (its own parser, so the two agree)."""
    from toponymy.llm_wrappers import llm_output_to_result  # noqa: PLC0415
    from toponymy.templates import GET_TOPIC_CLUSTER_NAMES_REGEX, GET_TOPIC_NAME_REGEX  # noqa: PLC0415

    try:
        regex = GET_TOPIC_CLUSTER_NAMES_REGEX if disambiguation else GET_TOPIC_NAME_REGEX
        result = llm_output_to_result(str(raw), regex)
    except Exception:
        return False
    key = "new_topic_name_mapping" if disambiguation else "topic_name"
    return isinstance(result, dict) and bool(result.get(key))


class _FailureGuard:
    """The guard's bookkeeping: counts each call's outcome and trips after too many failures.

    Kept apart from toponymy's ``LLMWrapper`` (which :func:`guard_llm_namer`
    subclasses lazily) so it reads on its own.  *tripped* is the exception
    class to raise: a ``FailFastLLMError`` that is also a
    :class:`LlmNamerTripped`, so toponymy does not retry it and callers here
    can catch it by name.
    """

    def __init__(
        self,
        fatal: tuple[type[BaseException], ...],
        tripped: type[Exception],
        on_name: Callable[[], None] | None,
        tally: Counter[str],
    ) -> None:
        self._fatal = fatal
        self._tripped = tripped
        self._on_name = on_name
        self._tally = tally
        self._failures = 0

    def _failed(self, why: str) -> None:
        self._tally["llm_failures"] += 1
        self._failures += 1
        if self._failures >= _MAX_CONSECUTIVE_FAILURES:
            raise self._tripped(f"the LLM namer failed {self._failures} times in a row; last: {why}")

    def call(self, prompt: Any, call: Callable[[], str]) -> str:
        """Run one LLM *call* for *prompt*, counting how it went."""
        disambiguation = _is_disambiguation(prompt)
        try:
            raw = call()
        except Exception as exc:
            why = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, self._fatal):
                self._tally["llm_failures"] += 1
                raise self._tripped(why) from exc
            self._failed(why)
            raise
        if not _parses(raw, disambiguation):
            self._failed(f"unreadable answer {str(raw)[:120]!r}")
            return raw
        self._failures = 0
        if disambiguation:
            self._tally["disambiguation"] += 1
        else:
            self._tally["named"] += 1
            if self._on_name is not None:
                self._on_name()
        return raw


def guard_llm_namer(
    inner: Any,
    on_name: Callable[[], None] | None = None,
    counts: Counter[str] | None = None,
) -> Any:
    """Wrap toponymy namer *inner* so a failing model ends the fit instead of stalling it.

    Every call goes through to *inner*.  An error or an answer toponymy cannot
    parse is passed back unchanged, so toponymy's own retries handle a passing
    hiccup, but it is counted: after :data:`_MAX_CONSECUTIVE_FAILURES` in a row
    (or at once, for an error *inner* declares fatal, such as a rejected API
    key) the guard raises :class:`LlmNamerTripped`, which toponymy does not
    retry, and the fit ends.

    ``on_name`` and ``counts`` work as for
    :func:`~vtscore.projection.signpost_build.make_keyphrase_namer`: one tick per
    topic named, and ``"named"`` / ``"disambiguation"`` tallies, plus
    ``"llm_failures"``.
    """
    from toponymy.llm_wrappers import FailFastLLMError, LLMWrapper  # noqa: PLC0415

    class _TrippedError(FailFastLLMError, LlmNamerTripped):  # type: ignore[misc]
        """Toponymy re-raises a ``FailFastLLMError`` without retrying it."""

    guard = _FailureGuard(
        tuple(getattr(inner, "FAIL_FAST_EXCEPTIONS", ())),
        _TrippedError,
        on_name,
        counts if counts is not None else Counter(),
    )
    # ``HuggingFaceNamer`` prints every system-prompted answer to stdout, so it
    # gets toponymy's single combined prompt instead (the format the library
    # builds for any namer without system prompts).
    system_prompts = bool(inner.supports_system_prompts) and type(inner).__name__ != "HuggingFaceNamer"

    class GuardedNamer(LLMWrapper):  # type: ignore[misc]
        def __init__(self) -> None:
            self.model = getattr(inner, "model", "")
            self.callback = None

        @property
        def supports_system_prompts(self) -> bool:
            return system_prompts

        def _call_llm(self, prompt: str, temperature: float, max_tokens: int) -> str:
            return guard.call(prompt, lambda: inner._call_llm(prompt, temperature, max_tokens))

        def _call_llm_with_system_prompt(
            self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int
        ) -> str:
            return guard.call(
                {"system": system_prompt, "user": user_prompt},
                lambda: inner._call_llm_with_system_prompt(system_prompt, user_prompt, temperature, max_tokens),
            )

    return GuardedNamer()


__all__ = [
    "API_KEY_ENV",
    "LABELERS",
    "LABELER_KEYPHRASE",
    "LABELER_LLM",
    "LLM_INSTRUCTIONS",
    "LLM_PROMPT_VERSION",
    "LLM_PROVIDERS",
    "LlmNamerTripped",
    "LlmSpec",
    "active_labeler",
    "active_namer_signature",
    "available_labelers",
    "build_llm_for_fit",
    "configured_labeler",
    "configured_llm",
    "guard_llm_namer",
    "llm_unavailable_reason",
    "namer_signature",
]
