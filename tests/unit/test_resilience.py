from __future__ import annotations

import pytest
from pydantic import ValidationError

from kassist.container import build_guardrails
from kassist.core.config import LLMProviderName, Settings
from kassist.generation.llm import (
    AllProvidersFailedError,
    CompletionRequest,
    CompletionResponse,
    LLMAuthError,
    LLMRateLimitError,
    LLMUnavailableError,
    Message,
    build_llm,
)
from kassist.generation.llm.resilience import (
    CachedLLM,
    FallbackLLM,
    InstrumentedLLM,
    RetryingLLM,
    TTLCache,
)
from kassist.observability.tracing import _exporters
from tests.conftest import FakeLLM

REQUEST = CompletionRequest(messages=(Message("user", "q"),))


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


# ------------------------------------------------------------------ retry


async def test_retry_recovers_from_transient_errors() -> None:
    inner = FakeLLM(LLMUnavailableError("down"), LLMUnavailableError("down"), "ok")
    sleep = RecordingSleep()

    response = await RetryingLLM(inner, max_retries=3, sleep=sleep).complete(REQUEST)

    assert response.text == "ok"
    assert len(inner.calls) == 3
    assert len(sleep.delays) == 2


async def test_retry_honours_retry_after_header() -> None:
    inner = FakeLLM(LLMRateLimitError("429", retry_after_s=4.0), "ok")
    sleep = RecordingSleep()

    await RetryingLLM(inner, sleep=sleep).complete(REQUEST)

    assert sleep.delays == [4.0]


async def test_retry_gives_up_after_budget() -> None:
    inner = FakeLLM(LLMRateLimitError("429"))
    sleep = RecordingSleep()

    with pytest.raises(LLMRateLimitError):
        await RetryingLLM(inner, max_retries=2, sleep=sleep).complete(REQUEST)

    assert len(inner.calls) == 3  # 1 attempt + 2 retries


async def test_auth_errors_are_not_retried() -> None:
    inner = FakeLLM(LLMAuthError("bad key"))
    sleep = RecordingSleep()

    with pytest.raises(LLMAuthError):
        await RetryingLLM(inner, sleep=sleep).complete(REQUEST)

    assert len(inner.calls) == 1
    assert sleep.delays == []


# ------------------------------------------------------------------ fallback


async def test_fallback_uses_next_provider_on_failure() -> None:
    groq = FakeLLM(LLMRateLimitError("429"), name="groq")
    ollama = FakeLLM("local answer", name="ollama")

    response = await FallbackLLM([groq, ollama]).complete(REQUEST)

    assert response.text == "local answer"
    assert response.provider == "ollama"


async def test_fallback_reports_every_failure() -> None:
    a = FakeLLM(LLMAuthError("bad key", provider="groq"), name="groq")
    b = FakeLLM(LLMUnavailableError("down"), name="ollama")

    with pytest.raises(AllProvidersFailedError) as info:
        await FallbackLLM([a, b]).complete(REQUEST)

    assert [e.provider for e in info.value.errors] == ["groq", "ollama"]


async def test_fallback_closes_all_clients() -> None:
    a, b = FakeLLM("x"), FakeLLM("y")
    await FallbackLLM([a, b]).aclose()
    assert a.closed
    assert b.closed


# ------------------------------------------------------------------ cache


async def test_cache_serves_repeat_requests_without_calling_provider() -> None:
    inner = FakeLLM("answer")
    llm = CachedLLM(inner, TTLCache())

    first = await llm.complete(REQUEST)
    second = await llm.complete(REQUEST)

    assert len(inner.calls) == 1
    assert not first.cached
    assert second.cached
    assert second.text == "answer"


async def test_cache_distinguishes_different_requests() -> None:
    inner = FakeLLM("answer")
    llm = CachedLLM(inner, TTLCache())

    await llm.complete(REQUEST)
    await llm.complete(CompletionRequest(messages=(Message("user", "other"),)))

    assert len(inner.calls) == 2


def test_ttl_cache_expires_and_evicts_lru() -> None:
    now = [0.0]
    cache = TTLCache(max_entries=2, ttl_s=10, clock=lambda: now[0])
    r = CompletionResponse(text="v", provider="fake", model="fake-1")
    cache.set("a", r)
    cache.set("b", r)
    assert cache.get("a") is not None  # touch a → b becomes LRU
    cache.set("c", r)
    assert cache.get("b") is None
    assert len(cache) == 2

    now[0] = 11.0
    assert cache.get("a") is None


# ------------------------------------------------------------------ factory


def test_factory_builds_full_stack_for_fallback_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "ollama")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")

    settings = Settings()
    llm = build_llm(settings)

    assert isinstance(llm, InstrumentedLLM)
    assert llm.name == "groq"
    assert llm.model == settings.providers.groq_model  # configured default flows through


# ------------------------------------------------------------------ free-tier chain


async def test_quota_exhaustion_fails_over_without_waiting() -> None:
    """A daily quota says 'retry in hours': the request must not sleep that long."""
    inner = FakeLLM(LLMRateLimitError("429 tokens per day", retry_after_s=7200.0), "ok")
    sleep = RecordingSleep()
    with pytest.raises(LLMRateLimitError):
        await RetryingLLM(inner, sleep=sleep).complete(REQUEST)
    assert sleep.delays == []


async def test_exhausted_provider_is_skipped_until_its_quota_resets() -> None:
    now = [1000.0]
    groq_a = FakeLLM(LLMRateLimitError("daily quota", retry_after_s=600.0), name="groq")
    groq_b = FakeLLM("answer from model b", name="groq", model="b")
    chain = FallbackLLM([groq_a, groq_b], clock=lambda: now[0])

    assert (await chain.complete(REQUEST)).text == "answer from model b"
    assert (await chain.complete(REQUEST)).text == "answer from model b"
    assert len(groq_a.calls) == 1  # skipped while cooling down

    now[0] += 601
    await chain.complete(REQUEST)
    assert len(groq_a.calls) == 2  # tried again once its quota resets


async def test_all_providers_cooling_down_are_still_tried() -> None:
    now = [0.0]
    a = FakeLLM(LLMUnavailableError("down"), "recovered", name="a")
    b = FakeLLM(LLMUnavailableError("down"), name="b")
    chain = FallbackLLM([a, b], clock=lambda: now[0])
    with pytest.raises(AllProvidersFailedError):
        await chain.complete(REQUEST)
    assert (await chain.complete(REQUEST)).text == "recovered"


def test_fallback_entries_can_name_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq:openai/gpt-oss-120b, ollama")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")

    settings = Settings()
    assert settings.llm.targets() == [
        (LLMProviderName.GROQ, None),
        (LLMProviderName.GROQ, "openai/gpt-oss-120b"),
        (LLMProviderName.OLLAMA, None),
    ]
    assert settings.providers.resolve(LLMProviderName.GROQ, "openai/gpt-oss-120b").model == (
        "openai/gpt-oss-120b"
    )


def test_unknown_fallback_provider_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "openai:gpt-9")
    with pytest.raises(ValidationError, match="Unknown LLM provider"):
        Settings()


def test_private_mode_keeps_everything_on_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq:openai/gpt-oss-120b,ollama")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("LLM_PRIVATE_MODE", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")

    settings = Settings()
    assert settings.llm.targets() == [(LLMProviderName.OLLAMA, None)]
    assert build_llm(settings).name == "ollama"
    guards = build_guardrails(settings)
    assert guards is not None
    assert not guards.has_classifier  # the hosted Prompt Guard is not used
    assert [name for name, _ in _exporters(settings)] == []


def test_private_mode_needs_no_hosted_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")  # no GROQ_API_KEY set
    monkeypatch.setenv("LLM_PRIVATE_MODE", "true")
    assert Settings().llm.targets() == [(LLMProviderName.OLLAMA, None)]
