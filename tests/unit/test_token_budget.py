"""Client-side tokens-per-minute pacing, with a fake clock (no real waiting)."""

from __future__ import annotations

import asyncio

import pytest

from kassist.core.config import Settings
from kassist.generation.llm import CompletionRequest, LLMRateLimitError, Message, build_llm
from kassist.generation.llm.resilience import (
    FallbackLLM,
    InstrumentedLLM,
    RetryingLLM,
    TokenBudgetLLM,
)
from tests.conftest import FakeLLM


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _request(chars: int = 400, max_tokens: int = 100) -> CompletionRequest:
    return CompletionRequest(messages=(Message("user", "x" * chars),), max_tokens=max_tokens)


def _budget(inner: FakeLLM, tpm: int, clock: FakeClock) -> TokenBudgetLLM:
    return TokenBudgetLLM(inner, tokens_per_minute=tpm, clock=clock, sleep=clock.sleep)


def test_estimate_is_prompt_chars_over_four_plus_capped_output() -> None:
    llm = TokenBudgetLLM(FakeLLM("x"), tokens_per_minute=1000, output_reserve=256)
    assert llm.estimate(_request(chars=400, max_tokens=100)) == 100 + 100
    assert llm.estimate(_request(chars=400, max_tokens=4096)) == 100 + 256


async def test_requests_within_budget_never_wait() -> None:
    clock = FakeClock()
    llm = _budget(FakeLLM("ok"), tpm=10_000, clock=clock)
    for _ in range(5):
        await llm.complete(_request())
    assert clock.slept == []


async def test_waits_until_oldest_usage_leaves_the_window() -> None:
    clock = FakeClock()
    inner = FakeLLM("ok")  # FakeLLM reports 10 + 5 = 15 tokens actually used
    llm = _budget(inner, tpm=400, clock=clock)

    # estimate = 400 chars/4 + 100 = 200 each; reconciled down to 15 after each call
    await llm.complete(_request())
    assert llm.used() == 15  # actual usage replaced the 200-token reservation
    # A call needs room for its 200-token *estimate*: it fits while used <= 200,
    # i.e. 14 calls (14 x 15 = 210 used). The 15th must wait for the window to roll.
    for _ in range(13):
        await llm.complete(_request())
    assert llm.used() == 210
    assert clock.slept == []

    await llm.complete(_request())  # 210 + 200 > 400
    assert len(clock.slept) == 1
    assert clock.slept[0] == pytest.approx(60.0)
    assert len(inner.calls) == 15


async def test_failed_call_keeps_its_conservative_reservation() -> None:
    clock = FakeClock()
    llm = _budget(FakeLLM(LLMRateLimitError("429")), tpm=1000, clock=clock)
    with pytest.raises(LLMRateLimitError):
        await llm.complete(_request())
    assert llm.used() == 200  # the estimate stays: we don't know what the provider counted


async def test_oversized_request_passes_when_window_is_empty() -> None:
    clock = FakeClock()
    llm = _budget(FakeLLM("ok"), tpm=50, clock=clock)
    await llm.complete(_request(chars=4000))  # estimate 1100 > 50, but nothing else in flight
    assert clock.slept == []


async def test_concurrent_callers_are_paced_not_rejected() -> None:
    clock = FakeClock()
    inner = FakeLLM("ok")
    llm = _budget(inner, tpm=450, clock=clock)  # two 200-token reservations fit, a third not
    results = await asyncio.gather(*(llm.complete(_request()) for _ in range(3)))
    assert len(results) == 3  # all served — the overflow waited instead of failing
    assert len(inner.calls) == 3


def test_invalid_budget_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        TokenBudgetLLM(FakeLLM("x"), tokens_per_minute=0)


def _unwrap_chain(llm: object) -> list[object]:
    """InstrumentedLLM -> (Cached) -> Fallback|Retrying -> TokenBudget -> provider."""
    layers = []
    node = llm
    while node is not None:
        layers.append(node)
        node = getattr(node, "_inner", None) or (
            node._clients[0] if isinstance(node, FallbackLLM) else None
        )
    return layers


def test_factory_paces_only_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_CACHE_ENABLED", "false")
    off = _unwrap_chain(build_llm(Settings()))
    assert not any(isinstance(layer, TokenBudgetLLM) for layer in off)

    monkeypatch.setenv("LLM_TOKENS_PER_MINUTE", "7000")
    on = _unwrap_chain(build_llm(Settings()))
    kinds = [type(layer).__name__ for layer in on]
    assert isinstance(on[0], InstrumentedLLM)
    # pacing sits inside the retry layer, so retried calls are paced too
    assert kinds.index("RetryingLLM") < kinds.index("TokenBudgetLLM")
    assert isinstance(on[kinds.index("RetryingLLM")], RetryingLLM)


async def test_a_full_budget_spills_over_instead_of_waiting() -> None:
    from kassist.generation.llm.resilience import (
        FallbackLLM,
        LocalBudgetExceededError,
        RetryingLLM,
        TokenBudgetLLM,
    )
    from tests.conftest import FakeLLM

    now = [0.0]
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    first = FakeLLM("from the first model", name="groq", model="a")
    second = FakeLLM("from the second model", name="groq", model="b")
    paced_first = TokenBudgetLLM(
        first, tokens_per_minute=150, clock=lambda: now[0], sleep=sleep, max_wait_s=5
    )
    chain = FallbackLLM([RetryingLLM(paced_first, sleep=sleep), second], clock=lambda: now[0])
    request = CompletionRequest(messages=(Message("user", "x" * 400),), max_tokens=100)

    assert (await chain.complete(request)).text == "from the first model"
    # the first model's minute is used up: the next request goes to the second at once
    assert (await chain.complete(request)).text == "from the second model"
    assert sleeps == []
    with pytest.raises(LocalBudgetExceededError):
        await paced_first.complete(request)
