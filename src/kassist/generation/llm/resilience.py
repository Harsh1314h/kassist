"""Decorators that wrap any `LLMClient`: retry, fallback, cache, instrumentation.

They compose like middleware, so each concern is small and tested on its own:

    Instrumented( Cached( Fallback( [Retrying(groq), Retrying(gemini), Retrying(ollama)] ) ) )

This is how the free-tier rate limits are handled (see README "Cost strategy").
"""

from __future__ import annotations

import asyncio
import random
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace

from opentelemetry.trace import Status, StatusCode

from kassist.core.logging import get_logger
from kassist.generation.llm.base import CompletionRequest, CompletionResponse, LLMClient
from kassist.generation.llm.errors import (
    AllProvidersFailedError,
    LLMAuthError,
    LLMBadRequestError,
    LLMError,
    LLMRateLimitError,
    RetryableLLMError,
)
from kassist.observability import metrics
from kassist.observability.pricing import PriceTable
from kassist.observability.tracing import tracer

log = get_logger(__name__)

Sleep = Callable[[float], Awaitable[None]]


class _Wrapper:
    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def model(self) -> str:
        return self._inner.model

    async def aclose(self) -> None:
        await self._inner.aclose()


class LocalBudgetExceededError(LLMRateLimitError):
    """Our own pacer, not the provider, says this model is busy for a while."""


class TokenBudgetLLM(_Wrapper):
    """Client-side tokens-per-minute pacing: wait *before* sending instead of retrying after.

    Retries react to HTTP 429 after the fact. Against a hard per-minute cap (Groq free tier:
    8,000 tokens/minute, about 8 answers) a burst exhausts any retry budget: the Phase 4
    `answer_v2` evaluation lost 11 of 73 items that way. This wrapper keeps a 60 s sliding
    window of token usage per provider/model and makes callers wait until a request fits.

    * Reservation = prompt characters / 4 + min(max_tokens, output_reserve) — a cheap,
      tokenizer-free estimate.
    * After the response, the reservation is replaced by the *actual* usage, so
      over-estimates do not waste budget. Failed calls keep their estimate (conservative).
    * A single request larger than the whole budget is let through when the window is empty
      (otherwise it would wait forever).
    * Waiting is FIFO: the lock is held while sleeping, so callers are served in order.
    * `max_wait_s`: if a request would have to wait longer than this, it fails at once with
      `LocalBudgetExceededError` instead, so a fallback chain can send it to the next model (which
      has its own budget) rather than keep the user waiting. None = always wait (used for
      the last model of a chain, and for evaluation runs).
    """

    def __init__(
        self,
        inner: LLMClient,
        *,
        tokens_per_minute: int,
        output_reserve: int = 256,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
        max_wait_s: float | None = None,
    ) -> None:
        super().__init__(inner)
        self._max_wait = max_wait_s
        if tokens_per_minute <= 0:
            raise ValueError("tokens_per_minute must be positive")
        self._budget = tokens_per_minute
        self._output_reserve = output_reserve
        self._window = window_s
        self._clock = clock
        self._sleep = sleep
        self._events: deque[list[float]] = deque()  # [timestamp, tokens], mutable to reconcile
        self._lock = asyncio.Lock()

    def estimate(self, request: CompletionRequest) -> int:
        prompt_chars = sum(len(m.content) for m in request.messages)
        return prompt_chars // 4 + min(request.max_tokens, self._output_reserve)

    def used(self) -> float:
        now = self._clock()
        while self._events and now - self._events[0][0] >= self._window:
            self._events.popleft()
        return sum(tokens for _, tokens in self._events)

    async def _reserve(self, estimate: int) -> list[float]:
        async with self._lock:
            while True:
                used = self.used()
                if used + estimate <= self._budget or not self._events:
                    entry = [self._clock(), float(estimate)]
                    self._events.append(entry)
                    return entry
                wait = max(self._events[0][0] + self._window - self._clock(), 0.05)
                if self._max_wait is not None and wait > self._max_wait:
                    metrics.LLM_PACING_SPILLOVER.labels(provider=self.name, model=self.model).inc()
                    raise LocalBudgetExceededError(
                        f"{self.name}/{self.model}: tokens-per-minute budget full for {wait:.0f} s",
                        provider=self.name,
                        retry_after_s=wait,
                    )
                log.info(
                    "llm.pacing",
                    provider=self.name,
                    wait_s=round(wait, 2),
                    used=int(used),
                    estimate=estimate,
                    budget=self._budget,
                )
                metrics.LLM_PACING_WAIT.labels(provider=self.name, model=self.model).inc(wait)
                await self._sleep(wait)

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        entry = await self._reserve(self.estimate(request))
        response = await self._inner.complete(request)
        if response.usage.total_tokens:
            entry[1] = float(response.usage.total_tokens)  # reconcile with real usage
        return response


class RetryingLLM(_Wrapper):
    """Retries transient errors with exponential backoff + jitter.

    Honours the provider's `Retry-After` header when present — the polite way to
    deal with free-tier 429s instead of hammering the API.
    """

    def __init__(
        self,
        inner: LLMClient,
        *,
        max_retries: int = 3,
        base_delay_s: float = 1.0,
        max_delay_s: float = 20.0,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        super().__init__(inner)
        self._max_retries = max_retries
        self._base = base_delay_s
        self._cap = max_delay_s
        self._sleep = sleep

    def _delay(self, attempt: int, exc: RetryableLLMError) -> float:
        if exc.retry_after_s is not None:
            return min(exc.retry_after_s, self._cap)
        backoff = min(self._cap, self._base * 2.0 ** (attempt - 1))
        return backoff * random.uniform(0.5, 1.0)  # noqa: S311 — jitter, not crypto

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        attempt = 0
        while True:
            attempt += 1
            try:
                return await self._inner.complete(request)
            except RetryableLLMError as exc:
                if attempt > self._max_retries or isinstance(exc, LocalBudgetExceededError):
                    raise  # LocalBudgetExceededError: the point is to move on, not to wait
                if exc.retry_after_s is not None and exc.retry_after_s > self._cap:
                    # A daily quota says "come back in hours": waiting would hold the
                    # user's request, so give up now and let the fallback answer.
                    log.warning(
                        "llm.quota_exhausted",
                        provider=self.name,
                        model=self.model,
                        retry_after_s=round(exc.retry_after_s),
                        detail=str(exc)[:300],
                    )
                    raise
                delay = self._delay(attempt, exc)
                log.warning(
                    "llm.retry",
                    provider=self.name,
                    attempt=attempt,
                    delay_s=round(delay, 2),
                    error=type(exc).__name__,
                    # The provider's message says *which* limit was hit (per-minute,
                    # per-day, capacity) — the type alone cannot tell them apart.
                    detail=str(exc)[:300],
                )
                await self._sleep(delay)


class FallbackLLM:
    """Tries providers in order; returns the first success.

    Auth/bad-request errors also fall through: a revoked Groq key should not take
    the whole assistant down while Gemini or a local model is available.

    A provider that failed is skipped for a while (a simple circuit breaker): for as
    long as its `Retry-After` says when it is out of quota, otherwise for a short
    cooldown. Without this, every question would first wait for a provider known to
    be down. If every provider is cooling down, all are tried anyway.
    """

    def __init__(
        self,
        clients: Sequence[LLMClient],
        *,
        cooldown_s: float = 30.0,
        max_cooldown_s: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not clients:
            raise ValueError("FallbackLLM needs at least one client")
        self._clients = list(clients)
        self._cooldown = cooldown_s
        self._max_cooldown = max_cooldown_s
        self._clock = clock
        self._skip_until = [0.0] * len(self._clients)

    def _cool_down(self, index: int, exc: LLMError) -> None:
        retry_after = exc.retry_after_s if isinstance(exc, RetryableLLMError) else None
        if isinstance(exc, (LLMAuthError, LLMBadRequestError)):
            seconds = self._max_cooldown / 4  # a bad key/model will not fix itself soon
        else:
            seconds = retry_after if retry_after is not None else self._cooldown
        self._skip_until[index] = self._clock() + min(max(seconds, 1.0), self._max_cooldown)

    def _order(self) -> list[int]:
        now = self._clock()
        ready = [i for i in range(len(self._clients)) if self._skip_until[i] <= now]
        return ready or list(range(len(self._clients)))

    @property
    def name(self) -> str:
        return self._clients[0].name

    @property
    def model(self) -> str:
        return self._clients[0].model

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        errors: list[LLMError] = []
        order = self._order()
        for position, index in enumerate(order):
            client = self._clients[index]
            try:
                response = await client.complete(request)
            except LLMError as exc:
                exc.provider = exc.provider or client.name
                errors.append(exc)
                self._cool_down(index, exc)
                if position + 1 < len(order):
                    nxt = self._clients[order[position + 1]]
                    log.warning(
                        "llm.fallback",
                        failed=f"{client.name}/{client.model}",
                        next=f"{nxt.name}/{nxt.model}",
                        error=type(exc).__name__,
                    )
                continue
            self._skip_until[index] = 0.0
            return response
        raise AllProvidersFailedError(errors)

    async def aclose(self) -> None:
        for client in self._clients:
            await client.aclose()


class TTLCache:
    """Small in-process LRU + TTL cache.

    Good enough for one API replica; Phase 6 swaps it for Redis behind the same
    interface so the cache is shared across replicas.
    """

    def __init__(
        self,
        max_entries: int = 1024,
        ttl_s: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max = max_entries
        self._ttl = ttl_s
        self._clock = clock
        self._data: OrderedDict[str, tuple[float, CompletionResponse]] = OrderedDict()

    def get(self, key: str) -> CompletionResponse | None:
        item = self._data.get(key)
        if item is None:
            return None
        expires_at, value = item
        if self._clock() >= expires_at:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: str, value: CompletionResponse) -> None:
        self._data[key] = (self._clock() + self._ttl, value)
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


class CachedLLM(_Wrapper):
    """Identical request → stored response, zero tokens spent.

    Biggest win is the evaluation suite, which replays the same prompts on every run.
    """

    def __init__(self, inner: LLMClient, cache: TTLCache) -> None:
        super().__init__(inner)
        self._cache = cache

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        key = request.fingerprint(namespace=f"{self.name}:{self.model}")
        hit = self._cache.get(key)
        if hit is not None:
            return replace(hit, cached=True, latency_ms=0.0)
        response = await self._inner.complete(request)
        self._cache.set(key, response)
        return response


class InstrumentedLLM(_Wrapper):
    """The single choke point for every LLM call: one log line, one OpenTelemetry span
    (GenAI semantic conventions) and Prometheus metrics — calls, tokens, cost, latency."""

    def __init__(self, inner: LLMClient, prices: PriceTable | None = None) -> None:
        super().__init__(inner)
        self._prices = prices

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        started = time.perf_counter()
        with tracer().start_as_current_span(f"chat {self.model}") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.request.model", self.model)
            span.set_attribute("gen_ai.request.temperature", request.temperature)
            span.set_attribute("gen_ai.request.max_tokens", request.max_tokens)
            try:
                response = await self._inner.complete(request)
            except LLMError as exc:
                elapsed = time.perf_counter() - started
                metrics.LLM_REQUESTS.labels(
                    provider=exc.provider or self.name, model=self.model, outcome=type(exc).__name__
                ).inc()
                span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                span.set_attribute("error.type", type(exc).__name__)
                log.error(
                    "llm.completion.failed",
                    error=type(exc).__name__,
                    duration_ms=round(elapsed * 1000, 1),
                )
                raise

            elapsed = time.perf_counter() - started
            provider, model = response.provider, response.model
            usage = response.usage
            span.set_attribute("gen_ai.system", provider)
            span.set_attribute("gen_ai.response.model", model)
            span.set_attribute("gen_ai.usage.input_tokens", usage.input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", usage.output_tokens)
            span.set_attribute("kassist.cached", response.cached)
            outcome = "cached" if response.cached else "ok"
            metrics.LLM_REQUESTS.labels(provider=provider, model=model, outcome=outcome).inc()
            cost = None
            if not response.cached:  # a cache hit spent no tokens
                metrics.LLM_TOKENS.labels(provider=provider, model=model, kind="input").inc(
                    usage.input_tokens
                )
                metrics.LLM_TOKENS.labels(provider=provider, model=model, kind="output").inc(
                    usage.output_tokens
                )
                metrics.LLM_LATENCY.labels(provider=provider, model=model).observe(elapsed)
                if self._prices is not None:
                    cost = self._prices.cost(
                        provider, model, usage.input_tokens, usage.output_tokens
                    )
                    if cost is not None:
                        metrics.LLM_COST.labels(provider=provider, model=model).inc(cost)
                        span.set_attribute("kassist.cost_usd", cost)
        log.info(
            "llm.completion",
            provider=provider,
            model=model,
            cached=response.cached,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            latency_ms=round(response.latency_ms, 1),
            cost_usd=cost,
        )
        return response
