"""Builds the configured LLM client stack from settings."""

from __future__ import annotations

import httpx

from kassist.core.config import LLMProviderName, ProviderConfig, Settings
from kassist.generation.llm.base import LLMClient
from kassist.generation.llm.providers import AnthropicProvider, OpenAICompatibleProvider
from kassist.generation.llm.resilience import (
    CachedLLM,
    FallbackLLM,
    InstrumentedLLM,
    RetryingLLM,
    TokenBudgetLLM,
    TTLCache,
)
from kassist.observability.pricing import load_prices


def build_provider(
    config: ProviderConfig,
    *,
    timeout_s: float,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LLMClient:
    api_key = config.api_key.get_secret_value() if config.api_key else None
    if config.name is LLMProviderName.ANTHROPIC:
        assert api_key is not None  # guaranteed by ProviderSettings.resolve
        return AnthropicProvider(
            model=config.model,
            base_url=config.base_url,
            api_key=api_key,
            timeout_s=timeout_s,
            transport=transport,
        )
    return OpenAICompatibleProvider(
        name=config.name.value,
        model=config.model,
        base_url=config.base_url,
        api_key=api_key,
        timeout_s=timeout_s,
        transport=transport,
    )


def paced(
    client: LLMClient, tokens_per_minute: int, *, max_wait_s: float | None = None
) -> LLMClient:
    """Wrap in a tokens-per-minute budget when one is configured (0 = unlimited)."""
    if tokens_per_minute <= 0:
        return client
    return TokenBudgetLLM(client, tokens_per_minute=tokens_per_minute, max_wait_s=max_wait_s)


def build_llm(settings: Settings) -> LLMClient:
    llm = settings.llm
    # Pacing sits *inside* retries, so a retried call also waits for budget.
    targets = llm.targets()
    # Every model but the last spills over to the next instead of queueing when its budget
    # is full (LLM_PACING_MAX_WAIT_S); the last one waits, so a burst is slowed, not failed.
    spill = llm.pacing_max_wait_s or None
    chain: list[LLMClient] = [
        RetryingLLM(
            paced(
                build_provider(settings.providers.resolve(name, model), timeout_s=llm.timeout_s),
                llm.tokens_per_minute,
                max_wait_s=spill if i < len(targets) - 1 else None,
            ),
            max_retries=llm.max_retries,
        )
        for i, (name, model) in enumerate(targets)
    ]
    client: LLMClient = chain[0] if len(chain) == 1 else FallbackLLM(chain)
    if llm.cache_enabled:
        client = CachedLLM(client, TTLCache(llm.cache_max_entries, llm.cache_ttl_s))
    return InstrumentedLLM(client, load_prices(settings.observability.pricing_file))
