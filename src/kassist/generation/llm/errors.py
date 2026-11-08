"""LLM error taxonomy.

The split that matters is *retryable* vs *not*: a 429 or a 503 is worth retrying
(or failing over to another provider); a bad key or a malformed request is not.
"""

from __future__ import annotations


class LLMError(Exception):
    """Base class for every LLM-layer failure."""

    def __init__(self, message: str, *, provider: str | None = None) -> None:
        super().__init__(message)
        self.provider = provider


class RetryableLLMError(LLMError):
    """Transient failure — retrying later may succeed."""

    def __init__(
        self, message: str, *, provider: str | None = None, retry_after_s: float | None = None
    ) -> None:
        super().__init__(message, provider=provider)
        self.retry_after_s = retry_after_s


class LLMRateLimitError(RetryableLLMError):
    """HTTP 429 — free-tier quota or tokens-per-minute limit hit."""


class LLMUnavailableError(RetryableLLMError):
    """Timeout, connection refused, 5xx or provider overloaded."""


class LLMAuthError(LLMError):
    """Missing, invalid or unauthorised API key (401/403)."""


class LLMBadRequestError(LLMError):
    """The request itself is wrong (unknown model, context too long, ...)."""


class AllProvidersFailedError(LLMError):
    """Every provider in the fallback chain failed."""

    def __init__(self, errors: list[LLMError]) -> None:
        detail = "; ".join(f"{e.provider}: {e}" for e in errors)
        super().__init__(f"All LLM providers failed — {detail}")
        self.errors = errors
