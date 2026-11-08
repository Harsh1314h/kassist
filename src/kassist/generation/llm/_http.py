"""Shared HTTP plumbing: one place that maps transport/status failures to LLM errors."""

from __future__ import annotations

from typing import Any

import httpx

from kassist.generation.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMError,
    LLMRateLimitError,
    LLMUnavailableError,
)


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    try:
        return float(raw) if raw is not None else None
    except ValueError:
        return None  # HTTP-date form; fall back to our own backoff


def _error_for_status(response: httpx.Response, provider: str) -> LLMError:
    status = response.status_code
    body = response.text[:500]
    msg = f"HTTP {status}: {body}"
    if status in (401, 403):
        return LLMAuthError(msg, provider=provider)
    if status == 429:
        return LLMRateLimitError(msg, provider=provider, retry_after_s=_retry_after(response))
    if status >= 500:  # includes Anthropic's 529 "overloaded"
        return LLMUnavailableError(msg, provider=provider, retry_after_s=_retry_after(response))
    return LLMBadRequestError(msg, provider=provider)


async def post_json(
    client: httpx.AsyncClient, path: str, payload: dict[str, Any], *, provider: str
) -> dict[str, Any]:
    try:
        response = await client.post(path, json=payload)
    except httpx.TimeoutException as exc:
        raise LLMUnavailableError(f"timeout: {exc!r}", provider=provider) from exc
    except httpx.TransportError as exc:  # connection refused, DNS, reset...
        raise LLMUnavailableError(f"transport error: {exc!r}", provider=provider) from exc

    if response.is_error:
        raise _error_for_status(response, provider)
    try:
        data: dict[str, Any] = response.json()
    except ValueError as exc:
        raise LLMUnavailableError("provider returned non-JSON body", provider=provider) from exc
    return data
