"""Wire-format tests using httpx.MockTransport — no network, no keys."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from kassist.generation.llm import (
    CompletionRequest,
    LLMAuthError,
    LLMBadRequestError,
    LLMRateLimitError,
    LLMUnavailableError,
    Message,
)
from kassist.generation.llm.providers import AnthropicProvider, OpenAICompatibleProvider

REQUEST = CompletionRequest(
    messages=(Message("system", "Be brief."), Message("user", "Hi")),
    temperature=0.0,
    max_tokens=50,
)


def _recording(status: int, body: Any, headers: dict[str, str] | None = None):  # type: ignore[no-untyped-def]
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["json"] = json.loads(request.content)
        return httpx.Response(status, json=body, headers=headers)

    return httpx.MockTransport(handler), seen


async def test_openai_compatible_request_and_response_mapping() -> None:
    transport, seen = _recording(
        200,
        {
            "model": "llama-3.3-70b-versatile",
            "choices": [{"message": {"content": "Hello!"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        },
    )
    llm = OpenAICompatibleProvider(
        name="groq",
        model="llama-3.3-70b-versatile",
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_test",
        transport=transport,
    )

    response = await llm.complete(REQUEST)

    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["headers"]["authorization"] == "Bearer gsk_test"
    assert seen["json"]["messages"][0] == {"role": "system", "content": "Be brief."}
    assert seen["json"]["max_tokens"] == 50
    assert response.text == "Hello!"
    assert response.provider == "groq"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (12, 3)


async def test_ollama_sends_no_auth_header() -> None:
    transport, seen = _recording(200, {"choices": [{"message": {"content": "ok"}}]})
    llm = OpenAICompatibleProvider(
        name="ollama",
        model="qwen2.5:3b",
        base_url="http://localhost:11434/v1",
        api_key=None,
        transport=transport,
    )

    response = await llm.complete(REQUEST)

    assert "authorization" not in seen["headers"]
    assert response.usage.total_tokens == 0  # missing usage is tolerated


async def test_anthropic_lifts_system_prompt_and_joins_text_blocks() -> None:
    transport, seen = _recording(
        200,
        {
            "model": "claude-sonnet-5-5",
            "content": [{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}],
            "usage": {"input_tokens": 9, "output_tokens": 2},
        },
    )
    llm = AnthropicProvider(
        model="claude-sonnet-5-5",
        base_url="https://api.anthropic.com/v1",
        api_key="sk-ant-test",
        transport=transport,
    )

    response = await llm.complete(REQUEST)

    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == "sk-ant-test"
    assert "anthropic-version" in seen["headers"]
    assert seen["json"]["system"] == "Be brief."
    assert seen["json"]["messages"] == [{"role": "user", "content": "Hi"}]
    assert response.text == "Hello"
    assert response.usage.total_tokens == 11


@pytest.mark.parametrize(
    ("status", "headers", "expected", "retry_after"),
    [
        (401, None, LLMAuthError, None),
        (429, {"retry-after": "7"}, LLMRateLimitError, 7.0),
        (503, None, LLMUnavailableError, None),
        (529, None, LLMUnavailableError, None),
        (400, None, LLMBadRequestError, None),
    ],
)
async def test_http_status_maps_to_typed_error(
    status: int,
    headers: dict[str, str] | None,
    expected: type[Exception],
    retry_after: float | None,
) -> None:
    transport, _ = _recording(status, {"error": "x"}, headers)
    llm = OpenAICompatibleProvider(
        name="groq", model="m", base_url="https://x/v1", api_key="k", transport=transport
    )

    with pytest.raises(expected) as info:
        await llm.complete(REQUEST)

    assert getattr(info.value, "provider", None) == "groq"
    if retry_after is not None:
        assert info.value.retry_after_s == retry_after  # type: ignore[attr-defined]


async def test_connection_refused_is_retryable_unavailable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    llm = OpenAICompatibleProvider(
        name="ollama",
        model="m",
        base_url="http://localhost:11434/v1",
        api_key=None,
        transport=httpx.MockTransport(refuse),
    )

    with pytest.raises(LLMUnavailableError):
        await llm.complete(REQUEST)
