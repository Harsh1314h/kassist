"""Concrete provider clients.

Two wire formats cover all four providers:

* **OpenAI-compatible** `/chat/completions` — Ollama, Groq and Gemini all expose it,
  so one class serves three vendors.
* **Anthropic Messages** `/messages` — different shape (top-level `system`,
  content blocks), so it gets its own class.

Both use plain `httpx` rather than vendor SDKs: fewer dependencies, identical
error handling, and trivially mockable in tests via `httpx.MockTransport`.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from kassist.generation.llm._http import post_json
from kassist.generation.llm.base import CompletionRequest, CompletionResponse, Usage
from kassist.generation.llm.errors import LLMUnavailableError

ANTHROPIC_API_VERSION = "2023-06-01"


class _HTTPProvider:
    def __init__(
        self,
        *,
        name: str,
        model: str,
        base_url: str,
        headers: dict[str, str],
        timeout_s: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._name = name
        self._model = model
        self._client = httpx.AsyncClient(
            base_url=base_url, headers=headers, timeout=timeout_s, transport=transport
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    async def aclose(self) -> None:
        await self._client.aclose()


class OpenAICompatibleProvider(_HTTPProvider):
    def __init__(
        self,
        *,
        name: str,
        model: str,
        base_url: str,
        api_key: str | None,
        timeout_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        super().__init__(
            name=name,
            model=model,
            base_url=base_url,
            headers=headers,
            timeout_s=timeout_s,
            transport=transport,
        )

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        started = time.perf_counter()
        data = await post_json(self._client, "/chat/completions", payload, provider=self._name)
        latency_ms = (time.perf_counter() - started) * 1000

        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMUnavailableError(
                f"unexpected response shape: {str(data)[:200]}", provider=self._name
            ) from exc

        usage = data.get("usage") or {}
        return CompletionResponse(
            text=text,
            provider=self._name,
            model=data.get("model", self._model),
            usage=Usage(
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
            ),
            latency_ms=latency_ms,
        )


class AnthropicProvider(_HTTPProvider):
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        timeout_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            name="anthropic",
            model=model,
            base_url=base_url,
            headers={"x-api-key": api_key, "anthropic-version": ANTHROPIC_API_VERSION},
            timeout_s=timeout_s,
            transport=transport,
        )

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": [
                {"role": m.role, "content": m.content}
                for m in request.messages
                if m.role != "system"
            ],
        }
        if system:
            payload["system"] = system

        started = time.perf_counter()
        data = await post_json(self._client, "/messages", payload, provider=self._name)
        latency_ms = (time.perf_counter() - started) * 1000

        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise LLMUnavailableError(
                f"unexpected response shape: {str(data)[:200]}", provider=self._name
            )
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage = data.get("usage") or {}
        return CompletionResponse(
            text=text,
            provider=self._name,
            model=data.get("model", self._model),
            usage=Usage(
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
            ),
            latency_ms=latency_ms,
        )
