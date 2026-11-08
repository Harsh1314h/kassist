from __future__ import annotations

from collections.abc import Iterator

import pytest

from kassist.core.config import get_settings
from kassist.generation.llm import CompletionRequest, CompletionResponse, LLMError, Usage


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: object) -> Iterator[None]:
    """Tests never read the developer's real .env or inherit their shell's keys."""
    monkeypatch.chdir(tmp_path)  # type: ignore[arg-type]
    import os

    for key in list(os.environ):
        if key.startswith(("LLM_", "OLLAMA_", "GROQ_", "GEMINI_", "ANTHROPIC_", "APP_", "AUTH_")):
            monkeypatch.delenv(key, raising=False)
    # Most API tests exercise the RAG behaviour, not auth: they run in dev mode (groups
    # from X-User-Groups). tests/unit/test_auth.py switches to api_key mode explicitly.
    monkeypatch.setenv("AUTH_MODE", "dev")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class FakeLLM:
    """Scriptable LLMClient: returns or raises the queued outcomes in order."""

    def __init__(self, *outcomes: str | LLMError, name: str = "fake", model: str = "fake-1"):
        self._outcomes = list(outcomes)
        self._name = name
        self._model = model
        self.calls: list[CompletionRequest] = []
        self.closed = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.calls.append(request)
        outcome = self._outcomes.pop(0) if len(self._outcomes) > 1 else self._outcomes[0]
        if isinstance(outcome, LLMError):
            raise outcome
        return CompletionResponse(
            text=outcome, provider=self._name, model=self._model, usage=Usage(10, 5)
        )

    async def aclose(self) -> None:
        self.closed = True
