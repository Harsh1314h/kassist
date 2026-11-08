from __future__ import annotations

import pytest
from pydantic import ValidationError

from kassist.core.config import LLMProviderName, Settings


def test_defaults_run_fully_local_without_any_key() -> None:
    settings = Settings()
    assert settings.llm.provider is LLMProviderName.OLLAMA
    assert settings.llm.fallback_providers == []
    resolved = settings.providers.resolve(LLMProviderName.OLLAMA)
    assert resolved.api_key is None
    assert resolved.model == "qwen2.5:3b"


def test_fallbacks_parse_from_comma_separated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "gemini, ollama")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem_test")

    settings = Settings()

    assert settings.llm.fallback_providers == [LLMProviderName.GEMINI, LLMProviderName.OLLAMA]


def test_selected_provider_without_key_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    with pytest.raises(ValidationError, match="GROQ_API_KEY"):
        Settings()


def test_blank_key_is_treated_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        Settings()


def test_primary_cannot_also_be_a_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "ollama")
    with pytest.raises(ValidationError, match="must not contain the primary"):
        Settings()


def test_secrets_never_appear_in_dumps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-super-secret")

    settings = Settings()

    assert "super-secret" not in settings.model_dump_json()
    assert "super-secret" not in repr(settings)
