from __future__ import annotations

import json

import pytest

from kassist.cli import main


def test_config_prints_masked_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_very_secret")

    assert main(["config"]) == 0

    out = capsys.readouterr().out
    assert json.loads(out)["llm"]["provider"] == "groq"
    assert "gsk_very_secret" not in out


def test_invalid_config_exits_with_code_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")  # no key set

    assert main(["config"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_llm_check_reports_unreachable_provider(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9/v1")  # discard port: refuses
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")

    assert main(["llm-check", "hi"]) == 1
    assert "LLMUnavailableError" in capsys.readouterr().err
