"""API surface hardening: request body limits and no API docs in production."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi.testclient import TestClient

from kassist.api.main import create_app
from kassist.core.config import AuthSettings, Environment, IngestionSettings, Settings
from tests.conftest import FakeLLM
from tests.fakes import make_services

_MB = 1_048_576


def _client(llm: FakeLLM, settings: Settings | None = None) -> TestClient:
    app = create_app(settings or Settings(), services=make_services(llm), readiness_checks={})
    return TestClient(app)


def test_oversized_json_body_is_rejected_before_the_handler_runs() -> None:
    llm = FakeLLM("unused")
    with _client(llm) as client:
        response = client.post(
            "/v1/chat",
            content=b'{"question": "' + b"x" * (5 * _MB) + b'"}',
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413
    assert "exceeds the 4 MB limit" in response.json()["detail"]
    assert llm.calls == []


def test_body_without_content_length_is_counted_as_it_arrives() -> None:
    """Chunked transfer sends no Content-Length, so the declared-size check cannot see it."""

    def chunks() -> Iterator[bytes]:
        yield b'{"question": "'
        for _ in range(5):
            yield b"x" * _MB
        yield b'"}'

    llm = FakeLLM("unused")
    with _client(llm) as client:
        response = client.post(
            "/v1/chat", content=chunks(), headers={"Content-Type": "application/json"}
        )

    assert "content-length" not in response.request.headers
    assert response.status_code == 413
    assert llm.calls == []


def test_upload_limit_is_separate_and_larger() -> None:
    settings = Settings(ingestion=IngestionSettings(max_upload_mb=0.5))  # +1 MB framing slack
    with _client(FakeLLM("unused"), settings) as client:
        too_big = client.post("/v1/documents", files={"file": ("big.txt", b"x" * (2 * _MB))})
        ordinary = client.post("/v1/documents", files={"file": ("ok.txt", b"hello world")})

    assert too_big.status_code == 413
    assert "Request body exceeds" in too_big.json()["detail"]
    assert ordinary.status_code == 202


def test_api_docs_are_served_in_dev_but_not_in_production() -> None:
    prod = Settings(app_env=Environment.PROD, auth=AuthSettings(mode="api_key"))

    with _client(FakeLLM("unused")) as dev_client:
        assert dev_client.get("/openapi.json").status_code == 200
    with _client(FakeLLM("unused"), prod) as prod_client:
        assert prod_client.get("/docs").status_code == 404
        assert prod_client.get("/openapi.json").status_code == 404
        assert prod_client.get("/health/live").status_code == 200


def test_model_runtimes_do_not_phone_home() -> None:
    import os

    import kassist  # noqa: F401  - sets the defaults on import

    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"


def test_unexpected_errors_return_json() -> None:
    from fastapi.testclient import TestClient

    from kassist.api.main import create_app
    from kassist.core.config import Settings
    from tests.conftest import FakeLLM
    from tests.fakes import make_services

    services = make_services(FakeLLM("x"))

    async def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("database exploded")

    services.retriever.retrieve = boom  # type: ignore[method-assign]
    app = create_app(Settings(), services=services, readiness_checks={})
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/v1/search", json={"query": "leave"})
    assert response.status_code == 500
    body = response.json()
    assert body["error"] == "internal_error"
    assert "exploded" not in response.text  # no internals leak to the client
