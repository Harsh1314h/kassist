from __future__ import annotations

from fastapi.testclient import TestClient

from kassist.api.main import create_app
from kassist.core.config import Settings
from tests.conftest import FakeLLM
from tests.fakes import make_services


async def _ok() -> None:
    return None


async def _down() -> None:
    raise ConnectionError("qdrant unreachable")


def _client(**checks) -> tuple[TestClient, FakeLLM]:  # type: ignore[no-untyped-def]
    llm = FakeLLM("x", name="ollama", model="qwen2.5:3b")
    app = create_app(Settings(), services=make_services(llm), readiness_checks=checks)
    return TestClient(app), llm


def test_liveness_never_depends_on_services() -> None:
    client, _ = _client(qdrant=_down)
    with client:
        assert client.get("/health/live").json() == {"status": "ok"}


def test_readiness_ok_when_all_components_up() -> None:
    client, _ = _client(qdrant=_ok)
    with client:
        response = client.get("/health/ready")
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["llm_provider"] == "ollama"
    assert body["components"] == [{"name": "qdrant", "status": "ok", "detail": None}]


def test_readiness_503_when_a_component_is_down() -> None:
    client, _ = _client(qdrant=_down)
    with client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["components"][0]["detail"] == "ConnectionError"


def test_request_id_is_generated_or_propagated() -> None:
    client, _ = _client()
    with client:
        generated = client.get("/health/live").headers["X-Request-ID"]
        echoed = client.get("/health/live", headers={"X-Request-ID": "abc-123"})
    assert len(generated) == 32
    assert echoed.headers["X-Request-ID"] == "abc-123"


def test_llm_client_is_closed_on_shutdown() -> None:
    client, llm = _client()
    with client:
        pass
    assert llm.closed
