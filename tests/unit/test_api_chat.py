from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from kassist.api.chat import caller_groups
from kassist.api.main import create_app
from kassist.core.config import Settings
from kassist.generation.llm import LLMUnavailableError
from tests.conftest import FakeLLM
from tests.fakes import make_services

HANDBOOK = (
    b"# Handbook\n\n## Annual leave\nEmployees receive 24 days of paid annual leave per year.\n"
)


def _client(llm: FakeLLM) -> TestClient:
    return TestClient(create_app(Settings(), services=make_services(llm), readiness_checks={}))


@pytest.fixture
def client() -> Iterator[TestClient]:
    with _client(FakeLLM("Employees receive 24 days of paid annual leave per year [S1].")) as c:
        c.post("/v1/documents", files={"file": ("handbook.md", HANDBOOK)})
        yield c


def test_chat_returns_answer_with_citations(client: TestClient) -> None:
    response = client.post("/v1/chat", json={"question": "How many days of annual leave?"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["grounded"] is True
    assert body["citations"][0]["label"] == "S1"
    assert body["citations"][0]["heading_path"] == ["Handbook", "Annual leave"]
    assert body["usage"]["llm_calls"] == 1
    assert {"embed_ms", "search_ms", "rerank_ms", "generate_ms", "total_ms"} <= set(
        body["timings_ms"]
    )


def test_chat_refusal_is_200_with_reason(client: TestClient) -> None:
    body = client.post("/v1/chat", json={"question": "Capital of France?"}).json()
    assert body["status"] == "refused"
    assert body["refusal_reason"] == "no_relevant_documents"
    assert body["citations"] == []


def test_chat_validation(client: TestClient) -> None:
    assert client.post("/v1/chat", json={"question": ""}).status_code == 422
    assert client.post("/v1/chat", json={"question": "   "}).status_code == 422


def test_llm_outage_is_503_without_leaking_details() -> None:
    with _client(FakeLLM(LLMUnavailableError("secret upstream body"))) as c:
        c.post("/v1/documents", files={"file": ("handbook.md", HANDBOOK)})
        response = c.post("/v1/chat", json={"question": "How many days of annual leave?"})
    assert response.status_code == 503
    assert "secret" not in response.text


def test_search_returns_ranked_hits_without_llm(client: TestClient) -> None:
    body = client.post("/v1/search", json={"query": "annual leave days", "top_n": 3}).json()
    assert body["hits"][0]["rank"] == 1
    assert body["hits"][0]["citation"] == "Handbook > Annual leave"
    assert body["hits"][0]["rerank_score"] is not None


def test_search_respects_acl_header() -> None:
    with _client(FakeLLM("x")) as c:
        c.post(
            "/v1/documents",
            files={"file": ("pay.md", b"# Pay\nSenior salary band is 40 lakh.")},
            data={"acl_groups": "hr"},
        )
        anonymous = c.post("/v1/search", json={"query": "salary band"}).json()
        hr = c.post(
            "/v1/search", json={"query": "salary band"}, headers={"X-User-Groups": "hr"}
        ).json()
    assert anonymous["hits"] == []
    assert hr["hits"][0]["source_name"] == "pay.md"


def test_caller_groups_always_include_public() -> None:
    assert caller_groups(None) == ["public"]
    assert caller_groups(" hr, ,finance ") == ["finance", "hr", "public"]
