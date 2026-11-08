from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from kassist.api.main import create_app
from kassist.core.config import Settings
from tests.conftest import FakeLLM
from tests.fakes import make_services

HANDBOOK = b"# Handbook\n\n## Leave\nEmployees get 24 days of annual leave.\n"


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = create_app(
        Settings(), services=make_services(FakeLLM("x"), max_bytes=1024), readiness_checks={}
    )
    with TestClient(app) as c:
        yield c


def _upload(client: TestClient, name: str, data: bytes, acl: str | None = None):  # type: ignore[no-untyped-def]
    form = {"acl_groups": acl} if acl else None
    return client.post("/v1/documents", files={"file": (name, data)}, data=form)


def test_upload_is_accepted_then_indexed(client: TestClient) -> None:
    response = _upload(client, "handbook.md", HANDBOOK, acl="hr, all-staff")

    assert response.status_code == 202
    body = response.json()
    assert body["outcome"] == "queued"
    # TestClient runs background tasks before returning, so it's already processed.
    doc = client.get(body["status_url"]).json()
    assert doc["status"] == "indexed"
    assert doc["chunk_count"] == 1
    assert doc["title"] == "Handbook"
    assert doc["acl_groups"] == ["all-staff", "hr"]
    assert len(doc["content_hash"]) == 64


def test_identical_reupload_returns_200_unchanged(client: TestClient) -> None:
    first = _upload(client, "handbook.md", HANDBOOK).json()
    again = _upload(client, "handbook.md", HANDBOOK)

    assert again.status_code == 200
    assert again.json() == {**first, "outcome": "unchanged"}


def test_unsupported_type_is_415(client: TestClient) -> None:
    response = _upload(client, "malware.exe", b"MZ")
    assert response.status_code == 415
    assert "Supported" in response.json()["detail"]


def test_oversized_upload_is_413(client: TestClient) -> None:
    assert _upload(client, "big.txt", b"x" * 2048).status_code == 413


def test_failed_parse_is_visible_on_the_document(client: TestClient) -> None:
    body = _upload(client, "broken.docx", b"garbage").json()
    doc = client.get(body["status_url"]).json()
    assert doc["status"] == "failed"
    assert "Could not parse" in doc["error"]


def test_list_filter_and_pagination(client: TestClient) -> None:
    _upload(client, "a.md", b"# A\ntext a")
    _upload(client, "b.md", b"# B\ntext b")
    _upload(client, "c.docx", b"bad")

    page = client.get("/v1/documents", params={"limit": 1}).json()
    indexed = client.get("/v1/documents", params={"status": "indexed"}).json()

    assert page["total"] == 3
    assert len(page["items"]) == 1
    assert indexed["total"] == 2
    assert {d["source_name"] for d in indexed["items"]} == {"a.md", "b.md"}


def test_delete_then_404(client: TestClient) -> None:
    doc_id = _upload(client, "a.md", b"# A\ntext").json()["document_id"]

    assert client.delete(f"/v1/documents/{doc_id}").status_code == 204
    assert client.get(f"/v1/documents/{doc_id}").status_code == 404
    assert client.delete(f"/v1/documents/{doc_id}").status_code == 404
