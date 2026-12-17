"""Authentication, authorisation, rate limiting, streaming, retention and the admin CLI."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import text

from kassist.api.main import create_app
from kassist.auth.dependencies import RateLimiter
from kassist.auth.keys import Role, hash_key
from kassist.cli import main as cli_main
from kassist.container import Services
from kassist.core.config import Settings
from kassist.generation.llm import LLMUnavailableError
from tests.conftest import FakeLLM
from tests.fakes import make_services

HANDBOOK = (
    b"# Handbook\n\n## Annual leave\nEmployees receive 24 days of paid annual leave per year.\n"
)
SALARIES = b"# Salary bands\n\n## Engineering\nSenior engineers earn between 40 and 60 lakh.\n"
GOOD = "Employees receive 24 days of paid annual leave per year [S1]."


@pytest.fixture
def api_key_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_MODE", "api_key")


def _app(svc: Services) -> TestClient:
    return TestClient(create_app(Settings(), services=svc, readiness_checks={}))


async def _keys(svc: Services) -> dict[str, str]:
    assert svc.api_keys is not None
    _, admin = await svc.api_keys.create("admin", [], Role.ADMIN)
    _, staff = await svc.api_keys.create("staff", ["all-staff"])
    _, hr = await svc.api_keys.create("hr person", ["hr"])
    return {"admin": admin, "staff": staff, "hr": hr}


def _auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def secured(api_key_mode: None) -> Iterator[tuple[TestClient, dict[str, str], Services]]:
    svc = make_services(FakeLLM(GOOD))
    keys = asyncio.run(_keys(svc))
    with _app(svc) as client:
        admin = _auth(keys["admin"])
        client.post("/v1/documents", files={"file": ("handbook.md", HANDBOOK)}, headers=admin)
        client.post(
            "/v1/documents",
            files={"file": ("salaries.md", SALARIES)},
            data={"acl_groups": "hr"},
            headers=admin,
        )
        yield client, keys, svc


# ---------------------------------------------------------------------- authentication


def test_missing_and_invalid_keys_are_401(
    secured: tuple[TestClient, dict[str, str], Services],
) -> None:
    client, _, _ = secured
    missing = client.post("/v1/chat", json={"question": "annual leave?"})
    wrong = client.post(
        "/v1/chat", json={"question": "annual leave?"}, headers=_auth("ksk_not-a-real-key")
    )
    assert missing.status_code == 401
    assert missing.headers["WWW-Authenticate"] == "Bearer"
    assert wrong.status_code == 401


def test_x_api_key_header_also_accepted(
    secured: tuple[TestClient, dict[str, str], Services],
) -> None:
    client, keys, _ = secured
    me = client.get("/v1/me", headers={"X-API-Key": keys["staff"]})
    assert me.json() == {
        "name": "staff",
        "groups": ["all-staff", "public"],
        "role": "user",
        "expires_at": None,
    }


def test_groups_come_from_the_key_not_from_the_client(
    secured: tuple[TestClient, dict[str, str], Services],
) -> None:
    """The dev-mode header must not let an api_key caller widen their own access."""
    client, keys, _ = secured
    query = {"query": "salary bands senior engineers"}
    staff = client.post(
        "/v1/search", json=query, headers={**_auth(keys["staff"]), "X-User-Groups": "hr"}
    ).json()
    hr = client.post("/v1/search", json=query, headers=_auth(keys["hr"])).json()
    assert all(h["source_name"] != "salaries.md" for h in staff["hits"])
    assert hr["hits"][0]["source_name"] == "salaries.md"


def test_document_management_is_admin_only(
    secured: tuple[TestClient, dict[str, str], Services],
) -> None:
    client, keys, _ = secured
    upload = client.post(
        "/v1/documents", files={"file": ("x.md", b"# X\ntext")}, headers=_auth(keys["staff"])
    )
    listing = client.get("/v1/documents", headers=_auth(keys["staff"]))
    admin_listing = client.get("/v1/documents", headers=_auth(keys["admin"]))
    assert upload.status_code == 403
    assert listing.status_code == 403  # titles of restricted documents must not leak
    assert admin_listing.json()["total"] == 2


def test_revoked_key_stops_working(secured: tuple[TestClient, dict[str, str], Services]) -> None:
    client, keys, svc = secured
    assert client.get("/v1/me", headers=_auth(keys["staff"])).status_code == 200

    async def revoke() -> None:
        assert svc.api_keys is not None
        record = next(k for k in await svc.api_keys.list_keys() if k.name == "staff")
        assert await svc.api_keys.revoke(record.id)

    asyncio.run(revoke())
    assert client.get("/v1/me", headers=_auth(keys["staff"])).status_code == 401


async def test_only_the_hash_is_stored() -> None:
    svc = make_services(FakeLLM("x"))
    try:
        assert svc.api_keys is not None
        record, key = await svc.api_keys.create("x", ["hr"])
        async with svc.ingestion.registry.engine.connect() as conn:
            dump = " ".join(
                str(v)
                for row in (await conn.execute(text("SELECT * FROM api_keys"))).all()
                for v in row
            )
    finally:
        await svc.aclose()
    assert key.startswith("ksk_")
    assert key not in dump
    assert hash_key(key) in dump
    assert record.key_prefix == key[:8]


def test_dev_mode_is_refused_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("AUTH_MODE", "dev")
    with pytest.raises(ValidationError, match="refused when APP_ENV=prod"):
        Settings()


# ---------------------------------------------------------------------- rate limiting


def test_rate_limiter_sliding_window(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr("kassist.auth.dependencies.time.monotonic", lambda: now[0])
    limiter = RateLimiter(per_minute=2)
    assert limiter.check("a") is None
    assert limiter.check("a") is None
    wait = limiter.check("a")
    assert wait == pytest.approx(60.0)
    assert limiter.check("b") is None  # per principal
    now[0] += 60.0
    assert limiter.check("a") is None


def test_rate_limit_returns_429_with_retry_after(
    api_key_mode: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTH_RATE_LIMIT_PER_MINUTE", "2")
    svc = make_services(FakeLLM(GOOD))
    keys = asyncio.run(_keys(svc))
    with _app(svc) as client:
        codes = [
            client.post("/v1/search", json={"query": "leave"}, headers=_auth(keys["staff"]))
            for _ in range(3)
        ]
        other = client.post("/v1/search", json={"query": "leave"}, headers=_auth(keys["hr"]))
    assert [r.status_code for r in codes] == [200, 200, 429]
    assert int(codes[2].headers["Retry-After"]) >= 1
    assert other.status_code == 200


# ---------------------------------------------------------------------- streaming


def _events(body: str) -> list[tuple[str, dict[str, object]]]:
    out = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_stream_reports_stages_then_the_verified_answer() -> None:
    with _app(make_services(FakeLLM(GOOD))) as client:
        client.post("/v1/documents", files={"file": ("handbook.md", HANDBOOK)})
        response = client.post(
            "/v1/chat/stream", json={"question": "How many days of annual leave?"}
        )

    assert response.headers["content-type"].startswith("text/event-stream")
    events = _events(response.text)
    stages = [data["stage"] for name, data in events if name == "stage"]
    assert stages == ["searching", "writing", "verifying"]
    name, answer = events[-1]
    assert name == "answer"
    assert answer["status"] == "answered"
    assert answer["citations"][0]["label"] == "S1"
    assert answer["interaction_id"]


def test_stream_of_a_refusal_has_no_writing_stage() -> None:
    with _app(make_services(FakeLLM("unused"))) as client:
        client.post("/v1/documents", files={"file": ("handbook.md", HANDBOOK)})
        events = _events(
            client.post("/v1/chat/stream", json={"question": "Capital of France?"}).text
        )
    assert [d["stage"] for n, d in events if n == "stage"] == ["searching"]
    assert events[-1][1]["status"] == "refused"


def test_stream_reports_llm_outage_as_an_error_event() -> None:
    with _app(make_services(FakeLLM(LLMUnavailableError("secret upstream detail")))) as client:
        client.post("/v1/documents", files={"file": ("handbook.md", HANDBOOK)})
        response = client.post(
            "/v1/chat/stream", json={"question": "How many days of annual leave?"}
        )
    name, data = _events(response.text)[-1]
    assert name == "error"
    assert data["error"] == "llm_unavailable"
    assert "secret" not in response.text


def test_stream_reports_an_unexpected_failure_as_an_error_event() -> None:
    # Before: the stream ended with no answer and no error event.
    boom = RuntimeError("internal detail")
    with _app(make_services(FakeLLM(boom))) as client:  # type: ignore[arg-type]
        client.post("/v1/documents", files={"file": ("handbook.md", HANDBOOK)})
        response = client.post(
            "/v1/chat/stream", json={"question": "How many days of annual leave?"}
        )
    name, data = _events(response.text)[-1]
    assert name == "error"
    assert data["error"] == "internal_error"
    assert "internal detail" not in response.text


async def test_invalid_keys_are_not_cached() -> None:
    # Caching misses would let a caller spraying random keys grow the cache without bound.
    svc = make_services(FakeLLM("x"))
    try:
        store = svc.api_keys
        assert store is not None
        _, key = await store.create("x", [])
        for i in range(50):
            assert await store.verify(f"ksk_not-a-real-key-{i}") is None
        assert await store.verify(key) is not None
        assert len(store._cache) == 1
    finally:
        await svc.aclose()


# ---------------------------------------------------------------------- retention


async def test_retention_purges_old_interactions_and_their_feedback() -> None:
    from kassist.generation.answer import AnswerRequest

    svc = make_services(FakeLLM(GOOD))
    try:
        await svc.ingestion.ingest(HANDBOOK, "handbook.md")
        answer = await svc.answerer.answer(AnswerRequest("annual leave days?", ["public"]))
        store = svc.interactions
        assert store is not None
        old = await store.record(answer, acl_groups=["public"], request_id=None, trace_id=None)
        new = await store.record(answer, acl_groups=["public"], request_id=None, trace_id=None)
        await store.add_feedback(old, "down", None)
        async with svc.ingestion.registry.engine.begin() as conn:
            await conn.execute(
                text("UPDATE interactions SET created_at = :t WHERE id = :id"),
                {"t": datetime.now(UTC) - timedelta(days=200), "id": old},
            )
        deleted = await store.purge_before(datetime.now(UTC) - timedelta(days=90))
        assert deleted == (1, 1)
        assert await store.get(old) is None
        assert await store.get(new) is not None
    finally:
        await svc.aclose()


# ---------------------------------------------------------------------- CLI


def test_keys_cli_create_list_revoke(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POSTGRES_DSN", "sqlite+aiosqlite:///cli_keys.db")
    assert cli_main(["keys", "create", "--name", "Asha", "--groups", "hr,all-staff"]) == 0
    key = capsys.readouterr().out.strip()
    assert key.startswith("ksk_")

    assert cli_main(["keys", "list"]) == 0
    listing = capsys.readouterr().out
    assert "Asha" in listing
    assert key not in listing  # the key itself is never shown again
    key_id = listing.split()[0]

    assert cli_main(["keys", "revoke", key_id]) == 0
    assert cli_main(["keys", "revoke", key_id]) == 1  # already revoked
    assert cli_main(["retention", "purge", "--days", "30"]) == 0
    assert "Deleted 0 interaction(s)" in capsys.readouterr().out


def test_keys_cli_expiry_and_rotation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POSTGRES_DSN", "sqlite+aiosqlite:///cli_rotate.db")
    assert cli_main(["keys", "create", "--name", "Ravi", "--expires-days", "30"]) == 0
    first = capsys.readouterr()
    assert "expires " in first.err

    assert cli_main(["keys", "list"]) == 0
    listing = capsys.readouterr().out
    assert "active" in listing
    assert "never used" in listing
    key_id = listing.split()[0]

    assert cli_main(["keys", "rotate", key_id]) == 0
    rotated = capsys.readouterr()
    assert rotated.out.strip().startswith("ksk_")
    assert rotated.out.strip() != first.out.strip()
    assert "old key revoked" in rotated.err

    assert cli_main(["keys", "list"]) == 0
    states = [line.split()[2] for line in capsys.readouterr().out.splitlines()]
    assert sorted(states) == ["active", "revoked"]
    assert cli_main(["keys", "rotate", key_id]) == 1
