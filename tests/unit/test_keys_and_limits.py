"""Key expiry and rotation, audit identity and the shared rate limiter."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import create_async_engine

from kassist.api.main import create_app
from kassist.auth.keys import ApiKeyRecord, ApiKeyStore, Role
from kassist.auth.ratelimit import DatabaseRateLimiter
from kassist.core.config import Settings
from kassist.knowledge.registry import DocumentRegistry
from tests.conftest import FakeLLM
from tests.fakes import make_services

GOOD = "Employees get 24 days of annual leave [S1]."
HANDBOOK = b"# Handbook\n\n## Leave\nEmployees get 24 days of annual leave.\n"


def _store(name: str = "keys.db") -> ApiKeyStore:
    return ApiKeyStore(DocumentRegistry.from_url(f"sqlite+aiosqlite:///{name}").engine)


async def test_expired_keys_are_rejected() -> None:
    store = _store()
    record, key = await store.create("temp", ["hr"], expires_in_days=30)
    principal = await store.verify(key)
    assert principal is not None
    assert principal.expires_at is not None

    async with store._sessions() as session, session.begin():
        await session.execute(
            update(ApiKeyRecord)
            .where(ApiKeyRecord.id == record.id)
            .values(expires_at=datetime.now(UTC) - timedelta(minutes=1))
        )
    store._cache.clear()
    assert await store.verify(key) is None


async def test_cached_keys_still_expire() -> None:
    store = _store()
    _, key = await store.create("temp", [], expires_in_days=1)
    principal = await store.verify(key)
    assert principal is not None
    digest = next(iter(store._cache))
    loaded_at, _ = store._cache[digest]
    expired = principal.__class__(
        principal.id,
        principal.name,
        principal.groups,
        principal.role,
        expires_at=datetime.now(UTC) - timedelta(seconds=1),
    )
    store._cache[digest] = (loaded_at, expired)
    await store.verify(key)  # falls through to the database, which is still valid
    assert store._cache[digest][1] != expired


async def test_keys_without_expiry_never_expire() -> None:
    store = _store()
    record, key = await store.create("service", [], expires_in_days=0)
    assert record.expires_at is None
    assert await store.verify(key) is not None


async def test_rotation_issues_a_new_key_and_revokes_the_old() -> None:
    store = _store()
    old, old_key = await store.create("Asha", ["hr", "all-staff"], Role.ADMIN)
    rotated = await store.rotate(old.id, expires_in_days=90)
    assert rotated is not None
    new, new_key = rotated

    assert new.id != old.id
    assert (new.name, sorted(new.groups), new.role) == ("Asha", sorted(old.groups), "admin")
    assert await store.verify(new_key) is not None
    store._cache.clear()
    assert await store.verify(old_key) is None
    assert await store.rotate(old.id) is None  # already revoked


async def test_last_used_is_recorded() -> None:
    store = _store()
    record, key = await store.create("user", [])
    await store.verify(key)
    (listed,) = [r for r in await store.list_keys() if r.id == record.id]
    assert listed.last_used_at is not None


def test_audit_log_records_who_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_MODE", "api_key")
    svc = make_services(FakeLLM(GOOD))
    assert svc.api_keys is not None
    _, admin = asyncio.run(svc.api_keys.create("admin", [], Role.ADMIN))
    _, staff = asyncio.run(svc.api_keys.create("Ravi (staff)", ["all-staff"]))
    with TestClient(create_app(Settings(), services=svc, readiness_checks={})) as client:
        client.post(
            "/v1/documents",
            files={"file": ("handbook.md", HANDBOOK)},
            headers={"Authorization": f"Bearer {admin}"},
        )
        body = client.post(
            "/v1/chat",
            json={"question": "How many days of annual leave?"},
            headers={"Authorization": f"Bearer {staff}"},
        ).json()
        doc = client.get("/v1/documents", headers={"Authorization": f"Bearer {admin}"}).json()

    assert svc.interactions is not None
    record = asyncio.run(svc.interactions.get(body["interaction_id"]))
    assert record is not None
    assert record.principal_name == "Ravi (staff)"
    assert record.principal_id is not None
    assert doc["items"][0]["uploaded_by"] == "admin"


# ------------------------------------------------------------------ shared rate limit


async def test_database_limiter_is_shared_between_replicas() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///limits.db")
    replica_a = DatabaseRateLimiter(engine, per_minute=3)
    replica_b = DatabaseRateLimiter(engine, per_minute=3)

    results = [
        await replica_a.acheck("key-1"),
        await replica_b.acheck("key-1"),
        await replica_a.acheck("key-1"),
        await replica_b.acheck("key-1"),  # 4th request across both replicas
    ]
    assert results[:3] == [None, None, None]
    assert results[3] is not None
    assert 1 <= results[3] <= 60
    assert await replica_b.acheck("key-2") is None  # per principal
    await engine.dispose()


async def test_database_limiter_fails_open() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///limits2.db")
    limiter = DatabaseRateLimiter(engine, per_minute=1)
    await engine.dispose()

    async def broken(_key: str) -> float | None:
        raise ConnectionError("database down")

    limiter._check = broken  # type: ignore[method-assign]
    assert await limiter.acheck("k") is None
