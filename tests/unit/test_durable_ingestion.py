"""The ingestion queue survives restarts, crashed workers and hostile files."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from kassist.api.main import create_app
from kassist.core.config import Settings
from kassist.db import current_revision, migrate
from kassist.db.migrate import alembic_config
from kassist.ingestion.blobs import BlobStore
from kassist.ingestion.limits import DEFAULT_LIMITS
from kassist.ingestion.sandbox import ParseTimeoutError, parse_isolated, run_isolated
from kassist.ingestion.service import IngestionService, SubmitOutcome, sha256
from kassist.ingestion.worker import IngestionWorker
from kassist.knowledge.registry import Base, DocumentStatus
from tests.conftest import FakeLLM
from tests.fakes import make_service, make_services
from tests.unit._slow import sleep_then_return

HANDBOOK = b"# Handbook\n\n## Leave\nEmployees get 24 days of annual leave.\n"


def durable(db: str = "sqlite+aiosqlite:///queue.db") -> IngestionService:
    service = make_service(db)
    service.blobs = BlobStore(Path("uploads"))
    return service


# ------------------------------------------------------------------ queue


async def test_queued_upload_survives_a_restart() -> None:
    before = durable()
    submission = await before.submit(HANDBOOK, "handbook.md")
    assert submission.outcome is SubmitOutcome.QUEUED
    await before.registry.close()  # the process dies before processing

    after = durable()  # a new process: only the database and the stored file remain
    worker = IngestionWorker(after)
    assert await worker.run_once() is True
    assert await worker.run_once() is False  # queue drained

    record = await after.registry.get(submission.document_id)
    assert record is not None
    assert record.status == DocumentStatus.INDEXED
    assert record.chunk_count == 1


async def test_a_claimed_document_is_not_processed_twice() -> None:
    service = durable()
    submission = await service.submit(HANDBOOK, "handbook.md")
    assert await service.registry.claim(submission.document_id) is True
    assert await service.registry.claim(submission.document_id) is False

    result = await service.process(submission.document_id)
    assert result.status is SubmitOutcome.IN_PROGRESS


async def test_crashed_worker_jobs_are_requeued_then_failed() -> None:
    service = durable()
    doc_id = (await service.submit(HANDBOOK, "handbook.md")).document_id

    for attempt in range(1, 4):
        assert await service.registry.claim(doc_id)  # a worker starts... and dies
        # lease -1 s: "expired" regardless of clock resolution (Windows ticks ~15 ms)
        requeued, failed = await service.registry.requeue_stale(lease_s=-1, max_attempts=3)
        if attempt < 3:
            assert (requeued, failed) == (1, 0)
        else:
            assert (requeued, failed) == (0, 1)

    record = await service.registry.get(doc_id)
    assert record is not None
    assert record.status == DocumentStatus.FAILED
    assert "interrupted 3 times" in (record.error or "")


async def test_live_jobs_are_left_alone() -> None:
    service = durable()
    doc_id = (await service.submit(HANDBOOK, "handbook.md")).document_id
    await service.registry.claim(doc_id)
    assert await service.registry.requeue_stale(lease_s=600, max_attempts=3) == (0, 0)


async def test_missing_original_fails_with_a_clear_reason() -> None:
    service = durable()
    doc_id = (await service.submit(HANDBOOK, "handbook.md")).document_id
    assert service.blobs is not None
    service.blobs.delete(sha256(HANDBOOK))

    await IngestionWorker(service).run_once()
    record = await service.registry.get(doc_id)
    assert record is not None
    assert record.status == DocumentStatus.FAILED
    assert "upload it again" in (record.error or "")


async def test_originals_are_removed_when_no_document_uses_them() -> None:
    service = durable()
    blobs = service.blobs
    assert blobs is not None
    first = await service.ingest(HANDBOOK, "handbook.md")
    assert blobs.exists(sha256(HANDBOOK))

    changed = HANDBOOK + b"\nNew paragraph.\n"
    await service.ingest(changed, "handbook.md")  # new version replaces the old file
    assert not blobs.exists(sha256(HANDBOOK))
    assert blobs.exists(sha256(changed))

    assert await service.delete(first.document_id)
    assert not blobs.exists(sha256(changed))


async def test_requeue_reindexes_from_the_stored_original() -> None:
    service = durable()
    doc_id = (await service.ingest(HANDBOOK, "handbook.md")).document_id
    assert await service.registry.requeue(doc_id) is True
    assert await service.registry.requeue(doc_id) is False  # already queued

    await IngestionWorker(service).run_once()
    record = await service.registry.get(doc_id)
    assert record is not None
    assert record.status == DocumentStatus.INDEXED


def test_blob_keys_cannot_escape_the_folder(tmp_path: Path) -> None:
    blobs = BlobStore(tmp_path)
    for bad in ("../../etc/passwd", "A" * 64, "abc", "g" * 64):
        with pytest.raises(ValueError, match="SHA-256"):
            blobs.get(bad)


# ------------------------------------------------------------------ API


@pytest.fixture
def durable_client() -> Iterator[TestClient]:
    services = make_services(FakeLLM("x"), db_url="sqlite+aiosqlite:///api_queue.db")
    services.ingestion.blobs = BlobStore(Path("api_uploads"))
    app = create_app(Settings(), services=services, readiness_checks={})
    with TestClient(app) as client:
        yield client


def _wait_for(client: TestClient, url: str, status: str, timeout_s: float = 15) -> dict:  # type: ignore[type-arg]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        doc = client.get(url).json()
        if doc["status"] == status:
            return doc  # type: ignore[no-any-return]
        time.sleep(0.1)
    raise AssertionError(f"{url} never reached {status}: {doc}")


def test_in_process_worker_indexes_uploads_and_reindexes(durable_client: TestClient) -> None:
    upload = durable_client.post("/v1/documents", files={"file": ("handbook.md", HANDBOOK)})
    assert upload.status_code == 202
    body = upload.json()
    doc = _wait_for(durable_client, body["status_url"], "indexed")
    assert doc["attempts"] == 1
    assert doc["uploaded_by"] == "dev"

    again = durable_client.post(f"/v1/documents/{body['document_id']}/reindex")
    assert again.status_code == 202
    _wait_for(durable_client, body["status_url"], "indexed")

    assert durable_client.post("/v1/documents/nope/reindex").status_code == 404


# ------------------------------------------------------------------ sandbox


def test_isolated_runner_returns_results() -> None:
    assert run_isolated(sleep_then_return, (0.0, "ok"), timeout_s=60) == "ok"


def test_isolated_runner_stops_runaway_work() -> None:
    started = time.monotonic()
    with pytest.raises(ParseTimeoutError, match="longer than"):
        run_isolated(sleep_then_return, (60.0, "never"), timeout_s=2)
    assert time.monotonic() - started < 30


async def test_parse_isolated_parses_real_documents() -> None:
    parsed = await parse_isolated(HANDBOOK, "handbook.md", DEFAULT_LIMITS, timeout_s=60)
    assert parsed.title == "Handbook"


# ------------------------------------------------------------------ migrations


async def test_migrations_adopt_a_database_made_before_them() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///legacy.db")
    await migrate(engine, "0001")  # the original tables...
    async with engine.begin() as conn:
        await conn.execute(text("DROP TABLE alembic_version"))  # ...without migration history
        await conn.execute(
            text(
                "INSERT INTO documents (id, source_name, content_hash, source_type, status, "
                "size_bytes, chunk_count, acl_groups, created_at, updated_at) VALUES "
                "('d1', 'a.md', 'h', 'markdown', 'indexed', 1, 1, '[]', "
                "'2026-01-01 00:00:00', '2026-01-01 00:00:00')"
            )
        )
    await migrate(engine)
    head = ScriptDirectory.from_config(alembic_config()).get_current_head()
    assert await current_revision(engine) == head
    async with engine.connect() as conn:
        attempts = await conn.scalar(text("SELECT attempts FROM documents WHERE id = 'd1'"))
    assert attempts == 0  # existing rows kept, new column filled
    await engine.dispose()


async def test_migrations_match_the_models() -> None:
    """A model change without a migration fails here, not in production."""
    engine = create_async_engine("sqlite+aiosqlite:///models.db")
    await migrate(engine)

    def diff(connection):  # type: ignore[no-untyped-def]
        context = MigrationContext.configure(connection, opts={"compare_type": True})
        return compare_metadata(context, Base.metadata)

    async with engine.connect() as conn:
        changes = await conn.run_sync(diff)
    await engine.dispose()
    assert changes == []


async def test_concurrent_first_queries_migrate_once() -> None:
    service = durable("sqlite+aiosqlite:///concurrent.db")
    results = await asyncio.gather(*(service.registry.list_documents() for _ in range(5)))
    assert all(total == 0 for _, total in results)
