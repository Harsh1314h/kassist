"""Document registry (Postgres): the system of record for *what* is indexed.

Qdrant answers "which chunks are similar?"; the registry answers "which documents
exist, which version (content hash) is indexed, did ingestion succeed, who may read
it?". Keeping them separate means the vector index can always be rebuilt from the
registry plus the source files.

The schema is managed by Alembic migrations (`kassist.db`), applied lazily before the
first query or explicitly with `kassist db upgrade`.

The registry is also the ingestion job queue: a QUEUED row is a job, a worker claims it
with a conditional UPDATE (so two workers never process the same document) and the
row's `updated_at` is the lease — a PROCESSING row nobody has touched for longer than
the lease belongs to a worker that died, and is queued again.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from sqlalchemy import JSON, DateTime, Integer, String, Text, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class DocumentStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class Base(DeclarativeBase):
    pass


def _now() -> datetime:
    return datetime.now(UTC)


class DocumentRecord(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    # Logical identity: re-uploading the same name with new content = new version.
    source_name: Mapped[str] = mapped_column(String(512), unique=True, index=True)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    source_type: Mapped[str] = mapped_column(String(16))
    title: Mapped[str | None] = mapped_column(String(512), nullable=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    size_bytes: Mapped[int] = mapped_column(Integer)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    acl_groups: Mapped[list[str]] = mapped_column(JSON, default=list)
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    uploaded_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )


class DocumentRegistry:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._sessions = async_sessionmaker(engine, expire_on_commit=False)
        self._schema_ready = False

    @classmethod
    def from_url(cls, url: str) -> DocumentRegistry:
        return cls(create_async_engine(url, pool_pre_ping=True))

    async def ensure_schema(self) -> None:
        """Idempotent; called lazily so the API can start while Postgres is still booting."""
        if self._schema_ready:
            return
        from kassist.db import migrate  # late import: migrations import this module

        await migrate(self._engine)
        self._schema_ready = True

    async def ping(self) -> None:
        async with self._engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    @property
    def engine(self) -> AsyncEngine:
        """Shared with the interaction audit log (same database, one connection pool)."""
        return self._engine

    async def close(self) -> None:
        await self._engine.dispose()

    # ------------------------------------------------------------------ reads

    async def get(self, document_id: str) -> DocumentRecord | None:
        await self.ensure_schema()
        async with self._sessions() as session:
            return await session.get(DocumentRecord, document_id)

    async def get_by_source(self, source_name: str) -> DocumentRecord | None:
        await self.ensure_schema()
        async with self._sessions() as session:
            result = await session.execute(
                select(DocumentRecord).where(DocumentRecord.source_name == source_name)
            )
            return result.scalar_one_or_none()

    async def list_documents(
        self, *, limit: int = 50, offset: int = 0, status: DocumentStatus | None = None
    ) -> tuple[Sequence[DocumentRecord], int]:
        await self.ensure_schema()
        async with self._sessions() as session:
            query = select(DocumentRecord)
            total_query = select(func.count()).select_from(DocumentRecord)
            if status is not None:
                query = query.where(DocumentRecord.status == status.value)
                total_query = total_query.where(DocumentRecord.status == status.value)
            rows = await session.execute(
                query.order_by(DocumentRecord.created_at.desc()).limit(limit).offset(offset)
            )
            total = await session.scalar(total_query)
            return rows.scalars().all(), int(total or 0)

    # ------------------------------------------------------------------ writes

    async def upsert_queued(
        self,
        *,
        source_name: str,
        content_hash: str,
        source_type: str,
        size_bytes: int,
        acl_groups: list[str],
        uploaded_by: str | None = None,
    ) -> DocumentRecord:
        """Register a new document, or a new version of an existing one, as QUEUED.

        Keeps the existing id for a new version so that chunk ids (and any
        citations/feedback pointing at them) stay stable across re-indexing.
        """
        await self.ensure_schema()
        async with self._sessions() as session, session.begin():
            result = await session.execute(
                select(DocumentRecord).where(DocumentRecord.source_name == source_name)
            )
            record = result.scalar_one_or_none()
            if record is None:
                record = DocumentRecord(id=str(uuid.uuid4()), source_name=source_name)
                session.add(record)
            record.content_hash = content_hash
            record.source_type = source_type
            record.size_bytes = size_bytes
            record.acl_groups = acl_groups
            record.status = DocumentStatus.QUEUED.value
            record.error = None
            record.attempts = 0
            record.uploaded_by = uploaded_by
            record.updated_at = _now()
            return record

    async def set_status(
        self,
        document_id: str,
        status: DocumentStatus,
        *,
        error: str | None = None,
        chunk_count: int | None = None,
        title: str | None = None,
    ) -> None:
        await self.ensure_schema()
        async with self._sessions() as session, session.begin():
            record = await session.get(DocumentRecord, document_id)
            if record is None:
                return
            record.status = status.value
            record.error = error
            if chunk_count is not None:
                record.chunk_count = chunk_count
            if title is not None:
                record.title = title
            record.updated_at = _now()

    # ------------------------------------------------------------------ job queue

    async def claim(self, document_id: str) -> bool:
        """QUEUED -> PROCESSING for this document, atomically. False if someone else
        (another worker, or the API's background task) already claimed it."""
        await self.ensure_schema()
        async with self._sessions() as session, session.begin():
            result = await session.execute(
                update(DocumentRecord)
                .where(
                    DocumentRecord.id == document_id,
                    DocumentRecord.status == DocumentStatus.QUEUED.value,
                )
                .values(
                    status=DocumentStatus.PROCESSING.value,
                    attempts=DocumentRecord.attempts + 1,
                    updated_at=_now(),
                )
            )
            return bool(result.rowcount)  # type: ignore[attr-defined]

    async def claim_next(self) -> DocumentRecord | None:
        """Claim the oldest queued document, or None when the queue is empty."""
        await self.ensure_schema()
        for _ in range(5):  # lost a race to another worker: try the next one
            async with self._sessions() as session:
                candidate = await session.scalar(
                    select(DocumentRecord.id)
                    .where(DocumentRecord.status == DocumentStatus.QUEUED.value)
                    .order_by(DocumentRecord.updated_at)
                    .limit(1)
                )
            if candidate is None:
                return None
            if await self.claim(candidate):
                return await self.get(candidate)
        return None

    async def touch(self, document_id: str) -> None:
        """Renew the lease of a document being processed."""
        await self.ensure_schema()
        async with self._sessions() as session, session.begin():
            await session.execute(
                update(DocumentRecord)
                .where(DocumentRecord.id == document_id)
                .values(updated_at=_now())
            )

    async def requeue_stale(self, lease_s: float, max_attempts: int) -> tuple[int, int]:
        """PROCESSING rows whose lease expired: queue again, or fail after max_attempts.

        Returns (requeued, failed)."""
        await self.ensure_schema()
        cutoff = _now() - timedelta(seconds=lease_s)
        stale = (
            DocumentRecord.status == DocumentStatus.PROCESSING.value,
            DocumentRecord.updated_at < cutoff,
        )
        async with self._sessions() as session, session.begin():
            failed = await session.execute(
                update(DocumentRecord)
                .where(*stale, DocumentRecord.attempts >= max_attempts)
                .values(
                    status=DocumentStatus.FAILED.value,
                    error=f"Processing was interrupted {max_attempts} times; "
                    "upload the file again or contact an administrator",
                    updated_at=_now(),
                )
            )
            requeued = await session.execute(
                update(DocumentRecord)
                .where(*stale, DocumentRecord.attempts < max_attempts)
                .values(status=DocumentStatus.QUEUED.value, updated_at=_now())
            )
        return (
            int(requeued.rowcount or 0),  # type: ignore[attr-defined]
            int(failed.rowcount or 0),  # type: ignore[attr-defined]
        )

    async def requeue(self, document_id: str) -> bool:
        """Queue a document again (re-index from the stored original). False if it is
        unknown or already queued/processing."""
        await self.ensure_schema()
        async with self._sessions() as session, session.begin():
            result = await session.execute(
                update(DocumentRecord)
                .where(
                    DocumentRecord.id == document_id,
                    DocumentRecord.status.in_(
                        [DocumentStatus.INDEXED.value, DocumentStatus.FAILED.value]
                    ),
                )
                .values(
                    status=DocumentStatus.QUEUED.value, error=None, attempts=0, updated_at=_now()
                )
            )
            return bool(result.rowcount)  # type: ignore[attr-defined]

    async def count_by_status(self) -> dict[str, int]:
        await self.ensure_schema()
        async with self._sessions() as session:
            rows = await session.execute(
                select(DocumentRecord.status, func.count()).group_by(DocumentRecord.status)
            )
            return {status: int(n) for status, n in rows.all()}

    async def hash_in_use(self, content_hash: str) -> bool:
        await self.ensure_schema()
        async with self._sessions() as session:
            n = await session.scalar(
                select(func.count())
                .select_from(DocumentRecord)
                .where(DocumentRecord.content_hash == content_hash)
            )
            return bool(n)

    async def delete(self, document_id: str) -> bool:
        await self.ensure_schema()
        async with self._sessions() as session, session.begin():
            record = await session.get(DocumentRecord, document_id)
            if record is None:
                return False
            await session.delete(record)
            return True
