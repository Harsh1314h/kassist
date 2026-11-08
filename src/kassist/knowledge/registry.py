"""Document registry (Postgres): the system of record for *what* is indexed.

Qdrant answers "which chunks are similar?"; the registry answers "which documents
exist, which version (content hash) is indexed, did ingestion succeed, who may read
it?". Keeping them separate means the vector index can always be rebuilt from the
registry plus the source files.

Schema is created with `create_all` at startup for now; Alembic migrations arrive
with the first schema change (tracked in the README roadmap).
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import JSON, DateTime, Integer, String, Text, func, select, text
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
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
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

    async def delete(self, document_id: str) -> bool:
        await self.ensure_schema()
        async with self._sessions() as session, session.begin():
            record = await session.get(DocumentRecord, document_id)
            if record is None:
                return False
            await session.delete(record)
            return True
