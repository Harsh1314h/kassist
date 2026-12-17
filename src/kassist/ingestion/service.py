"""Ingestion orchestration: validate → dedup → parse → chunk → embed → index.

Two-step API so the HTTP layer can answer fast and process in the background:

* `submit()`  — cheap: validates, hashes, skips unchanged content, records QUEUED.
* `process()` — expensive: parsing, embedding and indexing (CPU-bound work runs
  in worker threads).

`ingest()` does both, for the CLI and tests.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import PurePath

from kassist.core.logging import get_logger
from kassist.ingestion.chunking import Chunker
from kassist.ingestion.errors import FileTooLargeError, IngestionError, UnsupportedFileTypeError
from kassist.ingestion.limits import DEFAULT_LIMITS, ParseLimits
from kassist.ingestion.loaders import (
    SUPPORTED_EXTENSIONS,
    extension_of,
    is_supported,
    load_document,
)
from kassist.ingestion.models import DocumentMetadata, SourceType
from kassist.knowledge.embeddings import DenseEmbedder, SparseEmbedder
from kassist.knowledge.registry import DocumentRegistry, DocumentStatus
from kassist.knowledge.vector_store import QdrantChunkStore

log = get_logger(__name__)

_SOURCE_TYPE_BY_EXT = {
    ".pdf": SourceType.PDF,
    ".docx": SourceType.DOCX,
    ".html": SourceType.HTML,
    ".htm": SourceType.HTML,
    ".md": SourceType.MARKDOWN,
    ".markdown": SourceType.MARKDOWN,
    ".txt": SourceType.TEXT,
    ".csv": SourceType.CSV,
    ".xlsx": SourceType.XLSX,
}
assert set(_SOURCE_TYPE_BY_EXT) == set(SUPPORTED_EXTENSIONS), "keep in sync with loaders"


class SubmitOutcome(StrEnum):
    QUEUED = "queued"  # new or changed content — needs processing
    UNCHANGED = "unchanged"  # identical content already indexed — nothing to do
    IN_PROGRESS = "in_progress"  # identical content already queued/processing


@dataclass(frozen=True, slots=True)
class Submission:
    document_id: str
    outcome: SubmitOutcome


@dataclass(frozen=True, slots=True)
class IngestionResult:
    document_id: str
    source_name: str
    status: DocumentStatus | SubmitOutcome
    chunk_count: int = 0
    error: str | None = None
    duration_ms: float = 0.0


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def title_from_filename(source_name: str) -> str:
    """'hr/product_catalog-2026.csv' → 'Product catalog 2026'. Fallback title for
    files without one (CSV/XLSX/TXT), so their chunks still carry document context."""
    stem = PurePath(source_name).stem
    words = re.sub(r"[_\-.]+", " ", stem).strip()
    return words[:1].upper() + words[1:] if words else source_name


class IngestionService:
    def __init__(
        self,
        *,
        registry: DocumentRegistry,
        store: QdrantChunkStore,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        chunker: Chunker,
        max_bytes: int,
        default_acl_groups: list[str],
        limits: ParseLimits = DEFAULT_LIMITS,
    ) -> None:
        self.registry = registry
        self.store = store
        self._dense = dense
        self._sparse = sparse
        self._chunker = chunker
        self.max_bytes = max_bytes
        self._default_acl = default_acl_groups
        self._limits = limits
        # One document at a time per process: embedding saturates the CPU anyway,
        # and it bounds memory when many uploads arrive at once.
        self._process_lock = asyncio.Lock()

    # ------------------------------------------------------------------ step 1

    async def submit(
        self,
        data: bytes,
        source_name: str,
        acl_groups: list[str] | None = None,
        *,
        force: bool = False,
    ) -> Submission:
        """`force=True` re-indexes identical content — needed after a parser/chunker change,
        which the content hash cannot see."""
        if not is_supported(source_name):
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{extension_of(source_name) or source_name}'. "
                f"Supported: {supported}"
            )
        if len(data) > self.max_bytes:
            size_mb, limit_mb = len(data) / 1_048_576, self.max_bytes / 1_048_576
            raise FileTooLargeError(f"{size_mb:.1f} MB exceeds the {limit_mb:.0f} MB limit")

        acl = sorted(set(acl_groups or self._default_acl))
        content_hash = sha256(data)
        existing = await self.registry.get_by_source(source_name)
        if existing is not None and existing.content_hash == content_hash and not force:
            same_acl = sorted(existing.acl_groups) == acl
            if existing.status == DocumentStatus.INDEXED and same_acl:
                log.info("ingest.unchanged", document_id=existing.id, source=source_name)
                return Submission(existing.id, SubmitOutcome.UNCHANGED)
            if existing.status in (DocumentStatus.QUEUED, DocumentStatus.PROCESSING) and same_acl:
                return Submission(existing.id, SubmitOutcome.IN_PROGRESS)

        record = await self.registry.upsert_queued(
            source_name=source_name,
            content_hash=content_hash,
            source_type=_SOURCE_TYPE_BY_EXT[extension_of(source_name)].value,
            size_bytes=len(data),
            acl_groups=acl,
        )
        log.info("ingest.queued", document_id=record.id, source=source_name, bytes=len(data))
        return Submission(record.id, SubmitOutcome.QUEUED)

    # ------------------------------------------------------------------ step 2

    async def process(self, document_id: str, data: bytes) -> IngestionResult:
        record = await self.registry.get(document_id)
        if record is None:
            raise LookupError(f"Unknown document {document_id}")
        source_name = record.source_name
        started = time.perf_counter()

        def elapsed() -> float:
            return round((time.perf_counter() - started) * 1000, 1)

        async with self._process_lock:
            await self.registry.set_status(document_id, DocumentStatus.PROCESSING)
            try:
                parsed = await asyncio.to_thread(load_document, data, source_name, self._limits)
                if not parsed.title:
                    parsed = replace(parsed, title=title_from_filename(source_name))
                chunks = self._chunker.chunk(parsed, document_id)
                if not chunks:
                    raise IngestionError("Document contains no extractable text")
                if len(chunks) > self._limits.max_chunks:
                    # Embedding runs on CPU under a process-wide lock: one oversized
                    # document would block every other upload for hours.
                    raise FileTooLargeError(
                        f"Document splits into {len(chunks):,} chunks; the limit is "
                        f"{self._limits.max_chunks:,}. Split it into smaller files."
                    )

                texts = [c.embed_text for c in chunks]
                dense, sparse = await asyncio.gather(
                    self._dense.embed_documents(texts), self._sparse.embed_documents(texts)
                )
                await self.store.ensure_collection(self._dense.dimension)
                meta = DocumentMetadata(
                    document_id=document_id,
                    source_name=source_name,
                    source_type=parsed.source_type,
                    title=parsed.title,
                    acl_groups=list(record.acl_groups),
                )
                await self.store.upsert_document(meta, chunks, dense, sparse)
            except IngestionError as exc:
                await self.registry.set_status(document_id, DocumentStatus.FAILED, error=str(exc))
                log.warning("ingest.failed", document_id=document_id, reason=str(exc))
                return IngestionResult(
                    document_id,
                    source_name,
                    DocumentStatus.FAILED,
                    error=str(exc),
                    duration_ms=elapsed(),
                )
            except Exception as exc:
                # Internal failure (Qdrant down, model download failed...): record it
                # without leaking internals to API clients, keep the stack in logs.
                await self.registry.set_status(
                    document_id,
                    DocumentStatus.FAILED,
                    error=f"Internal error: {type(exc).__name__}",
                )
                log.exception("ingest.error", document_id=document_id)
                return IngestionResult(
                    document_id,
                    source_name,
                    DocumentStatus.FAILED,
                    error=f"Internal error: {type(exc).__name__}",
                    duration_ms=elapsed(),
                )

            await self.registry.set_status(
                document_id, DocumentStatus.INDEXED, chunk_count=len(chunks), title=parsed.title
            )
        log.info(
            "ingest.indexed",
            document_id=document_id,
            source=source_name,
            chunks=len(chunks),
            duration_ms=elapsed(),
        )
        return IngestionResult(
            document_id, source_name, DocumentStatus.INDEXED, len(chunks), duration_ms=elapsed()
        )

    # ------------------------------------------------------------------ both

    async def ingest(
        self,
        data: bytes,
        source_name: str,
        acl_groups: list[str] | None = None,
        *,
        force: bool = False,
    ) -> IngestionResult:
        try:
            submission = await self.submit(data, source_name, acl_groups, force=force)
        except IngestionError as exc:
            return IngestionResult("", source_name, DocumentStatus.FAILED, error=str(exc))
        if submission.outcome is not SubmitOutcome.QUEUED:
            return IngestionResult(submission.document_id, source_name, submission.outcome)
        return await self.process(submission.document_id, data)

    async def delete(self, document_id: str) -> bool:
        if await self.registry.get(document_id) is None:
            return False
        await self.store.delete_document(document_id)  # index first: no orphaned chunks
        return await self.registry.delete(document_id)
