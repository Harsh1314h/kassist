"""Ingestion orchestration: validate → dedup → parse → chunk → embed → index.

Two-step API so the HTTP layer can answer fast and process in the background:

* `submit()`  — cheap: validates, hashes, skips unchanged content, stores the original
  file and records the document as QUEUED (a durable job).
* `process()` — expensive: claims the job, then parses (in a child process with a time
  limit in production), embeds and indexes.

Who calls `process()`: the ingestion worker (`kassist worker`, or the loop inside the
API), which picks up queued jobs — including those left behind by a restart. `ingest()`
does both steps inline, for the CLI and tests.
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
from kassist.ingestion.blobs import BlobStore
from kassist.ingestion.chunking import Chunker
from kassist.ingestion.errors import FileTooLargeError, IngestionError, UnsupportedFileTypeError
from kassist.ingestion.limits import DEFAULT_LIMITS, ParseLimits
from kassist.ingestion.loaders import (
    SUPPORTED_EXTENSIONS,
    extension_of,
    is_supported,
    load_document,
)
from kassist.ingestion.models import DocumentMetadata, ParsedDocument, SourceType
from kassist.ingestion.sandbox import parse_isolated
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
        blobs: BlobStore | None = None,
        parse_timeout_s: float | None = None,
        parse_max_memory_bytes: int = 0,
    ) -> None:
        self.registry = registry
        self.store = store
        self._dense = dense
        self._sparse = sparse
        self._chunker = chunker
        self.max_bytes = max_bytes
        self._default_acl = default_acl_groups
        self._limits = limits
        # Originals on disk make the queue durable; without them (tests, the hermetic
        # eval harness) `process` needs the bytes passed in.
        self.blobs = blobs
        # None = parse in a thread (trusted input: tests, eval); production parses each
        # file in a child process that is killed after this many seconds.
        self._parse_timeout_s = parse_timeout_s
        self._parse_max_memory = parse_max_memory_bytes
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
        uploaded_by: str | None = None,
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

        if self.blobs is not None:
            # Bytes first, then the queue row: a worker must never see a job whose file
            # is not on disk yet.
            await asyncio.to_thread(self.blobs.put, content_hash, data)
        record = await self.registry.upsert_queued(
            source_name=source_name,
            content_hash=content_hash,
            source_type=_SOURCE_TYPE_BY_EXT[extension_of(source_name)].value,
            size_bytes=len(data),
            acl_groups=acl,
            uploaded_by=uploaded_by,
        )
        if existing is not None and existing.content_hash != content_hash:
            await self._drop_blob_if_unused(existing.content_hash)
        log.info("ingest.queued", document_id=record.id, source=source_name, bytes=len(data))
        return Submission(record.id, SubmitOutcome.QUEUED)

    # ------------------------------------------------------------------ step 2

    async def process(
        self, document_id: str, data: bytes | None = None, *, claimed: bool = False
    ) -> IngestionResult:
        """Parse, embed and index one queued document.

        Claims the job first (QUEUED -> PROCESSING, atomically) unless the caller already
        did (`claimed=True`, the worker). If another worker got there first, returns
        IN_PROGRESS without doing anything. `data=None` reads the stored original."""
        record = await self.registry.get(document_id)
        if record is None:
            raise LookupError(f"Unknown document {document_id}")
        source_name = record.source_name
        started = time.perf_counter()

        def elapsed() -> float:
            return round((time.perf_counter() - started) * 1000, 1)

        async with self._process_lock:
            if not claimed and not await self.registry.claim(document_id):
                return IngestionResult(document_id, source_name, SubmitOutcome.IN_PROGRESS)
            try:
                if data is None:
                    data = await self._load_original(record.content_hash)
                parsed = await self._parse(data, source_name)
                await self.registry.touch(document_id)  # renew the lease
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
                await self.registry.touch(document_id)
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
        uploaded_by: str | None = None,
    ) -> IngestionResult:
        try:
            submission = await self.submit(
                data, source_name, acl_groups, force=force, uploaded_by=uploaded_by
            )
        except IngestionError as exc:
            return IngestionResult("", source_name, DocumentStatus.FAILED, error=str(exc))
        if submission.outcome is not SubmitOutcome.QUEUED:
            return IngestionResult(submission.document_id, source_name, submission.outcome)
        return await self.process(submission.document_id, data)

    async def delete(self, document_id: str) -> bool:
        record = await self.registry.get(document_id)
        if record is None:
            return False
        await self.store.delete_document(document_id)  # index first: no orphaned chunks
        deleted = await self.registry.delete(document_id)
        await self._drop_blob_if_unused(record.content_hash)
        return deleted

    # ------------------------------------------------------------------ helpers

    async def _parse(self, data: bytes, source_name: str) -> ParsedDocument:
        if self._parse_timeout_s is None:
            return await asyncio.to_thread(load_document, data, source_name, self._limits)
        return await parse_isolated(
            data,
            source_name,
            self._limits,
            timeout_s=self._parse_timeout_s,
            max_memory_bytes=self._parse_max_memory,
        )

    async def _load_original(self, content_hash: str) -> bytes:
        data = (
            await asyncio.to_thread(self.blobs.get, content_hash)
            if self.blobs is not None
            else None
        )
        if data is None:
            raise IngestionError("The original file is no longer stored; upload it again")
        return data

    async def _drop_blob_if_unused(self, content_hash: str) -> None:
        if self.blobs is not None and not await self.registry.hash_in_use(content_hash):
            await asyncio.to_thread(self.blobs.delete, content_hash)
