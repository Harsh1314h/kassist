"""End-to-end ingestion against real Qdrant (in-memory mode) and a real SQL registry
(SQLite) — only the embedding models are faked."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from qdrant_client import AsyncQdrantClient

from kassist.ingestion.service import IngestionService, SubmitOutcome, title_from_filename
from kassist.knowledge.registry import DocumentStatus
from kassist.knowledge.vector_store import QdrantChunkStore, VectorStoreError
from tests.fakes import make_service

HANDBOOK = (
    b"# Handbook\n\n## Leave\nEmployees get 24 days of annual leave.\n\n## Remote\nUp to 3 days.\n"
)


@pytest.fixture
async def service() -> AsyncIterator[IngestionService]:
    svc = make_service()
    yield svc
    await svc.store.close()
    await svc.registry.close()


async def test_ingest_indexes_document_and_records_it(service: IngestionService) -> None:
    result = await service.ingest(HANDBOOK, "handbook.md")

    assert result.status is DocumentStatus.INDEXED
    assert result.chunk_count == 2
    record = await service.registry.get(result.document_id)
    assert record is not None
    assert record.status == "indexed"
    assert record.title == "Handbook"
    assert record.acl_groups == ["public"]
    assert await service.store.count(result.document_id) == 2


async def test_identical_reupload_is_skipped(service: IngestionService) -> None:
    first = await service.ingest(HANDBOOK, "handbook.md")
    calls_before = service._dense.calls  # type: ignore[attr-defined]

    second = await service.ingest(HANDBOOK, "handbook.md")

    assert second.status is SubmitOutcome.UNCHANGED
    assert second.document_id == first.document_id
    assert service._dense.calls == calls_before  # type: ignore[attr-defined] # no re-embedding


async def test_changed_content_reindexes_in_place_and_drops_stale_chunks(
    service: IngestionService,
) -> None:
    first = await service.ingest(HANDBOOK, "handbook.md")
    shorter = b"# Handbook\n\n## Leave\nEmployees get 30 days of annual leave.\n"

    second = await service.ingest(shorter, "handbook.md")

    assert second.status is DocumentStatus.INDEXED
    assert second.document_id == first.document_id  # same logical document
    assert await service.store.count(first.document_id) == 1  # old chunk #2 removed
    record = await service.registry.get(first.document_id)
    assert record is not None
    assert record.chunk_count == 1


async def test_acl_change_alone_triggers_reindex(service: IngestionService) -> None:
    await service.ingest(HANDBOOK, "handbook.md")
    result = await service.ingest(HANDBOOK, "handbook.md", acl_groups=["hr", "managers"])
    assert result.status is DocumentStatus.INDEXED
    record = await service.registry.get(result.document_id)
    assert record is not None
    assert record.acl_groups == ["hr", "managers"]


async def test_unparseable_file_is_recorded_as_failed(service: IngestionService) -> None:
    result = await service.ingest(b"not really a docx", "broken.docx")

    assert result.status is DocumentStatus.FAILED
    assert result.error is not None
    assert "Could not parse" in result.error
    record = await service.registry.get(result.document_id)
    assert record is not None
    assert record.status == "failed"


async def test_unsupported_and_oversized_files_are_rejected_before_registering() -> None:
    svc = make_service(max_bytes=10)
    try:
        unsupported = await svc.ingest(b"x", "virus.exe")
        too_big = await svc.ingest(b"x" * 11, "big.txt")
        assert unsupported.status is DocumentStatus.FAILED
        assert unsupported.error is not None
        assert "Unsupported" in unsupported.error
        assert too_big.status is DocumentStatus.FAILED
        _records, total = await svc.registry.list_documents()
        assert total == 0
    finally:
        await svc.store.close()
        await svc.registry.close()


async def test_structured_file_gets_filename_title(service: IngestionService) -> None:
    result = await service.ingest(b"sku,price\nA,1\n", "product_catalog.csv")
    record = await service.registry.get(result.document_id)
    assert record is not None
    assert record.title == "Product catalog"


async def test_delete_removes_record_and_chunks(service: IngestionService) -> None:
    result = await service.ingest(HANDBOOK, "handbook.md")

    assert await service.delete(result.document_id) is True
    assert await service.registry.get(result.document_id) is None
    assert await service.store.count(result.document_id) == 0
    assert await service.delete(result.document_id) is False


async def test_store_refuses_collection_with_different_dimension() -> None:
    client = AsyncQdrantClient(location=":memory:")
    await QdrantChunkStore(client, "c").ensure_collection(32)
    with pytest.raises(VectorStoreError, match="incompatible"):
        await QdrantChunkStore(client, "c").ensure_collection(384)
    await client.close()


def test_title_from_filename() -> None:
    assert title_from_filename("hr/product_catalog-2026.csv") == "Product catalog 2026"


async def test_force_reindexes_identical_content(service: IngestionService) -> None:
    first = await service.ingest(HANDBOOK, "handbook.md")
    calls = service._dense.calls  # type: ignore[attr-defined]

    forced = await service.ingest(HANDBOOK, "handbook.md", force=True)

    assert forced.status is DocumentStatus.INDEXED
    assert forced.document_id == first.document_id
    assert service._dense.calls == calls + 1  # type: ignore[attr-defined]
