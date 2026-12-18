"""Qdrant collection holding one point per chunk, with a dense AND a sparse vector.

Payload carries everything needed to cite and to filter without a second lookup:
document id/name/title, page or row range, heading path, ACL groups.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from qdrant_client import AsyncQdrantClient, models

from kassist.core.logging import get_logger
from kassist.ingestion.models import Chunk, DocumentMetadata
from kassist.knowledge.embeddings import SparseVector

log = get_logger(__name__)

DENSE = "dense"
SPARSE = "sparse"

# Fields we filter on get a payload index — without one, Qdrant scans every point.
_KEYWORD_INDEXES = ("document_id", "acl_groups", "source_type")
_INTEGER_INDEXES = ("chunk_index",)


class VectorStoreError(Exception):
    pass


SearchMode = Literal["hybrid", "dense", "sparse"]


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk_id: str
    score: float
    payload: dict[str, Any]


def access_filter(
    acl_groups: Sequence[str],
    *,
    document_ids: Sequence[str] | None = None,
    source_types: Sequence[str] | None = None,
) -> models.Filter:
    """A chunk is visible if it shares at least one group with the caller.

    Enforced inside the vector search itself (not post-filtered), so restricted
    text never leaves Qdrant and top-k is not silently shrunk by filtering.
    """
    must: list[models.Condition] = [
        models.FieldCondition(key="acl_groups", match=models.MatchAny(any=list(acl_groups)))
    ]
    if document_ids:
        must.append(
            models.FieldCondition(key="document_id", match=models.MatchAny(any=list(document_ids)))
        )
    if source_types:
        must.append(
            models.FieldCondition(key="source_type", match=models.MatchAny(any=list(source_types)))
        )
    return models.Filter(must=must)


class QdrantChunkStore:
    def __init__(self, client: AsyncQdrantClient, collection: str, *, batch_size: int = 128):
        self._client = client
        self._collection = collection
        self._batch_size = batch_size
        self._ready = False

    @property
    def collection(self) -> str:
        return self._collection

    async def ensure_collection(self, dense_dimension: int) -> None:
        """Create the collection on first use; refuse to run against a mismatched one."""
        if self._ready:
            return
        if await self._client.collection_exists(self._collection):
            info = await self._client.get_collection(self._collection)
            vectors = info.config.params.vectors
            existing = vectors.get(DENSE) if isinstance(vectors, dict) else None
            if existing is None or existing.size != dense_dimension:
                raise VectorStoreError(
                    f"Collection '{self._collection}' exists with an incompatible schema "
                    f"(expected dense size {dense_dimension}). Changing the embedding model "
                    "requires a new collection and a re-index."
                )
            if "text" not in (info.payload_schema or {}):
                # Collections created before identifier search existed. (Without the
                # index, Qdrant still answers text matches, as a slower substring scan.)
                await self._create_text_index()
        else:
            await self._client.create_collection(
                self._collection,
                vectors_config={
                    DENSE: models.VectorParams(
                        size=dense_dimension, distance=models.Distance.COSINE
                    )
                },
                # IDF is computed by Qdrant at query time, so BM25 stays correct as
                # the corpus grows — no re-embedding when documents are added.
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            for field in _KEYWORD_INDEXES:
                await self._client.create_payload_index(
                    self._collection, field, models.PayloadSchemaType.KEYWORD
                )
            for field in _INTEGER_INDEXES:
                await self._client.create_payload_index(
                    self._collection, field, models.PayloadSchemaType.INTEGER
                )
            await self._create_text_index()
            log.info("qdrant.collection.created", collection=self._collection, dim=dense_dimension)
        self._ready = True

    async def upsert_document(
        self,
        meta: DocumentMetadata,
        chunks: Sequence[Chunk],
        dense: Sequence[Sequence[float]],
        sparse: Sequence[SparseVector],
    ) -> None:
        """Write a document's chunks, then drop leftovers from a longer previous version.

        Chunk ids are deterministic per (document, index), so re-indexing overwrites
        in place: readers never see the document disappear mid-update.
        """
        if not (len(chunks) == len(dense) == len(sparse)):
            raise ValueError("chunks, dense and sparse vectors must have equal length")
        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector={
                    DENSE: list(d),
                    SPARSE: models.SparseVector(indices=s.indices, values=s.values),
                },
                payload=_payload(meta, chunk),
            )
            for chunk, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        for start in range(0, len(points), self._batch_size):
            await self._client.upsert(
                self._collection, points[start : start + self._batch_size], wait=True
            )
        await self._client.delete(
            self._collection,
            models.FilterSelector(
                filter=models.Filter(
                    must=[
                        _match("document_id", meta.document_id),
                        models.FieldCondition(
                            key="chunk_index", range=models.Range(gte=len(chunks))
                        ),
                    ]
                )
            ),
            wait=True,
        )

    async def delete_document(self, document_id: str) -> None:
        if not await self._client.collection_exists(self._collection):
            return
        await self._client.delete(
            self._collection,
            models.FilterSelector(filter=models.Filter(must=[_match("document_id", document_id)])),
            wait=True,
        )

    async def count(self, document_id: str | None = None) -> int:
        if not await self._client.collection_exists(self._collection):
            return 0
        flt = models.Filter(must=[_match("document_id", document_id)]) if document_id else None
        result = await self._client.count(self._collection, count_filter=flt, exact=True)
        return result.count

    async def hybrid_search(
        self,
        dense: Sequence[float],
        sparse: SparseVector,
        *,
        flt: models.Filter,
        candidates: int,
        limit: int,
        mode: SearchMode = "hybrid",
    ) -> list[SearchHit]:
        """Dense + sparse (BM25) search fused with Reciprocal Rank Fusion, server-side.

        RRF uses ranks, not raw scores, so cosine similarities and BM25 scores (which
        live on different scales) combine without any tuning. `mode="dense"|"sparse"`
        runs a single arm — used by the evaluation experiments to measure what each
        arm contributes.
        """
        if not await self._client.collection_exists(self._collection):
            return []
        if mode != "hybrid":
            single = await self._client.query_points(
                self._collection,
                query=(
                    list(dense)
                    if mode == "dense"
                    else models.SparseVector(indices=sparse.indices, values=sparse.values)
                ),
                using=DENSE if mode == "dense" else SPARSE,
                query_filter=flt,
                limit=limit,
                with_payload=True,
            )
            return [
                SearchHit(chunk_id=str(p.id), score=float(p.score), payload=dict(p.payload or {}))
                for p in single.points
            ]
        result = await self._client.query_points(
            self._collection,
            prefetch=[
                models.Prefetch(query=list(dense), using=DENSE, filter=flt, limit=candidates),
                models.Prefetch(
                    query=models.SparseVector(indices=sparse.indices, values=sparse.values),
                    using=SPARSE,
                    filter=flt,
                    limit=candidates,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=flt,
            limit=limit,
            with_payload=True,
        )
        return [
            SearchHit(chunk_id=str(p.id), score=float(p.score), payload=dict(p.payload or {}))
            for p in result.points
        ]

    async def _create_text_index(self) -> None:
        """Full-text index on the chunk text, for exact identifier lookups (text_match).
        Idempotent; also added to collections created before it existed."""
        await self._client.create_payload_index(
            self._collection,
            "text",
            models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.WORD,
                lowercase=True,
            ),
        )

    async def text_match(self, phrase: str, *, flt: models.Filter, limit: int) -> list[SearchHit]:
        """Chunks whose text contains `phrase` (every token of it), within `flt`.

        Embeddings and BM25 both blur codes such as `OX-NET-2301` or `E-8011`: the dense
        model treats them as noise and BM25 splits them into common pieces ("ox", "net").
        A literal match finds the one table row or article that names the code."""
        if not await self._client.collection_exists(self._collection):
            return []
        condition = models.FieldCondition(key="text", match=models.MatchText(text=phrase))
        points, _ = await self._client.scroll(
            self._collection,
            scroll_filter=models.Filter(must=[flt, condition]),
            limit=limit,
            with_payload=True,
        )
        return [
            SearchHit(chunk_id=str(p.id), score=0.0, payload=dict(p.payload or {})) for p in points
        ]

    async def close(self) -> None:
        await self._client.close()


def _match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _payload(meta: DocumentMetadata, chunk: Chunk) -> dict[str, Any]:
    return {
        "document_id": meta.document_id,
        "source_name": meta.source_name,
        "source_type": meta.source_type.value,
        "title": meta.title,
        "acl_groups": meta.acl_groups,
        "chunk_index": chunk.index,
        "text": chunk.text,
        "heading_path": list(chunk.heading_path),
        "location": chunk.location,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "row_start": chunk.row_start,
        "row_end": chunk.row_end,
        "token_count": chunk.token_count,
    }
