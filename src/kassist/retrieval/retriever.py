"""Hybrid retrieval with access control and reranking.

query ─▶ embed (dense ∥ sparse) ─▶ Qdrant hybrid search + RRF (ACL-filtered)
      ─▶ cross-encoder rerank ─▶ top-n chunks, best first
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Sequence
from dataclasses import replace

from kassist.core.logging import get_logger
from kassist.knowledge.embeddings import DenseEmbedder, SparseEmbedder
from kassist.knowledge.vector_store import QdrantChunkStore, SearchMode, access_filter
from kassist.observability.tracing import tracer
from kassist.retrieval.models import RetrievalResult, RetrievedChunk
from kassist.retrieval.reranker import Reranker

log = get_logger(__name__)


class HybridRetriever:
    def __init__(
        self,
        *,
        store: QdrantChunkStore,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        reranker: Reranker | None,
        candidates: int = 20,
        top_n: int = 6,
        mode: SearchMode = "hybrid",
    ) -> None:
        self._store = store
        self._dense = dense
        self._sparse = sparse
        self._reranker = reranker
        self.candidates = candidates
        self.top_n = top_n
        self.mode: SearchMode = mode

    async def retrieve(
        self,
        query: str,
        *,
        acl_groups: Sequence[str],
        top_n: int | None = None,
        document_ids: Sequence[str] | None = None,
        source_types: Sequence[str] | None = None,
    ) -> RetrievalResult:
        with tracer().start_as_current_span("rag.retrieve") as span:
            result = await self._retrieve(
                query,
                acl_groups=acl_groups,
                top_n=top_n,
                document_ids=document_ids,
                source_types=source_types,
            )
            span.set_attribute("retrieval.mode", self.mode)
            span.set_attribute("retrieval.candidates", result.candidates)
            span.set_attribute("retrieval.returned", len(result.chunks))
            if result.best_score is not None:
                span.set_attribute("retrieval.best_score", result.best_score)
            return result

    async def _retrieve(
        self,
        query: str,
        *,
        acl_groups: Sequence[str],
        top_n: int | None = None,
        document_ids: Sequence[str] | None = None,
        source_types: Sequence[str] | None = None,
    ) -> RetrievalResult:
        top_n = top_n or self.top_n
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        with tracer().start_as_current_span("retrieval.embed"):
            dense_vec, sparse_vec = await asyncio.gather(
                self._dense.embed_query(query), self._sparse.embed_query(query)
            )
        timings["embed_ms"] = _ms(t0)

        t0 = time.perf_counter()
        with tracer().start_as_current_span("retrieval.search"):
            hits = await self._store.hybrid_search(
                dense_vec,
                sparse_vec,
                flt=access_filter(acl_groups, document_ids=document_ids, source_types=source_types),
                candidates=self.candidates,
                mode=self.mode,
                # Fused list feeding the reranker: as many as one arm returns.
                limit=self.candidates if self._reranker else top_n,
            )
        identifiers = find_identifiers(query)
        if identifiers:
            # Third arm: chunks that literally contain a code from the question. Added to
            # the candidates (not forced into the answer): the reranker still decides.
            flt = access_filter(acl_groups, document_ids=document_ids, source_types=source_types)
            exact = await asyncio.gather(
                *(self._store.text_match(code, flt=flt, limit=5) for code in identifiers)
            )
            seen = {h.chunk_id for h in hits}
            for hit in (h for group in exact for h in group):
                if hit.chunk_id not in seen:
                    hits.append(hit)
                    seen.add(hit.chunk_id)
        timings["search_ms"] = _ms(t0)
        chunks = [RetrievedChunk.from_payload(h.chunk_id, h.score, h.payload) for h in hits]

        if self._reranker is not None and chunks:
            t0 = time.perf_counter()
            # Score with the section context the embeddings also saw: a "Week one" section
            # whose body never says "week one" otherwise loses its strongest signal here.
            with tracer().start_as_current_span("retrieval.rerank") as span:
                span.set_attribute("retrieval.reranker", self._reranker.model_name)
                scores = await self._reranker.score(
                    query, [f"{c.citation_label}\n{c.text}" for c in chunks]
                )
            chunks = sorted(
                (replace(c, rerank_score=s) for c, s in zip(chunks, scores, strict=True)),
                key=lambda c: c.score,
                reverse=True,
            )
            timings["rerank_ms"] = _ms(t0)

        result = RetrievalResult(
            query=query,
            chunks=keep_exact_matches(chunks, identifiers, top_n),
            candidates=len(hits),
            timings_ms=timings,
        )
        log.info(
            "retrieval.done",
            candidates=len(hits),
            returned=len(result.chunks),
            best_score=round(result.best_score, 3) if result.best_score is not None else None,
            **timings,
        )
        return result


# Codes people quote verbatim: SKUs (OX-NET-2301), error codes (E-8011), ticket and
# article numbers (KB-20012). Letters, at least one hyphen, and a digit somewhere.
_IDENTIFIER = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+\b")


def find_identifiers(query: str, limit: int = 3) -> list[str]:
    found: list[str] = []
    for match in _IDENTIFIER.findall(query):
        code = match.upper()
        if any(ch.isdigit() for ch in code) and code not in found:
            found.append(code)
    return found[:limit]


def keep_exact_matches(
    chunks: Sequence[RetrievedChunk], identifiers: Sequence[str], top_n: int, pinned: int = 2
) -> list[RetrievedChunk]:
    """The top `top_n` chunks, but with up to `pinned` chunks that literally contain a code
    from the question guaranteed a place.

    The cross-encoder judges meaning; it cannot tell near-identical rows of a 3,000-row
    catalogue apart by their SKU, and in testing it ranked the one row that answers
    "price of OX-NET-2301" 8th — retrieval had found it first. A passage that quotes the
    exact code the user asked about is relevant by definition, so it is kept."""
    top = list(chunks[:top_n])
    if not identifiers:
        return top
    codes = [code.lower() for code in identifiers]
    exact = [c for c in chunks if any(code in c.text.lower() for code in codes)][:pinned]
    for chunk in exact:
        if chunk not in top:
            for i in range(len(top) - 1, -1, -1):  # replace the weakest non-exact chunk
                if top[i] not in exact:
                    top[i] = chunk
                    break
    return top


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
