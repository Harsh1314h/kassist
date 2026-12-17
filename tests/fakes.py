"""Deterministic, offline test doubles for the knowledge layer."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence

from qdrant_client import AsyncQdrantClient

from kassist.auth.keys import ApiKeyStore
from kassist.container import Services
from kassist.generation.answer import AnswerService
from kassist.generation.llm import LLMClient
from kassist.generation.llm.resilience import InstrumentedLLM
from kassist.generation.prompts import load_prompt
from kassist.guardrails.injection import InjectionClassifier
from kassist.guardrails.pipeline import Guardrails
from kassist.guardrails.policy import GuardrailPolicy, load_policy
from kassist.ingestion.chunking import Chunker
from kassist.ingestion.limits import DEFAULT_LIMITS, ParseLimits
from kassist.ingestion.service import IngestionService
from kassist.knowledge.embeddings import SparseVector
from kassist.knowledge.registry import DocumentRegistry
from kassist.knowledge.vector_store import QdrantChunkStore
from kassist.observability.interactions import InteractionStore
from kassist.retrieval.retriever import HybridRetriever

_WORD = re.compile(r"\w+")


def _bucket(token: str, size: int) -> int:
    return int(hashlib.md5(token.encode(), usedforsecurity=False).hexdigest(), 16) % size


class HashingDenseEmbedder:
    """Bag-of-words hashed into a small normalised vector. Similar text → similar vector."""

    def __init__(self, dimension: int = 32) -> None:
        self._dimension = dimension
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "fake-dense"

    @property
    def dimension(self) -> int:
        return self._dimension

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        for token in _WORD.findall(text.lower()):
            vec[_bucket(token, self._dimension)] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class HashingSparseEmbedder:
    @property
    def model_name(self) -> str:
        return "fake-sparse"

    def _vector(self, text: str) -> SparseVector:
        counts = Counter(_bucket(t, 100_000) for t in _WORD.findall(text.lower()))
        indices = sorted(counts)
        return SparseVector(indices=indices, values=[float(counts[i]) for i in indices])

    async def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [self._vector(t) for t in texts]

    async def embed_query(self, text: str) -> SparseVector:
        return self._vector(text)


def make_service(
    db_url: str = "sqlite+aiosqlite:///registry.db",
    *,
    max_bytes: int = 5 * 1_048_576,
    max_tokens: int = 120,
    overlap_tokens: int = 20,
    limits: ParseLimits = DEFAULT_LIMITS,
) -> IngestionService:
    return IngestionService(
        registry=DocumentRegistry.from_url(db_url),
        store=QdrantChunkStore(AsyncQdrantClient(location=":memory:"), "test_chunks"),
        dense=HashingDenseEmbedder(),
        sparse=HashingSparseEmbedder(),
        chunker=Chunker(max_tokens, overlap_tokens),
        max_bytes=max_bytes,
        default_acl_groups=["public"],
        limits=limits,
    )


class OverlapReranker:
    """Score = 2 x (query words found in the text) - 1, so no overlap scores -1."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    @property
    def model_name(self) -> str:
        return "fake-reranker"

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.seen.extend(texts)
        q = {w for w in _WORD.findall(query.lower()) if len(w) > 2}
        return [2.0 * len(q & set(_WORD.findall(t.lower()))) - 1.0 for t in texts]


def make_services(
    llm: LLMClient,
    *,
    db_url: str = "sqlite+aiosqlite:///registry.db",
    max_bytes: int = 5 * 1_048_576,
    min_relevance: float | None = 0.0,
    retry_ungrounded: bool = True,
    rerank: bool = True,
    guard: bool = False,
    policy: GuardrailPolicy | None = None,
    classifier: InjectionClassifier | None = None,
) -> Services:
    ingestion = make_service(db_url, max_bytes=max_bytes)
    retriever = HybridRetriever(
        store=ingestion.store,
        dense=ingestion._dense,
        sparse=ingestion._sparse,
        reranker=OverlapReranker() if rerank else None,
        candidates=10,
        top_n=4,
    )
    # Same wrapper production applies in build_llm: spans + metrics for every LLM call.
    instrumented = InstrumentedLLM(llm)
    answerer = AnswerService(
        llm=instrumented,
        retriever=retriever,
        min_relevance=min_relevance,
        retry_ungrounded=retry_ungrounded,
        guardrails=(
            Guardrails(
                policy or load_policy(),
                classifier=classifier,
                system_prompt=load_prompt("answer_v1").system,
            )
            if guard
            else None
        ),
    )
    return Services(
        llm=instrumented,
        ingestion=ingestion,
        retriever=retriever,
        answerer=answerer,
        interactions=InteractionStore(ingestion.registry.engine),
        api_keys=ApiKeyStore(ingestion.registry.engine),
    )


class FixedClassifier:
    """Injection classifier returning a fixed score (None = unavailable)."""

    def __init__(self, score: float | None) -> None:
        self._score = score
        self.calls = 0
        self.seen: list[str] = []  # exactly what would have left the process

    async def score(self, text: str) -> float | None:
        self.calls += 1
        self.seen.append(text)
        return self._score
