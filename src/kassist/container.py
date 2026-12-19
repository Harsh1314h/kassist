"""Composition root: builds every service once, sharing expensive resources.

One Qdrant client, one DB engine and one copy of each embedding model are shared by
ingestion and retrieval — loading bge-small twice would double memory for nothing.
The API and CLI both build their dependencies here; tests build `Services` by hand
with fakes.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient

from kassist.auth.keys import ApiKeyStore
from kassist.auth.users import SessionTokens, UserStore
from kassist.core.config import LLMProviderName, ProviderConfig, Settings
from kassist.generation.answer import AnswerService
from kassist.generation.llm import LLMClient, build_llm
from kassist.generation.llm.factory import build_provider
from kassist.generation.llm.resilience import RetryingLLM
from kassist.generation.prompts import load_prompt
from kassist.guardrails.injection import PromptGuardClassifier
from kassist.guardrails.pipeline import Guardrails
from kassist.guardrails.policy import load_policy
from kassist.ingestion.blobs import BlobStore
from kassist.ingestion.chunking import Chunker
from kassist.ingestion.limits import ParseLimits
from kassist.ingestion.service import IngestionService
from kassist.ingestion.worker import IngestionWorker
from kassist.knowledge.embeddings import FastEmbedDense, FastEmbedSparse
from kassist.knowledge.registry import DocumentRegistry
from kassist.knowledge.vector_store import QdrantChunkStore
from kassist.observability.interactions import InteractionStore
from kassist.retrieval.reranker import FastEmbedReranker
from kassist.retrieval.retriever import HybridRetriever


@dataclass
class Services:
    llm: LLMClient
    ingestion: IngestionService
    retriever: HybridRetriever
    answerer: AnswerService
    interactions: InteractionStore | None = None
    api_keys: ApiKeyStore | None = None
    users: UserStore | None = None
    sessions: SessionTokens | None = None

    async def aclose(self) -> None:
        await self.llm.aclose()
        await self.ingestion.store.close()
        await self.ingestion.registry.close()


def build_guardrails(settings: Settings) -> Guardrails | None:
    guard = settings.guardrails
    if not guard.enabled:
        return None
    classifier = None
    if (
        guard.classifier_enabled
        and settings.external_ai_allowed
        and settings.providers.groq_api_key is not None
    ):
        groq = settings.providers
        classifier = PromptGuardClassifier(
            RetryingLLM(
                build_provider(
                    ProviderConfig(
                        name=LLMProviderName.GROQ,
                        base_url=groq.groq_base_url,
                        model=guard.classifier_model,
                        api_key=groq.groq_api_key,
                    ),
                    timeout_s=5.0,
                ),
                # No retries: on a free-tier 429 the classifier is skipped at once (the
                # pattern checks still run) instead of delaying every message, "hello"
                # included, by the retry wait.
                max_retries=0,
            )
        )
    return Guardrails(
        load_policy(guard.policy_file),
        classifier=classifier,
        system_prompt=load_prompt(settings.generation.answer_prompt).system,
    )


def build_answer_service(
    settings: Settings, *, llm: LLMClient, retriever: HybridRetriever
) -> AnswerService:
    gen, ret = settings.generation, settings.retrieval
    return AnswerService(
        llm=llm,
        retriever=retriever,
        answer_prompt=gen.answer_prompt,
        condense_prompt=gen.condense_prompt,
        min_relevance=ret.min_relevance if ret.rerank_enabled else None,
        context_max_tokens=ret.context_max_tokens,
        max_question_chars=gen.max_question_chars,
        max_history_turns=gen.max_history_turns,
        min_grounding=gen.min_grounding,
        retry_ungrounded=gen.retry_ungrounded,
        max_output_tokens=settings.llm.max_output_tokens,
        temperature=settings.llm.temperature,
        guardrails=build_guardrails(settings),
        trace_content=settings.observability.trace_content,
    )


def build_worker(settings: Settings, ingestion: IngestionService) -> IngestionWorker:
    ing = settings.ingestion
    return IngestionWorker(
        ingestion,
        poll_interval_s=ing.worker_poll_s,
        lease_s=ing.worker_lease_s,
        max_attempts=ing.worker_max_attempts,
    )


def build_services(
    settings: Settings,
    *,
    qdrant_client: AsyncQdrantClient | None = None,
    registry_url: str | None = None,
) -> Services:
    """`qdrant_client` / `registry_url` let the evaluation harness run hermetically
    (in-memory Qdrant, throwaway SQLite) with otherwise production wiring."""
    emb, ing, ret = settings.embeddings, settings.ingestion, settings.retrieval
    qdrant_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    if qdrant_key and settings.qdrant_url.startswith("http://"):
        # Expected inside the Compose network: Qdrant is reachable only on the private
        # backend network, where the key guards against other containers, not snoopers.
        warnings.filterwarnings("ignore", message="Api key is used with an insecure connection")
    store = QdrantChunkStore(
        qdrant_client or AsyncQdrantClient(url=settings.qdrant_url, api_key=qdrant_key, timeout=30),
        settings.qdrant_collection,
    )
    dense = FastEmbedDense(emb.dense_model, batch_size=emb.batch_size, cache_dir=emb.cache_dir)
    sparse = FastEmbedSparse(emb.sparse_model, batch_size=emb.batch_size, cache_dir=emb.cache_dir)
    ingestion = IngestionService(
        registry=DocumentRegistry.from_url(registry_url or settings.async_postgres_dsn),
        store=store,
        dense=dense,
        sparse=sparse,
        chunker=Chunker(ing.chunk_max_tokens, ing.chunk_overlap_tokens),
        max_bytes=int(ing.max_upload_mb * 1_048_576),
        default_acl_groups=ing.default_acl_groups,
        limits=ParseLimits(
            max_uncompressed_bytes=int(ing.max_uncompressed_mb * 1_048_576),
            max_pdf_pages=ing.max_pdf_pages,
            max_table_rows=ing.max_table_rows,
            max_chunks=ing.max_chunks,
        ),
        blobs=BlobStore(ing.upload_dir),
        parse_timeout_s=ing.parse_timeout_s or None,
        parse_max_memory_bytes=ing.parse_max_memory_mb * 1_048_576,
    )
    retriever = HybridRetriever(
        store=store,
        dense=dense,
        sparse=sparse,
        reranker=(
            FastEmbedReranker(
                ret.reranker_model, batch_size=ret.reranker_batch_size, cache_dir=emb.cache_dir
            )
            if ret.rerank_enabled
            else None
        ),
        candidates=ret.candidates,
        top_n=ret.top_n,
        mode=ret.mode,
    )
    llm = build_llm(settings)
    return Services(
        llm=llm,
        ingestion=ingestion,
        retriever=retriever,
        answerer=build_answer_service(settings, llm=llm, retriever=retriever),
        interactions=(
            InteractionStore(ingestion.registry.engine)
            if settings.observability.store_interactions
            else None
        ),
        api_keys=ApiKeyStore(ingestion.registry.engine, cache_ttl_s=settings.auth.key_cache_ttl_s),
        users=UserStore(ingestion.registry.engine, cache_ttl_s=settings.auth.key_cache_ttl_s),
        sessions=build_sessions(settings),
    )


def build_sessions(settings: Settings) -> SessionTokens | None:
    auth = settings.auth
    if not auth.sso_enabled or auth.session_secret is None:
        return None
    return SessionTokens(auth.session_secret.get_secret_value(), auth.session_ttl_hours * 3600)
