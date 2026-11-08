"""Hermetic evaluation environment.

Each run indexes the corpus into an in-memory Qdrant and a throwaway SQLite registry,
using the real embedding/reranker models and the configured LLM. Consequences:

* never touches the live index or registry;
* no Docker needed — the same command runs on a laptop and in GitHub Actions;
* chunking/embedding settings can be varied per run (`--set INGEST_CHUNK_MAX_TOKENS=200`)
  because the corpus is re-indexed every time.
"""

from __future__ import annotations

import asyncio
import subprocess
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qdrant_client import AsyncQdrantClient

from kassist.container import Services, build_guardrails, build_services
from kassist.core.config import LLMProviderName, ProviderConfig, Settings
from kassist.core.logging import get_logger
from kassist.evaluation.judge import LLMJudge
from kassist.generation.llm.factory import build_provider, paced
from kassist.generation.llm.resilience import RetryingLLM
from kassist.ingestion.loaders import is_supported

log = get_logger(__name__)


def _discover(corpus: Path) -> list[Path]:
    return sorted(p for p in corpus.rglob("*") if p.is_file() and is_supported(p.name))


@asynccontextmanager
async def eval_services(settings: Settings, corpus: Path) -> AsyncIterator[Services]:
    with tempfile.TemporaryDirectory(prefix="kassist-eval-") as tmp:
        services = build_services(
            settings,
            qdrant_client=AsyncQdrantClient(location=":memory:"),
            registry_url=f"sqlite+aiosqlite:///{Path(tmp, 'registry.db').as_posix()}",
        )
        try:
            files = await asyncio.to_thread(_discover, corpus)
            if not files:
                raise FileNotFoundError(f"No supported documents in {corpus}")
            for file in files:
                data = await asyncio.to_thread(file.read_bytes)
                result = await services.ingestion.ingest(data, file.relative_to(corpus).as_posix())
                if result.error:
                    raise RuntimeError(f"Failed to index {file.name}: {result.error}")
            log.info("eval.corpus_indexed", documents=len(files))
            yield services
        finally:
            await services.aclose()


def build_judge(settings: Settings, model: str) -> LLMJudge:
    """Judge on Groq with a different model family than the generator (bias control)."""
    key = settings.providers.groq_api_key
    if key is None:
        raise RuntimeError("The LLM judge needs GROQ_API_KEY")
    config = ProviderConfig(
        name=LLMProviderName.GROQ,
        base_url=settings.providers.groq_base_url,
        model=model,
        api_key=key,
    )
    # The judge model has its own provider quota, so it gets its own budget.
    judge = paced(build_provider(config, timeout_s=60.0), settings.llm.tokens_per_minute)
    return LLMJudge(RetryingLLM(judge, max_retries=4))


def config_snapshot(settings: Settings, *, judge_model: str | None) -> dict[str, Any]:
    """Everything that can change a score, recorded with every report."""
    guard = build_guardrails(settings)
    provider = settings.providers.resolve(settings.llm.provider)
    return {
        "llm": f"{provider.name.value}/{provider.model}",
        "answer_prompt": settings.generation.answer_prompt,
        "condense_prompt": settings.generation.condense_prompt,
        "retrieval_mode": settings.retrieval.mode,
        "candidates": settings.retrieval.candidates,
        "top_n": settings.retrieval.top_n,
        "reranker": settings.retrieval.reranker_model
        if settings.retrieval.rerank_enabled
        else None,
        "min_relevance": settings.retrieval.min_relevance,
        "chunk_max_tokens": settings.ingestion.chunk_max_tokens,
        "chunk_overlap_tokens": settings.ingestion.chunk_overlap_tokens,
        "dense_model": settings.embeddings.dense_model,
        "guardrails": guard is not None,
        "injection_classifier": bool(guard and guard.has_classifier),
        "judge": judge_model,
    }


def git_revision() -> str | None:
    try:
        out = subprocess.run(  # fixed argv, no shell
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError:
        return None
    return out.stdout.strip() or None


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
