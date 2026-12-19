"""Prometheus metrics.

Naming follows Prometheus conventions (`_total` counters, `_seconds` histograms, base
units). Label values are always low-cardinality: route *templates* not raw paths,
guardrail codes not matched text, model names not prompts.

Metrics are recorded at the edges (HTTP middleware, the LLM instrumentation choke point,
the API layer after an answer) so the RAG domain code stays free of monitoring calls and
offline evaluation runs never pollute production metrics.
"""

from __future__ import annotations

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    start_http_server,
)
from prometheus_client.exposition import CONTENT_TYPE_LATEST

from kassist import __version__

REGISTRY = CollectorRegistry(auto_describe=True)

_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60)

BUILD_INFO = Gauge("kassist_build_info", "Build information", ["version"], registry=REGISTRY)
BUILD_INFO.labels(version=__version__).set(1)

HTTP_REQUESTS = Counter(
    "kassist_http_requests_total",
    "HTTP requests",
    ["method", "route", "status"],
    registry=REGISTRY,
)
HTTP_LATENCY = Histogram(
    "kassist_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "route"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
ANSWERS = Counter(
    "kassist_answers_total",
    "Answers by outcome (answered / refused / blocked) and reason",
    ["status", "reason"],
    registry=REGISTRY,
)
UNGROUNDED_ANSWERS = Counter(
    "kassist_answers_ungrounded_total",
    "Answers returned with grounded=false (citations do not fully support them)",
    registry=REGISTRY,
)
STAGE_LATENCY = Histogram(
    "kassist_rag_stage_duration_seconds",
    "Latency of each RAG stage",
    ["stage"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
RETRIEVAL_SCORE = Histogram(
    "kassist_retrieval_best_score",
    "Best reranker score per question (drift here = corpus or query mix changed)",
    buckets=(-12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10),
    registry=REGISTRY,
)
LLM_REQUESTS = Counter(
    "kassist_llm_requests_total",
    "LLM calls by outcome (ok / cached / error type)",
    ["provider", "model", "outcome"],
    registry=REGISTRY,
)
LLM_TOKENS = Counter(
    "kassist_llm_tokens_total",
    "LLM tokens",
    ["provider", "model", "kind"],
    registry=REGISTRY,
)
LLM_COST = Counter(
    "kassist_llm_cost_usd_total",
    "Estimated LLM spend in USD (only for priced models)",
    ["provider", "model"],
    registry=REGISTRY,
)
LLM_PACING_WAIT = Counter(
    "kassist_llm_pacing_wait_seconds_total",
    "Time spent waiting for the client-side tokens-per-minute budget",
    ["provider", "model"],
    registry=REGISTRY,
)
LLM_LATENCY = Histogram(
    "kassist_llm_request_duration_seconds",
    "LLM call latency (including retries)",
    ["provider", "model"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
GUARDRAIL_FINDINGS = Counter(
    "kassist_guardrail_findings_total",
    "Guardrail findings by code (e.g. pii.email, injection.heuristic)",
    ["code"],
    registry=REGISTRY,
)
INGESTED_DOCUMENTS = Counter(
    "kassist_ingested_documents_total",
    "Document ingestion outcomes",
    ["status"],
    registry=REGISTRY,
)
INGEST_QUEUE = Gauge(
    "kassist_ingest_documents",
    "Documents by ingestion status (queued = waiting for the worker)",
    ["status"],
    registry=REGISTRY,
)
LLM_PACING_SPILLOVER = Counter(
    "kassist_llm_pacing_spillover_total",
    "Requests sent to the next model because this one's token budget was full",
    ["provider", "model"],
    registry=REGISTRY,
)
AUDIT_FAILURES = Counter(
    "kassist_audit_record_failures_total",
    "Answers that could not be written to the interaction audit log",
    registry=REGISTRY,
)
AUTH_FAILURES = Counter(
    "kassist_auth_failures_total",
    "Requests rejected for a missing, invalid or revoked API key",
    registry=REGISTRY,
)
RATE_LIMITED = Counter(
    "kassist_rate_limited_total",
    "Requests rejected by the per-principal rate limit",
    registry=REGISTRY,
)
FEEDBACK = Counter(
    "kassist_feedback_total",
    "User feedback on answers",
    ["rating"],
    registry=REGISTRY,
)


def render() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


def observe_answer(
    *,
    status: str,
    reason: str | None,
    grounded: bool,
    retrieval_score: float | None,
    guardrails: list[str],
    timings_ms: dict[str, float],
) -> None:
    ANSWERS.labels(status=status, reason=reason or "none").inc()
    if status == "answered" and not grounded:
        UNGROUNDED_ANSWERS.inc()
    if retrieval_score is not None:
        RETRIEVAL_SCORE.observe(retrieval_score)
    for code in guardrails:
        GUARDRAIL_FINDINGS.labels(code=code).inc()
    for key, ms in timings_ms.items():
        STAGE_LATENCY.labels(stage=key.removesuffix("_ms")).observe(ms / 1000)


def start_metrics_server(port: int) -> None:
    """Expose this process's metrics on their own port (the worker has no HTTP API)."""
    start_http_server(port, registry=REGISTRY)
