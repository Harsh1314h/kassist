"""OpenTelemetry tracing.

One trace per request:

    HTTP POST /v1/chat
    └─ rag.answer
       ├─ guard.input          (patterns + classifier: llm.chat prompt-guard)
       ├─ rag.condense         (llm.chat, only with history)
       ├─ rag.retrieve
       │  ├─ retrieval.embed
       │  ├─ retrieval.search
       │  └─ retrieval.rerank
       ├─ rag.generate         (llm.chat [+ retry])
       └─ guard.output

Exporters are configuration (ADR-0004): Langfuse over OTLP when LANGFUSE_* keys are set,
any OTLP/HTTP collector via OBS_OTLP_ENDPOINT, or the console. With none configured,
spans are still created so every log line, response and feedback record shares a trace id.

LLM spans use the OpenTelemetry GenAI semantic conventions (`gen_ai.*`), which Langfuse and
other LLM observability tools map to model / token / cost views.
"""

from __future__ import annotations

import base64

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SpanExporter

from kassist import __version__
from kassist.core.config import Settings
from kassist.core.logging import get_logger

log = get_logger(__name__)

_provider: TracerProvider | None = None


def _exporters(settings: Settings) -> list[tuple[str, SpanExporter]]:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    obs = settings.observability
    out: list[tuple[str, SpanExporter]] = []
    # Hosted tracing (Langfuse Cloud) is off in private mode; a self-hosted OTLP
    # collector or the console still work.
    if (
        settings.external_ai_allowed
        and settings.langfuse_public_key
        and settings.langfuse_secret_key
    ):
        pair = (
            f"{settings.langfuse_public_key.get_secret_value()}:"
            f"{settings.langfuse_secret_key.get_secret_value()}"
        )
        out.append(
            (
                "langfuse",
                OTLPSpanExporter(
                    endpoint=f"{settings.langfuse_host.rstrip('/')}/api/public/otel/v1/traces",
                    headers={"Authorization": "Basic " + base64.b64encode(pair.encode()).decode()},
                ),
            )
        )
    if obs.otlp_endpoint:
        out.append(("otlp", OTLPSpanExporter(endpoint=obs.otlp_endpoint)))
    if obs.console_traces:
        out.append(("console", ConsoleSpanExporter()))
    return out


def configure_tracing(settings: Settings) -> TracerProvider | None:
    """Idempotent: the global tracer provider can only be set once per process."""
    global _provider
    if _provider is not None or not settings.observability.tracing_enabled:
        return _provider
    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": settings.app_name,
                "service.version": __version__,
                "deployment.environment": settings.app_env.value,
            }
        )
    )
    names = []
    for name, exporter in _exporters(settings):
        provider.add_span_processor(BatchSpanProcessor(exporter))
        names.append(name)
    trace.set_tracer_provider(provider)
    _provider = provider
    log.info("tracing.configured", exporters=names or ["none (ids only)"])
    return provider


def add_span_processor(processor: SpanProcessor) -> None:
    """Attach an extra processor (tests use an in-memory exporter)."""
    if _provider is None:
        raise RuntimeError("configure_tracing() first")
    _provider.add_span_processor(processor)


def shutdown_tracing() -> None:
    if _provider is not None:
        _provider.force_flush(timeout_millis=5000)


def tracer() -> trace.Tracer:
    return trace.get_tracer("kassist", __version__)


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None
