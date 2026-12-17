"""Structured logging.

Pretty console output in dev and one JSON object per line in prod, so a log
shipper (Loki, CloudWatch, ELK) can index fields such as `request_id`,
`provider` and `latency_ms` without regex parsing.
"""

from __future__ import annotations

import logging
import sys

import structlog
from opentelemetry import trace as otel_trace


class _CurrentStderr:
    """Resolves `sys.stderr` on every write, so loggers cached at startup keep working
    when the stream is swapped (test capture, daemonisation, log redirection)."""

    def write(self, message: str) -> int:
        return sys.stderr.write(message)

    def flush(self) -> None:
        sys.stderr.flush()


def _add_trace_id(
    _logger: object, _method: str, event: structlog.types.EventDict
) -> structlog.types.EventDict:
    """Stamp the active OpenTelemetry trace id on every log line (log <-> trace join)."""
    ctx = otel_trace.get_current_span().get_span_context()
    if ctx.is_valid:
        event.setdefault("trace_id", format(ctx.trace_id, "032x"))
    return event


def configure_logging(level: str = "INFO", json_logs: bool = False) -> None:
    shared: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,  # request_id etc. bound per request
        _add_trace_id,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]
    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())
    )
    if json_logs:
        shared.append(structlog.processors.format_exc_info)

    structlog.configure(
        processors=[*shared, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        logger_factory=structlog.PrintLoggerFactory(file=_CurrentStderr()),  # type: ignore[arg-type]
        cache_logger_on_first_use=True,
    )
    # Route stdlib loggers (uvicorn, httpx) through the same level.
    logging.basicConfig(level=level.upper(), stream=sys.stderr, format="%(message)s")
    # Per-request client logs (one line per Qdrant/LLM HTTP call) drown out our own
    # structured events; our wrappers already log what matters with timings.
    for noisy in ("httpx", "httpcore", "huggingface_hub", "fastembed", "alembic"):
        logging.getLogger(noisy).setLevel(max(logging.WARNING, logging.getLevelName(level.upper())))


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)  # type: ignore[no-any-return]
