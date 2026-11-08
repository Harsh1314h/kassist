"""Request-scoped context: request id, server span, access log and HTTP metrics.

Every log line, the response headers (`X-Request-ID`, `X-Trace-ID`), the audit record and
any feedback for a request share the same ids — so a thumbs-down in the UI leads straight
to the trace and the logs of that exact request.
"""

from __future__ import annotations

import time
import uuid

import structlog
from opentelemetry.trace import SpanKind, Status, StatusCode
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from kassist.core.logging import get_logger
from kassist.observability import metrics
from kassist.observability.tracing import current_trace_id, tracer

REQUEST_ID_HEADER = "X-Request-ID"
TRACE_ID_HEADER = "X-Trace-ID"
log = get_logger(__name__)


def route_template(request: Request) -> str:
    """'/v1/documents/{document_id}', not the raw path: bounded metric cardinality.

    Read *after* routing: the framework stores the matched route in the scope. (Matching
    routes ourselves broke when FastAPI started wrapping included routers.)
    """
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else "unmatched"


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # Reuse an upstream id (API gateway, load balancer) so traces join up end to end.
        incoming = request.headers.get(REQUEST_ID_HEADER, "")
        request_id = incoming if 0 < len(incoming) <= 128 else uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        with tracer().start_as_current_span(request.method, kind=SpanKind.SERVER) as span:
            span.set_attribute("http.request.method", request.method)
            span.set_attribute("kassist.request_id", request_id)
            request.state.request_id = request_id
            request.state.trace_id = current_trace_id()
            if request.state.trace_id:
                structlog.contextvars.bind_contextvars(trace_id=request.state.trace_id)
            started = time.perf_counter()
            try:
                response = await call_next(request)
            except Exception:
                span.set_status(Status(StatusCode.ERROR))
                metrics.HTTP_REQUESTS.labels(request.method, route_template(request), "500").inc()
                raise
            elapsed = time.perf_counter() - started
            route = route_template(request)
            span.update_name(f"{request.method} {route}")
            span.set_attribute("http.route", route)
            span.set_attribute("http.response.status_code", response.status_code)
            if response.status_code >= 500:
                span.set_status(Status(StatusCode.ERROR))

        metrics.HTTP_REQUESTS.labels(request.method, route, str(response.status_code)).inc()
        metrics.HTTP_LATENCY.labels(request.method, route).observe(elapsed)
        response.headers[REQUEST_ID_HEADER] = request_id
        if request.state.trace_id:
            response.headers[TRACE_ID_HEADER] = request.state.trace_id
        if route != "/metrics":  # scrapes every 15 s would drown the access log
            log.info(
                "http.request",
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                duration_ms=round(elapsed * 1000, 1),
            )
        return response
