"""Request-scoped context: request id, server span, access log and HTTP metrics.

Every log line, the response headers (`X-Request-ID`, `X-Trace-ID`), the audit record and
any feedback for a request share the same ids — so a thumbs-down in the UI leads straight
to the trace and the logs of that exact request.
"""

from __future__ import annotations

import time
import uuid

import structlog
from fastapi import HTTPException
from opentelemetry.trace import SpanKind, Status, StatusCode
from starlette.datastructures import Headers
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from kassist.core.logging import get_logger
from kassist.observability import metrics
from kassist.observability.tracing import current_trace_id, tracer

REQUEST_ID_HEADER = "X-Request-ID"
TRACE_ID_HEADER = "X-Trace-ID"
BODY_TOO_LARGE = 413
log = get_logger(__name__)


class BodySizeLimitMiddleware:
    """Caps the size of request bodies *as they arrive*.

    A size check inside a handler runs too late: the multipart parser has already written
    the whole upload to a temporary file, and a JSON body is already in memory. This
    middleware rejects an over-long `Content-Length` before reading anything, and counts
    the bytes of a body sent without one (chunked transfer), stopping at the limit.

    Uploads get their own, larger limit; every other route gets `default_max_bytes`. A
    reverse proxy should enforce the same limits in production — this is the backstop.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        upload_max_bytes: int,
        default_max_bytes: int = 4 * 1_048_576,
        upload_path_prefix: str = "/v1/documents",
    ) -> None:
        self._app = app
        self._upload_max = upload_max_bytes
        self._default_max = default_max_bytes
        self._upload_prefix = upload_path_prefix

    def _limit(self, path: str) -> int:
        return self._upload_max if path.startswith(self._upload_prefix) else self._default_max

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        limit = self._limit(scope["path"])
        detail = f"Request body exceeds the {limit / 1_048_576:.0f} MB limit"

        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            response = JSONResponse({"detail": detail}, status_code=BODY_TOO_LARGE)
            await response(scope, receive, send)
            return

        received = 0

        async def counted() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # Raised inside the handler's body parsing; FastAPI turns it into
                    # the 413 response.
                    raise HTTPException(BODY_TOO_LARGE, detail)
            return message

        await self._app(scope, counted, send)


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
