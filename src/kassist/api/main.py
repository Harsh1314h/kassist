"""FastAPI application factory.

`create_app()` accepts pre-built `Services` so tests can inject fakes (an LLM that
never hits the network, in-memory Qdrant, SQLite) without monkey-patching globals.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from kassist import __version__
from kassist.api import admin, auth, chat, documents, health
from kassist.api.middleware import BodySizeLimitMiddleware, RequestContextMiddleware
from kassist.auth.dependencies import RateLimiter
from kassist.auth.ratelimit import DatabaseRateLimiter
from kassist.container import Services, build_services, build_worker
from kassist.core.config import Environment, Settings, get_settings
from kassist.core.logging import configure_logging, get_logger
from kassist.generation.llm import LLMError
from kassist.observability import metrics
from kassist.observability.tracing import configure_tracing, shutdown_tracing

log = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    services: Services | None = None,
    readiness_checks: dict[str, health.Check] | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    configure_tracing(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc = services or build_services(settings)
        app.state.settings = settings
        app.state.services = svc
        app.state.rate_limiter = (
            DatabaseRateLimiter(svc.api_keys.engine, settings.auth.rate_limit_per_minute)
            if settings.auth.rate_limit_backend == "database" and svc.api_keys is not None
            else RateLimiter(settings.auth.rate_limit_per_minute)
        )
        if settings.auth.mode == "dev":
            log.warning(
                "auth.dev_mode",
                detail="AUTH_MODE=dev: groups come from X-User-Groups and every caller is "
                "admin. Never expose this instance.",
            )
        # Kept for the document/health routers, which only need these pieces.
        app.state.llm = svc.llm
        app.state.ingestion = svc.ingestion
        app.state.readiness_checks = (
            readiness_checks
            if readiness_checks is not None
            else {
                "qdrant": health.qdrant_check(settings),
                "postgres": svc.ingestion.registry.ping,
            }
        )
        # Single-process setups run the ingestion worker here; Compose runs it as its own
        # service (INGEST_WORKER_IN_API=false) so uploads never compete with answers.
        app.state.worker = None
        worker_task: asyncio.Task[None] | None = None
        stop_worker = asyncio.Event()
        if settings.ingestion.worker_in_api and svc.ingestion.blobs is not None:
            app.state.worker = build_worker(settings, svc.ingestion)
            worker_task = asyncio.create_task(app.state.worker.run(stop_worker))
        log.info(
            "app.startup",
            env=settings.app_env.value,
            llm_provider=svc.llm.name,
            llm_model=svc.llm.model,
            answer_prompt=svc.answerer.prompt_version,
        )
        try:
            yield
        finally:
            if worker_task is not None:
                stop_worker.set()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.wait_for(worker_task, timeout=30)
            await svc.aclose()
            shutdown_tracing()  # flush buffered spans before exit
            log.info("app.shutdown")

    # The interactive docs describe every endpoint to anyone who can reach the service;
    # they are a development aid, so production does not serve them.
    docs = settings.app_env is not Environment.PROD
    app = FastAPI(
        title="kassist — Enterprise Knowledge Assistant",
        version=__version__,
        description="Grounded RAG over enterprise documents, with citations.",
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    # Added first = innermost: RequestContextMiddleware (outermost) still logs and counts
    # the requests this one rejects. One MiB of slack covers multipart framing and fields.
    app.add_middleware(
        BodySizeLimitMiddleware,
        upload_max_bytes=int(settings.ingestion.max_upload_mb * 1_048_576) + 1_048_576,
    )
    app.add_middleware(RequestContextMiddleware)
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(auth.router)
    app.include_router(admin.router)

    if settings.observability.metrics_enabled:

        @app.get("/metrics", include_in_schema=False)
        async def prometheus_metrics() -> Response:
            body, content_type = metrics.render()
            return Response(content=body, media_type=content_type)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        # JSON like every other error (not a bare text 500), with the request id so a
        # user's report leads straight to the log line; the traceback stays in the logs.
        log.exception("app.unhandled", error=type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_error",
                "detail": "Something went wrong on our side. Please try again.",
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.exception_handler(LLMError)
    async def _llm_error(_: Request, exc: LLMError) -> JSONResponse:
        # Don't leak provider error bodies to clients; they are in the logs.
        log.error("llm.error", error=type(exc).__name__, provider=exc.provider)
        return JSONResponse(
            status_code=503,
            content={"error": "llm_unavailable", "detail": "The language model is unavailable."},
        )

    return app


def app_factory() -> FastAPI:  # pragma: no cover — used by `uvicorn --factory`
    return create_app()
