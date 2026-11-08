"""Liveness and readiness probes (Kubernetes-style).

* `/health/live`  — is the process up? Never touches dependencies.
* `/health/ready` — can it serve traffic? Checks each dependency, returns 503 if not.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Literal

import httpx
from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel

from kassist import __version__
from kassist.core.config import Settings

router = APIRouter(prefix="/health", tags=["health"])

Check = Callable[[], Awaitable[None]]


class ComponentStatus(BaseModel):
    name: str
    status: Literal["ok", "down"]
    detail: str | None = None


class ReadinessReport(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    llm_provider: str
    llm_model: str
    components: list[ComponentStatus]


def qdrant_check(settings: Settings) -> Check:
    async def check() -> None:
        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(f"{settings.qdrant_url.rstrip('/')}/readyz")
            response.raise_for_status()

    return check


async def _run(name: str, check: Check) -> ComponentStatus:
    try:
        await asyncio.wait_for(check(), timeout=3.0)
    except Exception as exc:  # a probe must report, never raise
        return ComponentStatus(name=name, status="down", detail=type(exc).__name__)
    return ComponentStatus(name=name, status="ok")


@router.get("/live")
async def live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", response_model=ReadinessReport)
async def ready(request: Request, response: Response) -> ReadinessReport:
    checks: dict[str, Check] = request.app.state.readiness_checks
    components = list(await asyncio.gather(*(_run(n, c) for n, c in checks.items())))
    healthy = all(c.status == "ok" for c in components)
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    llm = request.app.state.llm
    return ReadinessReport(
        status="ok" if healthy else "degraded",
        version=__version__,
        llm_provider=llm.name,
        llm_model=llm.model,
        components=components,
    )
