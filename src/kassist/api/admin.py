"""/v1/admin — adoption and quality numbers for administrators (the UI's Usage page)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel

from kassist.auth.dependencies import require_admin
from kassist.observability.interactions import InteractionStore, usage_summary

router = APIRouter(prefix="/v1/admin", tags=["admin"], dependencies=[Depends(require_admin)])


class UsageOut(BaseModel):
    days: int
    totals: dict[str, float]
    daily: list[dict[str, Any]]
    top_documents: list[dict[str, Any]]
    refusal_reasons: dict[str, int]
    models: dict[str, int]


@router.get("/usage", response_model=UsageOut)
async def usage(request: Request, days: Annotated[int, Query(ge=1, le=365)] = 30) -> UsageOut:
    store: InteractionStore | None = request.app.state.services.interactions
    if store is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, "The audit log is off (OBS_STORE_INTERACTIONS=false)"
        )
    summary = await usage_summary(store, days)
    return UsageOut(
        days=summary.days,
        totals=summary.totals,
        daily=summary.daily,
        top_documents=summary.top_documents,
        refusal_reasons=summary.refusal_reasons,
        models=summary.models,
    )
