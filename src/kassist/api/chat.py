"""/v1/chat (grounded answers), /v1/chat/stream (same, with progress events),
/v1/feedback and /v1/search (retrieval only, for debugging and evals).

Identity comes from the authenticated principal (API key): its groups are the ACL used
for retrieval. Clients cannot widen their own access.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from kassist.auth.dependencies import CurrentPrincipal, RateLimitedPrincipal
from kassist.auth.keys import Principal
from kassist.core.logging import get_logger
from kassist.generation.answer import (
    Answer,
    AnswerRequest,
    AnswerService,
    AnswerStatus,
    ChatTurn,
    InvalidQuestionError,
    RefusalReason,
)
from kassist.generation.llm import LLMError
from kassist.observability import metrics
from kassist.observability.interactions import InteractionStore
from kassist.observability.metrics import observe_answer
from kassist.retrieval.retriever import HybridRetriever

router = APIRouter(prefix="/v1", tags=["chat"])
log = get_logger(__name__)


# ---------------------------------------------------------------------- models


class TurnIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[TurnIn] = Field(default_factory=list, max_length=50)
    document_ids: list[str] | None = Field(
        default=None, description="Restrict the answer to these documents"
    )


class CitationOut(BaseModel):
    label: str
    document_id: str
    source_name: str
    title: str | None
    location: str | None
    heading_path: list[str]
    snippet: str
    relevance: float


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int
    llm_calls: int


class ChatOut(BaseModel):
    answer: str
    status: AnswerStatus
    refusal_reason: RefusalReason | None
    citations: list[CitationOut]
    grounded: bool
    grounding_score: float
    retrieval_score: float | None
    warnings: list[str]
    guardrails: list[str] = Field(description="Codes of guardrails that fired, e.g. pii.email")
    standalone_question: str
    prompt_version: str
    provider: str | None
    model: str | None
    usage: UsageOut
    timings_ms: dict[str, float]
    interaction_id: str | None = Field(description="Pass to POST /v1/feedback to rate this answer")
    trace_id: str | None = Field(description="Joins this answer to its logs and trace")


def _request(body: ChatIn, principal: Principal) -> AnswerRequest:
    return AnswerRequest(
        question=body.question,
        acl_groups=principal.groups,
        history=[ChatTurn(t.role, t.content) for t in body.history],
        document_ids=body.document_ids,
        user_name=principal.name,
    )


async def _finalise(request: Request, result: Answer, principal: Principal) -> ChatOut:
    """Shared by /chat and /chat/stream: metrics, audit record, response shape."""
    observe_answer(
        status=result.status.value,
        reason=result.refusal_reason.value if result.refusal_reason else None,
        grounded=result.grounded,
        retrieval_score=result.retrieval_score,
        guardrails=result.guardrails,
        timings_ms=result.timings_ms,
    )
    interaction_id = await _record(request, result, principal)
    return ChatOut(
        answer=result.answer,
        status=result.status,
        refusal_reason=result.refusal_reason,
        citations=[
            CitationOut(
                label=c.label,
                document_id=c.document_id,
                source_name=c.source_name,
                title=c.title,
                location=c.location,
                heading_path=list(c.heading_path),
                snippet=c.snippet,
                relevance=c.relevance,
            )
            for c in result.citations
        ],
        grounded=result.grounded,
        grounding_score=result.grounding_score,
        retrieval_score=result.retrieval_score,
        warnings=result.warnings,
        guardrails=result.guardrails,
        standalone_question=result.standalone_question,
        prompt_version=result.prompt_version,
        provider=result.provider,
        model=result.model,
        usage=UsageOut(
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            llm_calls=result.attempts + (1 if "condense_ms" in result.timings_ms else 0),
        ),
        timings_ms=result.timings_ms,
        interaction_id=interaction_id,
        trace_id=getattr(request.state, "trace_id", None),
    )


async def _record(request: Request, result: Answer, principal: Principal) -> str | None:
    """Best effort: an audit-log outage must not fail the user request. It is logged
    and counted instead, so it shows up on the dashboard."""
    store: InteractionStore | None = request.app.state.services.interactions
    if store is None:
        return None
    try:
        return await store.record(
            result,
            acl_groups=list(principal.groups),
            request_id=getattr(request.state, "request_id", None),
            trace_id=getattr(request.state, "trace_id", None),
            principal_id=principal.id,
            principal_name=principal.name,
        )
    except Exception as exc:  # database down, schema issue...
        log.error("audit.record_failed", error=type(exc).__name__)
        metrics.AUDIT_FAILURES.inc()
        return None


# ---------------------------------------------------------------------- chat


@router.post("/chat", response_model=ChatOut)
async def chat(request: Request, body: ChatIn, principal: RateLimitedPrincipal) -> ChatOut:
    answerer: AnswerService = request.app.state.services.answerer
    try:
        result = await answerer.answer(_request(body, principal))
    except InvalidQuestionError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return await _finalise(request, result, principal)


def _sse(event: str, data: object) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


@router.post(
    "/chat/stream",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def chat_stream(
    request: Request, body: ChatIn, principal: RateLimitedPrincipal
) -> StreamingResponse:
    """Server-sent events: `stage` events while the pipeline runs (searching, writing,
    verifying), then one `answer` event with the verified answer — or one `error` event.

    Tokens are deliberately *not* streamed: the answer is only shown once its citations
    have been verified (ADR-0006, ADR-0010).
    """
    answerer: AnswerService = request.app.state.services.answerer
    answer_request = _request(body, principal)
    queue: asyncio.Queue[bytes | None] = asyncio.Queue()

    async def progress(stage: str) -> None:
        await queue.put(_sse("stage", {"stage": stage}))

    async def run() -> None:
        try:
            result = await answerer.answer(answer_request, progress=progress)
            out = await _finalise(request, result, principal)
            await queue.put(_sse("answer", out.model_dump(mode="json")))
        except InvalidQuestionError as exc:
            await queue.put(_sse("error", {"error": "invalid_question", "detail": str(exc)}))
        except LLMError as exc:
            log.error("llm.error", error=type(exc).__name__, provider=exc.provider)
            await queue.put(
                _sse(
                    "error",
                    {"error": "llm_unavailable", "detail": "The language model is unavailable."},
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Without this the stream would just end with no answer and no error event,
            # and the exception would surface only as "Task exception was never retrieved".
            log.exception("chat.stream_failed", error=type(exc).__name__)
            await queue.put(
                _sse("error", {"error": "internal_error", "detail": "Something went wrong."})
            )
        finally:
            await queue.put(None)

    async def events() -> AsyncIterator[bytes]:
        task = asyncio.create_task(run())
        try:
            while (item := await queue.get()) is not None:
                yield item
        finally:
            if not task.done():  # client went away: stop spending tokens on it
                task.cancel()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------- feedback


class FeedbackIn(BaseModel):
    interaction_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)


class FeedbackOut(BaseModel):
    feedback_id: str
    interaction_id: str
    rating: str


@router.post("/feedback", response_model=FeedbackOut, status_code=status.HTTP_201_CREATED)
async def feedback(request: Request, body: FeedbackIn, _: CurrentPrincipal) -> FeedbackOut:
    """Any authenticated caller holding the interaction id (an unguessable UUID returned
    only to the asker) may rate it; the audit log stores no caller identity (ADR-0009)."""
    store: InteractionStore | None = request.app.state.services.interactions
    if store is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Interaction logging is disabled")
    record = await store.add_feedback(body.interaction_id, body.rating, body.comment)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown interaction_id")
    metrics.FEEDBACK.labels(rating=body.rating).inc()
    return FeedbackOut(
        feedback_id=record.id, interaction_id=record.interaction_id, rating=record.rating
    )


# ---------------------------------------------------------------------- search


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_n: int = Field(default=6, ge=1, le=50)
    document_ids: list[str] | None = None


class SearchHitOut(BaseModel):
    rank: int
    chunk_id: str
    document_id: str
    source_name: str
    citation: str
    text: str
    fused_score: float
    rerank_score: float | None


class SearchOut(BaseModel):
    query: str
    candidates: int
    hits: list[SearchHitOut]
    timings_ms: dict[str, float]


@router.post("/search", response_model=SearchOut)
async def search(request: Request, body: SearchIn, principal: RateLimitedPrincipal) -> SearchOut:
    retriever: HybridRetriever = request.app.state.services.retriever
    result = await retriever.retrieve(
        body.query,
        acl_groups=principal.groups,
        top_n=body.top_n,
        document_ids=body.document_ids,
    )
    return SearchOut(
        query=result.query,
        candidates=result.candidates,
        hits=[
            SearchHitOut(
                rank=i,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                source_name=c.source_name,
                citation=c.citation_label,
                text=c.text,
                fused_score=round(c.fused_score, 4),
                rerank_score=round(c.rerank_score, 3) if c.rerank_score is not None else None,
            )
            for i, c in enumerate(result.chunks, start=1)
        ],
        timings_ms=result.timings_ms,
    )


# ---------------------------------------------------------------------- history


class HistoryCitation(BaseModel):
    label: str
    source_name: str
    location: str | None = None
    heading_path: list[str] = []
    title: str | None = None
    snippet: str = ""


class HistoryItem(BaseModel):
    interaction_id: str
    created_at: datetime
    question: str  # as stored in the audit log: the standalone, PII-redacted question
    answer: str
    status: str
    citations: list[HistoryCitation]


@router.get("/history", response_model=list[HistoryItem])
async def history(
    request: Request,
    principal: CurrentPrincipal,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
) -> list[HistoryItem]:
    """Your own recent questions and answers, newest first — never anyone else's.
    Empty when the audit log is switched off."""
    store: InteractionStore | None = request.app.state.services.interactions
    if store is None:
        return []
    records = await store.history(principal.id, limit)
    return [
        HistoryItem(
            interaction_id=r.id,
            created_at=r.created_at,
            question=r.question,
            answer=r.answer,
            status=r.status,
            citations=[HistoryCitation(**c) for c in r.citations or []],
        )
        for r in records
    ]


# ---------------------------------------------------------------------- whoami


class WhoAmI(BaseModel):
    name: str
    groups: list[str]
    role: str
    expires_at: datetime | None = None  # the key's expiry, so the UI can warn in time


@router.get("/me", response_model=WhoAmI)
async def whoami(principal: CurrentPrincipal) -> WhoAmI:
    """Lets a client (the UI) show who it is signed in as and what it may access."""
    return WhoAmI(
        name=principal.name,
        groups=list(principal.groups),
        role=principal.role.value,
        expires_at=principal.expires_at,
    )
