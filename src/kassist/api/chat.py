"""/v1/chat (grounded answers) and /v1/search (retrieval only, for debugging and evals).

Identity: until real authentication lands (Phase 6), the caller's groups come from the
`X-User-Groups` header and every caller is implicitly in `public`. This is a development
stand-in — in production the groups must come from a verified token, never from a
client-controlled header.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Header, HTTPException, Request, status
from pydantic import BaseModel, Field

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
from kassist.observability import metrics
from kassist.observability.interactions import InteractionStore
from kassist.observability.metrics import observe_answer
from kassist.retrieval.retriever import HybridRetriever

router = APIRouter(prefix="/v1", tags=["chat"])
log = get_logger(__name__)

PUBLIC_GROUP = "public"


def caller_groups(header: str | None) -> list[str]:
    groups = {g.strip() for g in (header or "").split(",") if g.strip()}
    return sorted(groups | {PUBLIC_GROUP})


GroupsHeader = Annotated[
    str | None,
    Header(
        alias="X-User-Groups",
        description="Comma-separated groups (dev stand-in for auth; 'public' is implied)",
    ),
]


# ---------------------------------------------------------------------- chat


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


@router.post("/chat", response_model=ChatOut)
async def chat(request: Request, body: ChatIn, x_user_groups: GroupsHeader = None) -> ChatOut:
    answerer: AnswerService = request.app.state.services.answerer
    groups = caller_groups(x_user_groups)
    try:
        result = await answerer.answer(
            AnswerRequest(
                question=body.question,
                acl_groups=groups,
                history=[ChatTurn(t.role, t.content) for t in body.history],
                document_ids=body.document_ids,
            )
        )
    except InvalidQuestionError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    observe_answer(
        status=result.status.value,
        reason=result.refusal_reason.value if result.refusal_reason else None,
        grounded=result.grounded,
        retrieval_score=result.retrieval_score,
        guardrails=result.guardrails,
        timings_ms=result.timings_ms,
    )
    interaction_id = await _record(request, result, groups)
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


async def _record(request: Request, result: Answer, groups: list[str]) -> str | None:
    """Best effort: an audit-log outage must not fail the user request. It is logged
    and counted instead, so it shows up on the dashboard."""
    store: InteractionStore | None = request.app.state.services.interactions
    if store is None:
        return None
    try:
        return await store.record(
            result,
            acl_groups=groups,
            request_id=getattr(request.state, "request_id", None),
            trace_id=getattr(request.state, "trace_id", None),
        )
    except Exception as exc:  # database down, schema issue...
        log.error("audit.record_failed", error=type(exc).__name__)
        metrics.AUDIT_FAILURES.inc()
        return None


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
async def feedback(request: Request, body: FeedbackIn) -> FeedbackOut:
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
async def search(request: Request, body: SearchIn, x_user_groups: GroupsHeader = None) -> SearchOut:
    retriever: HybridRetriever = request.app.state.services.retriever
    result = await retriever.retrieve(
        body.query,
        acl_groups=caller_groups(x_user_groups),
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
