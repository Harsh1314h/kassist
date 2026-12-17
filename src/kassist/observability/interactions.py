"""Interaction audit log and user feedback (Postgres, same database as the registry).

Each answered request is stored with what is needed to review it — the PII-redacted
standalone question, the answer, citations, guardrail codes, model, prompt version,
tokens, latency — keyed by the same trace id as the logs and spans. Feedback attaches to
an interaction. Thumbs-down feedback is exported as golden-set candidates, closing the
loop: production failures become evaluation cases (ADR-0009).

What is *not* stored: raw questions (only the redacted form), retrieved chunk text beyond
the citation pointers, or the caller's identity beyond their groups.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from kassist.generation.answer import Answer
from kassist.guardrails import pii
from kassist.knowledge.registry import Base


def _now() -> datetime:
    return datetime.now(UTC)


class InteractionRecord(Base):
    __tablename__ = "interactions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    request_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    trace_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    question: Mapped[str] = mapped_column(Text)  # PII-redacted standalone question
    answer: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), index=True)
    refusal_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    grounded: Mapped[bool] = mapped_column(default=False)
    grounding_score: Mapped[float] = mapped_column(Float, default=0.0)
    retrieval_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    guardrails: Mapped[list[str]] = mapped_column(JSON, default=list)
    acl_groups: Mapped[list[str]] = mapped_column(JSON, default=list)
    prompt_version: Mapped[str] = mapped_column(String(32), default="")
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    # Who asked: key/user id and display name. Groups alone cannot answer "who saw this?"
    principal_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    principal_name: Mapped[str | None] = mapped_column(String(128), nullable=True)


class FeedbackRecord(Base):
    __tablename__ = "feedback"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    interaction_id: Mapped[str] = mapped_column(
        ForeignKey("interactions.id", ondelete="CASCADE"), unique=True, index=True
    )
    rating: Mapped[str] = mapped_column(String(8), index=True)  # "up" | "down"
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)  # PII-redacted
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


@dataclass(frozen=True, slots=True)
class FeedbackItem:
    interaction: InteractionRecord
    feedback: FeedbackRecord


class InteractionStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._sessions = async_sessionmaker(engine, expire_on_commit=False)
        self._ready = False

    async def ensure_schema(self) -> None:
        if self._ready:
            return
        from kassist.db import migrate

        await migrate(self._engine)
        self._ready = True

    async def record(
        self,
        answer: Answer,
        *,
        acl_groups: Sequence[str],
        request_id: str | None,
        trace_id: str | None,
        principal_id: str | None = None,
        principal_name: str | None = None,
    ) -> str:
        await self.ensure_schema()
        record = InteractionRecord(
            id=str(uuid.uuid4()),
            request_id=request_id,
            trace_id=trace_id,
            question=answer.standalone_question,
            answer=answer.answer,
            status=answer.status.value,
            refusal_reason=answer.refusal_reason.value if answer.refusal_reason else None,
            grounded=answer.grounded,
            grounding_score=answer.grounding_score,
            retrieval_score=answer.retrieval_score,
            citations=[
                {
                    "label": c.label,
                    "source_name": c.source_name,
                    "location": c.location,
                    "heading_path": list(c.heading_path),
                }
                for c in answer.citations
            ],
            guardrails=list(answer.guardrails),
            acl_groups=list(acl_groups),
            prompt_version=answer.prompt_version,
            model=f"{answer.provider}/{answer.model}" if answer.model else None,
            input_tokens=answer.input_tokens,
            output_tokens=answer.output_tokens,
            latency_ms=answer.timings_ms.get("total_ms", 0.0),
            principal_id=principal_id,
            principal_name=principal_name[:128] if principal_name else None,
        )
        async with self._sessions() as session, session.begin():
            session.add(record)
        return record.id

    async def add_feedback(
        self, interaction_id: str, rating: str, comment: str | None
    ) -> FeedbackRecord | None:
        """Upsert: a user changing their mind replaces their earlier rating."""
        await self.ensure_schema()
        if rating not in {"up", "down"}:
            raise ValueError("rating must be 'up' or 'down'")
        clean = pii.scan(comment, pii.CATEGORIES).text.strip() if comment else None
        async with self._sessions() as session, session.begin():
            if await session.get(InteractionRecord, interaction_id) is None:
                return None
            existing = (
                await session.execute(
                    select(FeedbackRecord).where(FeedbackRecord.interaction_id == interaction_id)
                )
            ).scalar_one_or_none()
            if existing is None:
                existing = FeedbackRecord(id=str(uuid.uuid4()), interaction_id=interaction_id)
                session.add(existing)
            existing.rating = rating
            existing.comment = clean or None
            existing.created_at = _now()
            return existing

    async def get(self, interaction_id: str) -> InteractionRecord | None:
        await self.ensure_schema()
        async with self._sessions() as session:
            return await session.get(InteractionRecord, interaction_id)

    async def purge_before(self, cutoff: datetime) -> tuple[int, int]:
        """Delete interactions (and their feedback) created before `cutoff`.

        Returns (interactions, feedback) deleted. Feedback rows are deleted explicitly
        rather than relying on ON DELETE CASCADE, which SQLite does not enforce unless
        foreign keys are switched on per connection.
        """
        await self.ensure_schema()
        async with self._sessions() as session, session.begin():
            old_ids = select(InteractionRecord.id).where(InteractionRecord.created_at < cutoff)
            feedback = await session.execute(
                delete(FeedbackRecord).where(FeedbackRecord.interaction_id.in_(old_ids))
            )
            interactions = await session.execute(
                delete(InteractionRecord).where(InteractionRecord.created_at < cutoff)
            )
        return (
            int(interactions.rowcount or 0),  # type: ignore[attr-defined]
            int(feedback.rowcount or 0),  # type: ignore[attr-defined]
        )

    async def feedback(self, rating: str | None = None, limit: int = 500) -> list[FeedbackItem]:
        await self.ensure_schema()
        query = (
            select(InteractionRecord, FeedbackRecord)
            .join(FeedbackRecord, FeedbackRecord.interaction_id == InteractionRecord.id)
            .order_by(FeedbackRecord.created_at.desc())
            .limit(limit)
        )
        if rating is not None:
            query = query.where(FeedbackRecord.rating == rating)
        async with self._sessions() as session:
            rows = (await session.execute(query)).all()
        return [FeedbackItem(interaction=i, feedback=f) for i, f in rows]


def golden_candidate(item: FeedbackItem) -> dict[str, Any]:
    """A golden-set *candidate*: `facts`/`sources` are left empty on purpose — the dataset
    loader rejects the item until a reviewer fills them in from the documents."""
    i, f = item.interaction, item.feedback
    return {
        "id": f"fb-{i.id[:8]}",
        "category": "from_feedback",
        "question": i.question,
        "expected_status": "answered",
        "facts": [],
        "sources": [],
        "reference": "",
        "_review": {
            "rating": f.rating,
            "comment": f.comment,
            "status": i.status,
            "refusal_reason": i.refusal_reason,
            "answer": i.answer,
            "citations": i.citations,
            "trace_id": i.trace_id,
            "prompt_version": i.prompt_version,
            "model": i.model,
            "created_at": i.created_at.isoformat() if i.created_at else None,
        },
    }
