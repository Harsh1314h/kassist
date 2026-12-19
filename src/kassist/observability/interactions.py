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
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    delete,
    func,
    select,
)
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

    async def history(self, principal_id: str, limit: int = 30) -> list[InteractionRecord]:
        """One person's most recent questions and answers, newest first."""
        await self.ensure_schema()
        async with self._sessions() as session:
            rows = await session.execute(
                select(InteractionRecord)
                .where(InteractionRecord.principal_id == principal_id)
                .order_by(InteractionRecord.created_at.desc())
                .limit(limit)
            )
            return list(rows.scalars().all())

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


@dataclass(frozen=True, slots=True)
class UsageSummary:
    days: int
    totals: dict[str, float]
    daily: list[dict[str, Any]]
    top_documents: list[dict[str, Any]]
    refusal_reasons: dict[str, int]
    models: dict[str, int]


async def usage_summary(
    store: InteractionStore, days: int, *, now: datetime | None = None
) -> UsageSummary:
    """Adoption and quality at a glance, for the admin dashboard.

    Aggregated in Python over the window's rows: portable across Postgres and SQLite,
    and bounded — the audit log only keeps OBS_INTERACTION_RETENTION_DAYS of history."""
    await store.ensure_schema()
    end = now or _now()
    start = (end - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
    async with store._sessions() as session:
        rows = (
            await session.execute(
                select(
                    InteractionRecord.created_at,
                    InteractionRecord.status,
                    InteractionRecord.refusal_reason,
                    InteractionRecord.citations,
                    InteractionRecord.principal_id,
                    InteractionRecord.model,
                    InteractionRecord.latency_ms,
                    InteractionRecord.input_tokens,
                    InteractionRecord.output_tokens,
                )
                .where(InteractionRecord.created_at >= start)
                .limit(200_000)
            )
        ).all()
        ratings = (
            await session.execute(
                select(FeedbackRecord.rating, func.count())
                .where(FeedbackRecord.created_at >= start)
                .group_by(FeedbackRecord.rating)
            )
        ).all()

    per_day: dict[str, Counter[str]] = {
        (start + timedelta(days=i)).date().isoformat(): Counter() for i in range(days)
    }
    documents: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    models: Counter[str] = Counter()
    status_totals: Counter[str] = Counter()
    people: set[str] = set()
    latency = tokens = 0.0
    for row in rows:
        day = per_day.get(row.created_at.date().isoformat())
        if day is not None:
            day["questions"] += 1
            day[row.status] += 1
        status_totals[row.status] += 1
        if row.refusal_reason:
            reasons[row.refusal_reason] += 1
        if row.model:
            models[row.model] += 1
        if row.principal_id:
            people.add(row.principal_id)
        documents.update({c.get("source_name", "?") for c in row.citations or []})
        latency += row.latency_ms or 0.0
        tokens += (row.input_tokens or 0) + (row.output_tokens or 0)

    feedback = {rating: int(n) for rating, n in ratings}
    total = len(rows)
    return UsageSummary(
        days=days,
        totals={
            "questions": total,
            "answered": status_totals["answered"],
            "refused": status_totals["refused"],
            "blocked": status_totals["blocked"],
            "people": len(people),
            "feedback_up": feedback.get("up", 0),
            "feedback_down": feedback.get("down", 0),
            "avg_latency_ms": round(latency / total, 1) if total else 0.0,
            "tokens": tokens,
        },
        daily=[
            {
                "date": date,
                "questions": c["questions"],
                "answered": c["answered"],
                "refused": c["refused"],
                "blocked": c["blocked"],
            }
            for date, c in per_day.items()
        ],
        top_documents=[
            {"source_name": name, "citations": n} for name, n in documents.most_common(10)
        ],
        refusal_reasons=dict(reasons.most_common()),
        models=dict(models.most_common()),
    )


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
