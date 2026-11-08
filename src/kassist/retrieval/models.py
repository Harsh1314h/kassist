from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    source_name: str
    title: str | None
    text: str
    heading_path: tuple[str, ...]
    location: str | None
    chunk_index: int
    fused_score: float  # RRF score from hybrid search
    rerank_score: float | None = None  # cross-encoder logit; None if reranking disabled

    @property
    def score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.fused_score

    @property
    def citation_label(self) -> str:
        """'Employee handbook > Leave policy > Annual leave' or 'Product catalog, rows 1-9'."""
        name = self.title or self.source_name
        parts = [name, *[h for h in self.heading_path if h != name]]
        label = " > ".join(parts)
        return f"{label}, {self.location}" if self.location else label

    @classmethod
    def from_payload(cls, chunk_id: str, score: float, p: dict[str, Any]) -> RetrievedChunk:
        return cls(
            chunk_id=chunk_id,
            document_id=str(p.get("document_id", "")),
            source_name=str(p.get("source_name", "")),
            title=p.get("title"),
            text=str(p.get("text", "")),
            heading_path=tuple(p.get("heading_path") or ()),
            location=p.get("location"),
            chunk_index=int(p.get("chunk_index", 0)),
            fused_score=score,
        )


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    candidates: int  # how many came back from hybrid search before reranking
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def best_score(self) -> float | None:
        return max((c.score for c in self.chunks), default=None)
