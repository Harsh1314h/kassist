"""Context packing: turn ranked chunks into the numbered source list the LLM sees.

* Best-first, within a token budget — the budget is the main lever on cost per answer.
* Each source gets a stable label `S1..Sn` and a header saying where it comes from, so
  the model can cite precisely and we can map citations back to documents.
* Adjacent chunks of the same document (an answer split across a chunk boundary) are
  kept as separate, individually citable sources.
"""

from __future__ import annotations

from dataclasses import dataclass

from kassist.ingestion.chunking import count_tokens
from kassist.retrieval.models import RetrievedChunk


@dataclass(frozen=True, slots=True)
class Source:
    label: str  # "S1"
    chunk: RetrievedChunk


@dataclass(frozen=True, slots=True)
class PackedContext:
    sources: list[Source]
    text: str
    token_count: int
    dropped: int  # chunks that did not fit the budget

    def by_label(self) -> dict[str, Source]:
        return {s.label: s for s in self.sources}


def _render(label: str, chunk: RetrievedChunk) -> str:
    return f"[{label}] {chunk.citation_label}\n{chunk.text}"


def pack_context(chunks: list[RetrievedChunk], max_tokens: int) -> PackedContext:
    sources: list[Source] = []
    blocks: list[str] = []
    used = 0
    seen_text: set[str] = set()
    dropped = 0
    for chunk in chunks:
        key = chunk.text.strip()
        if key in seen_text:  # same text from a duplicated upload
            continue
        label = f"S{len(sources) + 1}"
        block = _render(label, chunk)
        cost = count_tokens(block)
        if sources and used + cost > max_tokens:
            dropped += 1
            continue  # a smaller, lower-ranked chunk may still fit
        seen_text.add(key)
        sources.append(Source(label, chunk))
        blocks.append(block)
        used += cost
    return PackedContext(
        sources=sources, text="\n\n".join(blocks), token_count=used, dropped=dropped
    )
