"""Structure-aware chunking.

Rules, in priority order:

1. **Never cross a section boundary.** Blocks are grouped by heading path (and by
   sheet for spreadsheets); a chunk never mixes two sections, so its heading path
   is exact and citations point to one place.
2. **Split on natural units.** Prose is split into paragraphs, then sentences, and
   only as a last resort into fixed word windows. Spreadsheet rows are atomic.
3. **Pack up to `max_tokens`**, carrying `overlap_tokens` of trailing prose into the
   next chunk so an answer that straddles a boundary is still retrievable.
4. **Embed with context.** `embed_text` = document title + heading path + text, so a
   chunk that says "15 days per year" still matches "annual leave allowance".

Token counts are an estimate (word-piece-like regex), deliberately independent of
any specific model's tokenizer; it is within ~10-15% of BPE counts for English.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby

from kassist.ingestion.models import Block, BlockKind, Chunk, ParsedDocument

_TOKEN = re.compile(r"\w+|[^\w\s]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_PARAGRAPH = re.compile(r"\n\s*\n")

# Stable namespace → chunk ids are deterministic (document_id, index). Re-indexing a
# document overwrites its points in place instead of creating duplicates.
CHUNK_NAMESPACE = uuid.UUID("6f0f6a8e-2b1c-4c58-9b8e-6b9a3c1d2e4f")


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


def chunk_id_for(document_id: str, index: int) -> str:
    return str(uuid.uuid5(CHUNK_NAMESPACE, f"{document_id}:{index}"))


@dataclass(frozen=True, slots=True)
class _Unit:
    text: str
    tokens: int
    page: int | None
    row: int | None


class Chunker:
    def __init__(self, max_tokens: int = 400, overlap_tokens: int = 60) -> None:
        if overlap_tokens >= max_tokens // 2:
            raise ValueError("overlap_tokens must be < max_tokens / 2")
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

    # ------------------------------------------------------------------ public

    def chunk(self, document: ParsedDocument, document_id: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        sections = groupby(document.blocks, key=lambda b: (b.heading_path, b.kind is BlockKind.ROW))
        for (path, is_rows), blocks in sections:
            units = list(self._units(list(blocks)))
            overlap = 0 if is_rows else self.overlap_tokens
            for group in self._pack(units, overlap):
                chunks.append(self._make_chunk(group, path, document, document_id, len(chunks)))
        return chunks

    # ------------------------------------------------------------------ splitting

    def _units(self, blocks: list[Block]) -> Iterator[_Unit]:
        for block in blocks:
            if block.kind is BlockKind.ROW:
                yield self._unit(block.text, block)
                continue
            # Tables split by line (one serialised row per line); prose by paragraph.
            parts = (
                block.text.split("\n")
                if block.kind is BlockKind.TABLE
                else _PARAGRAPH.split(block.text)
            )
            for part in parts:
                part = part.strip()
                if part:
                    yield from self._split_oversized(part, block)

    def _split_oversized(self, text: str, block: Block) -> Iterator[_Unit]:
        if count_tokens(text) <= self.max_tokens:
            yield self._unit(text, block)
            return
        sentences = _SENTENCE_END.split(text)
        if len(sentences) > 1:
            for sentence in sentences:
                yield from self._split_oversized(sentence, block)
            return
        # A single enormous "sentence" (log line, minified text): fixed word windows.
        words = text.split()
        step = max(1, int(self.max_tokens * 0.6))  # words are ~1.3 tokens
        for start in range(0, len(words), step):
            yield self._unit(" ".join(words[start : start + step]), block)

    @staticmethod
    def _unit(text: str, block: Block) -> _Unit:
        return _Unit(text=text, tokens=count_tokens(text), page=block.page, row=block.row)

    # ------------------------------------------------------------------ packing

    def _pack(self, units: list[_Unit], overlap_tokens: int) -> Iterator[list[_Unit]]:
        current: list[_Unit] = []
        size = 0
        fresh = 0  # units in `current` that are not overlap carried from the last chunk
        for unit in units:
            if current and size + unit.tokens > self.max_tokens:
                yield current
                current = self._tail(current, overlap_tokens)
                size = sum(u.tokens for u in current)
                fresh = 0
                # Drop carried overlap that would still not leave room for the new unit.
                while current and size + unit.tokens > self.max_tokens:
                    size -= current.pop(0).tokens
            current.append(unit)
            size += unit.tokens
            fresh += 1
        if current and fresh:
            yield current

    @staticmethod
    def _tail(units: list[_Unit], budget: int) -> list[_Unit]:
        tail: list[_Unit] = []
        used = 0
        for unit in reversed(units):
            if used + unit.tokens > budget:
                break
            tail.insert(0, unit)
            used += unit.tokens
        return tail

    # ------------------------------------------------------------------ assembly

    def _make_chunk(
        self,
        units: list[_Unit],
        path: tuple[str, ...],
        document: ParsedDocument,
        document_id: str,
        index: int,
    ) -> Chunk:
        is_rows = units[0].row is not None
        text = "\n".join(u.text for u in units) if is_rows else "\n\n".join(u.text for u in units)
        pages = [u.page for u in units if u.page is not None]
        rows = [u.row for u in units if u.row is not None]
        context = " > ".join(_dedupe_consecutive(p for p in (document.title, *path) if p))
        return Chunk(
            chunk_id=chunk_id_for(document_id, index),
            document_id=document_id,
            index=index,
            text=text,
            embed_text=f"{context}\n\n{text}" if context else text,
            token_count=count_tokens(text),
            heading_path=path,
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None,
            row_start=min(rows) if rows else None,
            row_end=max(rows) if rows else None,
        )


def _dedupe_consecutive(parts: Iterable[str]) -> list[str]:
    """Markdown/HTML often repeat the title as the H1: 'Handbook > Handbook > Leave'."""
    out: list[str] = []
    for part in parts:
        if not out or out[-1].casefold() != part.casefold():
            out.append(part)
    return out
