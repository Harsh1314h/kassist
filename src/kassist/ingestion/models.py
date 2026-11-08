"""Ingestion domain objects.

Loaders turn bytes into a `ParsedDocument` — an ordered list of `Block`s that keep
the structure citations need (page, heading path, spreadsheet row). The chunker
turns blocks into `Chunk`s. Nothing here knows about Qdrant, Postgres or HTTP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class SourceType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    HTML = "html"
    MARKDOWN = "markdown"
    TEXT = "text"
    CSV = "csv"
    XLSX = "xlsx"


class BlockKind(StrEnum):
    TEXT = "text"  # prose; the chunker may split it into paragraphs/sentences
    TABLE = "table"  # a table from a prose document, serialised row by row
    ROW = "row"  # one record of a structured file (CSV/XLSX); never split


@dataclass(frozen=True, slots=True)
class Block:
    text: str
    kind: BlockKind = BlockKind.TEXT
    page: int | None = None  # 1-based, PDFs only
    heading_path: tuple[str, ...] = ()  # e.g. ("Leave policy", "Sick leave")
    row: int | None = None  # 1-based data row number, structured files only


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    source_type: SourceType
    blocks: list[Block]
    title: str | None = None


@dataclass(frozen=True, slots=True)
class Chunk:
    """The unit that is embedded, retrieved and cited."""

    chunk_id: str
    document_id: str
    index: int
    text: str  # shown to the user / LLM and quoted in citations
    embed_text: str  # text + document/section context — what gets embedded
    token_count: int
    heading_path: tuple[str, ...] = ()
    page_start: int | None = None
    page_end: int | None = None
    row_start: int | None = None
    row_end: int | None = None

    @property
    def location(self) -> str | None:
        """Human-readable pointer used in citations: 'p. 3-4', 'rows 21-40'."""
        if self.page_start is not None:
            if self.page_end in (None, self.page_start):
                return f"p. {self.page_start}"
            return f"pp. {self.page_start}-{self.page_end}"
        if self.row_start is not None:
            if self.row_end in (None, self.row_start):
                return f"row {self.row_start}"
            return f"rows {self.row_start}-{self.row_end}"
        return None


@dataclass(frozen=True, slots=True)
class DocumentMetadata:
    """Document-level fields copied onto every chunk's payload (for filtering/citing)."""

    document_id: str
    source_name: str
    source_type: SourceType
    title: str | None
    acl_groups: list[str] = field(default_factory=list)
