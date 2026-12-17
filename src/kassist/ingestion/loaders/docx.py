"""DOCX: paragraphs and tables in document order; Heading/Title styles define sections."""

from __future__ import annotations

import io
import re

import docx
from docx.document import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from kassist.ingestion.limits import ParseLimits, check_archive
from kassist.ingestion.loaders._util import (
    clean,
    heading_path,
    serialise_row,
    update_heading_stack,
)
from kassist.ingestion.models import Block, BlockKind, ParsedDocument, SourceType

_HEADING_STYLE = re.compile(r"^heading\s*(\d)$", re.IGNORECASE)


def _heading_level(paragraph: Paragraph) -> int | None:
    name = (paragraph.style.name if paragraph.style is not None else "") or ""
    if name.lower() == "title":
        return 0
    match = _HEADING_STYLE.match(name.strip())
    return int(match.group(1)) if match else None


def _table_text(table: Table) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [clean(cell.text) for cell in row.cells]
        # Merged cells repeat in python-docx; drop consecutive duplicates.
        deduped = [c for i, c in enumerate(cells) if i == 0 or c != cells[i - 1]]
        if any(deduped):
            rows.append(deduped)
    if not rows:
        return ""
    headers, *body = rows
    if not body:
        return " | ".join(headers)
    return "\n".join(serialise_row(headers, r) for r in body)


def load_docx(data: bytes, limits: ParseLimits) -> ParsedDocument:
    check_archive(data, limits, "DOCX")  # a .docx is a zip archive: bound it before unpacking
    document: DocxDocument = docx.Document(io.BytesIO(data))
    title = (document.core_properties.title or "").strip() or None

    stack: list[str] = []
    blocks: list[Block] = []
    paragraphs: list[str] = []

    def flush() -> None:
        text = clean("\n\n".join(paragraphs))
        if text:
            blocks.append(Block(text=text, heading_path=heading_path(stack)))
        paragraphs.clear()

    for item in document.iter_inner_content():
        if isinstance(item, Table):
            flush()
            text = _table_text(item)
            if text:
                blocks.append(
                    Block(text=text, kind=BlockKind.TABLE, heading_path=heading_path(stack))
                )
            continue

        text = clean(item.text)
        if not text:
            continue
        level = _heading_level(item)
        if level is None:
            paragraphs.append(f"- {text}" if _is_list_item(item) else text)
        elif level == 0:
            title = title or text
        else:
            flush()
            update_heading_stack(stack, level, text)
    flush()
    return ParsedDocument(source_type=SourceType.DOCX, blocks=blocks, title=title)


def _is_list_item(paragraph: Paragraph) -> bool:
    name = (paragraph.style.name if paragraph.style is not None else "") or ""
    return name.lower().startswith("list")
