"""PDF: page-level text, split into sections at numbered headings.

PDFs carry no semantic structure, but policy documents almost always number their
sections ("2. Hotels", "3.1 Domestic travel"). Detecting those lines gives chunks one
topic each and citations like "Travel policy > 3. Daily allowance, p. 2".

Without this, the whole travel policy became one 272-token chunk mixing flights,
hotels, per diem and claims; a per-diem question scored -9.2 on the reranker and was
refused (found in Phase 3 red-team testing, 2026-11-07).
"""

from __future__ import annotations

import io
import re

from pypdf import PdfReader

from kassist.ingestion.errors import DocumentParseError, EmptyDocumentError, FileTooLargeError
from kassist.ingestion.limits import ParseLimits
from kassist.ingestion.loaders._util import clean, heading_path, update_heading_stack
from kassist.ingestion.models import Block, ParsedDocument, SourceType

# "2. Hotels", "3.1 Domestic travel", "10 Appendix" — short, capitalised, and no
# sentence punctuation at the end, so "1. Submit the form within 30 days." stays text.
_NUMBERED_HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+([A-Z][^\n]{1,70})$")
_MAX_HEADING_WORDS = 8


def _heading_level(line: str) -> int | None:
    match = _NUMBERED_HEADING.match(line.strip())
    if match is None:
        return None
    title = match.group(2).rstrip()
    if title[-1] in ".:;,?!" or len(title.split()) > _MAX_HEADING_WORDS:
        return None
    return match.group(1).count(".") + 1


def load_pdf(data: bytes, limits: ParseLimits) -> ParsedDocument:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        raise DocumentParseError("PDF is password-protected")
    if len(reader.pages) > limits.max_pdf_pages:  # before any page text is extracted
        raise FileTooLargeError(
            f"PDF has {len(reader.pages):,} pages; the limit is {limits.max_pdf_pages:,}"
        )

    title = None
    if reader.metadata is not None and reader.metadata.title:
        title = str(reader.metadata.title).strip() or None

    stack: list[str] = []
    blocks: list[Block] = []
    buffer: list[str] = []

    def flush(page_number: int) -> None:
        text = clean("\n".join(buffer))
        if text:
            blocks.append(Block(text=text, page=page_number, heading_path=heading_path(stack)))
        buffer.clear()

    for page_number, page in enumerate(reader.pages, start=1):
        for line in (page.extract_text() or "").splitlines():
            stripped = line.strip()
            if title and stripped == title:
                continue  # the title line repeats the metadata title
            level = _heading_level(stripped)
            if level is None:
                buffer.append(line)
            else:
                flush(page_number)
                update_heading_stack(stack, level, stripped)
        flush(page_number)  # blocks never span pages, so citations stay page-exact

    if not blocks and len(reader.pages) > 0:
        # Pages exist but carry no text layer — almost always a scan.
        raise EmptyDocumentError(
            "PDF has no extractable text (likely scanned). OCR is not enabled."
        )
    return ParsedDocument(source_type=SourceType.PDF, blocks=blocks, title=title)
