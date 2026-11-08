"""Plain text and Markdown."""

from __future__ import annotations

import re

from kassist.ingestion.loaders._util import clean, decode, heading_path, update_heading_stack
from kassist.ingestion.models import Block, ParsedDocument, SourceType

_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^(```|~~~)")


def load_text(data: bytes) -> ParsedDocument:
    text = clean(decode(data))
    blocks = [Block(text=text)] if text else []
    return ParsedDocument(source_type=SourceType.TEXT, blocks=blocks)


def load_markdown(data: bytes) -> ParsedDocument:
    """Split on ATX headings (#, ##, ...) so every block knows its section.

    Headings inside fenced code blocks are ignored.
    """
    stack: list[str] = []
    blocks: list[Block] = []
    buffer: list[str] = []
    title: str | None = None
    in_fence = False

    def flush() -> None:
        body = clean("\n".join(buffer))
        if body:
            blocks.append(Block(text=body, heading_path=heading_path(stack)))
        buffer.clear()

    for line in decode(data).splitlines():
        if _FENCE.match(line.strip()):
            in_fence = not in_fence
            buffer.append(line)
            continue
        match = None if in_fence else _ATX_HEADING.match(line)
        if match:
            flush()
            level, heading = len(match.group(1)), match.group(2).strip()
            if level == 1 and title is None:
                title = heading
            update_heading_stack(stack, level, heading)
        else:
            buffer.append(line)
    flush()
    return ParsedDocument(source_type=SourceType.MARKDOWN, blocks=blocks, title=title)
