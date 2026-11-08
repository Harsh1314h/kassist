"""HTML: walk the DOM in document order, tracking h1-h6 as the section path."""

from __future__ import annotations

from bs4 import BeautifulSoup, Tag

from kassist.ingestion.loaders._util import (
    clean,
    decode,
    heading_path,
    serialise_row,
    update_heading_stack,
)
from kassist.ingestion.models import Block, BlockKind, ParsedDocument, SourceType

_HEADINGS = {f"h{i}": i for i in range(1, 7)}
_TEXT_TAGS = {"p", "li", "pre", "blockquote", "dd", "dt", "figcaption"}
_NOISE = ["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"]


def _table_text(table: Tag) -> str:
    rows = [
        [cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])]
        for tr in table.find_all("tr")
    ]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    headers, *body = rows
    if not body:  # header-only table: keep it as a line of text
        return " | ".join(headers)
    return "\n".join(serialise_row(headers, r) for r in body)


def load_html(data: bytes) -> ParsedDocument:
    soup = BeautifulSoup(decode(data), "html.parser")
    for tag in soup(_NOISE):
        tag.decompose()

    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else None
    root = soup.body or soup

    stack: list[str] = []
    blocks: list[Block] = []
    for el in root.find_all([*_HEADINGS, *_TEXT_TAGS, "table"]):
        # Skip nested matches (a <p> inside an <li>, any text inside a <table>):
        # their text is already captured by the outer element.
        if el.find_parent(["table", *_TEXT_TAGS]) is not None:
            continue
        if el.name in _HEADINGS:
            heading = el.get_text(" ", strip=True)
            if heading:
                update_heading_stack(stack, _HEADINGS[el.name], heading)
                if title is None and el.name == "h1":
                    title = heading
            continue
        if el.name == "table":
            text, kind = _table_text(el), BlockKind.TABLE
        else:
            text, kind = clean(el.get_text(" ", strip=True)), BlockKind.TEXT
            if el.name == "li":
                text = f"- {text}"
        if text:
            blocks.append(Block(text=text, kind=kind, heading_path=heading_path(stack)))

    return ParsedDocument(source_type=SourceType.HTML, blocks=_merge_adjacent(blocks), title=title)


def _merge_adjacent(blocks: list[Block]) -> list[Block]:
    """Join consecutive prose blocks of the same section into one block of paragraphs."""
    merged: list[Block] = []
    for block in blocks:
        prev = merged[-1] if merged else None
        if (
            prev is not None
            and prev.kind is BlockKind.TEXT
            and block.kind is BlockKind.TEXT
            and prev.heading_path == block.heading_path
        ):
            # Consecutive list items stay one paragraph; anything else is a new paragraph.
            in_list = block.text.startswith("- ") and prev.text.rsplit("\n", 1)[-1].startswith("- ")
            sep = "\n" if in_list else "\n\n"
            merged[-1] = Block(text=prev.text + sep + block.text, heading_path=prev.heading_path)
        else:
            merged.append(block)
    return merged
