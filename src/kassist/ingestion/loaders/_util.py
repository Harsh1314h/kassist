"""Small text helpers shared by loaders."""

from __future__ import annotations

import re
from collections.abc import Sequence

_WS = re.compile(r"[^\S\n]+")  # any whitespace except newline (tabs, NBSP, ...)
_BLANK_LINES = re.compile(r"\n{3,}")


def clean(text: str) -> str:
    """Normalise whitespace but keep paragraph breaks (blank lines) intact."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [_WS.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def decode(data: bytes) -> str:
    """Decode text files: UTF-8 (with or without BOM), falling back to cp1252."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def serialise_row(headers: Sequence[str], values: Sequence[str]) -> str:
    """'Column: value | Column: value' — keeps each value next to its meaning,
    which embeds and retrieves far better than a bare CSV line."""
    pairs = [
        f"{h.strip() or f'col{i + 1}'}: {v.strip()}"
        for i, (h, v) in enumerate(zip(headers, values, strict=False))
        if v and v.strip()
    ]
    return " | ".join(pairs)


def update_heading_stack(stack: list[str], level: int, title: str) -> None:
    """Maintain the current heading path when a level-`level` heading appears."""
    del stack[level - 1 :]
    while len(stack) < level - 1:
        stack.append("")  # skipped level, e.g. h1 → h3
    stack.append(title)


def heading_path(stack: list[str]) -> tuple[str, ...]:
    return tuple(h for h in stack if h)
