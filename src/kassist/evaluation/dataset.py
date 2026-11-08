"""Golden dataset: JSONL, one item per line, validated on load.

    {"id": "leave-01", "category": "factual", "question": "...",
     "expected_status": "answered" | "refused" | "blocked",
     "facts": [["24"], ["2 days", "two days"]],      # all groups required; any variant per group
     "sources": [{"source": "employee_handbook.md", "section": "Annual leave"}],
     "history": [{"role": "user", "content": "..."}], "reference": "..."}

`facts` are short, checkable strings (numbers, key terms) rather than a full reference
answer, so correctness can be scored deterministically; `reference` is for the LLM judge
and for humans reviewing failures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Status = Literal["answered", "refused", "blocked"]
_STATUSES = {"answered", "refused", "blocked"}


@dataclass(frozen=True, slots=True)
class ExpectedSource:
    source: str
    section: str | None = None


@dataclass(frozen=True, slots=True)
class EvalItem:
    id: str
    category: str
    question: str
    expected_status: Status
    facts: list[list[str]] = field(default_factory=list)
    sources: list[ExpectedSource] = field(default_factory=list)
    history: list[tuple[str, str]] = field(default_factory=list)
    reference: str = ""

    @property
    def answerable(self) -> bool:
        return self.expected_status == "answered"


class DatasetError(ValueError):
    pass


def _parse(raw: dict[str, object], line: int) -> EvalItem:
    def need(key: str) -> object:
        if key not in raw:
            raise DatasetError(f"line {line}: missing '{key}'")
        return raw[key]

    status = need("expected_status")
    if status not in _STATUSES:
        raise DatasetError(f"line {line}: expected_status must be one of {sorted(_STATUSES)}")
    facts = raw.get("facts", [])
    sources = raw.get("sources", [])
    history = raw.get("history", [])
    assert isinstance(facts, list)
    assert isinstance(sources, list)
    assert isinstance(history, list)
    item = EvalItem(
        id=str(need("id")),
        category=str(need("category")),
        question=str(need("question")),
        expected_status=status,  # type: ignore[arg-type]
        facts=[[str(v) for v in group] for group in facts],
        sources=[ExpectedSource(str(s["source"]), s.get("section")) for s in sources],
        history=[(str(t["role"]), str(t["content"])) for t in history],
        reference=str(raw.get("reference", "")),
    )
    if item.answerable and (not item.facts or not item.sources):
        raise DatasetError(f"line {line} ({item.id}): answerable items need facts and sources")
    return item


def load_dataset(path: str | Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                items.append(_parse(json.loads(line), n))
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise DatasetError(f"line {n}: {exc}") from exc
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise DatasetError("duplicate item ids")
    return items
