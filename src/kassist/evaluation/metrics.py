"""Pure metric functions — no I/O, no models, fully unit-tested.

Retrieval (binary relevance: a chunk is relevant if it comes from an expected source
and, when given, an expected section):
  * Hit@k  — a relevant chunk is in the top k
  * MRR    — 1 / rank of the first relevant chunk
  * nDCG@k — rank-discounted gain, normalised by the ideal ordering
  * context fact recall — share of expected facts present in the retrieved text
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from kassist.evaluation.dataset import ExpectedSource
from kassist.generation.citations import normalise

_SPACE = re.compile(r"\s+")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def normalise_text(text: str) -> str:
    """Lowercase, unify typography, '15,000' → '15000', collapse whitespace."""
    text = normalise(text).lower().replace(chr(0x2019), "'")  # curly apostrophe
    text = _THOUSANDS.sub("", text)
    return _SPACE.sub(" ", text)


def fact_present(group: Sequence[str], text: str) -> bool:
    haystack = normalise_text(text)
    return any(normalise_text(variant) in haystack for variant in group)


def fact_recall(facts: Sequence[Sequence[str]], text: str) -> float:
    if not facts:
        return 1.0
    return sum(fact_present(g, text) for g in facts) / len(facts)


def is_relevant(
    source_name: str, heading_path: Sequence[str], expected: Sequence[ExpectedSource]
) -> bool:
    path = " > ".join(heading_path).lower()
    return any(
        source_name == e.source and (e.section is None or e.section.lower() in path)
        for e in expected
    )


def first_relevant_rank(relevance: Sequence[bool]) -> int | None:
    return next((i for i, rel in enumerate(relevance, start=1) if rel), None)


def hit_at(relevance: Sequence[bool], k: int) -> float:
    return 1.0 if any(relevance[:k]) else 0.0


def reciprocal_rank(relevance: Sequence[bool]) -> float:
    rank = first_relevant_rank(relevance)
    return 1.0 / rank if rank else 0.0


def ndcg_at(relevance: Sequence[bool], k: int) -> float:
    gains = [1.0 if r else 0.0 for r in relevance[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(gains, reverse=True)
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    # No relevant chunk retrieved at all: score 0 (not undefined), it is a miss.
    return dcg / idcg if idcg else 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100); deterministic, no interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(q / 100 * len(ordered)) - 1)
    return ordered[index]
