"""Citation parsing and grounding verification.

After generation we check the answer *against the sources it cites*, sentence by sentence:

1. **Citation validity** — every `[S#]` must refer to a source we actually sent. Invented
   labels are removed and counted.
2. **Coverage** — every factual sentence must carry at least one citation.
3. **Support** (lexical, deterministic, ~0 ms):
   * every number in the sentence (amounts, days, dates, percentages) must appear in the
     cited sources — the most common and most harmful hallucination in policy Q&A;
   * at least half of the sentence's content words must appear in the cited sources.

This is a deliberately cheap first line of defence. It cannot judge entailment
("may" vs "must"); Phase 4 adds an LLM-as-judge faithfulness metric offline, and a
stricter online judge can be enabled per policy (see ADR-0006).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

_CITATION = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S?\d+)*)\s*\]", re.IGNORECASE)
_LABEL = re.compile(r"S?(\d+)", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_WORD = re.compile(r"[a-z][a-z'\-]+|\d[\d,.:/]*\d|\d")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_NO_ANSWER = re.compile(r"\bNO_ANSWER\b")

# Models write citations and typography in their own house style; normalise before
# checking. Found live: gpt-oss emits lenticular-bracket citations (U+3010/U+3011),
# dagger line references (U+2020), narrow no-break spaces inside numbers (U+202F) and
# non-breaking hyphens (U+2011). Code points, not glyphs, keep the table unambiguous.
_TYPOGRAPHY = str.maketrans(
    {
        0x3010: "[",  # U+3010 left black lenticular bracket
        0x3011: "]",  # U+3011 right black lenticular bracket
        0xFF3B: "[",  # U+FF3B fullwidth left square bracket
        0xFF3D: "]",  # U+FF3D fullwidth right square bracket
        0x3014: "[",  # U+3014 left tortoise shell bracket
        0x3015: "]",  # U+3015 right tortoise shell bracket
        0x00A0: " ",  # U+00A0 no-break space
        0x2007: " ",  # U+2007 figure space
        0x2009: " ",  # U+2009 thin space
        0x202F: " ",  # U+202F narrow no-break space
        0x2010: "-",  # U+2010 hyphen
        0x2011: "-",  # U+2011 non-breaking hyphen
        0x2012: "-",  # U+2012 figure dash
        0x2013: "-",  # U+2013 en dash
    }
)
_LINE_REFERENCE = re.compile(re.escape(chr(0x2020)) + r"[^\[\],;]*")  # dagger line refs: [S1+L1-L3]


def normalise(text: str) -> str:
    """Map model-specific citation brackets and typography to plain ASCII forms."""
    return _LINE_REFERENCE.sub("", text.translate(_TYPOGRAPHY))


# Sentences that talk *about* coverage rather than stating a fact need no citation.
_META = re.compile(
    r"\b(not (?:covered|mentioned|specified|stated|included|available)|"
    r"(?:do|does|did) not (?:cover|mention|specify|say|state|include|contain)|"
    r"no information|not (?:in|part of) the (?:provided )?(?:sources|documents))\b",
    re.IGNORECASE,
)

_STOPWORD_TEXT = """
    a an and are as at be been but by can could did do does for from had has have how if in
    into is it its may might more most must no not of on or our per shall should so such than
    that the their them then there these they this those to under up upon was we were what when
    where which while who whom why will with within without would you your yes also any all each
    other only same some very just about after before between both during over"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def _stem(word: str) -> str:
    """Crude but stable normalisation: 'employees'/'employee' → 'employ'."""
    return word[:6] if len(word) > 6 else word


def _content_words(text: str) -> set[str]:
    words = set()
    for raw in _WORD.findall(text.lower()):
        if raw[0].isdigit() or raw in _STOPWORDS or len(raw) < 3:
            continue
        words.add(_stem(raw))
    return words


def _numbers(text: str) -> set[str]:
    # "INR 9,000" and "9000" are the same number; "2." at sentence end is "2".
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


@dataclass(frozen=True, slots=True)
class SentenceCheck:
    text: str
    labels: tuple[str, ...]
    factual: bool
    supported: bool
    support: float  # share of content words found in cited sources
    missing_numbers: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CitationReport:
    answer: str  # answer text with invalid citation markers removed
    cited: tuple[str, ...]  # valid labels in order of first use
    invalid: tuple[str, ...]  # labels the model invented
    sentences: tuple[SentenceCheck, ...] = field(default=())

    @property
    def factual_sentences(self) -> list[SentenceCheck]:
        return [s for s in self.sentences if s.factual]

    @property
    def uncited(self) -> int:
        return sum(1 for s in self.factual_sentences if not s.labels)

    @property
    def grounding_score(self) -> float:
        """Share of factual sentences that are cited AND supported (1.0 if none)."""
        factual = self.factual_sentences
        if not factual:
            return 1.0
        return sum(1 for s in factual if s.supported) / len(factual)


def is_refusal(answer: str) -> bool:
    """The model used the NO_ANSWER escape hatch and said nothing else of substance."""
    answer = normalise(answer)
    if not _NO_ANSWER.search(answer):
        return False
    remainder = _CITATION.sub("", _NO_ANSWER.sub("", answer)).strip(" .\n")
    return len(remainder) < 20


def _normalise_labels(group: str) -> list[str]:
    return [f"S{m.group(1)}" for m in _LABEL.finditer(group)]


def verify(answer: str, sources: Mapping[str, str]) -> CitationReport:
    """Check `answer` against `sources` ({"S1": chunk text, ...})."""
    invalid: list[str] = []

    def _clean(match: re.Match[str]) -> str:
        labels = _normalise_labels(match.group(1))
        valid = [label for label in labels if label in sources]
        invalid.extend(label for label in labels if label not in sources)
        return "".join(f"[{label}]" for label in valid)

    cleaned = _CITATION.sub(_clean, normalise(answer))
    cited: list[str] = []
    checks: list[SentenceCheck] = []
    source_words = {k: _content_words(v) for k, v in sources.items()}
    source_numbers = {k: _numbers(v) for k, v in sources.items()}

    for raw in _SENTENCE_SPLIT.split(cleaned):
        sentence = _BULLET.sub("", raw).strip()
        if not sentence:
            continue
        labels = tuple(dict.fromkeys(_normalise_labels(" ".join(_CITATION.findall(sentence)))))
        for label in labels:
            if label not in cited:
                cited.append(label)
        body = _CITATION.sub("", sentence).strip()
        words, numbers = _content_words(body), _numbers(body)
        factual = bool(numbers) or len(words) >= 3
        if _META.search(body) or body.endswith(":"):
            factual = False  # "X is not covered by the documents." / list lead-in
        if not factual:
            checks.append(SentenceCheck(body, labels, False, True, 1.0))
            continue

        cited_words = set().union(*(source_words[label] for label in labels)) if labels else set()
        cited_nums = set().union(*(source_numbers[label] for label in labels)) if labels else set()
        support = len(words & cited_words) / len(words) if words else 1.0
        missing = tuple(sorted(numbers - cited_nums))
        supported = bool(labels) and not missing and support >= 0.5
        checks.append(SentenceCheck(body, labels, True, supported, round(support, 3), missing))

    return CitationReport(
        answer=cleaned.strip(),
        cited=tuple(cited),
        invalid=tuple(dict.fromkeys(invalid)),
        sentences=tuple(checks),
    )


def snippet(text: str, max_chars: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[: max_chars - 1].rsplit(" ", 1)[0] + "…"


__all__: Sequence[str] = ["CitationReport", "SentenceCheck", "is_refusal", "snippet", "verify"]
