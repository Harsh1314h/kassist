"""PII detection and redaction.

Regex alone over-matches (any 12 digits look like an Aadhaar number, any 16 like a
card). Each detector therefore pairs a pattern with a *validator* where the format
has one — Verhoeff checksum for Aadhaar, Luhn for payment cards, structural checks
for PAN — so a policy number or SKU is not redacted by accident.

Deliberately dependency-free and deterministic (see ADR-0007 for why not Presidio).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass

# ---------------------------------------------------------------------- validators

_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def verhoeff_valid(number: str) -> bool:
    checksum = 0
    for i, ch in enumerate(reversed(_digits(number))):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[i % 8][int(ch)]]
    return checksum == 0


def luhn_valid(number: str) -> bool:
    digits = [int(d) for d in _digits(number)]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return len(digits) >= 13 and total % 10 == 0


# ---------------------------------------------------------------------- detectors


@dataclass(frozen=True, slots=True)
class Detector:
    category: str
    pattern: re.Pattern[str]
    placeholder: str
    validate: Callable[[str], bool] | None = None


DETECTORS: tuple[Detector, ...] = (
    Detector(
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL]",
    ),
    Detector(
        "card",
        re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
        "[CARD]",
        luhn_valid,
    ),
    Detector(
        "aadhaar",  # 12 digits, first digit 2-9, optional spaces/hyphens in 4-4-4
        re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b"),
        "[AADHAAR]",
        verhoeff_valid,
    ),
    Detector(
        "pan",  # AAAAA9999A, 4th letter = holder type
        re.compile(r"\b[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z]\b"),
        "[PAN]",
    ),
    Detector(
        "ifsc",
        re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
        "[IFSC]",
    ),
    Detector(
        "phone",  # Indian mobile, optional +91 / 0 prefix
        re.compile(r"(?<![\w+])(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}\b"),
        "[PHONE]",
    ),
)


@dataclass(frozen=True, slots=True)
class PIIScan:
    text: str  # with redactions applied for categories whose action is "redact"
    counts: Mapping[str, int]  # category -> occurrences (all detected categories)


def scan(text: str, redact: frozenset[str] | set[str] = frozenset()) -> PIIScan:
    """Detect PII; replace categories in `redact` with placeholders.

    Detectors run in order (cards before Aadhaar/phone) and later detectors skip
    spans already replaced, so one number is never counted twice.
    """
    counts: Counter[str] = Counter()
    for detector in DETECTORS:

        def _sub(match: re.Match[str], d: Detector = detector) -> str:
            value = match.group(0)
            if d.validate is not None and not d.validate(value):
                return value
            counts[d.category] += 1
            return d.placeholder if d.category in redact else value

        text = detector.pattern.sub(_sub, text)
    return PIIScan(text=text, counts=dict(counts))


CATEGORIES: frozenset[str] = frozenset(d.category for d in DETECTORS)
