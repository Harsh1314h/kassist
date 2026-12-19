"""Conversational basics: greetings, thanks, goodbyes, "what can you do?", "who am I?".

Without this, every message goes through retrieval: "hello" finds no document and is
refused, which feels broken. These messages are recognised by rules (instant, free,
predictable — no model call, nothing to hallucinate) and answered with a short, fixed
reply that points back to what the assistant is for.

Only messages that are *entirely* small talk match; "hi, how many leave days do I get?"
does not, and is answered from the documents as usual. The check runs after the input
guardrails, so it cannot be used to slip anything past them.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from enum import StrEnum


class Intent(StrEnum):
    GREETING = "greeting"
    THANKS = "thanks"
    GOODBYE = "goodbye"
    WELLBEING = "wellbeing"
    CAPABILITIES = "capabilities"
    IDENTITY = "identity"


_NAME = r"(?:\s+(?:there|kassist|assistant|bot|team|all|everyone))?"
_PATTERNS: list[tuple[Intent, re.Pattern[str]]] = [
    (
        Intent.GREETING,
        re.compile(
            r"(?:hi+|hello+|hey+|hiya|howdy|greetings|namaste|namaskar|yo|"
            r"good\s+(?:morning|afternoon|evening|day))" + _NAME
        ),
    ),
    (
        Intent.THANKS,
        re.compile(
            r"(?:thanks?(?:\s+(?:a\s+lot|so\s+much|very\s+much))?|thank\s+you(?:\s+so\s+much|"
            r"\s+very\s+much)?|thx|ty|cheers|great,?\s+thanks?|ok(?:ay)?,?\s+thanks?|"
            r"much\s+appreciated|that\s+(?:helps|helped|was\s+helpful))" + _NAME
        ),
    ),
    (
        Intent.GOODBYE,
        re.compile(
            r"(?:bye+|goodbye|good\s+bye|see\s+you(?:\s+later)?|take\s+care|"
            r"good\s+night|cya)" + _NAME
        ),
    ),
    (
        Intent.WELLBEING,
        re.compile(
            r"(?:how\s+are\s+you(?:\s+doing)?(?:\s+today)?|how'?s\s+it\s+going|"
            r"how\s+do\s+you\s+do|what'?s\s+up|sup)" + _NAME
        ),
    ),
    (
        Intent.CAPABILITIES,
        re.compile(
            r"(?:help|what\s+can\s+you\s+do|what\s+do\s+you\s+do|who\s+are\s+you|"
            r"what\s+are\s+you|how\s+does\s+this\s+work|how\s+do\s+i\s+use\s+(?:this|you)|"
            r"what\s+can\s+i\s+ask(?:\s+you)?|what\s+is\s+kassist|introduce\s+yourself)"
        ),
    ),
    (
        Intent.IDENTITY,
        re.compile(
            r"(?:who\s+am\s+i|what\s+(?:can|am)\s+i\s+(?:allowed\s+to\s+)?(?:see|access|read)|"
            r"which\s+documents\s+can\s+i\s+(?:see|access|read)|what\s+are\s+my\s+(?:groups|"
            r"permissions|access\s+rights))"
        ),
    ),
]
_TRIM = re.compile(r"[\s!?.,:;~*]+")


def classify(message: str) -> Intent | None:
    """The intent of a message that is nothing but small talk, else None."""
    text = _TRIM.sub(" ", message.lower()).strip()
    if not text or len(text) > 60:
        return None
    for intent, pattern in _PATTERNS:
        if pattern.fullmatch(text):
            return intent
    return None


CAPABILITIES_TEXT = (
    "I'm kassist, an assistant for your company's documents. Ask me anything they cover — "
    "policies, travel and expenses, products and prices, contracts, projects, offices — and "
    "I'll answer with the exact source for every statement. If the documents you can access "
    "don't contain the answer, I'll say so rather than guess. Follow-up questions work too."
)


def reply(intent: Intent, *, name: str | None, groups: Sequence[str]) -> str:
    if intent is Intent.GREETING:
        return (
            "Hello! I'm kassist. Ask me a question about your company's documents — for "
            "example a policy, a product, a contract or a project — and I'll answer with "
            "the source."
        )
    if intent is Intent.THANKS:
        return "You're welcome! Is there anything else you'd like to look up?"
    if intent is Intent.GOODBYE:
        return "Goodbye! Come back any time you need something from the company documents."
    if intent is Intent.WELLBEING:
        return (
            "I'm doing well, thanks for asking! What would you like to find in the company "
            "documents?"
        )
    if intent is Intent.CAPABILITIES:
        return CAPABILITIES_TEXT
    readable = ", ".join(g for g in groups if g) or "public"
    who = f"You're signed in as **{name}**. " if name else ""
    return (
        f"{who}You can read documents shared with these groups: {readable}. "
        "Anything outside them is invisible to me when I answer you."
    )
