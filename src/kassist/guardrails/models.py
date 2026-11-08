from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Action(StrEnum):
    ALLOW = "allow"  # detect and record only
    REDACT = "redact"  # replace with a placeholder, continue
    BLOCK = "block"  # stop the request


class Stage(StrEnum):
    INPUT = "input"
    CONTEXT = "context"
    OUTPUT = "output"


@dataclass(frozen=True, slots=True)
class Finding:
    """One guardrail hit. Never carries the matched sensitive text itself."""

    code: str  # e.g. "pii.aadhaar", "injection.heuristic", "output.system_prompt_leak"
    stage: Stage
    action: Action
    detail: str = ""  # safe to log: pattern name, score — never the raw value
    count: int = 1


@dataclass(frozen=True, slots=True)
class GuardResult:
    text: str  # possibly redacted
    findings: list[Finding] = field(default_factory=list)

    @property
    def blocked(self) -> Finding | None:
        return next((f for f in self.findings if f.action is Action.BLOCK), None)

    @property
    def codes(self) -> list[str]:
        return [f.code for f in self.findings]
