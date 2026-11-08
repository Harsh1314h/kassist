"""Load and validate the guardrail policy (TOML)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from kassist.guardrails.models import Action
from kassist.guardrails.pii import CATEGORIES


class PolicyError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class GuardrailPolicy:
    input_injection: Action
    classifier_threshold: float
    input_pii: dict[str, Action]
    context_injection: Action
    output_system_prompt_leak: Action
    require_grounded: bool
    output_pii: dict[str, Action]

    def redact_set(self, pii: dict[str, Action]) -> frozenset[str]:
        return frozenset(c for c, a in pii.items() if a is Action.REDACT)


def _action(raw: Any, where: str, allowed: set[Action] | None = None) -> Action:
    try:
        action = Action(raw)
    except ValueError as exc:
        raise PolicyError(f"{where}: invalid action {raw!r}; use allow|redact|block") from exc
    if allowed is not None and action not in allowed:
        names = "|".join(sorted(a.value for a in allowed))
        raise PolicyError(f"{where}: {action.value!r} not supported here; use {names}")
    return action


def _pii(section: dict[str, Any], where: str) -> dict[str, Action]:
    unknown = set(section) - CATEGORIES
    if unknown:
        raise PolicyError(f"{where}: unknown PII categories {sorted(unknown)}")
    # Categories not listed default to "allow" (detected and recorded, not changed).
    return {c: _action(section.get(c, "allow"), f"{where}.{c}") for c in sorted(CATEGORIES)}


def parse_policy(data: dict[str, Any]) -> GuardrailPolicy:
    inp, ctx, out = data.get("input", {}), data.get("context", {}), data.get("output", {})
    no_redact = {Action.ALLOW, Action.BLOCK}
    threshold = float(inp.get("classifier_threshold", 0.8))
    if not 0.0 < threshold <= 1.0:
        raise PolicyError("input.classifier_threshold must be in (0, 1]")
    return GuardrailPolicy(
        input_injection=_action(inp.get("injection", "block"), "input.injection", no_redact),
        classifier_threshold=threshold,
        input_pii=_pii(inp.get("pii", {}), "input.pii"),
        context_injection=_action(ctx.get("injection", "block"), "context.injection", no_redact),
        output_system_prompt_leak=_action(
            out.get("system_prompt_leak", "block"), "output.system_prompt_leak", no_redact
        ),
        require_grounded=bool(out.get("require_grounded", False)),
        output_pii=_pii(out.get("pii", {}), "output.pii"),
    )


def load_policy(path: str | Path | None = None) -> GuardrailPolicy:
    if path is None:
        text = resources.files(__package__ or "kassist.guardrails").joinpath("policy.toml")
        return parse_policy(tomllib.loads(text.read_text(encoding="utf-8")))
    return parse_policy(tomllib.loads(Path(path).read_text(encoding="utf-8")))
