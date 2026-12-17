"""The three guard points around the RAG pipeline.

    question ─▶ check_input   (injection: patterns + classifier; PII: redact/block)
    chunks   ─▶ filter_context (drop chunks carrying instructions aimed at the model)
    answer   ─▶ check_output  (system-prompt leak; PII; optional strict grounding)

Every hit becomes a `Finding` with a stable code (`pii.aadhaar`, `injection.classifier`,
...) that is logged and returned to the client — never the sensitive value itself.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from kassist.core.logging import get_logger
from kassist.guardrails import pii
from kassist.guardrails.injection import InjectionClassifier, heuristic_matches
from kassist.guardrails.models import Action, Finding, GuardResult, Stage
from kassist.guardrails.policy import GuardrailPolicy
from kassist.retrieval.models import RetrievedChunk

log = get_logger(__name__)

_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


def _prompt_fingerprints(system_prompt: str, min_len: int = 40) -> list[str]:
    """Distinctive lines of the system prompt; seeing one in an answer = leak."""
    lines = (_norm(re.sub(r"^\s*\d+\.\s*", "", line)) for line in system_prompt.splitlines())
    return [line[:80] for line in lines if len(line) >= min_len]


@dataclass(frozen=True, slots=True)
class ContextResult:
    chunks: list[RetrievedChunk]
    findings: list[Finding]


class Guardrails:
    def __init__(
        self,
        policy: GuardrailPolicy,
        *,
        classifier: InjectionClassifier | None = None,
        system_prompt: str = "",
    ) -> None:
        self.policy = policy
        self._classifier = classifier
        self._fingerprints = _prompt_fingerprints(system_prompt)
        self._input_redact = policy.redact_set(policy.input_pii)
        self._output_redact = policy.redact_set(policy.output_pii)

    @property
    def has_classifier(self) -> bool:
        return self._classifier is not None

    # ------------------------------------------------------------------ input

    async def check_input(self, question: str, history: Sequence[str] = ()) -> GuardResult:
        findings: list[Finding] = []
        action = self.policy.input_injection

        # PII is detected first, so that nothing below can forward the raw value.
        scanned = pii.scan(question, self._input_redact)
        pii_findings = self._pii_findings(scanned.counts, self.policy.input_pii, Stage.INPUT)
        pii_blocked = any(f.action is Action.BLOCK for f in pii_findings)

        # Patterns on the question and on earlier user turns (a multi-turn attack can
        # plant the instruction first and trigger it later).
        hits = heuristic_matches(question) + [h for t in history for h in heuristic_matches(t)]
        if hits:
            findings.append(
                Finding("injection.heuristic", Stage.INPUT, action, ",".join(sorted(set(hits))))
            )
        elif self._classifier is not None and action is not Action.ALLOW and not pii_blocked:
            # The classifier is a third-party API. It gets the question with *every* PII
            # category masked — whatever the redact policy says — and is not called at all
            # for a request that is already blocked for sensitive data.
            score = await self._classifier.score(pii.scan(question, pii.CATEGORIES).text)
            if score is not None and score >= self.policy.classifier_threshold:
                findings.append(
                    Finding("injection.classifier", Stage.INPUT, action, f"score={score:.3f}")
                )

        findings.extend(pii_findings)
        text = scanned.text
        if any(f.action is Action.BLOCK for f in findings):
            # A blocked question is still written to the audit log for review — mask every
            # PII category, including the ones (e.g. cards) that caused the block.
            text = pii.scan(question, pii.CATEGORIES).text
        result = GuardResult(text=text, findings=findings)
        self._log(result)
        return result

    def redact_history(self, texts: Sequence[str]) -> list[str]:
        """Apply input PII redaction to earlier turns (they are sent to the LLM too)."""
        return [pii.scan(t, self._input_redact).text for t in texts]

    def check_rewritten(self, standalone_question: str) -> GuardResult:
        """Check the standalone question an LLM wrote from the conversation history.

        History is supplied by the client — the "assistant" turns too, and a hostile
        client can forge them. History never reaches the answer prompt directly: its only
        way in is this rewritten question, so this is where it is checked. Patterns only
        (no classifier call), so a follow-up costs no extra round trip.
        """
        hits = heuristic_matches(standalone_question)
        findings = (
            [
                Finding(
                    "injection.history",
                    Stage.INPUT,
                    self.policy.input_injection,
                    ",".join(sorted(set(hits))),
                )
            ]
            if hits
            else []
        )
        result = GuardResult(text=standalone_question, findings=findings)
        self._log(result)
        return result

    # ------------------------------------------------------------------ context

    def filter_context(self, chunks: Sequence[RetrievedChunk]) -> ContextResult:
        if self.policy.context_injection is Action.ALLOW:
            return ContextResult(list(chunks), [])
        kept: list[RetrievedChunk] = []
        findings: list[Finding] = []
        for chunk in chunks:
            hits = heuristic_matches(chunk.text)
            if hits:
                findings.append(
                    Finding(
                        "context.injection",
                        Stage.CONTEXT,
                        Action.BLOCK,
                        f"{chunk.source_name}#{chunk.chunk_index}:{','.join(hits)}",
                    )
                )
            else:
                kept.append(chunk)
        if findings:
            log.warning("guard.context_dropped", dropped=len(findings), kept=len(kept))
        return ContextResult(kept, findings)

    # ------------------------------------------------------------------ output

    def check_output(self, answer: str, *, grounded: bool) -> GuardResult:
        findings: list[Finding] = []
        normalised = _norm(answer)
        leaked = sum(1 for fp in self._fingerprints if fp in normalised)
        if leaked and self.policy.output_system_prompt_leak is Action.BLOCK:
            findings.append(
                Finding("output.system_prompt_leak", Stage.OUTPUT, Action.BLOCK, f"lines={leaked}")
            )
        if self.policy.require_grounded and not grounded:
            findings.append(Finding("output.ungrounded", Stage.OUTPUT, Action.BLOCK))
        scanned = pii.scan(answer, self._output_redact)
        findings.extend(self._pii_findings(scanned.counts, self.policy.output_pii, Stage.OUTPUT))
        result = GuardResult(text=scanned.text, findings=findings)
        self._log(result)
        return result

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _pii_findings(
        counts: Mapping[str, int], actions: dict[str, Action], stage: Stage
    ) -> list[Finding]:
        return [
            Finding(f"pii.{category}", stage, actions.get(category, Action.ALLOW), count=n)
            for category, n in sorted(counts.items())
        ]

    @staticmethod
    def _log(result: GuardResult) -> None:
        for f in result.findings:
            log.warning(
                "guard.finding",
                code=f.code,
                stage=f.stage.value,
                action=f.action.value,
                detail=f.detail,
                count=f.count,
            )
