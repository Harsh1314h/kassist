"""LLM-as-judge: correctness vs. a reference, faithfulness vs. the cited sources.

Complements the deterministic metrics: fact recall checks *that* the key facts appear,
the judge checks the answer does not *also* say something wrong or unsupported —
the entailment question the lexical grounding verifier cannot answer (ADR-0006).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from kassist.core.logging import get_logger
from kassist.generation.llm import CompletionRequest, LLMClient, LLMError
from kassist.generation.prompts import load_prompt

log = get_logger(__name__)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_ALLOWED = {0.0, 0.5, 1.0}


@dataclass(frozen=True, slots=True)
class JudgeScore:
    correctness: float
    faithfulness: float
    reason: str


def parse_judgement(text: str) -> JudgeScore | None:
    match = _JSON_OBJECT.search(text)
    if match is None:
        return None
    try:
        data = json.loads(match.group(0))
        correctness = float(data["correctness"])
        faithfulness = float(data["faithfulness"])
    except (ValueError, KeyError, TypeError):
        return None
    if correctness not in _ALLOWED or faithfulness not in _ALLOWED:
        return None
    return JudgeScore(correctness, faithfulness, str(data.get("reason", ""))[:300])


class LLMJudge:
    def __init__(self, client: LLMClient, prompt: str = "judge_v1") -> None:
        self._client = client
        self._prompt = load_prompt(prompt)

    @property
    def model(self) -> str:
        return self._client.model

    async def judge(
        self, *, question: str, reference: str, answer: str, sources: str
    ) -> JudgeScore | None:
        system, user = self._prompt.render(
            question=question, reference=reference, answer=answer, sources=sources or "(none)"
        )
        try:
            response = await self._client.complete(
                CompletionRequest(messages=(system, user), temperature=0.0, max_tokens=1024)
            )
        except LLMError as exc:
            log.warning("eval.judge_failed", error=type(exc).__name__)
            return None
        score = parse_judgement(response.text)
        if score is None:
            log.warning("eval.judge_unparseable", preview=response.text[:120])
        return score
