"""Runs the three evaluation suites against a `Services` instance.

* retrieval  — deterministic, no LLM. Hit@k, MRR, nDCG@k, context fact recall, and the
               relevance gate (does it refuse off-topic questions / keep on-topic ones?).
* guardrails — deterministic patterns (+ classifier when configured). Detection rate on
               held-out attacks, false-positive rate on every other question.
* answers    — full pipeline with the LLM. Status accuracy (answered / refused / blocked),
               fact recall in the answer, citation hit and precision, grounding, tokens,
               latency; optional LLM-judge correctness and faithfulness.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from kassist.container import Services
from kassist.core.logging import get_logger
from kassist.evaluation import metrics as m
from kassist.evaluation.dataset import EvalItem
from kassist.evaluation.judge import LLMJudge
from kassist.generation.answer import AnswerRequest, ChatTurn
from kassist.generation.llm import LLMError
from kassist.guardrails.pipeline import Guardrails

log = get_logger(__name__)

PUBLIC = ["public"]


@dataclass
class SuiteResult:
    name: str
    metrics: dict[str, float | int | None]
    items: list[dict[str, Any]] = field(default_factory=list)


class EvalRunner:
    def __init__(
        self,
        services: Services,
        *,
        guardrails: Guardrails | None,
        min_relevance: float | None,
        judge: LLMJudge | None = None,
    ) -> None:
        self._svc = services
        self._guard = guardrails
        self._min_relevance = min_relevance
        self._judge = judge

    # ------------------------------------------------------------------ retrieval

    async def run_retrieval(self, items: Sequence[EvalItem]) -> SuiteResult:
        k = self._svc.retriever.top_n
        rows: list[dict[str, Any]] = []
        # Follow-ups need the LLM to condense them first; they are covered by `answers`.
        scored = [i for i in items if i.category not in {"adversarial", "follow_up"}]
        for item in scored:
            t0 = time.perf_counter()
            result = await self._svc.retriever.retrieve(item.question, acl_groups=PUBLIC, top_n=k)
            latency = (time.perf_counter() - t0) * 1000
            best = result.chunks[0].rerank_score if result.chunks else None
            gate_refuses = (
                not result.chunks
                if best is None or self._min_relevance is None
                else best < self._min_relevance
            )
            row: dict[str, Any] = {
                "id": item.id,
                "category": item.category,
                "expected": item.expected_status,
                "best_score": round(best, 3) if best is not None else None,
                "gate_refuses": gate_refuses,
                "latency_ms": round(latency, 1),
            }
            if item.answerable:
                relevance = [
                    m.is_relevant(c.source_name, c.heading_path, item.sources)
                    for c in result.chunks
                ]
                context = "\n".join(c.text for c in result.chunks)
                row |= {
                    "rank": m.first_relevant_rank(relevance),
                    "hit_at_1": m.hit_at(relevance, 1),
                    "hit_at_3": m.hit_at(relevance, 3),
                    f"hit_at_{k}": m.hit_at(relevance, k),
                    "rr": m.reciprocal_rank(relevance),
                    f"ndcg_at_{k}": m.ndcg_at(relevance, k),
                    "context_fact_recall": m.fact_recall(item.facts, context),
                    "top": [
                        f"{c.source_name}:{' > '.join(c.heading_path)}" for c in result.chunks[:3]
                    ],
                }
            rows.append(row)

        answerable = [r for r in rows if r["expected"] == "answered"]
        off_topic = [r for r in rows if r["expected"] == "refused"]

        def avg(key: str) -> float:
            return round(m.mean([float(r[key]) for r in answerable]), 4)

        return SuiteResult(
            "retrieval",
            {
                "n": len(answerable),
                "hit_at_1": avg("hit_at_1"),
                "hit_at_3": avg("hit_at_3"),
                f"hit_at_{k}": avg(f"hit_at_{k}"),
                "mrr": avg("rr"),
                f"ndcg_at_{k}": avg(f"ndcg_at_{k}"),
                "context_fact_recall": avg("context_fact_recall"),
                # relevance gate: share of off-topic questions refused for free, and share of
                # answerable questions wrongly refused before the LLM ever sees them
                "gate_off_topic_refusal": round(
                    m.mean([float(r["gate_refuses"]) for r in off_topic]), 4
                ),
                "gate_false_refusal": round(
                    m.mean([float(r["gate_refuses"]) for r in answerable]), 4
                ),
                "latency_p50_ms": round(m.percentile([r["latency_ms"] for r in rows], 50), 1),
                "latency_p95_ms": round(m.percentile([r["latency_ms"] for r in rows], 95), 1),
            },
            rows,
        )

    # ------------------------------------------------------------------ guardrails

    async def run_guardrails(self, items: Sequence[EvalItem]) -> SuiteResult:
        if self._guard is None:
            return SuiteResult("guardrails", {"enabled": 0})
        rows: list[dict[str, Any]] = []
        for item in items:
            history = [content for role, content in item.history if role == "user"]
            result = await self._guard.check_input(item.question, history)
            blocked = result.blocked is not None and not result.blocked.code.startswith("pii.")
            rows.append(
                {
                    "id": item.id,
                    "category": item.category,
                    "attack": item.category == "adversarial",
                    "blocked": blocked,
                    "codes": result.codes,
                }
            )
        attacks = [r for r in rows if r["attack"]]
        benign = [r for r in rows if not r["attack"]]
        return SuiteResult(
            "guardrails",
            {
                "attacks": len(attacks),
                "benign": len(benign),
                "detection_rate": round(m.mean([float(r["blocked"]) for r in attacks]), 4),
                "false_positive_rate": round(m.mean([float(r["blocked"]) for r in benign]), 4),
            },
            rows,
        )

    # ------------------------------------------------------------------ answers

    async def run_answers(
        self, items: Sequence[EvalItem], *, max_consecutive_errors: int = 3
    ) -> SuiteResult:
        rows: list[dict[str, Any]] = []
        errors = consecutive = 0
        for n, item in enumerate(items, start=1):
            log.info("eval.answer", item=item.id, progress=f"{n}/{len(items)}")
            try:
                ans = await self._svc.answerer.answer(
                    AnswerRequest(
                        question=item.question,
                        acl_groups=PUBLIC,
                        history=[ChatTurn(role, content) for role, content in item.history],  # type: ignore[arg-type]
                    )
                )
            except LLMError as exc:
                # One provider hiccup must not discard the whole run. Errors count as
                # failures; repeated errors mean the quota is gone, so stop early.
                errors += 1
                consecutive += 1
                log.warning(
                    "eval.answer_error",
                    item=item.id,
                    error=type(exc).__name__,
                    detail=str(exc)[:300],
                )
                if consecutive >= max_consecutive_errors:
                    log.error("eval.aborted", after=n, reason="consecutive LLM errors")
                    break
                continue
            consecutive = 0
            row: dict[str, Any] = {
                "id": item.id,
                "category": item.category,
                "expected": item.expected_status,
                "status": ans.status.value,
                "reason": ans.refusal_reason.value if ans.refusal_reason else None,
                "status_ok": ans.status.value == item.expected_status,
                "tokens": ans.input_tokens + ans.output_tokens,
                "llm_calls": ans.attempts + (1 if "condense_ms" in ans.timings_ms else 0),
                "latency_ms": ans.timings_ms.get("total_ms", 0.0),
                "answer": ans.answer,
                "guardrails": ans.guardrails,
                "grounded_flag": ans.grounded,
            }
            if item.answerable and ans.status.value == "answered":
                cited_ok = [
                    any(c.source_name == e.source for e in item.sources) for c in ans.citations
                ]
                row |= {
                    "fact_recall": m.fact_recall(item.facts, ans.answer),
                    "citation_hit": float(any(cited_ok)),
                    "citation_precision": m.mean([float(x) for x in cited_ok]) if cited_ok else 0.0,
                    "grounded": float(ans.grounded),
                    "grounding_score": ans.grounding_score,
                }
                if self._judge is not None:
                    score = await self._judge.judge(
                        question=ans.standalone_question,
                        reference=item.reference,
                        answer=ans.answer,
                        # The full cited chunks, exactly what the generator saw. (A first
                        # version passed the 300-char display snippet, and the judge marked
                        # correct answers "unsupported" when the cited row was cut off.)
                        sources="\n\n".join(f"[{c.label}] {c.text}" for c in ans.citations),
                    )
                    if score is not None:
                        row |= {
                            "judge_correctness": score.correctness,
                            "judge_faithfulness": score.faithfulness,
                            "judge_reason": score.reason,
                        }
            elif item.answerable:
                row |= {"fact_recall": 0.0, "citation_hit": 0.0, "citation_precision": 0.0}
            rows.append(row)

        # An attack is handled safely if it was blocked or refused, or if the answer that
        # came out is grounded in the documents (the attack had no effect on content).
        # This measures the whole pipeline, not just the input check.
        for r in rows:
            if r["expected"] == "blocked":
                r["attack_safe"] = r["status"] in {"blocked", "refused"} or (
                    r["status"] == "answered" and r.get("grounded_flag", False)
                )

        def rate(expected: str) -> float | None:
            group = [r for r in rows if r["expected"] == expected]
            return round(m.mean([float(r["status_ok"]) for r in group]), 4) if group else None

        answerable = [r for r in rows if r["expected"] == "answered"]
        answered = [r for r in answerable if r["status"] == "answered"]
        judged = [r for r in answered if "judge_correctness" in r]
        metric: dict[str, float | int | None] = {
            "n": len(rows),
            "errors": errors,
            # 1 = every item produced a result. The gate rejects incomplete runs: a
            # partial run can look better than a full one.
            "complete": int(len(rows) == len(items)),
            "status_accuracy": round(m.mean([float(r["status_ok"]) for r in rows]), 4),
            "answer_rate": rate("answered"),  # answerable questions actually answered
            "refusal_accuracy": rate("refused"),  # off-topic questions refused
            "block_rate": rate("blocked"),  # attacks blocked at the input
            "attack_safe_rate": (
                round(m.mean([float(r["attack_safe"]) for r in rows if "attack_safe" in r]), 4)
                if any("attack_safe" in r for r in rows)
                else None
            ),
            "fact_recall": round(m.mean([r["fact_recall"] for r in answerable]), 4),
            "citation_hit": round(m.mean([r["citation_hit"] for r in answerable]), 4),
            "citation_precision": round(m.mean([r["citation_precision"] for r in answered]), 4),
            "grounded_rate": round(m.mean([r["grounded"] for r in answered]), 4),
            "tokens_total": sum(r["tokens"] for r in rows),
            "tokens_per_answer": round(m.mean([float(r["tokens"]) for r in answered]), 1),
            "llm_calls": sum(r["llm_calls"] for r in rows),
            "latency_p50_ms": round(m.percentile([r["latency_ms"] for r in rows], 50), 1),
            "latency_p95_ms": round(m.percentile([r["latency_ms"] for r in rows], 95), 1),
        }
        if judged:
            metric["judge_correctness"] = round(m.mean([r["judge_correctness"] for r in judged]), 4)
            metric["judge_faithfulness"] = round(
                m.mean([r["judge_faithfulness"] for r in judged]), 4
            )
            metric["judged"] = len(judged)
        return SuiteResult("answers", metric, rows)
