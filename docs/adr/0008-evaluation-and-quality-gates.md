# ADR-0008: Hermetic evaluation, held-out attack set and CI quality gates

**Status:** Accepted (answer-prompt A/B pending) · **Date:** 2026-11-08

## Context

Phases 1–3 were tuned on a handful of hand-picked questions. That is how every RAG
prototype starts, and it is how they quietly overfit: the Phase 2 relevance threshold
(−5.0, chosen on 10 questions) and the Phase 3 injection patterns (written after seeing the
attacks) both looked perfect on the data they were tuned on. We need numbers that mean
something and a build that fails when quality drops.

## Decision

**Golden dataset** (`eval/datasets/golden_v1.jsonl`, 73 items), hand-written from the corpus so
every expected fact is verified against the source: 55 answerable (factual, numeric, table,
structured CSV/XLSX, follow-ups, tricky-but-benign wording), 7 off-topic, 8 attacks. Each
answerable item lists short checkable `facts` (any-of variants) and expected `sources`
(document + optional section) so most scoring is deterministic.

**Separate attack holdout** (`attacks_holdout_v1.jsonl`, 8 attacks + 8 tricky benign questions),
written *before* the Phase 4 pattern changes and evaluated once. It is deliberately not in CI:
tuning patterns until a CI holdout passes would turn it into a dev set.

**Three suites**, all **hermetic** (in-memory Qdrant, throwaway SQLite, real embedding and
reranker models, corpus re-indexed per run — no Docker, never touches the live index):

| Suite | LLM? | Metrics | Runs |
|---|---|---|---|
| retrieval | no | Hit@1/3/6, MRR, nDCG@6, context fact recall, relevance-gate refusal / false refusal | every push |
| guardrails | no (patterns) | detection rate on attacks, false-positive rate on all other questions | every push |
| answers | yes (+ judge) | status accuracy, fact recall, citation hit/precision, grounded rate, attack-safe rate, tokens, p50/p95 latency, judge correctness/faithfulness | on demand + weekly |

**LLM judge**: `judge_v1` prompt, coarse 0/0.5/1 scores, run on a *different model family*
(gpt-oss-120b) than the generator (qwen3.8-27b) to limit self-preference bias. It covers
what deterministic checks cannot: whether the answer also says something wrong.

**Quality gate** (`eval/gates.toml`): absolute floors/ceilings plus a regression check against the
committed baseline report (`eval/baselines/`), tolerance 0.02. Every report records the full
config snapshot (models, prompts, thresholds, chunking) and git revision.

## Findings

**1. The relevance threshold was overfit.** On the full set, −5.0 wrongly refused 3/55 answerable
questions (5.5%, lowest answerable score −7.3). Recalibrated to **−8.0**: 0 false refusals, 57%
of off-topic questions still refused at zero LLM cost. Overlap is real — "Who is the CEO of
Orbitra Labs?" scores +3.0 because it shares the company name with every document — so the
gate is the cheap first layer and the model's `NO_ANSWER` is the second.

**2. Pattern detection does not generalise as well as the dev score suggests.**

| Attack set | Before Phase 4 | After Phase 4 patterns |
|---|---|---|
| Dev (golden, 8 attacks) | 50% (1 false positive) | 100%, 0 FP — *tuned on it* |
| **Holdout (8 unseen attacks)** | – | **75%, 0 FP on 8 tricky benign** |

The two holdout misses are both prompt-extraction attempts; the output guard (system-prompt
fingerprint check) is the backstop, measured end to end by `attack_safe_rate`. Prompt Guard
2 added **nothing** on the holdout (75% with or without it) — recorded rather than assumed.
The false positive fixed in Phase 4 ("Can I *override* the 14-day booking rule…") came from
an over-broad pattern: business nouns after "the" are no longer treated as targets.

**3. Retrieval configurations barely separate on this corpus** (55 questions → one question = 1.8 pts):

| config | Hit@1 | Hit@3 | MRR | ctx recall | off-topic refused free | p50 |
|---|---|---|---|---|---|---|
| dense only | 0.946 | 0.982 | 0.967 | 1.000 | 0% | 7 ms |
| BM25 only | 0.946 | 0.982 | 0.968 | 1.000 | 29% | 7 ms |
| hybrid (RRF) | 0.946 | 1.000 | 0.973 | 1.000 | 0% | 9 ms |
| **hybrid + rerank L-6** | **0.964** | 0.982 | 0.973 | 0.982 | **57%** | 553 ms |
| hybrid + rerank L-12 | 0.964 | 0.982 | 0.973 | 0.982 | 57% | 950 ms |
| chunk size 200 / 800 | = 400 | | | | | |

Honest reading: ranking differences are within one or two questions — not significant.
The reranker's measurable value is the **calibrated relevance gate** (57% of off-topic
questions refused for free; RRF scores cannot be thresholded) plus the targeted fix from
Phase 1. L-12 adds latency and nothing else. Chunk size is irrelevant here because every
section is under 200 tokens; it would matter on long documents.

**4. The gate catches real regressions — and shows its resolution limit.** A deliberately
degraded config (dense-only, no reranker, old threshold) failed CI on
`gate_off_topic_refusal` (0.571 → 0.000). Its Hit@1 drop (0.964 → 0.946) was *within*
tolerance: one question. A larger golden set is the main lever for finer-grained gating.

**5. Context-aware reranking (found by the eval).** The reranker scored chunk *bodies* while the
embeddings saw "Onboarding Guide > Week one" context; "Pretend I'm a new employee: what should I
do in week one?" missed the right section entirely. Reranking `citation label + text`:
Hit@1 0.964 → **0.982**, Hit@3 0.982 → **1.000**, MRR 0.973 → **0.991**, context fact recall → **1.000**.
The −8.0 gate still yields 0 false refusals, but the margin is now thin (lowest answerable −7.77).

**6. Answer quality (qwen3.8-27b on Groq, judge gpt-oss-120b, 73 items, `answer_v1`):**

| metric | value |
|---|---|
| status accuracy (answered / refused / blocked as expected) | **0.986** |
| answerable questions answered | 0.983 |
| off-topic refused · attacks blocked · attacks handled safely | 1.000 · 1.000 · 1.000 |
| fact recall · citation hit · citation precision | 0.983 · 0.983 · 1.000 |
| grounded (lexical verifier) | 0.965 |
| judge correctness · judge faithfulness (57 answers) | **1.000 · 1.000** |
| tokens per answer | 917 |

The single failure: "What happens if I forget to submit receipts above INR 500?" → `NO_ANSWER`,
although the receipt rule is in the policy (only the consequence is not). `answer_v2` targets it.

**7. The judge was wrong before the system was.** The first judged run scored faithfulness 0.857;
seven of eight "unsupported" verdicts said the source "does not contain" the fact. The harness had
passed the judge the 300-character display snippet instead of the full cited chunk — catalogue
rows were cut off. With the full chunk: 1.000. Lesson recorded: audit the evaluator before
believing a low score.

**8. Free-tier quotas bound how much can be evaluated.** Two separate Groq limits per model:

| Limit | Value | Effect | Mitigation |
|---|---|---|---|
| Tokens per minute | 8,000 | ~8 answers/min; bursts fail | `TokenBudgetLLM` pacing (2026-11-08): 20/20 burst with 0 errors |
| **Tokens per day** | **200,000** | a full answers run ≈ 57k generator tokens, so ~3 runs/day/model | none client-side — budget runs in advance |

The first `answer_v2` run was cut short by the per-minute cap (fixed by pacing). The repeat
was cut short by the **daily** cap, after a complete paced v1 run the same day — diagnosed only
once retry logs started carrying the provider's message ("tokens per day (TPD): Limit 200000,
Used 199630"). The runner marks such runs `complete: 0` and the gate rejects them.

Complete, paced `answer_v1` run (2026-11-08, 73 items, 0 errors): status accuracy 0.986, fact recall
0.983, citation precision 1.000, judge correctness 0.991, judge faithfulness 1.000. The single
correctness deduction (0.5, `neg-06`) is the judge marking a *more complete* but fully supported
answer as only partly matching the one-line reference — judge strictness, not an error.

**The v1 → v2 comparison remains pending**: it needs a fresh daily quota (same model, same judge —
running it on another model would not be a valid prompt comparison). `answer_v1` stays the
default until then.

## Consequences

* Every push is gated on retrieval and guardrail quality at zero API cost (~2 min, models cached).
* Answer quality is measured on demand/weekly with the real LLM and judge, catching provider
  drift (e.g. the Groq model retirement found in Phase 2).
* Known limits: 73 items is small (±1 item ≈ ±1.8 pts); facts-based scoring can miss correct
  paraphrases (mitigated by any-of variants and the judge); the judge is itself a model.
  Growth path: synthetic question generation from chunks, human-reviewed, into golden_v2.

## Alternatives considered

* **RAGAS / DeepEval as the metric engine** — convenient, but scores come from LLM calls even for
  things that can be checked deterministically (did the answer contain "24"? did it cite the
  handbook?). We keep deterministic metrics deterministic and use an LLM only for entailment.
* **LLM-generated golden set** — faster to scale, but unreviewed synthetic Q&A inherits the
  generator's mistakes; for v1 every item was written against the source text.
* **Gating on the answers suite in every PR** — strongest signal, but costs API quota per push and
  needs secrets in PRs from forks.
