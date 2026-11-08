# ADR-0006: Hybrid retrieval, reranking, citation grounding and refusal policy

**Status:** Accepted · **Date:** 2026-11-07

## Context

An enterprise assistant is only useful if people can trust it. The failure that destroys
trust is a fluent, confident answer that is not in the documents — a wrong leave balance,
an invented reimbursement limit. We need (a) the right passages, (b) answers that cite them,
(c) a check that the citations actually support the answer, and (d) a policy for when to
refuse — all cheap enough to run on every request.

## Decision

**Retrieval** — dense (bge-small) + sparse (BM25) search inside Qdrant, fused with Reciprocal
Rank Fusion, ACL filter applied *inside* both searches; then a cross-encoder reranker
(`ms-marco-MiniLM-L-6-v2`, 80 MB, CPU) re-orders the top 20 and we keep the top 6.

**Layered refusal**, cheapest first:

| Layer | Trigger | Cost |
|---|---|---|
| 1. Relevance gate | best reranker score < `RETRIEVAL_MIN_RELEVANCE` (−8.0; was −5.0, see below) | 0 LLM tokens |
| 2. Model escape hatch | prompt instructs exactly `NO_ANSWER` when sources don't answer | 1 call |
| 3. Grounding verifier | answer has no valid citation after one stricter retry | 2 calls |

**Grounding verifier** (deterministic, ~0 ms): every factual sentence must cite a source we sent;
every number in it must appear in the cited source; ≥50% of its content words must appear there.
Invented `[S#]` labels are stripped. Answers whose grounding score is below `GEN_MIN_GROUNDING`
(0.8) are retried once at temperature 0; if still weak they are returned with `grounded: false`
and explicit warnings rather than silently.

**Prompts** are versioned TOML files (`answer_v1`), selected by config, recorded on every answer.

**Follow-ups** are condensed into a standalone query by the LLM before retrieval (only when
there is history), so "how many days?" after a remote-work question searches for remote-work days.

## Reranker choice and performance

Measured on a 12-core laptop CPU, 20 real candidate chunks:

| Model | One batch of 32 | Length-sorted, batch 1 |
|---|---|---|
| MiniLM-L-12 | 2,460 ms | 504 ms |
| MiniLM-L-6 | 1,250 ms | **255 ms** |

Scores are identical across batching strategies; a single big batch pads every pair to the
longest chunk. L-6 and L-12 score the same on MS MARCO (MRR@10 39.01 vs 39.02), so L-6 with
length-sorted batch-1 scoring is the default (~0.6 s per query end to end in the pipeline,
down from 2.8 s in the first implementation).

> **Superseded 2026-11-08 (ADR-0008):** on the 55-question golden set, −5.0 wrongly refused
> 5.5% of answerable questions. The threshold is now −8.0 (0 false refusals). The table below
> is kept as the record of how a 10-question calibration overfit.

## Calibration (sample corpus, MiniLM-L-6, 2026-11-07)

Top reranker score per question:

| Set | n | min | max |
|---|---|---|---|
| In-scope questions | 10 | −4.42 | 7.92 |
| Off-topic questions | 6 | −11.28 | −4.20 |

Threshold −5.0 → 0/10 false refusals; 5/6 off-topic questions refused before the LLM. The
remaining one ("Orbitra's stock price", −4.20) shares vocabulary with the corpus and is left
to layer 2. The margin is thin (−4.42 vs −4.20), which is exactly why the threshold is only
the *first* layer and not the only one. Lowest in-scope scores come from table/row chunks, which this reranker (trained on
prose) scores conservatively. The threshold is re-checked in Phase 4 on the full golden set.

Reranking also fixed the one hybrid-search miss found in Phase 1: "hotel limit in Bengaluru"
ranked the office-address spreadsheet first (keyword match); after reranking the travel policy
is first.

## Live validation with a real LLM (Groq, 2026-11-07)

* **Citation styles differ by model.** gpt-oss-120b cited as `【S1】` / `【S1†L1-L3】` and used
  narrow no-break spaces inside numbers. The verifier recognised none of it, so 7/10 correct
  answers were refused as `ungrounded` — and the stricter retry could not help, because the
  fault was in our parser, not the answer. Fix: `normalise()` maps model-specific brackets and
  typography to ASCII before verification; regression tests use the exact captured strings.
  After the fix: 10/10 answered and grounded on both models tested.
* **Follow-ups lost their topic.** `condense_v1` rewrote "any money to set up my home desk?"
  (after a remote-work question) as a context-free question; reranker score −6.93 → refused.
  `condense_v2` carries the conversation's topic forward: 4/4 follow-ups answered vs 3/4, and
  topic switches are left unchanged. v1 is kept for comparison; v2 is the default.
* **Access control verified end to end**: an HR-only document is invisible to public callers
  (0 chunks in top-20 retrieval) and answered with citations for `hr`.
* **Free-tier rate limits** (HTTP 429) occurred repeatedly; backoff honouring `Retry-After`
  recovered every time with no failed requests.

## Consequences

* Off-topic traffic costs no LLM tokens; refusals carry a machine-readable reason.
* Every answer exposes `grounding_score`, `retrieval_score`, warnings, prompt version, tokens and
  per-stage timings — the raw material for Phase 4 evaluation and Phase 5 dashboards.
* The lexical verifier cannot judge entailment ("may" vs "must", negation). Phase 4 adds an
  LLM-as-judge faithfulness metric offline; an online judge can be added behind a policy flag
  for high-risk domains, at the cost of one extra call per answer.
* **Streaming is deferred to Phase 6.** Verification needs the complete answer; streaming raw
  tokens would show unverified text. The UI will stream with a "verifying" state, then attach
  citations — designed together with the app rather than bolted on here.
* `X-User-Groups` is a development stand-in for identity; Phase 6 replaces it with
  authenticated claims. It must never be exposed to untrusted clients as-is.

## Alternatives considered

* **Dense-only retrieval** — misses exact identifiers (SKUs, policy codes); hybrid costs one
  extra sparse lookup inside the same Qdrant query.
* **Weighted score fusion** — needs per-corpus tuning of incompatible score scales; RRF doesn't.
* **bge-reranker-v2-m3** — stronger and multilingual, but 2.3 GB; revisit if the corpus is not English.
* **MiniLM-L-12** — no measurable quality gain over L-6 on MS MARCO, 2× slower.
* **LLM-as-judge on every answer** — best accuracy, doubles cost and latency; kept for offline eval.
* **No refusal threshold** — the LLM would be asked about every off-topic question and
  small local models are the most likely to improvise.
