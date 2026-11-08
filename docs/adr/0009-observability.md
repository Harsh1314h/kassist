# ADR-0009: Observability — metrics, traces, audit log and the feedback loop

**Status:** Accepted · **Date:** 2026-11-08 · **Amends:** ADR-0004

## Context

A RAG service fails quietly: answers get vaguer, refusals creep up, a provider slows down,
a guardrail starts firing on a new document. Operators need to see this in aggregate
(metrics), per request (traces, logs), and over time from the users' side (feedback) — and
the feedback has to flow back into the evaluation set, or the same failure recurs.

## Decision

| Signal | Implementation | Answers |
|---|---|---|
| **Metrics** | Prometheus `/metrics` (prometheus-client), opt-in Prometheus + Grafana compose profile with a provisioned 14-panel dashboard | Is it healthy? Refusal / block / ungrounded rates, stage latency, tokens, LLM errors, guardrail hits, retrieval-score drift, spend, feedback |
| **Traces** | OpenTelemetry SDK, one trace per request: `HTTP → rag.answer → guard.input → rag.condense → rag.retrieve (embed, search, rerank) → rag.generate → chat <model> → guard.output`; LLM spans use GenAI semantic conventions | Why was *this* answer slow / refused / wrong? |
| **Logs** | structlog JSON with `request_id` and `trace_id` on every line | What happened, in order? |
| **Audit log** | `interactions` table (Postgres): redacted question, answer, status, citations, guardrail codes, model, prompt version, tokens, latency, trace id | What did the assistant tell people? |
| **Feedback** | `POST /v1/feedback` (up/down + comment, upsert) → `feedback` table → `kassist feedback export` → golden-set candidates | Where is it failing users? |

**Design rules**

* *Metrics at the edges.* HTTP middleware, the single `InstrumentedLLM` choke point and the API
  layer record metrics; the RAG domain code only emits OpenTelemetry spans (a no-op API until a
  provider is configured). Offline evaluation runs never touch production metrics.
* *Bounded cardinality.* Route **templates** (`/v1/documents/{document_id}`), guardrail codes and
  model names as labels; never ids, questions or user data.
* *Privacy by default.* Spans carry stage names, timings, scores and token counts — no question or
  answer text unless `OBS_TRACE_CONTENT=true`, and even then only the PII-redacted question. The
  audit log stores the redacted question; feedback comments are redacted; blocked attempts are
  stored with **every** PII category masked (including the card number that caused the block).
* *One id everywhere.* The OpenTelemetry trace id is in the response (`X-Trace-ID`, `trace_id`),
  every log line, the audit record and the exported feedback candidate.
* *Unknown cost is not zero.* LLM cost comes from a price table (`pricing.toml`); models without a
  price report `null`, never `0`, so a missing price cannot hide spend.
* *Feedback cannot silently become ground truth.* Exported candidates have empty `facts`/`sources`;
  the dataset loader rejects them until a reviewer fills them in from the documents.

**Exporters are configuration** (amends ADR-0004): instead of the Langfuse SDK, spans go over
standard OTLP/HTTP — to Langfuse's OTLP endpoint when `LANGFUSE_*` keys are set, to any collector
via `OBS_OTLP_ENDPOINT` (Jaeger, Tempo, an OTel Collector), or to the console. Switching backends
is an `.env` change.

## Verification (live, 2026-11-08)

API on the host with Groq, live Qdrant/Postgres, Prometheus + Grafana in compose, mixed traffic
(answers, off-topic, injection, PII, a cached repeat, feedback):

* `/metrics` counted 6 answered / 2 refused / 1 blocked; a repeated question appeared as
  `outcome="cached"` with no extra tokens. Prometheus scraped the host target (`health=up`) and
  PromQL matched; Grafana provisioned the dashboard and datasource and returned
  `sum(kassist_llm_tokens_total) = 4557` through its query API.
* One trace id joined the access log, `guard.finding` and `answer.blocked` log lines and the audit row.
* No raw email, phone or card number in `interactions` or `feedback` (verified with SQL).
* `kassist feedback export` produced a review-gated candidate from a thumbs-down.

**Found and fixed during verification** (regression tests added):

1. **Metric cardinality bug:** the route lookup matched FastAPI's internal included-router wrapper,
   so metrics were labelled with raw paths (`/v1/documents/abc`). The route is now read from the
   scope after routing. A test asserts ids never appear in `/metrics`.
2. **Blocked attempts audited with an empty question** — the most important rows for a security
   review. Now stored, fully PII-masked.
3. **Cache hits reported the original token count** on the answer (the Prometheus counter was
   already right). Cached answers now report 0 tokens.

**Not verified live:** the Langfuse export (no Langfuse keys in this environment). The OTLP
exporter path is the same one used for any collector; the Langfuse-specific part is the endpoint
URL and Basic-auth header.

## Consequences

* An operator can go from a Grafana spike → a trace id in the logs → the audit row → the user's
  feedback without guessing, and production failures become reviewed evaluation cases.
* Cost: one `/metrics` scrape every 15 s; span creation is in-process; the audit write is one
  INSERT per answer (best effort — an audit outage is counted on the dashboard, not raised to users).
* Retention policy for `interactions` is not implemented yet (needs a decision on how long answers
  may be kept); it belongs with authentication in Phase 6.

## Alternatives considered

* **Langfuse SDK / LangSmith** — richer LLM-specific UIs, but vendor-coupled instrumentation;
  OTLP keeps the code backend-agnostic and still feeds Langfuse.
* **OpenTelemetry auto-instrumentation for FastAPI/httpx** — less code, but generic spans without
  RAG stages and more dependencies; manual spans name the stages that matter.
* **Metrics via OpenTelemetry (OTLP) instead of Prometheus** — workable, but the Prometheus pull
  model is the common denominator in enterprises and needs no collector for a single service.
* **Storing full prompts/contexts for every request** — maximal debuggability, but it copies
  document content and user text into a second store with weaker access control.
