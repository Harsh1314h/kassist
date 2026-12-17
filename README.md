# kassist — Enterprise GenAI Knowledge Assistant

A production-shaped **Retrieval-Augmented Generation** service: ingests structured and
unstructured documents, answers questions **grounded in citations**, refuses when the
knowledge base has no answer, and is **evaluated in CI**, **guard-railed** and **observable**.

> Status: **Phase 0 — foundations** ✅  ·  **Phase 1 — ingestion** ✅  ·  **Phase 2 — RAG** ✅  ·  **Phase 3 — guardrails** ✅  ·  **Phase 4 — evaluation** ✅  ·  **Phase 5 — observability** ✅  ·  **Phase 6 — app & auth** ✅

## Architecture

```
  Files ──▶ Parser ──▶ Chunker ──▶ Embedder ──▶ Qdrant (dense + sparse)    Postgres (registry, jobs, feedback)

  User ─▶ UI ─▶ FastAPI ─▶ Input guardrails ─▶ Query rewrite ─▶ Hybrid retrieve ─▶ RRF ─▶ Rerank
                    ▲                                                                        │
                    └── SSE ◀── Output guardrails + citation verifier ◀── LLM ◀── Context packer

  Cross-cutting: structlog · OpenTelemetry · Langfuse · Prometheus      Offline: eval harness ─▶ CI gate
```

## Quick start

Prerequisites: Python 3.12 via [uv](https://docs.astral.sh/uv/), Docker Desktop,
and [Ollama](https://ollama.com/download) for free local inference.

```bash
cp .env.example .env            # then edit if you want Groq / Gemini
uv sync                         # creates .venv with all dependencies
ollama pull qwen2.5:3b          # ~2 GB, fits a 4 GB GPU
docker compose up -d qdrant postgres
uv run kassist llm-check "Say hello in five words."
uv run kassist ingest data/samples   # index the demo corpus (downloads ~90 MB of models once)
uv run uvicorn kassist.api.main:app_factory --factory --reload
```

Open <http://localhost:8000/docs> for the interactive API.

## Run the whole thing

```bash
cp .env.example .env                 # set LLM_PROVIDER/GROQ_API_KEY (or use Ollama)
docker compose up -d --build         # qdrant, postgres, api :8000, ui :8501
docker compose exec api kassist ingest /app/data/samples   # or upload in the UI (admin)
docker compose exec api kassist keys create --name "Admin" --admin
docker compose exec api kassist keys create --name "Asha" --groups hr,all-staff
```

Open <http://localhost:8501>, paste a key, ask a question. API docs: <http://localhost:8000/docs>.

| Endpoint | Who | Purpose |
|---|---|---|
| `POST /v1/chat` | user | grounded answer with citations |
| `POST /v1/chat/stream` | user | same, as server-sent events: `stage`… then `answer` |
| `POST /v1/search` | user | retrieval only (ranked chunks) |
| `POST /v1/feedback` | user | thumbs up/down on an answer |
| `GET /v1/me` | user | who am I, which groups |
| `/v1/documents` | admin | upload / list / delete |
| `/health/*`, `/metrics` | ops | probes, Prometheus |

Every request needs `Authorization: Bearer ksk_…`; the key's groups decide which documents
retrieval can see (`AUTH_MODE=dev` restores header-based groups for local work and is refused
when `APP_ENV=prod`). Limits: 30 requests/min per key. Design: [ADR-0010](docs/adr/0010-auth-ui-and-deployment.md).

**Exposure:** Docker Compose publishes every port on `127.0.0.1` only. `KASSIST_BIND=0.0.0.0`
opens the API and UI to your network for a demo (plain HTTP — keys travel unencrypted); the
databases and dashboards stay on localhost. Uploads are bounded in size *and* in what they
unpack or parse into (zip bombs, page/row/chunk counts). What was hardened, and what is
still open: [ADR-0011](docs/adr/0011-security-hardening.md).

**Production checklist:** `APP_ENV=prod` (also turns `/docs` off) · `AUTH_MODE=api_key` · real
`POSTGRES_PASSWORD` / `POSTGRES_DSN` · `QDRANT_API_KEY` set on Qdrant and the API ·
TLS in front of the API and UI · `LOG_JSON=true` · `LLM_TOKENS_PER_MINUTE` set below the provider
quota · `kassist retention purge` on a schedule · `GRAFANA_ADMIN_PASSWORD` set and anonymous
access off · rate limiting and body-size limits at the gateway when running several replicas.

## Ingestion — the knowledge repository

```
bytes ─▶ loader ─▶ ParsedDocument(blocks with page / heading path / row)
      ─▶ structure-aware chunker ─▶ dense (bge-small) + sparse (BM25) vectors
      ─▶ Qdrant point per chunk (payload: text, citation location, ACL groups)
      ─▶ Postgres registry row (content hash, status, chunk count, ACL)
```

| Format | Structure preserved for citations |
|---|---|
| PDF | page numbers (`pp. 3-4`) |
| DOCX / HTML / Markdown | section heading path (`Handbook > Leave policy > Sick leave`), tables |
| CSV / XLSX | row ranges (`rows 21-40`), sheet name; each row serialised as `Column: value` |

* **Incremental**: identical re-uploads are skipped by SHA-256; changed files are re-indexed
  in place (deterministic chunk ids) and stale chunks removed — no duplicates, no downtime.
* **Access control ready**: every chunk carries `acl_groups`; Phase 2 filters retrieval by them.
* **Async API**: `POST /v1/documents` returns `202` + a status URL; work runs in the background.

| Endpoint | Purpose |
|---|---|
| `POST /v1/documents` | upload (multipart `file`, optional `acl_groups=hr,managers`) |
| `GET /v1/documents?status=indexed` | list / filter / paginate |
| `GET /v1/documents/{id}` | status, chunk count, error, hash |
| `DELETE /v1/documents/{id}` | remove from registry and index |

Demo corpus: [`data/samples/`](data/samples/) — a fictional company's handbook (MD), security
policy (HTML), travel policy (PDF), onboarding guide (DOCX), product catalogue (CSV) and
offices/holidays (XLSX). Binary files are regenerated by `scripts/build_sample_corpus.py`.

Developer commands (`make help` on Linux/macOS/Git Bash):

| Task | Command |
|---|---|
| Lint + format check | `uv run ruff check . && uv run ruff format --check .` |
| Type check | `uv run mypy` |
| Unit tests + coverage | `uv run pytest --cov` |
| Effective config (secrets masked) | `uv run kassist config` |

## Asking questions — the RAG pipeline

```
question (+history) ─▶ condense follow-up            [LLM, only if history]
  ─▶ dense ∥ BM25 search, ACL-filtered, RRF fusion   (Qdrant, one query)
  ─▶ cross-encoder rerank top 20 → keep 6            (local, CPU)
  ─▶ relevance gate ── nothing relevant ─▶ refuse    [0 tokens]
  ─▶ numbered sources [S1..Sn] within token budget
  ─▶ grounded prompt (versioned)                     [LLM]
  ─▶ NO_ANSWER ─▶ refuse
  ─▶ verify citations: labels exist, numbers match, words overlap
       weak ─▶ one stricter retry ─▶ still uncited ─▶ refuse
  ─▶ answer + citations + grounding report
```

```bash
curl -s localhost:8000/v1/chat -H "Content-Type: application/json"   -d '{"question": "What is the hotel limit per night in Bengaluru?"}'
```

```jsonc
{
  "answer": "The nightly hotel limit in Tier 1 cities, including Bengaluru, is INR 9,000 including taxes [S1].",
  "status": "answered",            // or "refused" + refusal_reason
  "citations": [{ "label": "S1", "source_name": "travel_expense_policy.pdf",
                  "location": "pp. 1-2", "snippet": "…", "relevance": 6.1 }],
  "grounded": true, "grounding_score": 1.0, "retrieval_score": 6.1,
  "warnings": [], "prompt_version": "answer_v1",
  "usage": { "input_tokens": 912, "output_tokens": 31, "llm_calls": 1 },
  "timings_ms": { "embed_ms": 9, "search_ms": 6, "rerank_ms": 48, "generate_ms": 820, "total_ms": 890 }
}
```
_(illustrative shape; see `/docs` for the schema)_

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat` | grounded answer; body `{question, history?, document_ids?}` |
| `POST /v1/search` | retrieval only (no LLM) — ranked chunks with fused and rerank scores |

Access: `X-User-Groups: hr,managers` header (development stand-in for auth; `public` implied).

Refusal reasons: `no_relevant_documents` (relevance gate, no LLM call), `model_declined`
(model answered `NO_ANSWER`), `ungrounded` (no valid citation after retry). Design and the
threshold calibration are in [ADR-0006](docs/adr/0006-grounding-and-refusal.md).

## Guardrails

```
question ─▶ PII detect ─▶ injection patterns ─▶ Prompt Guard 2 (PII-masked text) ─┐
                                                                                 ▼
   follow-up ─▶ rewritten question re-checked (history is client-supplied)
                                                                                 ▼
      retrieved chunks ─▶ drop chunks carrying instructions (indirect injection)
                                                                                 ▼
answer ─▶ system-prompt leak check ─▶ PII redaction ─▶ (optional) strict grounding
```

| Stage | Check | Default |
|---|---|---|
| Input | email, phone, Aadhaar (Verhoeff), PAN, IFSC | redact before LLM/logs |
| Input | payment card (Luhn) | block |
| Input | injection patterns, after Unicode normalisation (zero-width, fullwidth, look-alike letters) | block |
| Input | Llama Prompt Guard 2 (Groq, ~130 ms, 0 tokens) — sees the question with all PII masked | block |
| Input | question rewritten from conversation history (forged turns) | block |
| Context | instructions embedded in documents | drop chunk |
| Output | system prompt echoed | block |
| Output | Aadhaar, PAN, card | redact |

Policy lives in [`src/kassist/guardrails/policy.toml`](src/kassist/guardrails/policy.toml) —
security owns it, `GUARD_POLICY_FILE` swaps it, no code change. Responses carry a
`guardrails` list (e.g. `["pii.email"]`) and `status: "blocked"` with a `refusal_reason`
(`prompt_injection`, `sensitive_data`, `unsafe_output`). Rationale and measurements:
[ADR-0007](docs/adr/0007-guardrails.md).

## Observability

```bash
docker compose --profile observability up -d     # Prometheus :9090 + Grafana :3000 (dashboard provisioned)
uv run uvicorn kassist.api.main:app_factory --factory --port 8000
```

| Signal | Where |
|---|---|
| Metrics | `GET /metrics` → Prometheus → Grafana dashboard *kassist — Knowledge Assistant* (14 panels: traffic, stage latency, outcomes, refusal/ungrounded share, retrieval-score drift, tokens, LLM errors, spend, guardrail hits, feedback) |
| Traces | OpenTelemetry, one trace per request across every RAG stage; exported to Langfuse (`LANGFUSE_*`), any OTLP collector (`OBS_OTLP_ENDPOINT`) or the console |
| Logs | JSON (`LOG_JSON=true`) with `request_id` and `trace_id` on every line |
| Audit | `interactions` table: redacted question, answer, citations, guardrail codes, model, tokens, latency, trace id |
| Feedback | `POST /v1/feedback {interaction_id, rating: up/down, comment}` → `kassist feedback export` → golden-set candidates (review required) |

Every `/v1/chat` response carries `trace_id` (also `X-Trace-ID`) and `interaction_id`, so a
thumbs-down leads straight to the trace, the logs and the audit row. Privacy defaults: no question
or answer text in spans, PII redacted in the audit log and feedback, cost `null` (not 0) for
unpriced models. Design and live verification: [ADR-0009](docs/adr/0009-observability.md).

## Cost strategy — how this runs for $0

Only **generation** and **LLM-as-judge evaluation** use an LLM. Parsing, embeddings,
vector search, reranking and PII detection all run locally.

| Mode | `LLM_PROVIDER` | Cost | Use for |
|---|---|---|---|
| Local | `ollama` | free, unlimited | day-to-day development |
| Hosted free tier | `groq` / `gemini` | free, rate-limited | demos, faster/larger models |
| Paid | `anthropic` | per token | final evaluation runs, production |

Free-tier rate limits are absorbed by the LLM layer, not by callers:

* **Retry with exponential backoff + jitter**, honouring `Retry-After` on HTTP 429.
* **Fallback chain** — e.g. `LLM_PROVIDER=groq`, `LLM_FALLBACK_PROVIDERS=gemini,ollama`.
* **Response cache** — identical prompts never cost twice (big win for eval runs).

Scaling levers (planned): semantic cache, small/large model routing, reranker-driven
context trimming, provider prompt caching, batch APIs for offline jobs, per-tenant
budgets, and self-hosted vLLM past the volume break-even point.

## Project layout

```
src/kassist/
  api/          FastAPI app, routers, middleware
  core/         typed settings, structured logging
  generation/   llm/ (provider stack), prompts/ (versioned TOML), context, citations, answer
  retrieval/    hybrid retriever, cross-encoder reranker
  container.py  composition root shared by API and CLI
  ingestion/    loaders/, chunking, service (submit → process)
  knowledge/    embeddings, Qdrant chunk store, Postgres document registry
  guardrails/   PII, injection detection, policy.toml, input/context/output guards
  evaluation/   dataset, metrics, LLM judge, runner, reports, gates, hermetic harness
  observability/ Prometheus metrics, OpenTelemetry tracing, pricing, audit log + feedback
  auth/         API keys, principals, roles, rate limiting, keys/retention CLI
ui/             Streamlit app (thin HTTP client) + its own Dockerfile
deploy/observability/  Prometheus config, Grafana provisioning + dashboard (generated)
docs/adr/       architecture decision records
tests/          unit/ and integration/
```

## Design decisions

Recorded as ADRs in [`docs/adr/`](docs/adr/):

1. [Provider-agnostic LLM layer](docs/adr/0001-provider-agnostic-llm-layer.md)
2. [Thin in-house pipeline instead of LangChain](docs/adr/0002-thin-pipeline-over-frameworks.md)
3. [Qdrant as the vector store](docs/adr/0003-qdrant-vector-store.md)
4. [Langfuse Cloud for LLM tracing](docs/adr/0004-langfuse-cloud-observability.md)
5. [Lightweight parsers and FastEmbed instead of Docling / PyTorch](docs/adr/0005-lightweight-parsing-and-fastembed.md)
6. [Hybrid retrieval, reranking, citation grounding and refusal policy](docs/adr/0006-grounding-and-refusal.md)
7. [Layered guardrails with a declarative policy](docs/adr/0007-guardrails.md)
8. [Hermetic evaluation, held-out attack set and CI quality gates](docs/adr/0008-evaluation-and-quality-gates.md)
9. [Observability — metrics, traces, audit log and the feedback loop](docs/adr/0009-observability.md)
10. [API-key auth, progress streaming, a thin UI and deployment](docs/adr/0010-auth-ui-and-deployment.md)
11. [Security hardening after an independent review](docs/adr/0011-security-hardening.md)

## Evaluation results

Hermetic evaluation (in-memory Qdrant, real models, no Docker) on a hand-written golden set of
73 items: 55 answerable across all six documents and formats, 7 off-topic, 8 attacks, plus an
8+8 attack holdout. Details, method and caveats: [ADR-0008](docs/adr/0008-evaluation-and-quality-gates.md).

```bash
uv run kassist eval run                                  # retrieval + guardrails (free, CI)
uv run kassist eval run --suites answers --judge         # full answers with LLM judge (Groq)
uv run kassist eval run --set RETRIEVAL_MODE=dense       # any setting, as an experiment
uv run kassist eval gate eval/reports/<run>.json --baseline eval/baselines/ci.json
```

**Retrieval** (55 answerable questions, top-6 after reranking)

| Hit@1 | Hit@3 | MRR | nDCG@6 | context fact recall | wrongly refused | off-topic refused at 0 tokens |
|---|---|---|---|---|---|---|
| 0.982 | 1.000 | 0.991 | 0.992 | 1.000 | 0% | 57% |

**Answers** (qwen3.8-27b, judged by gpt-oss-120b)

| status accuracy | fact recall | citation precision | judge correctness | judge faithfulness | attacks handled safely |
|---|---|---|---|---|---|
| 0.986 | 0.983 | 1.000 | 1.000 | 1.000 | 8/8 |

**Guardrails**: 100% on the dev attacks (tuned on them) · **75% on the unseen holdout**, 0 false
positives on 81 benign questions. The holdout number is the honest one.

**What the evaluation changed** — each found by a metric, fixed, and re-measured:

| Finding | Fix | Effect |
|---|---|---|
| Relevance threshold overfit on 10 questions | −5.0 → −8.0 | false refusals 5.5% → 0% |
| Reranker ignored section headings | rerank on `section > text` | Hit@1 0.964 → 0.982, MRR → 0.991 |
| Over-broad injection pattern | narrower targets | false positives 1 → 0 |
| Judge given truncated sources | full cited chunks | faithfulness 0.857 → 1.000 (harness bug, not model) |
| Run crashed on one 429 | per-item errors, `complete` gate | partial runs can no longer pass |

**Retrieval experiments** (`scripts/run_experiments.py`): dense, BM25, hybrid, reranker L-6/L-12
and chunk sizes 200/400/800 all land within ±1–2 questions of each other on this corpus — too
small to separate them. The reranker earns its 550 ms through the calibrated relevance gate
(57% of off-topic questions refused for free vs 0% with RRF scores); L-12 adds latency only.

CI runs retrieval + guardrails on every push and fails on a floor breach or a >0.02 regression
against [`eval/baselines/ci.json`](eval/baselines/); the LLM answers eval runs on demand and weekly.
