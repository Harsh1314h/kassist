# kassist — Enterprise Knowledge Assistant

**Ask questions in plain language and get answers from your company's own documents — each
with the exact source it came from.** When the documents don't contain the answer, kassist
says so instead of guessing. Built for internal use: company sign-in, document-level
access control, guardrails against manipulation and data leaks, an audit trail, and
quality measured automatically on every change.

> **▶ Try it live: <https://kassist-demo.streamlit.app>** — sign in with one click as
> **User** or **HR** and ask about a fictional company's **~1,150 documents** (catalogue,
> support articles, contracts, reports, manuals, minutes); the HR-only questions are
> refused for User and answered for HR. No account needed.
> (If it has been idle, click *"Yes, get this app back up"* and give it about a minute.)

![An answer with its verified source](docs/images/ask.jpg)

| For managers | For engineers |
|---|---|
| [**Live demo**](https://kassist-demo.streamlit.app) · [One-page brief](docs/MANAGER_BRIEF.md) · [Security](SECURITY.md) · [Guided test](docs/TESTING.md) | [Deploy (free)](docs/DEPLOYMENT.md) · [Runbook](docs/RUNBOOK.md) · [Design decisions](#design-decisions) |

## What it does

* **Answers with citations** from PDF, Word, Excel, CSV, HTML, Markdown and text files —
  page numbers, section headings and spreadsheet rows are kept so every claim points at
  its source. Citations are verified before an answer is shown; unsupported answers are
  refused.
* **Respects who may read what.** Each document is readable only by the groups chosen on
  upload (salary bands → HR only); retrieval filters inside the search, so other documents
  effectively don't exist for that person.
* **Company sign-in** with Microsoft Entra ID or Google Workspace; API keys (expiring,
  rotatable) for scripts and integrations.
* **Guardrails:** prompt-injection detection (patterns + ML classifier), personal data
  redacted before it reaches a model or a log, card numbers refused, poisoned documents
  neutralised.
* **Conversational:** greetings, thanks and "what can you do?" get a friendly reply
  instantly (no search, no model call); each person or role keeps their own conversations,
  and signed-in users find their earlier questions again (`GET /v1/history`).
* **Admin tools:** document management with background indexing, a usage dashboard, an
  audit log of every answer, feedback (👍/👎) that feeds the evaluation set.
* **Runs for free:** a free Oracle Cloud server, Groq's free tier with automatic fallback
  to a local model when the quota runs out, and a **private mode** in which nothing leaves
  the server.

![Usage dashboard](docs/images/usage.jpg)

## Quality, measured

Evaluated automatically in CI on a hand-written set of 73 questions over six documents in
six formats (details and caveats below):

| Finds the right source first | Correct outcome (answer or refuse) | Citations accurate | Faithful to sources | Attacks handled |
|---|---|---|---|---|
| 98.2 % | 98.6 % | 100 % | 100 % | 8/8 dev · 75 % unseen |

**At scale** — 188 known-answer questions over a generated corpus of about 1,150 documents
(6,424 passages; [docs/DEMO.md](docs/DEMO.md)): the right document ranked first **100 %**,
the exact fact handed to the model **100 %**, off-topic questions refused **100 %**, median
search-and-rank time under a second on a laptop CPU.

A change that lowers retrieval quality or guardrail detection fails the build.

## Architecture

```mermaid
flowchart LR
    U([Employee]) -->|HTTPS| C[Caddy<br/>TLS, headers]
    C --> UI[Web UI<br/>Streamlit]
    C -->|/v1| API[API<br/>FastAPI]
    UI --> API
    IdP[(Microsoft / Google<br/>sign-in)] -. OIDC .- UI
    API --> G{{Guardrails}}
    G --> R[Hybrid search<br/>+ rerank, ACL-filtered]
    R --> Q[(Qdrant<br/>vectors)]
    R --> LLM[LLM chain<br/>Groq → Groq → local Ollama]
    LLM --> V{{Citation check}}
    API --> P[(Postgres<br/>registry, users, audit,<br/>job queue)]
    W[Worker<br/>parse → chunk → embed] --> Q
    W --> P
    API -->|uploads| F[(Originals)]
    F --> W
    B[Nightly backup] -.-> P & Q & F
```

```
question ─▶ input guardrails ─▶ condense follow-up ─▶ dense ∥ BM25 search (ACL-filtered) ─▶ RRF
  ─▶ cross-encoder rerank ─▶ relevance gate (refuse, 0 tokens) ─▶ grounded prompt ─▶ LLM
  ─▶ verify citations (retry once / refuse) ─▶ output guardrails ─▶ answer + sources
```

## Try it locally (5 minutes)

Prerequisites: [uv](https://docs.astral.sh/uv/), Docker Desktop, and a free
[Groq key](https://console.groq.com/keys) (or [Ollama](https://ollama.com/download) for a
fully local model).

```bash
cp .env.example .env                 # set LLM_PROVIDER=groq and GROQ_API_KEY (see comments)
docker compose up -d --build         # qdrant, postgres, api :8000, worker, ui :8501
docker compose exec api kassist ingest /app/data/samples      # fictional demo company
docker compose exec api kassist ingest /app/data/acl-demo --acl hr
docker compose exec api kassist keys create --name "Admin" --admin
docker compose exec api kassist keys create --name "Ravi (staff)" --groups all-staff
```

Open <http://localhost:8501>, paste a key, ask *"When is business class allowed?"*. The
full guided test (with expected answers): [docs/TESTING.md](docs/TESTING.md).

**Deploy it on the internet for free** — HTTPS, sign-in, backups:
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## API

Every request needs `Authorization: Bearer <key or session>`. Interactive docs at
`/docs` outside production.

| Endpoint | Who | Purpose |
|---|---|---|
| `POST /v1/chat` | user | grounded answer with citations |
| `POST /v1/chat/stream` | user | same, as server-sent events: `stage`… then `answer` |
| `POST /v1/search` | user | retrieval only (ranked chunks) |
| `POST /v1/feedback` | user | thumbs up/down on an answer |
| `GET /v1/me` | user | who am I, which groups, when my key expires |
| `/v1/documents` | admin | upload / list / re-index / delete |
| `GET /v1/admin/usage` | admin | questions, people, outcomes, feedback, top documents |
| `POST /v1/auth/session` | UI only | exchange a verified company identity for a session |
| `/health/live` | public | liveness (`/health/ready` and `/metrics` stay internal) |

Limits: 30 requests/minute per identity, shared by all API replicas.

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
* **Access control**: every chunk carries `acl_groups`; retrieval filters by them inside the vector search.
* **Durable queue**: `POST /v1/documents` stores the original and returns `202` + a status URL; the
  worker indexes it, a restart loses nothing, and `POST /v1/documents/{id}/reindex` re-processes a
  stored original ([ADR-0012](docs/adr/0012-durable-ingestion-and-migrations.md)).

| Endpoint | Purpose |
|---|---|
| `POST /v1/documents` | upload (multipart `file`, optional `acl_groups=hr,managers`) |
| `GET /v1/documents?status=indexed` | list / filter / paginate |
| `GET /v1/documents/{id}` | status, chunk count, error, hash |
| `POST /v1/documents/{id}/reindex` | re-process the stored original |
| `DELETE /v1/documents/{id}` | remove from registry, index and storage |

Demo corpus: [`data/samples/`](data/samples/) — a fictional company's handbook (MD), security
policy (HTML), travel policy (PDF), onboarding guide (DOCX), product catalogue (CSV) and
offices/holidays (XLSX). Binary files are regenerated by `scripts/build_sample_corpus.py`.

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
curl -s https://<your-domain>/v1/chat -H "Authorization: Bearer ksk_..." \
  -H "Content-Type: application/json" -d '{"question": "What is the hotel limit per night in Bengaluru?"}'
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

## Cost — how this runs for $0

Only **answer generation** (and the optional LLM judge) uses a hosted model. Parsing,
embeddings, vector search, reranking and PII detection all run on the server.

| Mode | Setting | Cost | Use for |
|---|---|---|---|
| Free hosted chain (default in production) | `LLM_PROVIDER=groq`, `LLM_FALLBACK_PROVIDERS=groq:openai/gpt-oss-120b,ollama` | free | answers in ~1–2 s while the daily quota lasts, then the local model |
| Private | `LLM_PRIVATE_MODE=true` | free | confidential documents: nothing leaves the server; 20–60 s per answer on CPU |
| Paid | `LLM_PROVIDER=anthropic` (or any provider) | per token | volume and speed beyond the free tier |

* Each Groq model has its own daily quota, so two models double the free capacity.
* A provider out of daily quota is skipped immediately (no waiting on a `Retry-After` of
  hours) until its quota resets; transient errors are retried with backoff.
* Identical prompts are served from a cache; questions the documents don't cover are
  refused before any model is called.

Design: [ADR-0013](docs/adr/0013-free-model-chain-and-private-mode.md).

## Project layout

```
src/kassist/
  api/           FastAPI app: chat, documents, auth (sessions), admin (usage), health
  auth/          API keys, SSO users + session tokens, roles, shared rate limiting, admin CLI
  core/          typed settings, structured logging
  db/            Alembic migrations (schema for every store)
  generation/    llm/ (provider chain, retries, failover, cache), prompts/, context, citations, answer
  retrieval/     hybrid retriever, cross-encoder reranker
  ingestion/     loaders/, chunking, blob store, parse sandbox, service, worker
  knowledge/     embeddings, Qdrant chunk store, Postgres document registry (job queue)
  guardrails/    PII, injection detection, policy.toml, input/context/output guards
  evaluation/    dataset, metrics, LLM judge, runner, reports, gates, hermetic harness
  observability/ Prometheus metrics, OpenTelemetry tracing, pricing, audit log, usage, feedback
  container.py   composition root shared by API, worker and CLI
ui/              Streamlit app (thin HTTP client, company sign-in) + Dockerfile
deploy/          production compose, Caddy, backups, secrets generator, deploy script, Oracle setup
docs/            deployment, runbook, testing, manager brief, ADRs
tests/           unit/ (320+) and integration/
```

## Developer commands

| Task | Command |
|---|---|
| Lint + format check | `uv run ruff check . && uv run ruff format --check .` |
| Type check (strict) | `uv run mypy` |
| Unit tests + coverage | `uv run pytest --cov` |
| Retrieval + guardrail evaluation (CI gate) | `uv run kassist eval run --suites retrieval,guardrails` |
| Database migrations | `uv run kassist db upgrade` |
| Ingestion worker | `uv run kassist worker` |
| Effective config (secrets masked) | `uv run kassist config` |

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
12. [Durable ingestion queue, parse sandbox and schema migrations](docs/adr/0012-durable-ingestion-and-migrations.md)
13. [A free model chain that degrades instead of failing, and a private mode](docs/adr/0013-free-model-chain-and-private-mode.md)
14. [Company sign-in (OpenID Connect) with access managed in kassist](docs/adr/0014-company-sign-in.md)
15. [Free production deployment on one Oracle Cloud server](docs/adr/0015-free-production-deployment.md)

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
