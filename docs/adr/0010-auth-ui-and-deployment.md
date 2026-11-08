# ADR-0010: API-key auth, progress streaming, a thin UI and deployment

**Status:** Accepted · **Date:** 2026-11-08

## Context

Until now, access control trusted an `X-User-Groups` header: anyone who could reach the API
could claim any group, and the HR-only salary document was one header away. The service also
had no user interface, no per-user limits and no retention policy for the audit log.

## Decision

### Authentication and authorisation

* **API keys** (`ksk_` + 256 random bits), created with `kassist keys create`, shown once and
  stored only as a SHA-256 hash. A slow password hash protects *guessable* secrets; these are
  not guessable, so a fast hash keeps per-request verification cheap. Verified keys are cached
  for 30 s, so revocation takes effect within 30 s on every replica.
* Each key carries **groups** (the retrieval ACL — it can no longer be widened by the client)
  and a **role**: `user` (ask, search, give feedback) or `admin` (also manage documents).
  Listing documents is admin-only, because the list would reveal the titles of documents a
  user's groups don't grant.
* **`AUTH_MODE=dev`** keeps the header-based groups for local work, logs a warning at startup,
  and is **refused by settings validation when `APP_ENV=prod`**.
* Why not OIDC/JWT now: there is no identity provider in this environment. Keys suit the two
  real callers (the UI backend and service integrations); the `Principal` abstraction is where
  a JWT verifier (e.g. Entra ID groups → ACL groups) plugs in without touching the RAG code.

### Rate limiting

Sliding-window per key (default 30 requests/min) on `/v1/chat`, `/v1/chat/stream` and
`/v1/search`; `429` with `Retry-After`; counted in `kassist_rate_limited_total`. It is
in-process: with N replicas the effective limit is N × the setting — Redis is the upgrade path.

### Streaming: progress, not tokens

`POST /v1/chat/stream` sends server-sent events: `stage` (`searching`, `writing`,
`verifying`) as the pipeline advances, then one `answer` (the same payload as `/v1/chat`) or
one `error`. Tokens are **not** streamed: the answer is verified (citations, numbers, output
guardrails) before anyone sees it, and showing unverified text that might then be withdrawn
would undo that. With answers capped at ~5 sentences and ~1 s of generation, stage events
remove the "is it doing anything?" wait at no risk. If the client disconnects, the pipeline
task is cancelled so no tokens are spent on an answer nobody will read.

### UI

Streamlit, in its own container, as a **thin HTTP client** (`ui/client.py`): it does not import
the backend, holds no document access of its own and never sees text the key may not read.
Pages: **Ask** (live stages, verified answer, refusal/block badges, source cards, thumbs
up/down → feedback, trace id), **Documents** (admin: upload with groups, list, delete with
confirmation), **Quality** (latest evaluation numbers).

### Retention

`kassist retention purge [--days N]` deletes audit-log interactions and their feedback older than
`OBS_INTERACTION_RETENTION_DAYS` (default 90) — run it from cron / a scheduled job.

## Live verification (2026-11-08)

Full stack in Docker (API, UI, Qdrant, Postgres), keys created with the CLI, exercised in a browser:

* No key → 401; staff key → 403 on document management; admin key → 200; `/v1/me` shows the key's groups.
* Ask page: stage indicator ("Searching the documents you can access…") → verified answer with a
  source card and trace id; thumbs-up recorded; a follow-up ("and what about international
  trips?") resolved from history to the right answer; an off-topic question shown as a refusal;
  an injection shown as blocked. Documents page: denied for staff, full table for admin.
* The sample corpus is mounted read-only into the API container, so
  `kassist ingest /app/data/samples` works inside it (the image itself excludes `data/`).

**Found and fixed during the live run:**

1. **One blocked message poisoned the rest of the conversation.** The UI sent the blocked
   injection back as history; the API's input guard scans earlier user turns (to catch
   multi-turn attacks) and blocked every later question — "What is the capital of Australia?"
   came back *blocked*. The UI now sends only completed exchanges (question + answered reply);
   the API-side check stays, since a hostile client can still send poisoned history. Regression
   test added.
2. The progress label said "Verified answer" for blocked and refused requests; it now reflects
   the outcome. 3. The Quality page showed "100.0%" truncated and the dev-set attack detection
   (100%) without the held-out number (75%); both fixed — the page states the honest number.

The demo keys were revoked after the run.

## Consequences

* Access control now rests on a verified identity; the original "one header away" hole is closed
  and covered by a test (a staff key sending `X-User-Groups: hr` still cannot see HR documents).
* Operators manage keys and retention from the CLI; there is no self-service key UI.
* Known limits: no OIDC/SSO yet; rate limits and the key cache are per process; Streamlit suits an
  internal tool, not a high-traffic public front end (React + the same API would be the path).

## Alternatives considered

* **JWT/OIDC now** — the right end state, but needs an identity provider to verify against.
* **Token streaming** — better perceived latency for long answers, but shows unverified text.
* **Gradio / Chainlit** — Chainlit is chat-first and good; Streamlit gives the multi-page admin and
  quality views with less code. **React/Next.js** — best UX, several times the code for a demo.
* **Rate limiting at a gateway** (nginx, Kong) — preferred in production; in-app keeps the demo
  self-contained and the limit per *principal* rather than per IP.
