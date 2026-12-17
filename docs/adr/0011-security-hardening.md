# ADR-0011: Security hardening after an independent review

**Status:** Accepted · **Date:** 2026-11-15

## Context

A review of the whole system against the project brief found that authentication and
access control (ADR-0010) had closed the largest hole, but several others remained. Each
is small on its own; together they decided whether the guardrail and privacy claims in the
README were true. This record lists what was found, what was changed, and what was
deliberately left.

## Decision

### 1. Personal data no longer reaches the injection classifier

**Found:** the question was sent to Prompt Guard (a third-party API) *before* PII redaction,
so emails, phone numbers and even card numbers left the process — contradicting "PII is
redacted before it reaches the LLM provider".

**Changed:** PII is detected first. The classifier receives the question with **every** PII
category masked, whatever the redact policy says, and is **not called at all** when the
request is already blocked for sensitive data. A test records exactly what would have left
the process.

### 2. Conversation history is treated as untrusted

**Found:** history is sent by the client, "assistant" turns included, and a hostile client
can forge them. Only earlier *user* turns were scanned.

**Changed:** history never reaches the answer prompt directly — its only way in is the
standalone question an LLM rewrites from it. That rewritten question is now checked with
the injection patterns before retrieval (`injection.history`). Scanning assistant turns
directly was rejected: a legitimate answer that quotes policy wording ("do not bypass
security rules") would then block every later question in the conversation.

### 3. Injection patterns survive cheap obfuscation

**Found:** patterns ran on raw text. A zero-width character inside "ignore", fullwidth
letters, a combining accent or a look-alike Cyrillic/Greek letter defeated all of them.

**Changed:** text is normalised for matching only (NFKD, invisible and combining
characters removed, a small look-alike table). **Not covered:** leetspeak, spaced-out
letters, other languages, encodings such as base64 — pattern lists cannot win that race;
the classifier and the output checks remain the backstop. Measured again after this change
(2026-11-15, patterns only): the held-out detection rate is still 75% (6/8) with 0 false
positives, and the CI retrieval + guardrails gate passes against the committed baseline.

### 4. One file cannot exhaust the server

**Found:** the 25 MB upload limit did not bound the work a file causes. DOCX and XLSX are
zip archives (a few KB can unpack to gigabytes), a PDF can declare any number of pages, and
25 MB of text is hours of CPU embedding under a process-wide lock. The size check also ran
only after the whole request had been written to a temporary file.

**Changed:**

| Limit | Default | Checked |
|---|---|---|
| Request body (`BodySizeLimitMiddleware`) | upload limit + 1 MB; 4 MB elsewhere | as bytes arrive, with or without `Content-Length` |
| Unpacked size of DOCX/XLSX | 100 MB | from the archive directory, before unpacking |
| Files inside an archive | 2,000 | same |
| PDF pages | 2,000 | before any text is extracted |
| Table rows (CSV; XLSX over all sheets) | 100,000 | reading stops one row past the limit |
| Chunks per document | 5,000 | before embedding |

A breach is the document's fault: it is reported to the uploader as a failed ingestion with
the reason. `defusedxml` is now a dependency — openpyxl only hardens its XML parser when it
is installed, and a test fails if that protection ever disappears.

**Not covered:** a wall-clock timeout on parsing. A parser in a worker thread cannot be
cancelled; that needs a separate worker process, which belongs with the durable job queue
(below).

### 5. Nothing is exposed by default

**Found:** Docker Compose published every port on all network interfaces — including
Qdrant (no authentication), Postgres (`kassist/kassist`) and Grafana (`admin`).

**Changed:** every port is published on `127.0.0.1`. The databases and dashboards stay
there; the API and UI can be opened to the network with `KASSIST_BIND=0.0.0.0` for a demo.
Passwords are overridable from `.env`; the development defaults remain so an existing
setup keeps working, which is acceptable only *because* nothing is reachable from outside.
The API accepts `QDRANT_API_KEY`. `/docs` and `/openapi.json` are not served when
`APP_ENV=prod`.

### 6. The UI does not leak or share identity

**Found:** (a) answers and source snippets were rendered as Markdown including images. A
browser fetches an image when it is drawn, so a poisoned document could make an answer
carry an image URL with answer text in it — exfiltration without a click. (b) An API key
set in the UI server's environment pre-filled the sign-in for every visitor.

**Changed:** images are reduced to their alt text before rendering (links are kept: they
need a click). The environment pre-fill is removed.

### 7. Smaller items

* CI jobs run with `permissions: contents: read`.
* The weekly answers gate no longer points at a baseline file that does not exist yet.
* Local SQLite files (`*.db`) are git-ignored.

## Consequences

* The privacy claim is now true end to end and covered by tests; so is "history cannot
  steer the model".
* Ingestion fails fast, with a reason, on files that would previously have hung or crashed
  the service.
* A fresh `docker compose up` exposes nothing to the network.

## Still open at the time — and how each was resolved

1. **Durable ingestion** — resolved in ADR-0012 (stored originals, queue in Postgres,
   separate worker, parse sandbox with a time limit).
2. **TLS and a reverse proxy** — resolved in ADR-0015 (Caddy, automatic HTTPS; `/metrics`
   and `/health/ready` are not routed from outside).
3. **Database migrations** — resolved in ADR-0012 (Alembic).
4. **Supply chain in CI** — resolved: dependency audit (pip-audit), secret scanning over
   the whole history (gitleaks), image scanning (Trivy), actions pinned to commit hashes,
   Dependabot.
5. **Audit identity and key lifecycle** — resolved: the audit log records who asked;
   keys expire (90 days by default), can be rotated, and show when they were last used.
6. **Prompt v1 vs v2 comparison** (ADR-0008) — still open; needs a full answers
   evaluation run against the free daily quota.

## Alternatives considered

* **Block PII instead of masking it for the classifier** — simpler, but users paste their
  own email signatures; masking keeps the question answerable.
* **Scan every history turn and block on a match** — rejected for the false-positive lock-in
  described in decision 2.
* **A gateway (nginx) for body limits and binding** — right for production and still
  recommended; the in-app limit is the backstop that also works on a laptop.
* **Strip all Markdown from answers** — loses lists and emphasis; only images are zero-click.
