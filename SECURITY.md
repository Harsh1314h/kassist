# Security

kassist answers questions from company documents, so it holds the documents themselves,
who may read each one, who asked what, and credentials. This page summarises how each is
protected, what data goes where, and what remains the operator's responsibility. Design
records: [ADR-0007](docs/adr/0007-guardrails.md) (guardrails),
[ADR-0010](docs/adr/0010-auth-ui-and-deployment.md) (auth),
[ADR-0011](docs/adr/0011-security-hardening.md) (review),
[ADR-0014](docs/adr/0014-company-sign-in.md) (sign-in),
[ADR-0015](docs/adr/0015-free-production-deployment.md) (deployment).

## Reporting a vulnerability

Please do not open a public issue. Contact the repository owner privately (GitHub →
*Security → Report a vulnerability* on this repository) with steps to reproduce.

## Controls

### Identity and access
* **Company sign-in** (OpenID Connect: Microsoft Entra ID or Google Workspace). Sessions are
  HMAC-signed, expire after 8 hours, and stop working within 30 seconds when a person is
  disabled. Only email domains on an allow-list are admitted automatically.
* **API keys** for scripts: 256-bit random, stored only as SHA-256 hashes, shown once,
  expire after 90 days by default, rotatable, last use recorded.
* **Document-level access control:** every chunk carries the groups allowed to read its
  document, and retrieval filters by the caller's groups *inside the vector search*, so
  text from a document someone may not read never reaches the model or the answer.
* **Roles:** only administrators can upload, delete or list documents and see usage.
* **Rate limits** per identity (30 requests/minute), shared by all API replicas.

### AI-specific protections
* **Prompt injection:** pattern detection after Unicode normalisation, an ML classifier
  (Llama Prompt Guard 2), re-checking of follow-up questions rewritten from conversation
  history, and removal of retrieved passages that contain instructions (indirect injection).
  Measured: 100 % of the development attack set, 75 % of an unseen hold-out set, 0 false
  positives on 81 legitimate questions (ADR-0008) — the hold-out number is the honest one.
* **Grounding:** answers must cite their sources; citations are verified against the cited
  text; unsupported answers are refused rather than shown.
* **Sensitive data:** emails, phone numbers and Indian identifiers (Aadhaar with checksum,
  PAN, IFSC) are redacted before anything reaches a model or a log; card numbers (Luhn) are
  refused. The policy file is owned by security and swappable without code changes.
* **Output checks:** system-prompt leakage is blocked; identifiers are redacted from answers.
* **The UI** renders images in answers as text, so a poisoned document cannot make a browser
  send answer text to another server.

### Platform
* HTTPS only (Caddy, automatic certificates, HSTS), security headers, HTTP redirected.
* Only `/v1/*`, `/health/live` and the UI are reachable from outside; metrics, readiness
  and API docs are not. Databases are on a private network with no published ports;
  Qdrant requires an API key.
* Containers: non-root, read-only filesystem, all Linux capabilities dropped,
  `no-new-privileges`, memory limits.
* Uploaded files are bounded in size and in what they expand into (zip bombs, page/row/
  chunk counts), and parsed in a separate process that is killed after 120 s and, on
  Linux, limited in memory.
* Secrets are random, generated on the server, never committed; CI scans the whole git
  history for leaked secrets.

### Supply chain
* Locked dependencies (`uv.lock`); CI fails on known-vulnerable Python packages
  (pip-audit) and on fixable critical/high vulnerabilities in the images (Trivy).
* GitHub Actions pinned to commit hashes; jobs have read-only repository permissions.
* Dependabot proposes updates weekly; the test suite and quality gates must pass.
* Telemetry of bundled runtimes (ONNX Runtime, Hugging Face Hub) is switched off.

### Audit and retention
* Every answer is logged with who asked, the (redacted) question, the answer, its
  citations, guardrail findings, model, tokens, latency and trace id; uploads record who
  uploaded them. The audit log is kept 90 days (`kassist retention purge`).
* Backups (database, index, originals) nightly, 14 days, optionally off-server.

## Where data goes

| Data | Stored | Sent outside the server |
|---|---|---|
| Uploaded documents (originals, text, search index) | Server disk (Postgres, Qdrant, upload volume), backups | Never |
| A question | Audit log (PII redacted) | **Normal mode:** the redacted question and the retrieved passages go to Groq to write the answer, and the redacted question to Groq's Prompt Guard. **Private mode:** nowhere |
| Answers | Audit log | Never |
| Embeddings / reranking | Computed on the server | Never |
| Traces | Only if Langfuse is configured (no question/answer text by default) | Off in private mode |
| Sign-in | Email, name, last sign-in time | The identity provider (Microsoft/Google) handles the login itself |

Groq's free tier processes requests under Groq's terms; have your security team review
them before sending real company documents, or use private mode. Google Gemini's free tier
is deliberately not recommended for company data (its terms allow use of prompts to
improve Google products and human review).

## Threat model (summary)

| Threat | Mitigation | Residual risk |
|---|---|---|
| Employee reads a document outside their groups | ACL filter inside retrieval; tested per release | Misconfigured groups on upload (admin error) |
| Prompt injection by a user | Patterns + classifier + rewritten-question re-check | Novel attacks (75 % hold-out detection) |
| Poisoned document instructs the model | Instruction-bearing chunks dropped; grounding; images not rendered | Subtle misinformation in a trusted document |
| Stolen API key | Expiry, rotation, revocation, rate limit, audit log | Misuse until noticed |
| Stolen session token | 8 h expiry, user disable | Use within the window |
| Malicious upload (DoS) | Admin-only uploads, size/expansion limits, parse sandbox with timeout and memory cap | — |
| Server compromise | Hardened containers, private networks, automatic OS updates, fail2ban | Single-server deployment |
| Data loss | Nightly checksummed backups, tested restore, optional off-server copy | Up to a day of changes |
| Third-party AI provider retention | Redaction before sending; private mode | Provider's own policies in normal mode |

## Operator responsibilities

* Keep `deploy/.env` and `deploy/ui-secrets/secrets.toml` secret and backed up.
* Decide whether normal mode (Groq) is acceptable for the documents loaded.
* Review administrators and keys periodically (see [RUNBOOK.md](docs/RUNBOOK.md)).
* Merge security updates (Dependabot) and redeploy.
