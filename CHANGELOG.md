# Changelog

## 1.0.0 — 2026-12-17

First production release: ready to deploy for a company pilot at no cost.

### Added
- **Durable ingestion:** uploaded originals are stored; the document registry is the job
  queue; a separate worker process indexes uploads, recovers jobs from crashed workers and
  survives restarts; re-index from the stored original.
- **Parse sandbox:** every file is parsed in a child process with a time limit (and a
  memory limit on Linux).
- **Database migrations** (Alembic), adopting databases created before them.
- **Company sign-in** (OpenID Connect: Microsoft Entra ID or Google Workspace) with users,
  groups and roles managed in kassist (`kassist users ...`).
- **API key lifecycle:** expiry (90 days by default), rotation, last-used tracking.
- **Audit identity:** the audit log records who asked; uploads record who uploaded them.
- **Shared rate limits** in Postgres, correct across API replicas.
- **Free model chain:** provider entries can name a model (`groq:openai/gpt-oss-120b`); a
  provider out of daily quota is skipped immediately with a cooldown; **private mode**
  keeps everything on the server.
- **Usage dashboard** for administrators (`GET /v1/admin/usage`, UI page).
- **Production stack:** Caddy with automatic HTTPS and security headers, hardened
  read-only containers, Ollama, nightly backups with restore, secrets generator, deploy
  script, Oracle Cloud setup script.
- **CI supply-chain checks:** pip-audit, gitleaks over the full history, Trivy image scans,
  Dependabot, actions pinned to commit hashes.
- Documentation: deployment guide, runbook, security overview, manager brief, ADR-0012…0015.

### Changed
- JSON error bodies for unexpected errors (with the request id).
- ONNX Runtime and Hugging Face telemetry are disabled.
- Images install OS security updates at build time.

### Fixed
- `filelock` upgraded past known vulnerabilities.
- Generated links use `https` behind the reverse proxy.

## 0.1.0 — 2026-11-15

Grounded RAG over PDF/DOCX/HTML/Markdown/CSV/XLSX with citations and refusal, hybrid
retrieval and reranking, layered guardrails, hermetic evaluation with CI quality gates,
observability (metrics, traces, audit log, feedback), API keys, Streamlit UI, and a
security review (ADR-0001…0011).
