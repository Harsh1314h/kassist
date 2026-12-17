# ADR-0015: Free production deployment on one Oracle Cloud server

**Status:** Accepted · **Date:** 2026-12-17

## Context

The service must run on the internet for a company pilot at no cost. It needs roughly
4–6 GB of memory (API and worker each hold the embedding and reranking models; the local
LLM needs about 3 GB) plus Postgres and Qdrant.

## Decision

**Hosting: Oracle Cloud "Always Free", Ampere A1 (ARM).** The only free offer with enough
memory for the whole stack on one machine. Rejected: AWS and Google Cloud free tiers
(1 GB instances; AWS's free plan is time-limited credit), Render/Koyeb free plans (512 MB),
Hugging Face Spaces (sleeps after inactivity, no persistent disk), and splitting the stack
across several free managed services (more accounts and more inactivity rules, for no
gain). Fallback: any always-on Linux or Windows machine with Docker and Tailscale Funnel —
the same compose file runs there unchanged.

**One Compose file** (`deploy/docker-compose.prod.yml`): Caddy, UI, API, worker, Postgres,
Qdrant, Ollama, backup. Every base image is multi-arch; the same file builds on x86 and ARM.

**Edge:** Caddy terminates TLS with automatic Let's Encrypt certificates, redirects HTTP,
adds HSTS and other security headers, and routes only `/v1/*`, `/health/live` and the UI.
`/metrics`, `/health/ready` and the API docs answer 404 from outside. Only Caddy publishes
ports; databases are on a network Caddy is not attached to. A free DuckDNS name (or a
company subdomain) points at the server.

**Container hardening:** application containers run as a non-root user with a read-only
filesystem (writable paths are tmpfs or named volumes), all Linux capabilities dropped,
`no-new-privileges`, memory limits and rotated logs. Qdrant requires an API key. All
secrets are random, generated on the server by `deploy/generate-secrets.sh`, and kept in a
`chmod 600` file that is never committed. Images install the distribution's security
updates at build time.

**Privacy of the runtime itself:** ONNX Runtime uploads usage telemetry with a persistent
device id by default, and huggingface_hub reports downloads; both are disabled
(`ORT_DISABLE_TELEMETRY`, `HF_HUB_DISABLE_TELEMETRY`, `DO_NOT_TRACK`).

**Backups:** every night, `pg_dump` + a Qdrant snapshot + the uploaded originals, with
checksums, kept 14 days, optionally copied off the server with rclone (Oracle Object
Storage's free 20 GB). `restore.sh` verifies checksums and restores all three.

### Oracle-specific risks and how they are handled

| Risk | Handling |
|---|---|
| The free A1 allowance was reported halved in 2026 (to 2 OCPU / 12 GB) | The stack is sized for 12 GB (memory limits total about 12 GB with swap as headroom) |
| Idle free instances can be reclaimed (CPU, network and memory all below 20 % for 7 days) | The local model stays loaded, keeping memory use above the threshold; upgrading the account to Pay-As-You-Go (still free within Always Free limits) removes reclamation entirely — with a budget alert at $1; nightly backups make a rebuild a 30-minute job |
| "Out of host capacity" when creating the instance | Try another availability domain or retry later (docs/DEPLOYMENT.md) |
| Oracle's Ubuntu images block ports 80/443 in iptables as well as in the VCN security list | `deploy/oracle/setup-server.sh` opens them and persists the rules |
| A single server is a single point of failure | Accepted for a free pilot; documented restore path; the compose file moves to any host |

## Verification (2026-12-17)

The production compose stack was run locally (Caddy on `localhost`): HTTPS with the
expected headers and HTTP→HTTPS redirect; internal routes 404 from outside; 23/23
end-to-end checks through the public address (uploads of all six formats indexed by the
worker, cited answers, refusal, injection blocked, document access control, feedback,
key rejection); private mode with the local model; backup, simulated loss and restore;
the queue surviving restarts. The images scan clean of fixable critical/high
vulnerabilities (Trivy) and the dependency set is clean (pip-audit).

## Consequences

* The pilot runs at no cost, with HTTPS, backups and monitoring.
* Free tiers carry no uptime guarantee; moving to paid infrastructure later changes
  where the compose file runs, not the application.
