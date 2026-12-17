# ADR-0012: Durable ingestion queue, parse sandbox and schema migrations

**Status:** Accepted · **Date:** 2026-12-17

## Context

ADR-0011 left two production gaps at the top of its list. Uploads were processed in a
background task inside the API process, with the bytes held only in memory: a restart
lost queued work and left documents stuck in `processing`. And parsing had no time
limit — a crafted PDF could keep a worker thread busy forever, because a thread cannot be
stopped. Separately, tables were created with `create_all`, which cannot add a column to
an existing table, so the first schema change would have required manual SQL on every
deployment.

## Decision

**The registry is the queue; the disk keeps the bytes.** `submit()` writes the original to
`INGEST_UPLOAD_DIR` (content-addressed by SHA-256, atomic write) *before* recording the
document as `QUEUED`, so a worker never sees a job without its file. A worker claims a job
with a conditional `UPDATE … WHERE status = 'queued'` — two workers can never process the
same document — and the row's `updated_at` is the lease. A `PROCESSING` row untouched for
`INGEST_WORKER_LEASE_S` belonged to a worker that died: it is queued again, and marked
`FAILED` after `INGEST_WORKER_MAX_ATTEMPTS` interruptions so a file that crashes the
parser cannot loop forever. Postgres was already there; a broker (Redis, RabbitMQ) would
add a service to run, secure and back up for a queue of a few hundred jobs a day.

**A separate worker process.** `kassist worker` runs the same code as its own container,
so embedding a large upload never competes with answering questions. For a laptop,
`INGEST_WORKER_IN_API=true` runs the same loop inside the API.

**Parsing in a killable child process.** Each file is parsed in a fresh `spawn` process
that is terminated after `INGEST_PARSE_TIMEOUT_S` (120 s), with an address-space limit on
Linux (`INGEST_PARSE_MAX_MEMORY_MB`). The cost — about a second of process start-up per
document — is negligible next to embedding.

**Originals are kept.** Besides durability, they make `POST /v1/documents/{id}/reindex`
possible (after a parser upgrade, nobody has to upload again) and they are what a backup
restores. A blob is deleted when no document references its hash any more.

**Alembic migrations.** Every store runs `migrate(engine)` before its first query (and
operators can run `kassist db upgrade`); concurrent callers are serialised by an asyncio
lock per engine and a Postgres advisory lock across processes. Revision 0001 creates only
missing tables, so databases made by the old `create_all` are adopted in place. A unit test
compares the migrated schema with the models and fails when someone changes a model
without a migration.

## Verification

* Unit tests: restart with queued work, double-claim, lease expiry and the attempt limit,
  missing original, blob clean-up, re-index, a runaway parse stopped by the sandbox,
  migration adoption and model/migration drift (SQLite and, separately, Postgres 16).
* Live (2026-12-17, production compose stack): an upload made while the worker was
  stopped survived an API restart and was indexed when the worker came back; the
  pre-migration development database (6 documents, 2 keys) upgraded to head in place.

## Consequences

* A restart or crash loses no upload; the worst case is a retry after the lease.
* Uploaded originals take disk space (the same as the documents) and are backed up.
* Migrations are now part of every schema change (`src/kassist/db/migrations/versions`).
