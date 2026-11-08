# ADR-0004: Langfuse Cloud (free tier) for LLM tracing

**Status:** Accepted, amended by [ADR-0009](0009-observability.md) (Langfuse via OTLP, no SDK) · **Date:** 2026-11-07

## Context

We need per-request LLM traces (prompt, retrieved context, tokens, cost, latency per
stage), prompt-version tracking and a place to attach user feedback. Self-hosting
current Langfuse requires Postgres + ClickHouse + Redis + object storage — too heavy
next to Qdrant, Postgres and a local LLM on a 16 GB laptop.

## Decision

* Instrument with **OpenTelemetry** (vendor-neutral) and **structlog** JSON logs.
* Export LLM traces to **Langfuse Cloud** on its free tier; tracing is disabled when
  keys are absent, so the app runs fully offline.
* Expose service metrics on a Prometheus `/metrics` endpoint.

## Consequences

* Zero extra local infrastructure; traces viewable in a hosted UI for demos.
* Because instrumentation is OpenTelemetry-first, moving to self-hosted Langfuse,
  Arize Phoenix or Grafana Tempo is an exporter change.
* Trade-off: prompts/context leave the machine when tracing is enabled — acceptable
  for a demo corpus; production would self-host (documented in this ADR).

## Alternatives considered

* **Self-hosted Langfuse** — right choice in production, too heavy for the dev laptop.
* **LangSmith** — SaaS, coupled to the LangChain ecosystem we chose not to use.
* **Arize Phoenix** — good open-source option; weaker prompt management.
* **Datadog / New Relic LLM observability** — paid.
