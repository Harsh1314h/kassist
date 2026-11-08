# ADR-0002: Thin in-house RAG pipeline instead of LangChain / LlamaIndex

**Status:** Accepted · **Date:** 2026-11-07

## Context

RAG orchestration frameworks offer ready-made chains, retrievers and loaders. The
project's core requirements — citation grounding, guardrails, evaluation, per-stage
observability — all sit *inside* the pipeline steps those frameworks abstract away.

## Decision

Implement the pipeline as plain, typed Python modules (`ingestion/`, `retrieval/`,
`generation/`, `guardrails/`) with explicit data objects passed between stages.
Use focused libraries for hard sub-problems (Docling for parsing, sentence-transformers
for embeddings/reranking, Presidio for PII), not an orchestration framework.

## Consequences

* Every stage is unit-testable, traceable as its own span, and swappable.
* Debugging reads our code, not framework internals.
* No exposure to framework breaking changes between minor versions.
* Trade-off: we write ~a few hundred lines a framework would give us (chunkers,
  fusion, prompt assembly). Accepted — this is the logic the project exists to show.

## Alternatives considered

* **LangChain** — fast to prototype; deep abstraction layers, frequent API churn,
  and hidden prompt/retrieval behaviour that conflicts with grounding and eval goals.
* **LlamaIndex** — stronger RAG focus, same black-box concern; may be revisited for
  specific components (e.g. a node parser) behind our own interfaces.
* **Haystack** — clean pipeline model, but adds a framework runtime we don't need.
