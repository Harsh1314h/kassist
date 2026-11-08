# ADR-0003: Qdrant as the vector store

**Status:** Accepted · **Date:** 2026-11-07

## Context

We need dense + sparse (BM25-style) hybrid retrieval, metadata filtering for
document-level access control, persistence, and a path to production — on a
16 GB laptop, at no cost.

## Decision

Qdrant (self-hosted, Docker), with named dense and sparse vectors per point and
ACL/document metadata stored as payload with indexed filters.

## Consequences

* Hybrid search and payload filtering are native — no second search engine.
* Same image runs locally and in production (or Qdrant Cloud) without code change.
* Light footprint (~200 MB RAM for our corpus size).
* Trade-off: one more service to operate vs. reusing Postgres.

## Alternatives considered

* **pgvector** — close second; one database for everything. Hybrid search and
  sparse vectors need more hand-rolled SQL. Revisit if ops simplicity dominates.
* **FAISS** — an index library, not a database: no metadata filters, CRUD or server.
* **Chroma** — great for prototypes, less proven under concurrent production load.
* **Pinecone** — managed and capable, but paid, cloud-only, vendor lock-in.
* **Milvus / Weaviate** — capable, heavier to run than this scale warrants.
