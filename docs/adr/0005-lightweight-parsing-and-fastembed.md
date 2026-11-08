# ADR-0005: Lightweight parsers and FastEmbed instead of Docling and PyTorch

**Status:** Accepted · **Date:** 2026-11-07 · **Amends:** the original implementation plan

## Context

The initial plan named Docling for parsing and sentence-transformers for embeddings and
reranking. Both pull in PyTorch (~2 GB) plus layout/OCR models. The target machine has
16 GB RAM and a 4 GB GPU that is already reserved for the local LLM (Ollama), and CI
runners should install the project in well under a minute.

## Decision

**Parsing** — one small loader per format behind a single `load_document()` dispatch:

| Format | Library | What we keep |
|---|---|---|
| PDF | `pypdf` (BSD) | text per page → page-level citations |
| DOCX | `python-docx` | Heading/Title styles → section path; tables; list items |
| HTML | `beautifulsoup4` | h1–h6 section path; tables; nav/footer/script stripped |
| Markdown / TXT | stdlib | ATX headings → section path (ignoring code fences) |
| CSV / XLSX | `pandas` + `openpyxl` | one self-describing record per row; sheet = section |

**Embeddings** — FastEmbed (ONNX Runtime, CPU): `BAAI/bge-small-en-v1.5` dense (384-d)
and `Qdrant/bm25` sparse. The reranker in Phase 2 will use FastEmbed's cross-encoder too.

## Consequences

* No PyTorch: install is a few hundred MB, embeddings run on CPU and leave the GPU to the LLM.
* Throughput on a laptop CPU is ample for this corpus (hundreds of chunks per second).
* Known gaps, accepted for now:
  * **Scanned PDFs** have no text layer → rejected with a clear `EmptyDocumentError`, not
    silently indexed as empty.
  * **PDF structure**: numbered headings ("2. Hotels", "3.1 Domestic") are detected and become
    sections (added 2026-11-07 after a retrieval miss); unnumbered headings and tables are not
    reconstructed.
  * **Complex DOCX** (text boxes, footnotes) is not extracted.
* The loader interface is `bytes → ParsedDocument`, so Docling (or a cloud parser) can be
  added later for PDFs only, as an optional extra, without touching chunking or indexing.

## Alternatives considered

* **Docling** — best-in-class layout and table recovery and OCR; too heavy as a default here,
  and the right upgrade path for PDF-heavy corpora.
* **Unstructured.io** — wide format coverage; large dependency tree, best features hosted/paid.
* **PyMuPDF** — fast and accurate, but AGPL-licensed, which is a problem for many enterprises.
* **sentence-transformers** — same models, but requires PyTorch.
* **Hosted embeddings (OpenAI, Gemini)** — recurring cost per token, and document text
  leaves the machine at ingestion time.
