"""Pre-build the live demo's search index with the real ingestion pipeline.

    uv run python scripts/build_large_corpus.py     # once: generate data/large/
    uv run python scripts/build_demo_index.py       # -> demo/index/demo-index.tar.gz

Embedding ~1,150 documents takes a few minutes on a laptop CPU and far longer on the free
demo host, which would make every wake-up from sleep unbearably slow. So the demo's index
is built here, once, by the production code path (loaders, chunker, the same embedding
models, IngestionService into Qdrant), and shipped as an archive: a Qdrant local store
plus the SQLite registry. The demo unpacks it in seconds (ui/demo.py).

Rebuild whenever the corpus, the chunker or the embedding models change; the manifest
records the models so a mismatch is detected at start-up.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tarfile
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "demo" / "index" / "demo-index.tar.gz"
SAMPLES = ROOT / "data" / "samples"
HR_DEMO = ROOT / "data" / "acl-demo"
LARGE = ROOT / "data" / "large"


def corpus() -> list[tuple[Path, str, list[str] | None]]:
    """(file, source name, acl groups or None for the default 'public')."""
    hr_only = set((LARGE / "hr_only.txt").read_text(encoding="utf-8").split())
    files: list[tuple[Path, str, list[str] | None]] = []
    files += [(p, p.name, None) for p in sorted(SAMPLES.iterdir()) if p.is_file()]
    files += [(p, p.name, ["hr"]) for p in sorted(HR_DEMO.iterdir()) if p.is_file()]
    for p in sorted(LARGE.rglob("*")):
        if not p.is_file() or p.name == "hr_only.txt":
            continue
        name = p.relative_to(LARGE).as_posix()
        files.append((p, name, ["hr"] if name in hr_only else None))
    return files


async def build(workdir: Path) -> dict[str, object]:
    from qdrant_client import AsyncQdrantClient

    from kassist.container import build_services
    from kassist.core.config import Settings

    settings = Settings()
    services = build_services(
        settings,
        qdrant_client=AsyncQdrantClient(path=str(workdir / "qdrant")),
        registry_url=f"sqlite+aiosqlite:///{(workdir / 'kassist.db').as_posix()}",
    )
    files = corpus()
    started = time.perf_counter()
    chunks = 0
    kinds: Counter[str] = Counter()
    try:
        for i, (path, name, groups) in enumerate(files, 1):
            result = await services.ingestion.ingest(
                path.read_bytes(), name, groups, uploaded_by="demo-build"
            )
            if result.error or not result.chunk_count:
                raise RuntimeError(f"{name}: {result.error or 'no chunks'}")
            chunks += result.chunk_count
            kinds[path.suffix.lstrip(".").upper()] += 1
            if i % 100 == 0 or i == len(files):
                rate = chunks / (time.perf_counter() - started)
                print(f"  {i}/{len(files)} documents, {chunks} chunks ({rate:.0f} chunks/s)")
    finally:
        await services.aclose()
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "documents": len(files),
        "chunks": chunks,
        "formats": dict(sorted(kinds.items())),
        "hr_only_documents": sum(1 for _, _, g in files if g),
        "dense_model": settings.embeddings.dense_model,
        "sparse_model": settings.embeddings.sparse_model,
        "chunk_max_tokens": settings.ingestion.chunk_max_tokens,
        "build_seconds": round(time.perf_counter() - started),
    }


def main() -> None:
    if not (LARGE / "hr_only.txt").exists():
        raise SystemExit("Run scripts/build_large_corpus.py first.")
    os.environ.setdefault("INGEST_PARSE_TIMEOUT_S", "0")  # our own generated files
    os.environ.setdefault("LOG_LEVEL", "WARNING")
    os.environ.setdefault("LLM_PROVIDER", "ollama")  # no model calls are made
    with tempfile.TemporaryDirectory(prefix="kassist-index-") as tmp:
        workdir = Path(tmp)
        os.environ["INGEST_UPLOAD_DIR"] = str(workdir / "uploads")
        manifest = asyncio.run(build(workdir))
        shutil.rmtree(workdir / "uploads", ignore_errors=True)  # originals are not shipped
        (workdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(ARCHIVE, "w:gz", compresslevel=9) as tar:
            for item in ("qdrant", "kassist.db", "manifest.json"):
                tar.add(workdir / item, arcname=item)
    size = ARCHIVE.stat().st_size / 1_048_576
    print(json.dumps(manifest, indent=2))
    print(f"Wrote {ARCHIVE.relative_to(ROOT)} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
