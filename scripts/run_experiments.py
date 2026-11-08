"""Retrieval experiments: one hermetic eval run per configuration, then a comparison table.

Retrieval suite only (deterministic, no LLM), so it is free and reproducible:

    uv run python scripts/run_experiments.py

Writes eval/reports/exp_<name>.json|md for each config and prints a Markdown table
that is pasted into docs/evaluation.md.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

EXPERIMENTS: list[tuple[str, list[str]]] = [
    ("dense_only", ["RETRIEVAL_MODE=dense", "RETRIEVAL_RERANK_ENABLED=false"]),
    ("bm25_only", ["RETRIEVAL_MODE=sparse", "RETRIEVAL_RERANK_ENABLED=false"]),
    ("hybrid", ["RETRIEVAL_MODE=hybrid", "RETRIEVAL_RERANK_ENABLED=false"]),
    ("hybrid_rerank_L6", []),  # the shipped default
    ("hybrid_rerank_L12", ["RETRIEVAL_RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-12-v2"]),
    ("chunks_200", ["INGEST_CHUNK_MAX_TOKENS=200", "INGEST_CHUNK_OVERLAP_TOKENS=30"]),
    ("chunks_800", ["INGEST_CHUNK_MAX_TOKENS=800", "INGEST_CHUNK_OVERLAP_TOKENS=100"]),
]
COLUMNS = ["hit_at_1", "hit_at_3", "mrr", "ndcg_at_6", "context_fact_recall", "latency_p50_ms"]


def main() -> int:
    rows = []
    for name, overrides in EXPERIMENTS:
        cmd = ["kassist", "eval", "run", "--suites", "retrieval", "--name", f"exp_{name}"]
        for o in overrides:
            cmd += ["--set", o]
        print(f"running {name} ...", file=sys.stderr, flush=True)
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
        if done.returncode != 0:
            print(done.stderr[-2000:], file=sys.stderr)
            return done.returncode
        report = json.loads(Path(f"eval/reports/exp_{name}.json").read_text(encoding="utf-8"))
        rows.append((name, report["metrics"]["retrieval"]))

    print("| config | " + " | ".join(COLUMNS) + " |")
    print("|---|" + "---|" * len(COLUMNS))
    for name, metrics in rows:
        cells = [
            f"{metrics[c]:.0f} ms" if c == "latency_p50_ms" else f"{metrics[c]:.3f}"
            for c in COLUMNS
        ]
        print(f"| {name} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
