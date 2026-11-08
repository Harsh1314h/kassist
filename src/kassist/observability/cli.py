"""`kassist feedback export`: turn production feedback into golden-set candidates.

    kassist feedback export --rating down --out eval/datasets/candidates.jsonl

Candidates carry the redacted question, the answer that was given, its citations, the
user's comment and the trace id under `_review`. `facts` and `sources` are empty on
purpose: the dataset loader rejects the item until a reviewer fills them in from the
documents, so unreviewed production data can never silently become ground truth.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


def add_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    fb = sub.add_parser("feedback", help="user feedback on answers")
    fbsub = fb.add_subparsers(dest="feedback_command", required=True)
    export = fbsub.add_parser("export", help="export feedback as golden-set candidates (JSONL)")
    export.add_argument("--rating", choices=["up", "down", "all"], default="down")
    export.add_argument("--limit", type=int, default=500)
    export.add_argument("--out", default="eval/datasets/candidates_from_feedback.jsonl")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


async def export(args: argparse.Namespace) -> int:
    from kassist.core.config import Settings
    from kassist.knowledge.registry import DocumentRegistry
    from kassist.observability.interactions import InteractionStore, golden_candidate

    settings = Settings()
    registry = DocumentRegistry.from_url(settings.async_postgres_dsn)
    try:
        store = InteractionStore(registry.engine)
        items = await store.feedback(
            rating=None if args.rating == "all" else args.rating, limit=args.limit
        )
    finally:
        await registry.close()

    out = Path(args.out)
    lines = "".join(json.dumps(golden_candidate(i), ensure_ascii=False) + "\n" for i in items)
    await asyncio.to_thread(_write, out, lines)
    print(
        f"Wrote {len(items)} candidate(s) to {out} — review and fill in facts/sources.",
        file=sys.stderr,
    )
    return 0
