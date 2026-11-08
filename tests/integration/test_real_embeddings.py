"""Real FastEmbed models (downloads ~90 MB on first run). Opt-in:

uv run pytest -m integration
"""

from __future__ import annotations

import math
import os

import pytest

from kassist.knowledge.embeddings import FastEmbedDense, FastEmbedSparse

pytestmark = pytest.mark.integration

CACHE = os.environ.get("EMBED_CACHE_DIR", os.path.abspath("models"))


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


async def test_dense_embeddings_capture_meaning() -> None:
    dense = FastEmbedDense(cache_dir=CACHE)
    leave, laptop = await dense.embed_documents(
        ["Employees receive 24 days of paid annual leave.", "Laptops must use disk encryption."]
    )
    query = await dense.embed_query("How much vacation time do I get?")

    assert dense.dimension == len(leave) == 384
    assert _cos(query, leave) > _cos(query, laptop)  # "vacation" ≈ "annual leave"


async def test_sparse_embeddings_match_exact_terms() -> None:
    sparse = FastEmbedSparse(cache_dir=CACHE)
    (doc,) = await sparse.embed_documents(["SKU ORB-CAM-200 has a 36 month warranty"])
    query = await sparse.embed_query("ORB-CAM-200 warranty")

    assert len(doc.indices) == len(doc.values) > 0
    assert set(query.indices) & set(doc.indices)  # shared exact tokens


async def test_reranker_prefers_the_answering_passage_and_keeps_order() -> None:
    from kassist.retrieval.reranker import FastEmbedReranker

    reranker = FastEmbedReranker(cache_dir=CACHE)
    texts = [
        "City: Bengaluru | Address: Orbitra Tower, Outer Ring Road | Seat capacity: 650",
        "Nightly hotel limits, including taxes: Tier 1 cities (Mumbai, Delhi NCR, Bengaluru) "
        "INR 9,000; Tier 2 cities INR 6,000.",
        "Write me a poem about the ocean waves.",
    ]
    scores = await reranker.score("What is the hotel limit per night in Bengaluru?", texts)

    assert len(scores) == 3
    assert scores[1] == max(scores)  # the hotel policy, not the office address
    assert scores[2] == min(scores)
