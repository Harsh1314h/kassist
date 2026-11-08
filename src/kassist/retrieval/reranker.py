"""Cross-encoder reranking.

Bi-encoder retrieval embeds query and chunk *separately*; it is fast but coarse. A
cross-encoder reads (query, chunk) *together* and scores true relevance — too slow
for the whole corpus, ideal for re-ordering the ~20 fused candidates.

On the sample corpus this is what fixes "hotel limit in Bengaluru": hybrid search
ranks the office-address row (keyword "Bengaluru") above the travel policy; the
cross-encoder understands the question is about hotel limits.

Performance (measured, 12-core laptop CPU, 20 real chunks): one big batch pads every
pair to the longest chunk and took ~2.4 s; scoring length-sorted with batch size 1
takes ~0.25 s with identical scores. MiniLM-L-6 matches L-12 on MS MARCO
(MRR@10 39.01 vs 39.02) at half the cost, so L-6 is the default.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

from kassist.knowledge.embeddings import LazyModel


@runtime_checkable
class Reranker(Protocol):
    @property
    def model_name(self) -> str: ...

    async def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


def score_length_sorted(
    score_batch: Callable[[list[str]], list[float]], texts: Sequence[str]
) -> list[float]:
    """Score texts shortest-first (so batches pad to similar lengths), then restore order."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_scores = score_batch([texts[i] for i in order])
    scores = [0.0] * len(texts)
    for position, original_index in enumerate(order):
        scores[original_index] = sorted_scores[position]
    return scores


class FastEmbedReranker:
    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        *,
        batch_size: int = 1,
        cache_dir: str | None = None,
    ) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model_name = model_name
        self._batch_size = batch_size
        self._model = LazyModel(TextCrossEncoder, model_name, cache_dir)

    @property
    def model_name(self) -> str:
        return self._model_name

    def _score(self, query: str, texts: Sequence[str]) -> list[float]:
        model = self._model.get()

        def batch(items: list[str]) -> list[float]:
            return [float(s) for s in model.rerank(query, items, batch_size=self._batch_size)]

        return score_length_sorted(batch, texts)

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return await asyncio.to_thread(self._score, query, texts)
