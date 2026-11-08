"""Dense + sparse embedders behind small protocols.

* **Dense** (`BAAI/bge-small-en-v1.5`, 384-d) captures meaning: "time off" ≈ "leave".
* **Sparse** (`Qdrant/bm25`) captures exact terms: SKUs, policy codes, names.

Hybrid retrieval (Phase 2) fuses both. Both models run locally on CPU through
FastEmbed (ONNX Runtime) — no API key, no per-token cost, no PyTorch install.
Models load lazily on first use and inference runs in a worker thread so the
event loop is never blocked.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class SparseVector:
    indices: list[int]
    values: list[float]


@runtime_checkable
class DenseEmbedder(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class SparseEmbedder(Protocol):
    @property
    def model_name(self) -> str: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]: ...

    async def embed_query(self, text: str) -> SparseVector: ...


class LazyModel:
    """Thread-safe lazy loader: the first caller downloads/loads, others wait."""

    def __init__(self, factory: Any, model_name: str, cache_dir: str | None) -> None:
        self._factory = factory
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model: Any = None
        self._lock = threading.Lock()

    def get(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._factory(
                        model_name=self._model_name, cache_dir=self._cache_dir
                    )
        return self._model


class FastEmbedDense:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        batch_size: int = 32,
        cache_dir: str | None = None,
    ) -> None:
        from fastembed import TextEmbedding

        self._model_name = model_name
        self._batch_size = batch_size
        self._model = LazyModel(TextEmbedding, model_name, cache_dir)
        self._dimension: int = TextEmbedding.get_embedding_size(model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _passages(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.get().passage_embed(list(texts), batch_size=self._batch_size)
        return [v.tolist() for v in vectors]

    def _query(self, text: str) -> list[float]:
        # bge models want an instruction prefix on queries; FastEmbed adds it here.
        return [float(x) for x in next(iter(self._model.get().query_embed(text)))]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._passages, texts)

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._query, text)


class FastEmbedSparse:
    def __init__(
        self,
        model_name: str = "Qdrant/bm25",
        *,
        batch_size: int = 32,
        cache_dir: str | None = None,
    ) -> None:
        from fastembed import SparseTextEmbedding

        self._model_name = model_name
        self._batch_size = batch_size
        self._model = LazyModel(SparseTextEmbedding, model_name, cache_dir)

    @property
    def model_name(self) -> str:
        return self._model_name

    @staticmethod
    def _convert(raw: Any) -> SparseVector:
        return SparseVector(indices=raw.indices.tolist(), values=raw.values.tolist())

    def _passages(self, texts: Sequence[str]) -> list[SparseVector]:
        raw = self._model.get().passage_embed(list(texts), batch_size=self._batch_size)
        return [self._convert(r) for r in raw]

    def _query(self, text: str) -> SparseVector:
        return self._convert(next(iter(self._model.get().query_embed(text))))

    async def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return await asyncio.to_thread(self._passages, texts)

    async def embed_query(self, text: str) -> SparseVector:
        return await asyncio.to_thread(self._query, text)
