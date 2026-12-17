"""Parse untrusted files in a separate process with a time and memory limit.

The size limits in `limits.py` bound what a file may *contain*; they cannot bound a
parser stuck in a pathological loop (a crafted PDF can keep pypdf busy for hours) or a
library that allocates far more than the file suggests. A thread cannot be stopped, a
process can: each parse runs in a fresh child process that is killed when it overruns.

On Linux the child also gets an address-space limit (RLIMIT_AS), so a parser that tries
to allocate without bound fails with MemoryError instead of taking the server down.
"""

from __future__ import annotations

import asyncio
import multiprocessing
import sys
from collections.abc import Callable
from multiprocessing.pool import Pool
from typing import Any

from kassist.ingestion.errors import IngestionError
from kassist.ingestion.limits import ParseLimits
from kassist.ingestion.loaders import load_document
from kassist.ingestion.models import ParsedDocument


class ParseTimeoutError(IngestionError):
    pass


def _limit_memory(max_bytes: int) -> None:  # pragma: no cover - runs in the child
    if max_bytes > 0 and sys.platform.startswith("linux"):
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (max_bytes, max_bytes))


def _parse(data: bytes, source_name: str, limits: ParseLimits) -> ParsedDocument:
    try:
        return load_document(data, source_name, limits)
    except MemoryError:  # pragma: no cover - needs RLIMIT_AS
        raise IngestionError("Document needs more memory to parse than allowed") from None


def run_isolated[T](
    fn: Callable[..., T], args: tuple[Any, ...], *, timeout_s: float, max_memory: int = 0
) -> T:
    """Run `fn(*args)` in a fresh child process; kill it after `timeout_s` seconds.
    `fn` must be importable by module path (spawned children re-import it)."""
    ctx = multiprocessing.get_context("spawn")  # no inherited threads, sockets or models
    pool: Pool = ctx.Pool(1, initializer=_limit_memory, initargs=(max_memory,))
    try:
        job = pool.apply_async(fn, args)
        try:
            return job.get(timeout=timeout_s)
        except multiprocessing.TimeoutError:
            raise ParseTimeoutError(
                f"Parsing took longer than {timeout_s:.0f} s and was stopped. The file may be "
                "damaged or unusually complex; try exporting it again or splitting it."
            ) from None
    finally:
        pool.terminate()
        pool.join()


async def parse_isolated(
    data: bytes,
    source_name: str,
    limits: ParseLimits,
    *,
    timeout_s: float,
    max_memory_bytes: int = 0,
) -> ParsedDocument:
    return await asyncio.to_thread(
        run_isolated,
        _parse,
        (data, source_name, limits),
        timeout_s=timeout_s,
        max_memory=max_memory_bytes,
    )
