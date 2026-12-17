"""The ingestion worker: turns queued documents into indexed ones.

Runs as its own process (`kassist worker`, the `worker` service in Docker Compose) so a
heavy upload never slows down question answering, or as a loop inside the API for a
single-process setup on a laptop. Either way the queue lives in Postgres and the files
on disk, so nothing is lost when a process restarts:

* QUEUED documents are picked up in upload order;
* a document left in PROCESSING by a crashed worker is queued again once its lease
  expires, and marked FAILED after `max_attempts` interruptions (a file that crashes
  the parser every time must not loop forever).
"""

from __future__ import annotations

import asyncio
import time

from kassist.core.logging import get_logger
from kassist.ingestion.service import IngestionService
from kassist.knowledge.registry import DocumentStatus
from kassist.observability import metrics

log = get_logger(__name__)


class IngestionWorker:
    def __init__(
        self,
        service: IngestionService,
        *,
        poll_interval_s: float = 2.0,
        lease_s: float = 600.0,
        max_attempts: int = 3,
        sweep_interval_s: float = 60.0,
    ) -> None:
        self._service = service
        self._poll = poll_interval_s
        self._lease = lease_s
        self._max_attempts = max_attempts
        self._sweep_every = sweep_interval_s
        self._last_sweep = float("-inf")
        self._wake = asyncio.Event()

    def wake(self) -> None:
        """Process the next job now instead of at the next poll (called after an upload)."""
        self._wake.set()

    async def sweep(self) -> None:
        """Re-queue (or fail) jobs whose worker died, and publish the queue depth."""
        registry = self._service.registry
        requeued, failed = await registry.requeue_stale(self._lease, self._max_attempts)
        if requeued or failed:
            log.warning("worker.recovered", requeued=requeued, failed=failed)
        counts = await registry.count_by_status()
        for status in DocumentStatus:
            metrics.INGEST_QUEUE.labels(status=status.value).set(counts.get(status.value, 0))
        self._last_sweep = time.monotonic()

    async def run_once(self) -> bool:
        """Process at most one document. Returns True if there was one."""
        if time.monotonic() - self._last_sweep >= self._sweep_every:
            await self.sweep()
        record = await self._service.registry.claim_next()
        if record is None:
            return False
        result = await self._service.process(record.id, claimed=True)
        metrics.INGESTED_DOCUMENTS.labels(status=str(result.status)).inc()
        return True

    async def run(self, stop: asyncio.Event | None = None) -> None:
        stop = stop or asyncio.Event()
        log.info("worker.started", poll_s=self._poll, lease_s=self._lease)
        while not stop.is_set():
            try:
                busy = await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Database briefly unreachable, etc.: keep the worker alive and retry.
                log.exception("worker.error")
                busy = False
            if busy:
                continue
            self._wake.clear()
            waiters = [asyncio.ensure_future(self._wake.wait()), asyncio.ensure_future(stop.wait())]
            try:
                await asyncio.wait(waiters, timeout=self._poll, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for waiter in waiters:
                    waiter.cancel()
        log.info("worker.stopped")
