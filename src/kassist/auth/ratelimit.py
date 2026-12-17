"""Request rate limits shared by every API replica (Postgres-backed).

An in-process limiter is exact for one process but lets N replicas accept N times the
limit. This one keeps per-minute counters in the shared database and estimates a
sliding window from the current and previous minute — the approach popularised by
Cloudflare: `previous * (1 - elapsed fraction) + current`. One upsert and one read per
request; old counters are pruned opportunistically.

If the database is unreachable the limiter allows the request (and logs): an outage of
the rate limiter must not become an outage of the product.
"""

from __future__ import annotations

import random
import time

from sqlalchemy import Integer, String, delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from kassist.core.logging import get_logger
from kassist.knowledge.registry import Base

log = get_logger(__name__)
WINDOW_S = 60


class RateLimitCounter(Base):
    __tablename__ = "rate_limits"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    window: Mapped[int] = mapped_column(Integer, primary_key=True)  # epoch minute
    count: Mapped[int] = mapped_column(Integer, default=0)


class DatabaseRateLimiter:
    def __init__(self, engine: AsyncEngine, per_minute: int) -> None:
        self._engine = engine
        self._sessions = async_sessionmaker(engine, expire_on_commit=False)
        self._limit = per_minute
        self._ready = False

    async def acheck(self, key: str) -> float | None:
        """Records a hit; returns seconds to wait if over the limit, else None."""
        if self._limit <= 0:
            return None
        try:
            return await self._check(key[:128])
        except Exception as exc:
            log.error("ratelimit.unavailable", error=type(exc).__name__)
            return None

    async def _check(self, key: str) -> float | None:
        if not self._ready:
            from kassist.db import migrate

            await migrate(self._engine)
            self._ready = True
        now = time.time()
        window = int(now // WINDOW_S)
        insert = pg_insert if self._engine.dialect.name == "postgresql" else sqlite_insert
        upsert = (
            insert(RateLimitCounter)
            .values(key=key, window=window, count=1)
            .on_conflict_do_update(
                index_elements=["key", "window"],
                set_={"count": RateLimitCounter.count + 1},
            )
            .returning(RateLimitCounter.count)
        )
        async with self._sessions() as session, session.begin():
            current = int((await session.execute(upsert)).scalar_one())
            previous = await session.scalar(
                select(RateLimitCounter.count).where(
                    RateLimitCounter.key == key, RateLimitCounter.window == window - 1
                )
            )
            if random.random() < 0.01:  # noqa: S311 - housekeeping, not security
                await session.execute(
                    delete(RateLimitCounter).where(RateLimitCounter.window < window - 1)
                )
        elapsed = (now % WINDOW_S) / WINDOW_S
        estimate = (previous or 0) * (1 - elapsed) + current
        if estimate > self._limit:
            return max(WINDOW_S - (now % WINDOW_S), 1.0)
        return None
