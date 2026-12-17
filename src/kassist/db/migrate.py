"""Run Alembic migrations against the shared database.

Every store (document registry, API keys, audit log, rate limits, users) calls
`migrate(engine)` lazily before its first query, so the API can start while Postgres is
still booting and a fresh database needs no manual step. Operators can also run
`kassist db upgrade` explicitly, e.g. before rolling out a new version.

Safe to call concurrently: within a process an asyncio lock serialises callers, and on
Postgres a transaction-scoped advisory lock serialises the API and worker processes.
Databases created before migrations existed (tables made by `create_all`) are adopted:
revision 0001 only creates the tables that are missing.
"""

from __future__ import annotations

import asyncio
import weakref
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import Connection, Engine, text
from sqlalchemy.ext.asyncio import AsyncEngine

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_ADVISORY_LOCK_ID = 724_110_001  # arbitrary constant, unique to kassist

# Keyed by the engine object itself, weakly: an id() could be reused by a new engine
# (a different database) once the old one is garbage collected.
_done: weakref.WeakSet[Engine] = weakref.WeakSet()
_locks: weakref.WeakKeyDictionary[Engine, asyncio.Lock] = weakref.WeakKeyDictionary()


def alembic_config(connection: Connection | None = None) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    if connection is not None:
        cfg.attributes["connection"] = connection
    return cfg


def _upgrade(connection: Connection, revision: str) -> None:
    command.upgrade(alembic_config(connection), revision)


async def migrate(engine: AsyncEngine, revision: str = "head") -> None:
    key = engine.sync_engine
    if revision == "head" and key in _done:
        return
    lock = _locks.setdefault(key, asyncio.Lock())
    async with lock:
        if revision == "head" and key in _done:
            return
        async with engine.begin() as conn:
            if conn.dialect.name == "postgresql":
                await conn.execute(text(f"SELECT pg_advisory_xact_lock({_ADVISORY_LOCK_ID})"))
            await conn.run_sync(_upgrade, revision)
        if revision == "head":
            _done.add(key)


async def current_revision(engine: AsyncEngine) -> str | None:
    def _current(connection: Connection) -> str | None:
        return MigrationContext.configure(connection).get_current_revision()

    async with engine.connect() as conn:
        return await conn.run_sync(_current)
