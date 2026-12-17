"""Alembic environment. Runs only on a connection handed over by `kassist.db.migrate`
(`kassist db upgrade` or a store's first query): no alembic.ini, no second engine."""

from __future__ import annotations

from alembic import context

# Import every model module so autogenerate sees the full schema.
from kassist.auth import keys, ratelimit, users  # noqa: F401
from kassist.knowledge.registry import Base
from kassist.observability import interactions  # noqa: F401

connection = context.config.attributes.get("connection")
if connection is None:  # pragma: no cover - guard against the plain `alembic` CLI
    raise RuntimeError("Run migrations with `kassist db upgrade`, not the alembic CLI.")

context.configure(
    connection=connection,
    target_metadata=Base.metadata,
    render_as_batch=True,  # SQLite (tests, eval harness) cannot ALTER most things in place
    compare_type=True,
)
with context.begin_transaction():
    context.run_migrations()
