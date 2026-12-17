"""Database schema management (Alembic migrations shared by every store)."""

from kassist.db.migrate import current_revision, migrate

__all__ = ["current_revision", "migrate"]
