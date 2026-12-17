"""Durable ingestion, audit identity and expiring API keys.

* documents.attempts / uploaded_by - the worker retries interrupted jobs a bounded
  number of times; uploads record which principal submitted them.
* interactions.principal_id / principal_name - the audit log records who asked,
  not only which groups they had.
* api_keys.expires_at / last_used_at - keys can expire; admins see stale keys.

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

TZ = sa.DateTime(timezone=True)


def upgrade() -> None:
    with op.batch_alter_table("documents") as batch:
        batch.add_column(sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("uploaded_by", sa.String(128), nullable=True))
    with op.batch_alter_table("interactions") as batch:
        batch.add_column(sa.Column("principal_id", sa.String(64), nullable=True))
        batch.add_column(sa.Column("principal_name", sa.String(128), nullable=True))
        batch.create_index("ix_interactions_principal_id", ["principal_id"])
    with op.batch_alter_table("api_keys") as batch:
        batch.add_column(sa.Column("expires_at", TZ, nullable=True))
        batch.add_column(sa.Column("last_used_at", TZ, nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("api_keys") as batch:
        batch.drop_column("last_used_at")
        batch.drop_column("expires_at")
    with op.batch_alter_table("interactions") as batch:
        batch.drop_index("ix_interactions_principal_id")
        batch.drop_column("principal_name")
        batch.drop_column("principal_id")
    with op.batch_alter_table("documents") as batch:
        batch.drop_column("uploaded_by")
        batch.drop_column("attempts")
