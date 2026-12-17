"""Initial schema: documents, API keys, audit log and feedback.

Idempotent on purpose: databases created before migrations existed already have some
or all of these tables (each store used to run `create_all` for its own tables), so
only the missing ones are created.

Revision ID: 0001
Revises:
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TZ = sa.DateTime(timezone=True)


def _missing(table: str) -> bool:
    return not sa.inspect(op.get_bind()).has_table(table)


def upgrade() -> None:
    if _missing("documents"):
        op.create_table(
            "documents",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("source_name", sa.String(512), nullable=False),
            sa.Column("content_hash", sa.String(64), nullable=False),
            sa.Column("source_type", sa.String(16), nullable=False),
            sa.Column("title", sa.String(512), nullable=True),
            sa.Column("status", sa.String(16), nullable=False),
            sa.Column("error", sa.Text(), nullable=True),
            sa.Column("size_bytes", sa.Integer(), nullable=False),
            sa.Column("chunk_count", sa.Integer(), nullable=False),
            sa.Column("acl_groups", sa.JSON(), nullable=False),
            sa.Column("created_at", TZ, nullable=False),
            sa.Column("updated_at", TZ, nullable=False),
        )
        op.create_index("ix_documents_source_name", "documents", ["source_name"], unique=True)
        op.create_index("ix_documents_content_hash", "documents", ["content_hash"])
        op.create_index("ix_documents_status", "documents", ["status"])

    if _missing("api_keys"):
        op.create_table(
            "api_keys",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("name", sa.String(128), nullable=False),
            sa.Column("key_prefix", sa.String(12), nullable=False),
            sa.Column("key_hash", sa.String(64), nullable=False),
            sa.Column("groups", sa.JSON(), nullable=False),
            sa.Column("role", sa.String(16), nullable=False),
            sa.Column("created_at", TZ, nullable=False),
            sa.Column("revoked_at", TZ, nullable=True),
        )
        op.create_index("ix_api_keys_key_hash", "api_keys", ["key_hash"], unique=True)

    if _missing("interactions"):
        op.create_table(
            "interactions",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("created_at", TZ, nullable=False),
            sa.Column("request_id", sa.String(128), nullable=True),
            sa.Column("trace_id", sa.String(32), nullable=True),
            sa.Column("question", sa.Text(), nullable=False),
            sa.Column("answer", sa.Text(), nullable=False),
            sa.Column("status", sa.String(16), nullable=False),
            sa.Column("refusal_reason", sa.String(32), nullable=True),
            sa.Column("grounded", sa.Boolean(), nullable=False),
            sa.Column("grounding_score", sa.Float(), nullable=False),
            sa.Column("retrieval_score", sa.Float(), nullable=True),
            sa.Column("citations", sa.JSON(), nullable=False),
            sa.Column("guardrails", sa.JSON(), nullable=False),
            sa.Column("acl_groups", sa.JSON(), nullable=False),
            sa.Column("prompt_version", sa.String(32), nullable=False),
            sa.Column("model", sa.String(128), nullable=True),
            sa.Column("input_tokens", sa.Integer(), nullable=False),
            sa.Column("output_tokens", sa.Integer(), nullable=False),
            sa.Column("latency_ms", sa.Float(), nullable=False),
        )
        op.create_index("ix_interactions_created_at", "interactions", ["created_at"])
        op.create_index("ix_interactions_trace_id", "interactions", ["trace_id"])
        op.create_index("ix_interactions_status", "interactions", ["status"])

    if _missing("feedback"):
        op.create_table(
            "feedback",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column(
                "interaction_id",
                sa.String(36),
                sa.ForeignKey("interactions.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("rating", sa.String(8), nullable=False),
            sa.Column("comment", sa.Text(), nullable=True),
            sa.Column("created_at", TZ, nullable=False),
        )
        op.create_index("ix_feedback_interaction_id", "feedback", ["interaction_id"], unique=True)
        op.create_index("ix_feedback_rating", "feedback", ["rating"])


def downgrade() -> None:
    for table in ("feedback", "interactions", "api_keys", "documents"):
        op.drop_table(table)
