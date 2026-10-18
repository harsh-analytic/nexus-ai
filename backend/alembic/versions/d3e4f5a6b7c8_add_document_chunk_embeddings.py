"""add document chunk embeddings

Revision ID: d3e4f5a6b7c8
Revises: 2af91e1114c9
Create Date: 2026-10-15

"""
from typing import Sequence, Union

from alembic import op
from pgvector.sqlalchemy import VECTOR
import sqlalchemy as sa


revision: str = "d3e4f5a6b7c8"
down_revision: Union[str, Sequence[str], None] = "2af91e1114c9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Enable pgvector and add nullable, backwards-compatible metadata."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column(
        "document_chunks",
        sa.Column("embedding", VECTOR(384), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("embedding_model", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("embedding_revision", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column(
            "embedding_status",
            sa.String(length=20),
            nullable=False,
            server_default="pending",
        ),
    )
    op.add_column(
        "document_chunks",
        sa.Column(
            "embedding_attempts",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    op.add_column(
        "document_chunks",
        sa.Column("embedding_last_error", sa.Text(), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("embedding_next_retry_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("embedding_updated_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    """Remove only columns owned by this migration; preserve the shared extension."""
    op.drop_column("document_chunks", "embedding_updated_at")
    op.drop_column("document_chunks", "embedding_next_retry_at")
    op.drop_column("document_chunks", "embedding_last_error")
    op.drop_column("document_chunks", "embedding_attempts")
    op.drop_column("document_chunks", "embedding_status")
    op.drop_column("document_chunks", "embedding_revision")
    op.drop_column("document_chunks", "embedding_model")
    op.drop_column("document_chunks", "embedding")
