"""Escalations and resolutions.

Creates only the tables that are missing, so a database made before migrations existed (by
``create_all``) is taken over as it is.

Revision ID: support_desk_0001
Revises:
Created: 2026-12-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "support_desk_0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    existing = set(sa.inspect(op.get_bind()).get_table_names())
    if "escalations" not in existing:
        op.create_table(
            "escalations",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("ticket_id", sa.String(64), nullable=False, unique=True),
            sa.Column("customer_email", sa.String(320), nullable=False),
            sa.Column("topic", sa.String(32), nullable=False),
            sa.Column("urgency", sa.String(16), nullable=False),
            sa.Column("reason", sa.Text(), nullable=False),
            sa.Column("summary", sa.Text(), nullable=False),
            sa.Column("created_at", sa.String(40), nullable=False),
            sa.Column("status", sa.String(16), nullable=False),
            sa.Column("resolved_by", sa.String(200)),
            sa.Column("resolved_at", sa.String(40)),
        )
        op.create_index("ix_escalations_status", "escalations", ["status"])
    if "resolutions" not in existing:
        op.create_table(
            "resolutions",
            sa.Column("ticket_id", sa.String(64), primary_key=True),
            sa.Column("resolution", sa.Text(), nullable=False),
            sa.Column("created_at", sa.String(40), nullable=False),
        )


def downgrade() -> None:
    op.drop_table("resolutions")
    op.drop_table("escalations")
