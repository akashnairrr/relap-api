"""drop the demo race

Revision ID: 5b1e0c9d2a47
Revises: 773e0bcca24e
Create Date: 2026-12-13 10:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "5b1e0c9d2a47"
down_revision: str | None = "773e0bcca24e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # The demo race lived in season 0; its model goes with it (ON DELETE CASCADE).
    op.execute("DELETE FROM races WHERE season = 0")
    op.execute("DELETE FROM precompute_runs WHERE season = 0")
    op.drop_column("races", "is_demo")


def downgrade() -> None:
    op.add_column("races", sa.Column("is_demo", sa.Boolean(), server_default="false", nullable=False))
