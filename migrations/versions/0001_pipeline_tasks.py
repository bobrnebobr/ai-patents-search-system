from alembic import op

revision = "0001_pipeline_tasks"
down_revision = None
branch_labels = None
depends_on = None


LEGACY_TASK_SCHEMA = """
CREATE TABLE IF NOT EXISTS pipeline_tasks (
    task_id UUID PRIMARY KEY,
    status TEXT NOT NULL,
    result_uri TEXT,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ
)
"""


def upgrade() -> None:
    op.execute(LEGACY_TASK_SCHEMA)


def downgrade() -> None:
    op.drop_table("pipeline_tasks")
