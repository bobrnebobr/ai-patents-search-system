from uuid import UUID

import asyncpg


class TaskRepository:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    async def initialize(self) -> None:
        conn = await asyncpg.connect(self.database_url)
        try:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pipeline_tasks (
                    task_id UUID PRIMARY KEY,
                    status TEXT NOT NULL,
                    result_uri TEXT,
                    error TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    finished_at TIMESTAMPTZ
                )
                """
            )
        finally:
            await conn.close()

    async def create_pending(self, task_id: UUID) -> None:
        conn = await asyncpg.connect(self.database_url)
        try:
            await conn.execute(
                "INSERT INTO pipeline_tasks(task_id, status) VALUES($1, 'PENDING')",
                task_id,
            )
        finally:
            await conn.close()

    async def remove_pending(self, task_id: UUID) -> None:
        conn = await asyncpg.connect(self.database_url)
        try:
            await conn.execute(
                "DELETE FROM pipeline_tasks WHERE task_id=$1 AND status='PENDING'", task_id
            )
        finally:
            await conn.close()

    async def result_uri(self, task_id: UUID) -> str | None:
        conn = await asyncpg.connect(self.database_url)
        try:
            return await conn.fetchval(
                "SELECT result_uri FROM pipeline_tasks WHERE task_id=$1 AND status='DONE'",
                task_id,
            )
        finally:
            await conn.close()

    async def mark_done(self, task_id: UUID, result_uri: str) -> None:
        conn = await asyncpg.connect(self.database_url)
        try:
            await conn.execute(
                """UPDATE pipeline_tasks SET status='DONE', result_uri=$2,
                   finished_at=now(), error=NULL WHERE task_id=$1""",
                task_id,
                result_uri,
            )
        finally:
            await conn.close()
