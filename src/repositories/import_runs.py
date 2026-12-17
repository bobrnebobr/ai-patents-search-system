from dataclasses import dataclass
from datetime import date
from typing import Literal

import asyncpg


@dataclass(frozen=True)
class ImportRun:
    id: int
    status: Literal["running", "succeeded", "failed"]
    next_start: int


@dataclass(frozen=True)
class ScheduleDates:
    last_success: date | None
    first_incomplete: date | None


class ImportRuns:
    def __init__(self, connection: asyncpg.Connection, source: str) -> None:
        self.connection = connection
        self.source = source

    async def lock(self) -> bool:
        return await self.connection.fetchval(
            "SELECT pg_try_advisory_lock(hashtextextended($1, 0))",
            f"ai-patent-radar:{self.source}",
        )

    async def schedule_dates(self, end: date) -> ScheduleDates:
        row = await self.connection.fetchrow(
            """
            SELECT max(date_to) FILTER (WHERE status='succeeded') AS last_success,
                   min(date_from) FILTER (WHERE status!='succeeded') AS first_incomplete
            FROM import_runs
            WHERE source=$1 AND scheduled AND date_to <= $2
            """,
            self.source,
            end,
        )
        return ScheduleDates(row["last_success"], row["first_incomplete"])

    async def claim(self, day: date, scheduled: bool) -> ImportRun:
        row = await self.connection.fetchrow(
            """
            INSERT INTO import_runs(source, date_from, date_to, status, scheduled)
            VALUES($1, $2, $2, 'running', $3)
            ON CONFLICT (source, date_from, date_to) DO UPDATE SET
                scheduled = import_runs.scheduled OR EXCLUDED.scheduled,
                status = CASE WHEN import_runs.status='succeeded'
                              THEN 'succeeded' ELSE 'running' END,
                finished_at = CASE WHEN import_runs.status='succeeded'
                                   THEN import_runs.finished_at END,
                error = NULL
            RETURNING id, status, next_start
            """,
            self.source,
            day,
            scheduled,
        )
        return ImportRun(row["id"], row["status"], row["next_start"])

    async def advance(self, run_id: int, next_start: int) -> None:
        await self.connection.execute(
            "UPDATE import_runs SET next_start=$2 WHERE id=$1", run_id, next_start
        )

    async def finish(self, run_id: int, error: str | None = None) -> None:
        await self.connection.execute(
            "UPDATE import_runs SET status=$2, finished_at=now(), error=$3 WHERE id=$1",
            run_id,
            "failed" if error is not None else "succeeded",
            error,
        )
