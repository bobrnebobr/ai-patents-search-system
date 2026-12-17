import json
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from hashlib import sha256
from uuid import UUID

import asyncpg

from src.repositories.patents import PatentRepository
from src.repositories.postgres import advisory_lock_key, connect
from src.schemas import (
    PatentIndexRecord,
    TaskMessage,
    TaskMetrics,
    TaskResult,
    TaskResultReference,
    TaskState,
)
from src.schemas.patents import InvalidIndexInput

EXPECTED_REVISION = "0002_task_results_and_imports"
DATABASE_ERRORS = (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError)


class TaskConflictError(RuntimeError):
    pass


class TaskPublication:
    def __init__(self, conn: asyncpg.Connection, task_id: UUID) -> None:
        self.conn = conn
        self.task_id = task_id

    async def stage(self, message: TaskMessage, delay: float) -> tuple[bool, bool]:
        body = message.model_dump(mode="json", exclude={"created_at", "task_id"})
        fingerprint = sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        payload = message.model_dump(mode="json")
        payload["_publish_headers"] = message.publish_headers()
        inserted = await self.conn.fetchval(
            """
            INSERT INTO pipeline_tasks (
                task_id, status, task_type, created_at, message_fingerprint,
                publish_payload, publish_retry_at
            ) VALUES ($1, 'PENDING', $2, $3, $4, $5, now() + make_interval(secs => $6))
            ON CONFLICT (task_id) DO NOTHING RETURNING TRUE
            """,
            self.task_id,
            message.task_type,
            message.created_at,
            fingerprint,
            json.dumps(payload),
            delay,
        )
        if inserted:
            return True, True

        record = await self.conn.fetchrow(
            """
            SELECT message_fingerprint, task_type, publish_payload,
                   (status='PENDING' AND publish_payload IS NOT NULL) AS needs_publish
            FROM pipeline_tasks WHERE task_id=$1
            """,
            self.task_id,
        )
        if record["task_type"] != message.task_type or record["message_fingerprint"] not in (
            None,
            fingerprint,
        ):
            raise TaskConflictError("task ID is already associated with another request")
        if record["needs_publish"] and record["publish_payload"]:
            saved_message = self._decode_payload(record["publish_payload"])
            message.remember_publish_headers(saved_message.publish_headers())
            message.created_at = saved_message.created_at
        return False, record["needs_publish"]

    async def due_message(self) -> TaskMessage | None:
        payload = await self.conn.fetchval(
            """
            SELECT publish_payload FROM pipeline_tasks
            WHERE task_id=$1 AND status='PENDING' AND publish_retry_at <= now()
            """,
            self.task_id,
        )
        return self._decode_payload(payload) if payload else None

    @staticmethod
    def _decode_payload(payload: str) -> TaskMessage:
        data = json.loads(payload)
        headers = data.pop("_publish_headers", {})
        message = TaskMessage.model_validate(data)
        message.remember_publish_headers(headers)
        return message

    async def confirm(self) -> None:
        await self.conn.execute(
            "UPDATE pipeline_tasks SET publish_payload=NULL, publish_retry_at=NULL "
            "WHERE task_id=$1",
            self.task_id,
        )

    async def retry_later(self, delay: float) -> None:
        await self.conn.execute(
            """
            UPDATE pipeline_tasks SET publish_retry_at=now() + make_interval(secs => $2)
            WHERE task_id=$1 AND publish_payload IS NOT NULL
            """,
            self.task_id,
            delay,
        )

    async def remove_pending(self) -> None:
        await self.conn.execute(
            "DELETE FROM pipeline_tasks WHERE task_id=$1 AND status='PENDING' AND attempts=0",
            self.task_id,
        )


class TaskRepository:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.patents = PatentRepository(database_url)

    async def initialize(self) -> None:
        async with connect(self.database_url) as conn:
            tables_ready = await conn.fetchval(
                """
                SELECT to_regclass('alembic_version') IS NOT NULL
                   AND to_regclass('pipeline_tasks') IS NOT NULL
                   AND to_regclass('task_results') IS NOT NULL
                   AND to_regclass('patents') IS NOT NULL
                   AND to_regclass('import_runs') IS NOT NULL
                """
            )
            version = None
            if tables_ready:
                versions = await conn.fetch("SELECT version_num FROM alembic_version")
                if len(versions) == 1:
                    version = versions[0]["version_num"]
            if version != EXPECTED_REVISION:
                raise RuntimeError(
                    f"Database schema requires Alembic revision {EXPECTED_REVISION}. "
                    "Run 'alembic upgrade head' before starting the application."
                )

    @asynccontextmanager
    async def publication(self, task_id: UUID) -> AsyncIterator[TaskPublication]:
        async with connect(self.database_url) as conn:
            await conn.execute("SELECT pg_advisory_lock($1)", advisory_lock_key("publish", task_id))
            yield TaskPublication(conn, task_id)

    async def due_publications(self) -> list[UUID]:
        async with connect(self.database_url) as conn:
            records = await conn.fetch(
                """
                SELECT task_id FROM pipeline_tasks
                WHERE status='PENDING' AND publish_payload IS NOT NULL AND publish_retry_at <= now()
                ORDER BY publish_retry_at LIMIT 20
                """
            )
            return [record["task_id"] for record in records]

    async def get_task(self, task_id: UUID) -> TaskState | None:
        async with connect(self.database_url) as conn:
            record = await conn.fetchrow(
                """
                SELECT task_id, task_type, status, attempts, created_at, started_at,
                       finished_at, result_uri, error
                FROM pipeline_tasks WHERE task_id=$1
                """,
                task_id,
            )
        return TaskState.model_validate(dict(record)) if record else None

    async def get_result(self, task_id: UUID) -> TaskResult | TaskResultReference | None:
        async with connect(self.database_url) as conn:
            record = await conn.fetchrow(
                """
                SELECT t.task_id, t.task_type, t.result_uri,
                       COALESCE(t.finished_at, t.created_at) AS finished_at, r.payload
                FROM pipeline_tasks t LEFT JOIN task_results r USING (task_id)
                WHERE t.task_id=$1 AND t.status='DONE'
                """,
                task_id,
            )
        if record is None:
            return None
        if record["payload"] is not None:
            return TaskResult.model_validate_json(record["payload"])
        return TaskResultReference.model_validate(dict(record))

    async def metrics(self) -> TaskMetrics:
        async with connect(self.database_url) as conn:
            record = await conn.fetchrow(
                """
                SELECT count(*) FILTER (WHERE status='PENDING') AS pending,
                       count(*) FILTER (WHERE status='PROCESSING') AS processing,
                       count(*) FILTER (WHERE status='DONE') AS done,
                       count(*) FILTER (WHERE status='FAILED') AS failed,
                       extract(epoch FROM (now() - min(created_at)
                           FILTER (WHERE status='PENDING'))) AS oldest_pending_age_seconds,
                       extract(epoch FROM avg(finished_at - started_at)
                           FILTER (WHERE status IN ('DONE', 'FAILED')))
                           AS average_processing_seconds,
                       (SELECT max(finished_at) FROM import_runs WHERE status='succeeded')
                           AS last_successful_import_at
                FROM pipeline_tasks
                """
            )
        return TaskMetrics(
            counts={
                "PENDING": record["pending"],
                "PROCESSING": record["processing"],
                "DONE": record["done"],
                "FAILED": record["failed"],
            },
            oldest_pending_age_seconds=record["oldest_pending_age_seconds"],
            average_processing_seconds=record["average_processing_seconds"],
            last_successful_import_at=record["last_successful_import_at"],
        )

    @asynccontextmanager
    async def processing(
        self, message: TaskMessage, *, max_attempts: int
    ) -> AsyncIterator[int | None]:
        task_id = message.task_id
        async with connect(self.database_url) as conn:
            await conn.execute("SELECT pg_advisory_lock($1)", advisory_lock_key("process", task_id))
            await conn.execute(
                """
                INSERT INTO pipeline_tasks (task_id, status, task_type, created_at)
                VALUES ($1, 'PENDING', $2, $3) ON CONFLICT (task_id) DO NOTHING
                """,
                task_id,
                message.task_type,
                message.created_at,
            )
            attempt = await conn.fetchval(
                """
                UPDATE pipeline_tasks
                SET status='PROCESSING', attempts=attempts+1, error=NULL,
                    started_at=COALESCE(started_at, now()),
                    publish_payload=NULL, publish_retry_at=NULL
                WHERE task_id=$1 AND status IN ('PENDING', 'PROCESSING') AND attempts < $2
                RETURNING attempts
                """,
                task_id,
                max_attempts,
            )
            if attempt is None:
                await conn.execute(
                    """
                    UPDATE pipeline_tasks
                    SET status='FAILED', finished_at=now(),
                        error=COALESCE(error, 'Processing attempt limit reached'),
                        publish_payload=NULL, publish_retry_at=NULL
                    WHERE task_id=$1 AND status IN ('PENDING', 'PROCESSING')
                    """,
                    task_id,
                )
                yield None
                return

            try:
                yield attempt
            except Exception as error:
                failed = isinstance(error, InvalidIndexInput) or attempt >= max_attempts
                await conn.execute(
                    """
                    UPDATE pipeline_tasks SET status=$2, error=$3,
                        finished_at=CASE WHEN $2='FAILED' THEN now() END
                    WHERE task_id=$1 AND status='PROCESSING'
                    """,
                    task_id,
                    "FAILED" if failed else "PENDING",
                    f"Processing failed ({type(error).__name__})",
                )
                raise

    def indexing(self, patent_ids: Sequence[str]) -> AbstractAsyncContextManager[None]:
        return self.patents.indexing(patent_ids)

    async def indexed_hashes(self, collection: str, patent_ids: Sequence[str]) -> dict[str, str]:
        return await self.patents.indexed_hashes(collection, patent_ids)

    async def save_result(
        self,
        result: TaskResult,
        result_uri: str | None = None,
        *,
        index_records: Sequence[PatentIndexRecord] = (),
    ) -> None:
        result = result.model_copy(update={"result_uri": result_uri or result.result_uri})
        async with connect(self.database_url) as conn, conn.transaction():
            updated = await conn.fetchval(
                """
                UPDATE pipeline_tasks SET status='DONE', result_uri=$2, finished_at=$3, error=NULL,
                    publish_payload=NULL, publish_retry_at=NULL
                WHERE task_id=$1 AND status='PROCESSING' AND task_type=$4 RETURNING TRUE
                """,
                result.task_id,
                result.result_uri,
                result.finished_at,
                result.task_type,
            )
            if not updated:
                raise TaskConflictError("task is not processing or its type changed")

            await conn.execute(
                "INSERT INTO task_results (task_id, payload) VALUES ($1, $2)",
                result.task_id,
                result.model_dump_json(),
            )
            if index_records:
                await conn.executemany(
                    """
                    INSERT INTO patents (
                        collection, patent_id, title, abstract, metadata,
                        content_hash, encoder_version, task_id, indexed_at
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                    ON CONFLICT (collection, patent_id) DO UPDATE SET
                        title=excluded.title, abstract=excluded.abstract,
                        metadata=excluded.metadata, content_hash=excluded.content_hash,
                        encoder_version=excluded.encoder_version, task_id=excluded.task_id,
                        indexed_at=excluded.indexed_at
                    WHERE patents.content_hash IS DISTINCT FROM excluded.content_hash
                    """,
                    [
                        (
                            item.collection,
                            item.patent.patent_id,
                            item.patent.title,
                            item.patent.abstract,
                            json.dumps(item.patent.model_dump(mode="json")["metadata"]),
                            item.content_hash,
                            item.encoder_version,
                            result.task_id,
                            result.finished_at,
                        )
                        for item in sorted(
                            index_records,
                            key=lambda record: (record.collection, record.patent.patent_id),
                        )
                    ],
                )
