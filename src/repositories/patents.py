import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from uuid import UUID

import asyncpg

from src.repositories.postgres import advisory_lock_key, connect
from src.schemas import PatentIndexRecord


class PatentRepository:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    @asynccontextmanager
    async def indexing(self, patent_ids: Sequence[str]) -> AsyncIterator[None]:
        locks = sorted({advisory_lock_key("patent", patent_id) for patent_id in patent_ids})
        async with connect(self.database_url) as conn:
            await conn.execute(
                "SELECT pg_advisory_lock(key) FROM unnest($1::bigint[]) AS key", locks
            )
            yield

    async def indexed_hashes(self, collection: str, patent_ids: Sequence[str]) -> dict[str, str]:
        async with connect(self.database_url) as conn:
            records = await conn.fetch(
                "SELECT patent_id, content_hash FROM patents "
                "WHERE collection=$1 AND patent_id=ANY($2::text[])",
                collection,
                patent_ids,
            )
        return {record["patent_id"]: record["content_hash"] for record in records}

    async def save_index_records(
        self,
        conn: asyncpg.Connection,
        index_records: Sequence[PatentIndexRecord],
        *,
        task_id: UUID,
        finished_at: datetime,
    ) -> None:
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
                        task_id,
                        finished_at,
                    )
                    for item in sorted(
                        index_records,
                        key=lambda record: (record.collection, record.patent.patent_id),
                    )
                ],
            )
