from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from hashlib import sha256
from uuid import UUID

import asyncpg


@asynccontextmanager
async def connect(database_url: str) -> AsyncIterator[asyncpg.Connection]:
    connection = await asyncpg.connect(database_url, timeout=5)
    try:
        yield connection
    finally:
        await connection.close()


def advisory_lock_key(namespace: str, identifier: UUID | str) -> int:
    return int.from_bytes(sha256(f"{namespace}:{identifier}".encode()).digest()[:8], signed=True)
