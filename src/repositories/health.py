import asyncio

import asyncpg

POSTGRES_HEALTH_TIMEOUT = 2


class PostgresHealthError(Exception):
    """Postgres could not complete its health probe."""


async def postgres_version(database_url: str) -> str:
    connection = None
    try:
        async with asyncio.timeout(POSTGRES_HEALTH_TIMEOUT):
            connection = await asyncpg.connect(database_url, timeout=POSTGRES_HEALTH_TIMEOUT)
            version = await connection.fetchval("SHOW server_version")
            await connection.close()
            return str(version)
    except (asyncpg.PostgresError, OSError) as error:
        raise PostgresHealthError(type(error).__name__) from error
    finally:
        if connection is not None and not connection.is_closed():
            connection.terminate()
