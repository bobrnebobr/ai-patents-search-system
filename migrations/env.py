import asyncio

from alembic import context
from sqlalchemy import Connection, pool
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from src.config import Settings

SCHEMA_LOCK_SQL = "SELECT pg_advisory_xact_lock(3874744832195759411)"

database_url = context.config.get_main_option("sqlalchemy.url") or Settings().database_url
url = make_url(database_url).set(drivername="postgresql+asyncpg")


def run_migrations(connection: Connection) -> None:
    context.configure(connection=connection)
    with context.begin_transaction():
        context.execute(SCHEMA_LOCK_SQL)
        context.run_migrations()


async def run_online() -> None:
    engine = create_async_engine(url, poolclass=pool.NullPool)
    try:
        async with engine.connect() as connection:
            await connection.run_sync(run_migrations)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    context.configure(url=url, literal_binds=True)
    with context.begin_transaction():
        context.execute(SCHEMA_LOCK_SQL)
        context.run_migrations()
else:
    asyncio.run(run_online())
