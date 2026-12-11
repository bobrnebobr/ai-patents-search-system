import asyncpg
import pytest

from src.services.health import check_postgres


class FakeConnection:
    def __init__(self) -> None:
        self.closed = False

    async def fetchval(self, query: str) -> str:
        assert query == "SHOW server_version"
        return "16.4"

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_check_postgres_returns_version_and_closes_connection(monkeypatch) -> None:
    connection = FakeConnection()

    async def fake_connect(database_url: str, *, timeout: int):
        assert database_url == "postgresql://test"
        assert timeout == 2
        return connection

    monkeypatch.setattr(asyncpg, "connect", fake_connect)

    result = await check_postgres("postgresql://test")

    assert result.status == "ok"
    assert result.version == "16.4"
    assert result.error is None
    assert result.response_time_ms >= 0
    assert connection.closed is True


@pytest.mark.asyncio
async def test_check_postgres_reports_connection_error(monkeypatch) -> None:
    async def fake_connect(database_url: str, *, timeout: int):
        raise OSError("database unavailable")

    monkeypatch.setattr(asyncpg, "connect", fake_connect)

    result = await check_postgres("postgresql://test")

    assert result.status == "error"
    assert result.version is None
    assert result.error == "OSError"
    assert result.response_time_ms >= 0
