import asyncio
from unittest.mock import AsyncMock

import asyncpg
import pytest

from src.config import Settings
from src.services.health import HealthService


class FakeConnection:
    def __init__(self) -> None:
        self.closed = False

    async def fetchval(self, query: str) -> str:
        assert query == "SHOW server_version"
        return "16.4"

    async def close(self) -> None:
        self.closed = True

    def is_closed(self) -> bool:
        return self.closed


@pytest.mark.asyncio
async def test_check_postgres_returns_version_and_closes_connection(monkeypatch) -> None:
    connection = FakeConnection()

    async def fake_connect(database_url: str, *, timeout: int):
        assert database_url == "postgresql://test"
        assert timeout == 2
        return connection

    monkeypatch.setattr(asyncpg, "connect", fake_connect)

    report = await HealthService(Settings(database_url="postgresql://test"), None).postgres()
    result = report.dependencies["postgres"]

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

    report = await HealthService(Settings(database_url="postgresql://test"), None).postgres()
    result = report.dependencies["postgres"]

    assert result.status == "error"
    assert result.version is None
    assert result.error == "OSError"
    assert result.response_time_ms >= 0


@pytest.mark.asyncio
async def test_check_postgres_times_out_during_query_and_terminates_connection(monkeypatch) -> None:
    class StalledConnection(FakeConnection):
        async def fetchval(self, query: str) -> str:
            await asyncio.Event().wait()
            raise AssertionError("query should have timed out")

        def terminate(self) -> None:
            self.closed = True

    connection = StalledConnection()
    monkeypatch.setattr(asyncpg, "connect", AsyncMock(return_value=connection))
    monkeypatch.setattr("src.repositories.health.POSTGRES_HEALTH_TIMEOUT", 0.01)

    report = await HealthService(Settings(database_url="postgresql://test"), None).postgres()

    assert report.dependencies["postgres"].error == "TimeoutError"
    assert report.status == "degraded"
    assert connection.closed


@pytest.mark.parametrize(
    ("broker_error", "probe_exception"),
    [
        (None, None),
        ("BrokerUnavailable", None),
        ("PublicationRecoveryUnavailable", None),
        ("BrokerUnavailable", TimeoutError),
        ("BrokerUnavailable", OSError),
    ],
)
def test_readyz_reports_broker_diagnostics(monkeypatch, broker_error, probe_exception):

    from litestar.testing import TestClient

    from src.app import create_app
    from src.messaging.broker import PipelineRuntime

    monkeypatch.setattr(PipelineRuntime, "start", AsyncMock())
    monkeypatch.setattr(PipelineRuntime, "stop", AsyncMock())
    readiness_error = AsyncMock(return_value=broker_error, side_effect=probe_exception)
    monkeypatch.setattr(PipelineRuntime, "readiness_error", readiness_error)
    app = create_app(settings=Settings(pipeline_enabled=True))
    postgres = AsyncMock(return_value="16.4")
    monkeypatch.setattr("src.services.health.postgres_version", postgres)

    with TestClient(app=app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        postgres.assert_not_awaited()
        readiness_error.assert_not_awaited()
        assert list(client.get("/api/v1/health").json()["dependencies"]) == ["postgres"]
        readiness_error.assert_not_awaited()
        response = client.get("/readyz")

    assert response.status_code == (200 if broker_error is None else 503)
    broker = response.json()["dependencies"]["rabbitmq"]
    assert broker["error"] == broker_error
    assert broker["response_time_ms"] >= 0
