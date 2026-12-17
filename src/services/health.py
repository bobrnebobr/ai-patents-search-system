import asyncio
from time import perf_counter
from typing import Protocol

from src.config import Settings
from src.repositories.health import PostgresHealthError, postgres_version
from src.schemas.health import DependencyHealth, HealthResponse


class BrokerReadiness(Protocol):
    async def readiness_error(self) -> str | None: ...


class HealthService:
    def __init__(self, settings: Settings, broker: BrokerReadiness | None) -> None:
        self._settings = settings
        self._broker = broker

    async def postgres(self) -> HealthResponse:
        return self._report({"postgres": await self._postgres()})

    async def readiness(self) -> HealthResponse:
        checks = {"postgres": self._postgres()}
        if self._settings.pipeline_enabled:
            checks["rabbitmq"] = self._rabbitmq()
        dependencies = dict(zip(checks, await asyncio.gather(*checks.values()), strict=True))
        return self._report(dependencies)

    @staticmethod
    def _report(dependencies: dict[str, DependencyHealth]) -> HealthResponse:
        healthy = all(dependency.status == "ok" for dependency in dependencies.values())
        return HealthResponse(status="ok" if healthy else "degraded", dependencies=dependencies)

    async def _postgres(self) -> DependencyHealth:
        started_at = perf_counter()
        error = version = None
        try:
            version = await postgres_version(self._settings.database_url)
        except PostgresHealthError as exc:
            error = str(exc)
        return DependencyHealth(
            status="error" if error else "ok",
            response_time_ms=round((perf_counter() - started_at) * 1000, 2),
            version=version,
            error=error,
        )

    async def _rabbitmq(self) -> DependencyHealth:
        started_at = perf_counter()
        try:
            error = (
                "BrokerUnavailable"
                if self._broker is None
                else await self._broker.readiness_error()
            )
        except OSError:
            error = "BrokerUnavailable"
        return DependencyHealth(
            status="error" if error else "ok",
            response_time_ms=round((perf_counter() - started_at) * 1000, 2),
            error=error,
        )
