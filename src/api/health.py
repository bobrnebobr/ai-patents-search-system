from litestar import Response, get
from litestar.di import NamedDependency
from litestar.status_codes import HTTP_200_OK, HTTP_503_SERVICE_UNAVAILABLE

from src.schemas.health import HealthResponse
from src.services.health import HealthService


def _health_response(report: HealthResponse) -> Response[HealthResponse]:
    return Response(
        content=report,
        status_code=HTTP_200_OK if report.status == "ok" else HTTP_503_SERVICE_UNAVAILABLE,
    )


@get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@get("/readyz")
async def readyz(health_service: NamedDependency[HealthService]) -> Response[HealthResponse]:
    return _health_response(await health_service.readiness())


@get("/api/v1/health")
async def health(health_service: NamedDependency[HealthService]) -> Response[HealthResponse]:
    return _health_response(await health_service.postgres())
