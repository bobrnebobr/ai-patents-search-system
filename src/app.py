import asyncio
from time import perf_counter
from typing import Any
from uuid import uuid4

from litestar import Litestar
from litestar.datastructures import State
from litestar.middleware import DefineMiddleware
from litestar.types import ASGIApp, Receive, Scope, Send
from loguru import logger
from opentelemetry.trace import SpanKind, Status, StatusCode

from src.api.agent import agent_chat, agent_download
from src.api.exception_handlers import EXCEPTION_HANDLERS
from src.api.health import health, healthz, readyz
from src.api.ml import MLController
from src.api.tasks import process_patents, submit_task, task_metrics, task_result, task_status
from src.api.version import version
from src.config import Settings
from src.dependencies import create_dependencies, ml_clients_lifespan
from src.logging_config import setup_logging
from src.messaging.broker import PipelineRuntime
from src.telemetry import extract_trace, log_exception, metrics, span, start_telemetry

_QUIET_ROUTES = {"/healthz", "/readyz", "/api/v1/health"}


def request_logging_middleware(*, app: ASGIApp) -> ASGIApp:
    async def middleware(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return

        request_id = uuid4().hex[:8]
        started_at = perf_counter()
        status_code = 500
        route = scope.get("path_template", "unmatched")
        method = scope["method"]
        parent = extract_trace(
            {
                key.decode("ascii"): value.decode("latin-1")
                for key, value in scope["headers"]
                if key in (b"traceparent", b"tracestate")
            }
        )
        task_id: bytes | None = None

        async def send_with_request_id(message: dict[str, Any]) -> None:
            nonlocal status_code, task_id

            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                task_id = next((value for key, value in headers if key == b"x-task-id"), None)
                if task_id is None:
                    task_id = next(
                        (
                            value.rsplit(b"/", 1)[-1]
                            for key, value in headers
                            if key == b"location" and value.startswith(b"/api/v1/tasks/")
                        ),
                        None,
                    )
                headers.append((b"x-request-id", request_id.encode()))
                message["headers"] = headers

            await send(message)

        attributes = {"http.request.method": method, "http.route": route}
        with (
            logger.contextualize(request_id=request_id),
            span(
                f"{method} {route}",
                kind=SpanKind.SERVER,
                context=parent,
                attributes=attributes,
            ) as request_span,
        ):
            try:
                await app(scope, receive, send_with_request_id)
            finally:
                duration = perf_counter() - started_at
                request_span.set_attribute("http.response.status_code", status_code)
                if status_code >= 500:
                    request_span.set_status(Status(StatusCode.ERROR))
                if task_id:
                    request_span.set_attribute("task.id", task_id.decode("ascii"))
                labels = {"route": route, "method": method, "status_code": str(status_code)}
                metrics().api_requests.add(1, labels)
                metrics().api_duration.record(duration, labels)
                fields = {
                    **labels,
                    "duration_seconds": duration,
                    "event": "http.request",
                    **({"task_id": task_id.decode("ascii")} if task_id else {}),
                }
                request_log = logger.bind(**fields)
                if status_code >= 500 and route not in _QUIET_ROUTES:
                    request_log.warning("HTTP request failed")
                elif route in _QUIET_ROUTES:
                    request_log.debug("Health check")
                else:
                    request_log.info("HTTP request completed")

    return middleware


def create_app(
    *,
    settings: Settings | None = None,
) -> Litestar:
    app_settings = settings if settings is not None else Settings()
    dependencies = create_dependencies(app_settings)
    runtime = PipelineRuntime(app_settings) if app_settings.pipeline_enabled else None
    telemetry = None

    def configure_app_logging() -> None:
        nonlocal telemetry
        setup_logging(app_settings.log_level, "api")
        telemetry = start_telemetry("api")

    async def start_pipeline(app: Litestar) -> None:
        if runtime is None:
            return
        app.state.pipeline = runtime
        try:
            await runtime.start()
        except Exception as error:
            log_exception("api.startup.failed", error)
            if telemetry is not None:
                await asyncio.to_thread(telemetry.close)
            raise

    async def stop_pipeline() -> None:
        logger.bind(event="api.shutdown.start").info("API shutdown started")
        try:
            if runtime is not None:
                await runtime.stop()
        finally:
            if telemetry is not None:
                await asyncio.to_thread(telemetry.close)
        logger.bind(event="api.shutdown.end").info("API shutdown completed")

    return Litestar(
        route_handlers=[
            healthz,
            readyz,
            health,
            version,
            MLController,
            agent_chat,
            agent_download,
            process_patents,
            submit_task,
            task_metrics,
            task_status,
            task_result,
        ],
        dependencies=dependencies,
        exception_handlers=EXCEPTION_HANDLERS,
        middleware=[DefineMiddleware(request_logging_middleware)],
        on_startup=[configure_app_logging, start_pipeline],
        on_shutdown=[stop_pipeline],
        state=State({"settings": app_settings}),
        lifespan=[ml_clients_lifespan],
    )


app = create_app()


if __name__ == "__main__":
    import uvicorn

    setup_logging(Settings().log_level, "api")
    uvicorn.run(app, host="0.0.0.0", port=8000, access_log=False, log_config=None)
