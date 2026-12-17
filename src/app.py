from time import perf_counter
from typing import Any
from uuid import uuid4

from litestar import Litestar
from litestar.datastructures import State
from litestar.middleware import DefineMiddleware
from litestar.types import ASGIApp, Receive, Scope, Send
from loguru import logger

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


def request_logging_middleware(*, app: ASGIApp) -> ASGIApp:
    async def middleware(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return

        request_id = uuid4().hex[:8]
        started_at = perf_counter()
        status_code = 500

        async def send_with_request_id(message: dict[str, Any]) -> None:
            nonlocal status_code

            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode()))
                message["headers"] = headers

            await send(message)

        with logger.contextualize(request_id=request_id):
            try:
                await app(scope, receive, send_with_request_id)
            finally:
                duration_ms = (perf_counter() - started_at) * 1000
                logger.info(
                    "{} {} -> {} ({:.1f} ms)",
                    scope["method"],
                    scope["path"],
                    status_code,
                    duration_ms,
                )

    return middleware


def create_app(
    *,
    settings: Settings | None = None,
) -> Litestar:
    app_settings = settings if settings is not None else Settings()
    dependencies = create_dependencies(app_settings)
    runtime = PipelineRuntime(app_settings) if app_settings.pipeline_enabled else None

    def configure_app_logging() -> None:
        setup_logging(app_settings.log_level)

    async def start_pipeline(app: Litestar) -> None:
        if runtime is None:
            return
        app.state.pipeline = runtime
        await runtime.start()

    async def stop_pipeline() -> None:
        if runtime is not None:
            await runtime.stop()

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
