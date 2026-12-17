import json
import logging
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC
from typing import TYPE_CHECKING
from uuid import UUID

from loguru import logger
from opentelemetry.trace import get_current_span

from src.telemetry import resource_attributes, safe_stack

if TYPE_CHECKING:
    from loguru import Message

run_context: ContextVar[str | None] = ContextVar("run_id", default=None)
_CREDENTIAL_URL = re.compile(r"(://)[^\s/@]+@")


@contextmanager
def task_context(task_id: UUID | str, **fields: object) -> Iterator[None]:
    run_id = fields.get("run_id")
    token = run_context.set(run_id if isinstance(run_id, str) else run_context.get())
    try:
        with logger.contextualize(task_id=str(task_id), **fields):
            yield
    finally:
        run_context.reset(token)


class LibraryLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        # Upstream exceptions may contain a DSN, headers, or the full message body.
        fields = {"library": record.name}
        if record.exc_info and record.exc_info[1] is not None:
            error = record.exc_info[1]
            fields.update(error_type=type(error).__name__, stacktrace=safe_stack(error))
        message = record.getMessage() if record.name.startswith("src.") else "Library event"
        logger.bind(event="library.log", **fields).log(record.levelno, message)


def setup_logging(level: str, service: str = "api") -> None:
    resource = resource_attributes(service)
    if service == "worker":
        os.environ["MLFLOW_CONFIGURE_LOGGING"] = "false"
        os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"

    def write_json(message: "Message") -> None:
        record = message.record
        span_context = get_current_span().get_span_context()
        payload = {
            **record["extra"],
            "timestamp": record["time"].astimezone(UTC).isoformat(),
            "level": logging.getLevelName(record["level"].no),
            "service": resource["service.name"],
            "instance": resource["service.instance.id"],
            "env": resource["deployment.environment.name"],
            "logger": record["name"],
            "message": _CREDENTIAL_URL.sub(r"\1[redacted]@", record["message"]),
        }
        if span_context.is_valid:
            payload.update(
                trace_id=f"{span_context.trace_id:032x}", span_id=f"{span_context.span_id:016x}"
            )
        if record["exception"] is not None:
            error = record["exception"].value
            payload.update(error_type=type(error).__name__, stacktrace=safe_stack(error))
        sys.stdout.write(json.dumps(payload, default=str) + "\n")
        sys.stdout.flush()

    logger.remove()
    # Discard Loguru's plaintext rendering, including its default exception formatter.
    logger.add(write_json, level=level.upper(), format=lambda _record: "", diagnose=False)
    logging.basicConfig(level=level.upper(), handlers=[LibraryLogHandler()], force=True)
    logging.captureWarnings(True)
    known = {"uvicorn", "uvicorn.error", "uvicorn.access", "faststream", "litestar", "mlflow"}
    known.update(name for name in logging.root.manager.loggerDict if name.startswith("faststream."))
    for name in known:
        library = logging.getLogger(name)
        library.handlers.clear()
        library.propagate = True
    # The ASGI middleware owns access logging, including dropping health checks at INFO.
    logging.getLogger("uvicorn.access").disabled = True
