import argparse
import asyncio
import os
import signal
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings  # noqa: E402
from src.logging_config import setup_logging, task_context  # noqa: E402
from src.messaging.broker import PipelineRuntime  # noqa: E402
from src.messaging.errors import PublishUncertainError, QueueFullError  # noqa: E402
from src.schemas import Patent, TaskMessage, TaskType  # noqa: E402
from src.schemas.patents import validate_index_patents  # noqa: E402
from src.telemetry import add_event, metrics, span, start_telemetry  # noqa: E402


class InvalidSourceRecordError(ValueError):
    def __init__(self, line_number: int) -> None:
        super().__init__(f"Invalid patent record at line {line_number}")
        self.line_number = line_number


async def submit_with_backpressure(runtime: PipelineRuntime, message: TaskMessage) -> int:
    retries = 0
    while True:
        try:
            await runtime.submit(message)
        except QueueFullError as error:
            retries += 1
            unconfirmed = isinstance(error, PublishUncertainError)
            wait = runtime.settings.retry_after_seconds
            event = "source.publish.unconfirmed" if unconfirmed else "source.backpressure"
            logger.bind(event=event, attempt=retries, wait_seconds=wait).warning(
                "Source is waiting to retry the task"
            )
            add_event(event, {"wait_seconds": wait, "attempt": retries})
            started = perf_counter()
            try:
                await asyncio.sleep(wait)
            finally:
                metrics().source_wait.record(perf_counter() - started)
        else:
            metrics().source_published.add(1)
            logger.bind(event="source.published", retries=retries).info("Source submitted task")
            return retries


async def publish(path: Path, task_type: TaskType = "CLASSIFY_PATENTS") -> None:
    # Configure the formatter even when validation of application settings fails.
    setup_logging(os.getenv("LOG_LEVEL", "INFO"), "source")
    settings = Settings()
    setup_logging(settings.log_level, "source")
    telemetry = start_telemetry("source")
    runtime = PipelineRuntime(settings)
    run_id = os.environ.get("SOURCE_RUN_ID", "").strip()[:100] or uuid4().hex
    published = 0
    retries = 0
    try:
        with logger.contextualize(run_id=run_id), path.open(encoding="utf-8") as source:
            logger.bind(event="source.batch.started", queue=settings.task_queue).info(
                "Source started reading JSONL"
            )
            await runtime.start()
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    patent = Patent.model_validate_json(line)
                    if task_type == "INDEX_PATENTS":
                        validate_index_patents([patent])
                except ValueError:
                    raise InvalidSourceRecordError(line_number) from None

                message = TaskMessage(task_type=task_type, patents=[patent])
                with (
                    task_context(message.task_id, run_id=run_id),
                    span(
                        "source.task",
                        attributes={"task.id": str(message.task_id), "task.type": task_type},
                    ),
                ):
                    retries += await submit_with_backpressure(runtime, message)
                    published += 1
            logger.bind(event="source.complete", published=published, retries=retries).info(
                "Source completed"
            )
    finally:
        with logger.contextualize(run_id=run_id):
            logger.bind(event="source.shutdown.start").info("Source shutdown started")
            try:
                await runtime.stop()
            finally:
                await asyncio.to_thread(telemetry.close)
            logger.bind(event="source.shutdown.end").info("Source shutdown completed")


async def run(path: Path, task_type: TaskType) -> None:
    loop = asyncio.get_running_loop()
    source = asyncio.create_task(publish(path, task_type))
    loop.add_signal_handler(signal.SIGTERM, source.cancel)
    try:
        await source
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument(
        "--task-type",
        choices=("CLASSIFY_PATENTS", "INDEX_PATENTS"),
        default="CLASSIFY_PATENTS",
    )
    args = parser.parse_args()
    try:
        asyncio.run(run(args.jsonl, args.task_type))
    except (asyncio.CancelledError, KeyboardInterrupt):
        logger.bind(event="source.interrupted").warning("Source interrupted")
        raise SystemExit(130) from None
    except InvalidSourceRecordError as error:
        logger.bind(event="source.invalid_record", line_number=error.line_number).error(
            "Source stopped at an invalid JSONL record"
        )
        raise SystemExit(1) from None
    except Exception as error:  # noqa: BLE001 - Log safe CLI errors without leaking DSN or input.
        logger.bind(event="source.failed", error_type=type(error).__name__).error("Source failed")
        raise SystemExit(1) from None
