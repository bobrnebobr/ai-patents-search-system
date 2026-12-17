from collections.abc import Awaitable, Callable, Mapping
from math import isfinite
from time import time
from uuid import UUID

from faststream import AckPolicy
from faststream.rabbit import RabbitBroker
from faststream.rabbit.annotations import RabbitMessage
from loguru import logger
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

from src.config import Settings
from src.logging_config import task_context
from src.messaging.topology import task_queue
from src.schemas import TaskMessage
from src.services.processing import ProcessingOutcome
from src.telemetry import extract_trace, metrics, record_error, span


async def raw_body(delivery: RabbitMessage) -> bytes:
    return delivery.body


def _task_id(value: str) -> str:
    try:
        return str(UUID(value))
    except ValueError:
        return "unknown"


def _queue_seconds(headers: Mapping[str, object]) -> float | None:
    published_at = headers.get("patent-published-at")
    if not isinstance(published_at, (str, int, float)):
        return None
    try:
        value = float(published_at)
    except ValueError:
        return None
    return max(0.0, time() - value) if isfinite(value) else None


async def _dead_letter(delivery: RabbitMessage, settings: Settings, current: Span) -> None:
    await delivery.reject(requeue=False)
    current.set_status(Status(StatusCode.ERROR))
    current.add_event("worker.task.dlq", {"messaging.destination.name": settings.dlq_queue})
    metrics().worker_tasks.add(1, {"outcome": "dlq"})
    logger.bind(event="worker.task.dlq", queue=settings.dlq_queue).error(
        "Task rejected without requeue"
    )


def register_task_subscriber(
    broker: RabbitBroker,
    settings: Settings,
    process: Callable[[TaskMessage], Awaitable[ProcessingOutcome]],
) -> None:
    @broker.subscriber(task_queue(settings), ack_policy=AckPolicy.MANUAL, decoder=raw_body)
    async def handle_task(delivery: RabbitMessage) -> None:
        headers = delivery.headers
        raw_run_id = headers.get("patent-run-id")
        run_id = raw_run_id[:100] if isinstance(raw_run_id, str) else None
        delivery_count = headers.get("x-delivery-count", 0)
        if not isinstance(delivery_count, int):
            delivery_count = 0
        with (
            span(
                "process",
                kind=SpanKind.CONSUMER,
                context=extract_trace(headers),
                attributes={
                    "messaging.system": "rabbitmq",
                    "messaging.destination.name": settings.task_queue,
                    "messaging.rabbitmq.delivery_count": delivery_count,
                },
            ) as current,
            task_context(
                _task_id(delivery.correlation_id),
                run_id=run_id,
                delivery_count=delivery_count,
            ),
        ):
            wait = _queue_seconds(headers)
            if wait is not None and not delivery_count:
                current.set_attribute("messaging.rabbitmq.queue_wait_seconds", wait)
            if delivery_count or getattr(delivery.raw_message, "redelivered", False) is True:
                metrics().worker_redeliveries.add(1)
                current.add_event("worker.task.redelivery")
                logger.bind(event="worker.task.redelivery").warning("Task redelivered")
            try:
                message = TaskMessage.model_validate_json(delivery.body)
                if "task_id" not in message.model_fields_set:
                    raise ValueError("Task ID missing")
            except ValueError as error:
                record_error(error, target=current)
                await _dead_letter(delivery, settings, current)
                return

            current.set_attribute("task.id", str(message.task_id))
            current.set_attribute("task.type", message.task_type)
            with task_context(message.task_id):
                logger.bind(event="worker.task.received", queue_wait_seconds=wait).info(
                    "Task received"
                )
                metrics().worker_in_progress.add(1)
                try:
                    outcome = await process(message)
                    if outcome is ProcessingOutcome.COMPLETED:
                        await delivery.ack()
                    elif outcome is ProcessingOutcome.RETRY:
                        current.set_status(Status(StatusCode.ERROR))
                        current.add_event("worker.task.requeue")
                        await delivery.reject(requeue=True)
                    else:
                        await _dead_letter(delivery, settings, current)
                finally:
                    metrics().worker_in_progress.add(-1)
