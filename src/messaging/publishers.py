import asyncio
from contextlib import suppress
from time import time
from uuid import uuid4

from aio_pika.exceptions import AMQPException, DeliveryError
from faststream.exceptions import SetupError
from faststream.rabbit import RabbitBroker
from loguru import logger
from opentelemetry.trace import SpanKind
from pamqp.commands import Basic

from src.config import Settings
from src.logging_config import run_context, task_context
from src.messaging.errors import PublishUncertainError, QueueFullError
from src.messaging.topology import task_queue
from src.repositories.tasks import DATABASE_ERRORS, TaskPublication, TaskRepository
from src.schemas import TaskMessage
from src.telemetry import extract_trace, record_source_nack, span, trace_headers


class TaskPublisher:
    def __init__(
        self, broker: RabbitBroker, settings: Settings, repository: TaskRepository
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.publisher = broker.publisher(task_queue(settings), persist=True, mandatory=True)
        self.retry_delay = max(1.0, float(settings.retry_after_seconds))

    async def submit(self, message: TaskMessage) -> None:
        with task_context(message.task_id):
            headers = trace_headers()
            if run_id := run_context.get():
                headers["patent-run-id"] = run_id
            message.remember_publish_headers(headers)
            async with self.repository.publication(message.task_id) as publication:
                created, needs_publish = await publication.stage(
                    message, self.settings.publish_timeout_seconds + self.retry_delay
                )
                if needs_publish:
                    await self.send(publication, message, created=created)

    async def send(
        self, publication: TaskPublication, message: TaskMessage, *, created: bool
    ) -> None:
        try:
            await self.publish(message)
        except PublishUncertainError:
            with suppress(*DATABASE_ERRORS):
                await publication.retry_later(self.retry_delay)
            raise
        except QueueFullError as error:
            if created:
                try:
                    await publication.remove_pending()
                except DATABASE_ERRORS as cleanup_error:
                    raise PublishUncertainError(
                        "could not clear the rejected task"
                    ) from cleanup_error
                raise
            with suppress(*DATABASE_ERRORS):
                await publication.retry_later(self.retry_delay)
            raise PublishUncertainError("an earlier publish still has no confirmation") from error

        try:
            await publication.confirm()
        except DATABASE_ERRORS as error:
            logger.warning(
                "RabbitMQ confirmed task {}, but its publish marker could not be cleared ({})",
                message.task_id,
                type(error).__name__,
            )

    async def publish(self, message: TaskMessage) -> None:
        remembered = message.publish_headers()
        parent = extract_trace(remembered) if "traceparent" in remembered else None
        with span(
            "publish",
            kind=SpanKind.PRODUCER,
            context=parent,
            attributes={
                "messaging.system": "rabbitmq",
                "messaging.destination.name": self.settings.task_queue,
                "task.id": str(message.task_id),
            },
        ) as attempt:
            headers = {**remembered, **trace_headers(), "patent-published-at": f"{time():.6f}"}
            try:
                await self._publish(message, headers)
            except BrokerNackError:
                record_source_nack()
                attempt.add_event("rabbitmq.nack")
                logger.bind(event="rabbitmq.nack").warning("RabbitMQ declined publication")
                raise QueueFullError("RabbitMQ rejected the task publish") from None
            except PublishUncertainError:
                attempt.add_event("rabbitmq.confirmation_missing")
                logger.bind(event="rabbitmq.confirmation_missing").warning(
                    "RabbitMQ publication confirmation unavailable"
                )
                raise
            logger.bind(event="rabbitmq.published").info("RabbitMQ confirmed publication")

    async def _publish(self, message: TaskMessage, headers: dict[str, str]) -> None:
        try:
            # A unique AMQP ID lets mandatory returns identify the correct send attempt.
            confirmed = await asyncio.wait_for(
                self.publisher.publish(
                    message,
                    message_id=str(uuid4()),
                    correlation_id=str(message.task_id),
                    headers=headers,
                    timeout=self.settings.publish_timeout_seconds,
                ),
                timeout=self.settings.publish_timeout_seconds,
            )
        except DeliveryError as error:
            if isinstance(error.frame, (Basic.Nack, Basic.Reject)):
                raise BrokerNackError from error
            raise QueueFullError("RabbitMQ rejected the task publish") from error
        except SetupError as error:
            raise QueueFullError("RabbitMQ rejected the task publish") from error
        except (AMQPException, OSError, TimeoutError) as error:
            raise PublishUncertainError("RabbitMQ publish confirmation was unavailable") from error
        if confirmed is False or isinstance(confirmed, (Basic.Nack, Basic.Reject)):
            raise BrokerNackError
        if confirmed is not True and not isinstance(confirmed, Basic.Ack):
            raise PublishUncertainError("RabbitMQ publish confirmation was unavailable")


class BrokerNackError(Exception):
    """RabbitMQ sent a negative publisher confirmation."""
