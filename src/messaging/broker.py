import asyncio
import logging
from contextlib import suppress

from faststream.rabbit import RabbitBroker
from faststream.rabbit.schemas import Channel

from src.config import Settings
from src.messaging.publishers import TaskPublisher
from src.messaging.recovery import recover_publications
from src.messaging.topology import declare_task_topology
from src.repositories.tasks import TaskRepository
from src.schemas import TaskMessage
from src.telemetry import register_queues


def register_broker_metrics(settings: Settings) -> None:
    register_queues(
        settings.task_queue,
        settings.dlq_queue,
        settings.queue_max_length if settings.backpressure_enabled else None,
    )


class WorkerBroker(RabbitBroker):
    def __init__(self, settings: Settings) -> None:
        super().__init__(
            settings.rabbitmq_url,
            logger=logging.getLogger("faststream.rabbit"),
            default_channel=Channel(prefetch_count=settings.worker_concurrency),
            graceful_timeout=settings.worker_graceful_timeout,
        )
        self.settings = settings

    async def start(self) -> None:
        await self.connect()
        await declare_task_topology(self, self.settings)
        await super().start()
        register_broker_metrics(self.settings)


class PipelineRuntime:
    def __init__(self, settings: Settings, repository: TaskRepository | None = None) -> None:
        self.settings = settings
        self.repository = repository or TaskRepository(settings.database_url)
        self.broker = RabbitBroker(
            settings.rabbitmq_url,
            logger=logging.getLogger("faststream.rabbit"),
            default_channel=Channel(publisher_confirms=True, on_return_raises=True),
        )
        self.task_publisher = TaskPublisher(self.broker, settings, self.repository)
        self.publisher = self.task_publisher.publisher
        self.retry_delay = self.task_publisher.retry_delay
        self.recovery_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        await self.repository.initialize()
        await self.broker.start()
        await declare_task_topology(self.broker, self.settings)
        register_broker_metrics(self.settings)
        self.recovery_task = asyncio.create_task(
            recover_publications(self.repository, self.task_publisher)
        )

    async def stop(self) -> None:
        try:
            if self.recovery_task is not None:
                self.recovery_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self.recovery_task
        finally:
            self.recovery_task = None
            await self.broker.stop()

    async def readiness_error(self) -> str | None:
        if self.recovery_task is None or self.recovery_task.done():
            return "PublicationRecoveryUnavailable"
        if not await self.broker.ping(timeout=1.0):
            return "BrokerUnavailable"
        return None

    async def is_ready(self) -> bool:
        return await self.readiness_error() is None

    async def submit(self, message: TaskMessage) -> None:
        await self.task_publisher.submit(message)
