from aio_pika.exceptions import AMQPException
from faststream.rabbit import RabbitBroker

from src.config import Settings
from src.pipeline.repository import TaskRepository
from src.pipeline.schemas import TaskMessage
from src.pipeline.topology import dead_letter_queue, dlq_exchange, task_queue


class QueueFullError(RuntimeError):
    pass


class PipelineRuntime:
    def __init__(self, settings: Settings, repository: TaskRepository | None = None) -> None:
        self.settings = settings
        self.repository = repository or TaskRepository(settings.database_url)
        self.broker = RabbitBroker(settings.rabbitmq_url)
        self.publisher = self.broker.publisher(task_queue(settings), persist=True, mandatory=True)
        self.broker.publisher(
            dead_letter_queue(settings), exchange=dlq_exchange(), persist=True, mandatory=True
        )

    async def start(self) -> None:
        await self.repository.initialize()
        await self.broker.start()

    async def stop(self) -> None:
        await self.broker.stop()

    async def submit(self, message: TaskMessage) -> None:
        await self.repository.create_pending(message.task_id)
        try:
            confirmed = await self.publisher.publish(
                message,
                message_id=str(message.task_id),
                timeout=self.settings.publish_timeout_seconds,
            )
            if confirmed is False:
                raise QueueFullError("RabbitMQ rejected publish: bounded queue is full")
        except (AMQPException, TimeoutError, QueueFullError) as error:
            await self.repository.remove_pending(message.task_id)
            raise QueueFullError("bounded queue is full or unavailable") from error
