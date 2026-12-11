from faststream.rabbit import RabbitExchange, RabbitQueue
from faststream.rabbit.schemas import QueueType

from src.config import Settings


def task_queue(settings: Settings) -> RabbitQueue:
    """The ready-message limit is the broker-side backpressure boundary."""
    arguments = {
        "x-dead-letter-exchange": "patent.tasks.dlx",
        "x-dead-letter-routing-key": settings.dlq_queue,
        "x-delivery-limit": settings.max_delivery_attempts,
    }
    if settings.backpressure_enabled:
        arguments.update(
            {
                "x-max-length": settings.queue_max_length,
                "x-overflow": "reject-publish",
            }
        )
    return RabbitQueue(
        settings.task_queue,
        durable=True,
        queue_type=QueueType.QUORUM,
        arguments=arguments,
    )


def dlq_exchange() -> RabbitExchange:
    return RabbitExchange("patent.tasks.dlx", durable=True)


def dead_letter_queue(settings: Settings) -> RabbitQueue:
    return RabbitQueue(
        settings.dlq_queue,
        durable=True,
        queue_type=QueueType.QUORUM,
        routing_key=settings.dlq_queue,
    )
