from collections.abc import Awaitable, Callable

from faststream import AckPolicy
from faststream.rabbit import RabbitBroker
from faststream.rabbit.annotations import RabbitMessage
from loguru import logger
from pydantic import ValidationError

from src.config import Settings
from src.messaging.topology import task_queue
from src.schemas import TaskMessage
from src.services.processing import ProcessingOutcome


async def raw_body(delivery: RabbitMessage) -> bytes:
    return delivery.body


def register_task_subscriber(
    broker: RabbitBroker,
    settings: Settings,
    process: Callable[[TaskMessage], Awaitable[ProcessingOutcome]],
) -> None:
    @broker.subscriber(task_queue(settings), ack_policy=AckPolicy.MANUAL, decoder=raw_body)
    async def handle_task(delivery: RabbitMessage) -> None:
        try:
            message = TaskMessage.model_validate_json(delivery.body)
        except ValidationError:
            logger.warning("Rejected invalid task message {}", delivery.message_id)
            await delivery.reject(requeue=False)
            return
        if "task_id" not in message.model_fields_set:
            logger.warning("Rejected task message {} without a task ID", delivery.message_id)
            await delivery.reject(requeue=False)
            return

        outcome = await process(message)
        if outcome is ProcessingOutcome.COMPLETED:
            await delivery.ack()
        else:
            await delivery.reject(requeue=outcome is ProcessingOutcome.RETRY)
