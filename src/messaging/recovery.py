import asyncio
from contextlib import suppress

from loguru import logger

from src.messaging.errors import QueueFullError
from src.messaging.publishers import TaskPublisher
from src.repositories.tasks import DATABASE_ERRORS, TaskRepository


async def recover_publications(repository: TaskRepository, publisher: TaskPublisher) -> None:
    while True:
        try:
            for task_id in await repository.due_publications():
                async with repository.publication(task_id) as publication:
                    message = await publication.due_message()
                    if message is not None:
                        with suppress(QueueFullError):
                            await publisher.send(publication, message, created=False)
        except DATABASE_ERRORS as error:
            logger.warning("Task publish recovery failed: {}", type(error).__name__)
        await asyncio.sleep(publisher.retry_delay)
