from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import ValidationError

from src.messaging.errors import PublishUncertainError, QueueFullError
from src.repositories.tasks import DATABASE_ERRORS, TaskRepository
from src.repositories.tasks import TaskConflictError as RepositoryConflictError
from src.schemas.messages import TaskMessage
from src.schemas.patents import Patent
from src.schemas.tasks import (
    TaskMetrics,
    TaskResult,
    TaskResultReference,
    TaskState,
    TaskStatus,
    TaskSubmission,
)


class TaskUnavailableError(Exception):
    def __init__(self, detail: str, *, task_id: UUID | None = None) -> None:
        super().__init__(detail)
        self.task_id = task_id


class TaskPublishUnconfirmedError(TaskUnavailableError):
    pass


class TaskConflictError(Exception):
    pass


class TaskNotFoundError(Exception):
    pass


class TaskResultUnavailableError(Exception):
    def __init__(self, status: TaskStatus) -> None:
        self.status = status


class InvalidTaskSubmissionError(ValueError):
    pass


class TaskSubmissionPort(Protocol):
    async def submit(self, message: TaskMessage) -> None: ...


class TaskService:
    def __init__(
        self, publisher: TaskSubmissionPort | None, repository: TaskRepository | None
    ) -> None:
        self._publisher = publisher
        self._repository = repository

    async def submit(
        self, submission: TaskSubmission | list[Patent], idempotency_key: str | None
    ) -> UUID:
        try:
            if isinstance(submission, TaskSubmission):
                message = TaskMessage(
                    task_type=submission.task_type,
                    patents=submission.patents,
                    query=submission.query,
                )
            else:
                message = TaskMessage(patents=submission)
        except ValidationError as error:
            raise InvalidTaskSubmissionError("expected between 1 and 1000 patents") from error
        if self._publisher is None:
            raise TaskUnavailableError("pipeline is disabled")
        if idempotency_key is not None:
            message.task_id = uuid5(NAMESPACE_URL, f"ai-patent-radar:tasks:{idempotency_key}")
        try:
            await self._publisher.submit(message)
        except PublishUncertainError as error:
            raise TaskPublishUnconfirmedError(
                "task publish could not be confirmed", task_id=message.task_id
            ) from error
        except QueueFullError as error:
            raise TaskUnavailableError(
                "pipeline is overloaded; retry later", task_id=message.task_id
            ) from error
        except RepositoryConflictError as error:
            raise TaskConflictError(str(error)) from error
        except DATABASE_ERRORS as error:
            raise TaskUnavailableError(
                "task database is unavailable", task_id=message.task_id
            ) from error

        return message.task_id

    @asynccontextmanager
    async def _reads(self) -> AsyncIterator[TaskRepository]:
        if self._repository is None:
            raise TaskUnavailableError("pipeline is disabled")
        try:
            yield self._repository
        except DATABASE_ERRORS as error:
            raise TaskUnavailableError("task database is unavailable") from error

    async def metrics(self) -> TaskMetrics:
        async with self._reads() as repository:
            return await repository.metrics()

    async def get_task(self, task_id: UUID) -> TaskState:
        async with self._reads() as repository:
            task = await repository.get_task(task_id)
        if task is None:
            raise TaskNotFoundError("task was not found")
        return task

    async def get_result(self, task_id: UUID) -> TaskResult | TaskResultReference:
        task = await self.get_task(task_id)
        if task.status != "DONE":
            raise TaskResultUnavailableError(task.status)
        async with self._reads() as repository:
            result = await repository.get_result(task_id)
        if result is None:
            raise TaskNotFoundError("task result was not found")
        return result
