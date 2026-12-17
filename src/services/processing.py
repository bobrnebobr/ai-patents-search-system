import asyncio
from collections.abc import Callable
from concurrent.futures import Executor
from enum import Enum, auto
from threading import Lock
from typing import Protocol
from uuid import UUID

from loguru import logger

from src.repositories.tasks import TaskRepository
from src.schemas import Patent, PatentLabel, TaskMessage, TaskResult
from src.schemas.patents import validate_index_patents
from src.services.indexing import PatentIndexer


class ResultStore(Protocol):
    def put(self, result: TaskResult) -> str: ...


class WorkerModel(Protocol):
    model_uri: str

    def predict(self, patents: list[Patent]) -> list[PatentLabel]: ...


class ClassificationResources:
    def __init__(
        self, model_factory: Callable[[], WorkerModel], store_factory: Callable[[], ResultStore]
    ) -> None:
        self._model_factory = model_factory
        self._store_factory = store_factory
        self._model: WorkerModel | None = None
        self._store: ResultStore | None = None
        self._lock = Lock()

    def classify(self, message: TaskMessage) -> tuple[TaskResult, str]:
        with self._lock:
            if self._model is None:
                self._model = self._model_factory()
            model = self._model
        labels = model.predict(message.patents)
        result = TaskResult(
            task_id=message.task_id,
            labels=labels,
            query=message.query,
            model_uri=model.model_uri,
            model_versions=getattr(model, "model_versions", {}),
        )
        with self._lock:
            if self._store is None:
                self._store = self._store_factory()
            store = self._store
        return result, store.put(result)

    def close(self) -> None:
        with self._lock:
            store, self._store = self._store, None
            if (close := getattr(store, "close", None)) is not None:
                close()


class ProcessingOutcome(Enum):
    COMPLETED = auto()
    RETRY = auto()
    FAILED = auto()


class TaskProcessor:
    def __init__(
        self,
        repository: TaskRepository,
        classifier: ClassificationResources,
        indexer: PatentIndexer,
        executor: Executor,
        *,
        max_attempts: int,
    ) -> None:
        self.repository = repository
        self.classifier = classifier
        self.indexer = indexer
        self.executor = executor
        self.max_attempts = max_attempts

    async def process(self, message: TaskMessage) -> ProcessingOutcome:
        try:
            async with self.repository.processing(
                message, max_attempts=self.max_attempts
            ) as attempt:
                if attempt is not None:
                    if message.task_type == "INDEX_PATENTS":
                        await self._index(message)
                    else:
                        await self._classify(message)
                    return ProcessingOutcome.COMPLETED
        except Exception as error:  # noqa: BLE001 - Model and storage failures may be retryable.
            logger.warning("Task {} failed ({})", message.task_id, type(error).__name__)
        return await self._existing_outcome(message.task_id)

    async def _existing_outcome(self, task_id: UUID) -> ProcessingOutcome:
        try:
            state = await self.repository.get_task(task_id)
        except Exception as error:  # noqa: BLE001 - Database outages remain retryable.
            logger.warning("Could not read task {} status ({})", task_id, type(error).__name__)
            return ProcessingOutcome.RETRY
        if state is not None and state.status == "DONE":
            return ProcessingOutcome.COMPLETED
        if state is not None and state.status == "FAILED":
            return ProcessingOutcome.FAILED
        return ProcessingOutcome.RETRY

    async def _classify(self, message: TaskMessage) -> None:
        result, result_uri = await asyncio.get_running_loop().run_in_executor(
            self.executor, self.classifier.classify, message
        )
        await self.repository.save_result(result, result_uri)

    async def _index(self, message: TaskMessage) -> None:
        validate_index_patents(message.patents)
        async with self.repository.indexing([patent.patent_id for patent in message.patents]):
            records = await self.indexer.index(message.patents, self.repository, self.executor)
            encoder = self.indexer.encoder_version
            result = TaskResult(
                task_id=message.task_id,
                task_type="INDEX_PATENTS",
                indexed_ids=[record.patent.patent_id for record in records],
                model_uri=encoder,
                model_versions={"encoder": encoder},
            )
            await self.repository.save_result(result, index_records=records)
