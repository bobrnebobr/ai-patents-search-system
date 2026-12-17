import asyncio
from collections.abc import Callable, Mapping
from concurrent.futures import Executor
from contextvars import copy_context
from datetime import UTC, datetime
from enum import Enum, auto
from threading import Lock
from typing import Protocol
from uuid import UUID

from loguru import logger
from opentelemetry.trace import get_current_span

from src.logging_config import task_context
from src.repositories.tasks import TaskRepository
from src.schemas import Patent, PatentLabel, TaskMessage, TaskResult
from src.schemas.patents import validate_index_patents
from src.services.indexing import PatentIndexer
from src.telemetry import inference_span, log_exception, metrics, record_error, span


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
                with span("model.load") as loading:
                    self._model = self._model_factory()
                    attributes = model_attributes(self._model)
                    loading.set_attributes(attributes)
                    logger.bind(event="worker.model.loaded", **attributes).info("Model loaded")
            model = self._model
        with inference_span(model_attributes(model)):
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
        with span("s3.save_result"):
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


def model_attributes(model: WorkerModel) -> dict[str, str]:
    versions = getattr(model, "model_versions", {})
    aliases = getattr(model, "model_aliases", {})
    attributes = {}
    if isinstance(versions, Mapping):
        attributes.update({f"model.{name}.version": version for name, version in versions.items()})
    if isinstance(aliases, Mapping):
        attributes.update({f"model.{name}.alias": alias for name, alias in aliases.items()})
    return attributes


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
        attempt = None
        try:
            async with self.repository.processing(
                message, max_attempts=self.max_attempts
            ) as attempt:
                if attempt is not None:
                    get_current_span().set_attribute("task.attempt", attempt)
                    with task_context(message.task_id, attempt=attempt):
                        if message.task_type == "INDEX_PATENTS":
                            await self._index(message)
                        else:
                            await self._classify(message)
                        self._terminal(message, "ok")
                        logger.bind(event="worker.task.completed").info("Task completed")
                        return ProcessingOutcome.COMPLETED
        except Exception as error:  # noqa: BLE001 - Model and storage failures may be retryable.
            record_error(error)
            metrics().worker_tasks.add(1, {"outcome": "error"})
            log_exception("worker.task.failed", error, attempt=attempt)
        outcome = await self._existing_outcome(message.task_id)
        if outcome is ProcessingOutcome.FAILED and attempt is not None:
            self._terminal(message, "error")
        return outcome

    @staticmethod
    def _terminal(message: TaskMessage, outcome: str) -> None:
        if outcome == "ok":
            metrics().worker_tasks.add(1, {"outcome": "ok"})
        duration = max(0, (datetime.now(UTC) - message.created_at).total_seconds())
        metrics().task_duration.record(duration, {"outcome": outcome})

    async def _existing_outcome(self, task_id: UUID) -> ProcessingOutcome:
        try:
            state = await self.repository.get_task(task_id)
        except Exception as error:  # noqa: BLE001 - Database outages remain retryable.
            record_error(error)
            log_exception("worker.task.status_unavailable", error)
            return ProcessingOutcome.RETRY
        if state is not None and state.status == "DONE":
            return ProcessingOutcome.COMPLETED
        if state is not None and state.status == "FAILED":
            return ProcessingOutcome.FAILED
        return ProcessingOutcome.RETRY

    async def _classify(self, message: TaskMessage) -> None:
        result, result_uri = await asyncio.get_running_loop().run_in_executor(
            self.executor, copy_context().run, self.classifier.classify, message
        )
        with span("db.save_result", attributes={"db.system.name": "postgresql"}):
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
            with span("db.save_result", attributes={"db.system.name": "postgresql"}):
                await self.repository.save_result(result, index_records=records)
