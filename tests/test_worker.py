from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Barrier, current_thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from faststream import TestApp
from faststream.rabbit.message import RabbitMessage
from faststream.rabbit.testing import TestRabbitBroker

from src.config import Settings
from src.messaging.topology import declare_task_topology
from src.schemas import Patent, PatentIndexRecord, PatentLabel, TaskMessage
from src.schemas.indexing import SPECTER_ENCODER_VERSION
from src.schemas.patents import InvalidIndexInput
from src.services.processing import ClassificationResources
from src.worker import build_worker


class FakeModel:
    model_uri = "models:/fake/7"

    def __init__(self, _settings: Settings) -> None:
        self.model_versions = {"encoder": "models:/encoder/2", "classifier": self.model_uri}
        self.queries = []

    def predict(self, patents: list[Patent]) -> list[PatentLabel]:
        assert current_thread().name.startswith("patent-worker")
        self.queries.extend(item.query for item in patents)
        return [
            PatentLabel(patent_id=item.patent_id, label="relevant", score=0.9) for item in patents
        ]


class FakeStore:
    def __init__(self, _settings: Settings) -> None:
        self.saved = []

    def put(self, result):
        assert current_thread().name.startswith("patent-worker")
        self.saved.append(result)
        return f"s3://test/labels/{result.task_id}.json"


class FakeIndexer:
    encoder_version = SPECTER_ENCODER_VERSION

    def __init__(self, _settings, _model) -> None:
        self.closed = False
        self.indexed = []

    async def close(self):
        self.closed = True

    async def index(self, patents, repository, _executor):
        assert repository.locked == [patent.patent_id for patent in patents]
        self.indexed.extend(patents)
        return [
            PatentIndexRecord(patent=patent, collection="patents", content_hash="known")
            for patent in patents
        ]


class FakeRepository:
    def __init__(self) -> None:
        self.status = {}
        self.results = {}
        self.attempts = {}
        self.index_records = []
        self.locked = []

    async def initialize(self) -> None:
        pass

    @asynccontextmanager
    async def processing(self, message, *, max_attempts):
        key = message.task_id
        if self.status.get(key) in {"DONE", "FAILED"}:
            yield None
            return
        attempt = self.attempts.get(key, 0) + 1
        self.attempts[key] = attempt
        self.status[key] = "PROCESSING"
        try:
            yield attempt
        except (InvalidIndexInput, RuntimeError) as error:
            terminal = isinstance(error, InvalidIndexInput) or attempt >= max_attempts
            self.status[key] = "FAILED" if terminal else "PENDING"
            raise

    @asynccontextmanager
    async def indexing(self, patent_ids):
        self.locked = patent_ids
        try:
            yield
        finally:
            self.locked = []

    async def get_task(self, task_id):
        return SimpleNamespace(status=self.status.get(task_id))

    async def save_result(self, result, result_uri=None, *, index_records=()):
        if index_records:
            assert self.locked == [record.patent.patent_id for record in index_records]
        self.index_records.extend(index_records)
        self.results[result.task_id] = result.model_copy(update={"result_uri": result_uri})
        self.status[result.task_id] = "DONE"


def build_test_worker(settings, repository, *, store_factory=FakeStore):
    model = FakeModel(settings)
    store = store_factory(settings)
    indexer = FakeIndexer(settings, model)

    def load_model(_settings):
        assert current_thread().name.startswith("patent-worker")
        return model

    model_factory = Mock(side_effect=load_model)
    create_store = Mock(return_value=store)
    app, broker = build_worker(
        settings,
        model_factory=model_factory,
        store_factory=create_store,
        index_factory=lambda _settings, _model: indexer,
        repository=repository,
    )
    return app, broker, model, store, indexer, model_factory, create_store


def test_classification_initializes_once_without_serializing_deliveries():
    predictions = Barrier(2, timeout=5)
    uploads = Barrier(2, timeout=5)

    def predict(_patents):
        predictions.wait()
        return []

    model = Mock(model_uri="models:/fake/7", model_versions={}, predict=Mock(side_effect=predict))

    def put(result):
        uploads.wait()
        return f"s3://test/labels/{result.task_id}.json"

    store = Mock(put=Mock(side_effect=put))
    model_factory = Mock(return_value=model)
    store_factory = Mock(return_value=store)
    classifier = ClassificationResources(model_factory, store_factory)
    patent = Patent(patent_id="EP1", title="AI", abstract="A classifier")
    messages = [TaskMessage(patents=[patent]), TaskMessage(patents=[patent])]

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(classifier.classify, messages))

    classifier.close()
    model_factory.assert_called_once_with()
    store_factory.assert_called_once_with()
    store.close.assert_called_once_with()
    assert [result.task_id for result, _ in results] == [message.task_id for message in messages]


@pytest.mark.parametrize("fail_startup", [False, True])
@pytest.mark.asyncio
async def test_worker_closes_store_after_shutdown_or_failed_startup(fail_startup) -> None:
    settings = Settings(_env_file=None)
    store = FakeStore(settings)
    store.close = Mock()
    model_factory = Mock(side_effect=FakeModel)
    store_factory = Mock(return_value=store)

    def create_indexer(config, model):
        if fail_startup:
            raise RuntimeError("index startup failure")
        return FakeIndexer(config, model)

    app, broker = build_worker(
        settings,
        model_factory=model_factory,
        store_factory=store_factory,
        index_factory=create_indexer,
        repository=FakeRepository(),
    )
    if fail_startup:
        with pytest.raises(RuntimeError, match="index startup failure"):
            async with TestRabbitBroker(broker), TestApp(app):
                pytest.fail("worker started unexpectedly")
    else:
        async with TestRabbitBroker(broker) as test_broker, TestApp(app):
            model_factory.assert_not_called()
            store_factory.assert_not_called()
            await test_broker.publish(
                TaskMessage(patents=[Patent(patent_id="EP1", title="AI", abstract="A classifier")]),
                queue=settings.task_queue,
            )
            store.close.assert_not_called()

    if fail_startup:
        model_factory.assert_not_called()
        store_factory.assert_not_called()
        store.close.assert_not_called()
    else:
        store.close.assert_called_once_with()


@pytest.mark.asyncio
async def test_worker_classifies_legacy_and_task_queries_once(monkeypatch) -> None:
    settings = Settings(task_queue="test.patents", dlq_queue="test.patents.dlq")
    repo = FakeRepository()
    app, broker, model, store, indexer, factory, store_factory = build_test_worker(settings, repo)
    patent = Patent(patent_id="EP1", title="AI", abstract="A classifier", query="legacy query")
    legacy = TaskMessage(patents=[patent])
    current = TaskMessage(patents=[patent], query="task query")
    acked = []

    async def ack(delivery, **_kwargs):
        task = TaskMessage.model_validate_json(delivery.body)
        assert repo.status[task.task_id] == "DONE"
        assert repo.results[task.task_id].result_uri is not None
        acked.append(task.task_id)

    monkeypatch.setattr(RabbitMessage, "ack", ack)
    async with TestRabbitBroker(broker) as test_broker, TestApp(app):
        await test_broker.publish(
            legacy.model_dump(mode="json", exclude={"task_type"}), queue=settings.task_queue
        )
        await test_broker.publish(current, queue=settings.task_queue)
        await test_broker.publish(legacy, queue=settings.task_queue)

    assert factory.call_count == store_factory.call_count == 1
    assert indexer.closed
    assert acked == [legacy.task_id, current.task_id, legacy.task_id]
    assert model.queries == ["legacy query", "task query"]
    assert [item.task_id for item in store.saved] == [legacy.task_id, current.task_id]
    result = repo.results[current.task_id]
    assert result.result_uri.endswith(f"{current.task_id}.json")
    assert result.query == "task query"
    assert result.model_versions == model.model_versions
    assert result.labels[0].patent_id == patent.patent_id


@pytest.mark.asyncio
async def test_worker_indexes_on_the_same_queue_without_classification() -> None:
    settings = Settings(task_queue="test.patents", dlq_queue="test.patents.dlq")
    repo = FakeRepository()
    app, broker, model, store, indexer, model_factory, store_factory = build_test_worker(
        settings, repo
    )
    patent = Patent(patent_id="EP1", title="AI", abstract="A classifier")
    message = TaskMessage(
        patents=[patent], query="irrelevant to indexing", task_type="INDEX_PATENTS"
    )

    async with TestRabbitBroker(broker) as test_broker, TestApp(app):
        await test_broker.publish(message, queue=settings.task_queue)
        await test_broker.publish(message, queue=settings.task_queue)

    result = repo.results[message.task_id]
    model_factory.assert_not_called()
    store_factory.assert_not_called()
    assert not model.queries and not store.saved
    assert indexer.indexed == [patent]
    assert repo.index_records[0].patent == patent
    assert result.indexed_ids == [patent.patent_id]
    assert result.model_versions == {"encoder": SPECTER_ENCODER_VERSION}
    assert result.query is None and not result.labels


@pytest.mark.asyncio
async def test_worker_rejects_invalid_index_task_without_contacting_indexer(monkeypatch) -> None:
    settings = Settings(task_queue="test.patents", dlq_queue="test.patents.dlq")
    repo = FakeRepository()
    app, broker, _model, _store, indexer, _factory, _store_factory = build_test_worker(
        settings, repo
    )
    indexer.index = AsyncMock()
    reject = AsyncMock()
    monkeypatch.setattr(RabbitMessage, "reject", reject)
    message = TaskMessage(
        task_type="INDEX_PATENTS",
        patents=[Patent(patent_id="EP1", title=" ", abstract="Unusable legacy task")],
    )

    async with TestRabbitBroker(broker) as test_broker, TestApp(app):
        await test_broker.publish(message, queue=settings.task_queue)

    indexer.index.assert_not_awaited()
    reject.assert_awaited_once_with(requeue=False)
    assert repo.attempts[message.task_id] == 1
    assert repo.status[message.task_id] == "FAILED"


@pytest.mark.asyncio
async def test_worker_requeues_then_rejects_and_rejects_malformed_bodies(monkeypatch) -> None:
    class BrokenStore(FakeStore):
        def put(self, result):
            self.saved.append(result)
            raise RuntimeError("write failure")

    settings = Settings(
        task_queue="test.patents", dlq_queue="test.patents.dlq", max_delivery_attempts=2
    )
    repo = FakeRepository()
    app, broker, _model, store, _indexer, _factory, _store_factory = build_test_worker(
        settings, repo, store_factory=BrokenStore
    )
    message = TaskMessage(patents=[Patent(patent_id="EP1", title="AI", abstract="A classifier")])
    ack = AsyncMock()
    deliveries = []

    async def reject(_delivery, *, requeue):
        deliveries.append((requeue, repo.status.get(message.task_id)))

    monkeypatch.setattr(RabbitMessage, "ack", ack)
    monkeypatch.setattr(RabbitMessage, "reject", reject)
    async with TestRabbitBroker(broker) as test_broker, TestApp(app):
        for _ in range(3):
            await test_broker.publish(message, queue=settings.task_queue)
        await test_broker.publish(b"{bad json", queue=settings.task_queue)
        await test_broker.publish({"task_type": "unknown"}, queue=settings.task_queue)
        await test_broker.publish(
            message.model_dump(mode="json", exclude={"task_id"}), queue=settings.task_queue
        )

    ack.assert_not_awaited()
    assert deliveries == [(True, "PENDING"), *[(False, "FAILED")] * 5]
    assert len(store.saved) == 2
    assert not repo.results


@pytest.mark.asyncio
async def test_topology_declares_and_binds_the_dlq_before_the_task_queue() -> None:
    settings = Settings(task_queue="test.patents", dlq_queue="test.patents.dlq")
    events = []
    dlx = object()

    async def bind(exchange, *, routing_key):
        events.append(("bind", exchange, routing_key))

    async def declare_exchange(exchange):
        events.append(("declare_exchange", exchange.name))
        return dlx

    async def declare_queue(queue):
        events.append(("declare_queue", queue.name, queue.arguments["x-queue-type"]))
        return SimpleNamespace(bind=bind)

    await declare_task_topology(
        SimpleNamespace(declare_exchange=declare_exchange, declare_queue=declare_queue), settings
    )

    assert events == [
        ("declare_exchange", "patent.tasks.dlx"),
        ("declare_queue", settings.dlq_queue, "quorum"),
        ("bind", dlx, settings.dlq_queue),
        ("declare_queue", settings.task_queue, "quorum"),
    ]
