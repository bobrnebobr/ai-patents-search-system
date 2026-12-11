from uuid import uuid4

import pytest
from faststream.rabbit.testing import TestRabbitBroker

from src.config import Settings
from src.pipeline.schemas import Patent, PatentLabel, TaskMessage
from src.worker import build_worker


class FakeModel:
    model_uri = "models:/fake@champion"

    def __init__(self, _settings: Settings) -> None:
        pass

    def predict(self, patents: list[Patent]) -> list[PatentLabel]:
        return [
            PatentLabel(patent_id=item.patent_id, label="relevant", score=0.9) for item in patents
        ]


class FakeStore:
    def __init__(self, _settings: Settings) -> None:
        self.saved = []

    def put(self, result):
        self.saved.append(result)
        return f"s3://test/labels/{result.task_id}.json"


class FakeRepository:
    def __init__(self) -> None:
        self.done: dict = {}

    async def initialize(self) -> None:
        pass

    async def result_uri(self, task_id):
        return self.done.get(task_id)

    async def mark_done(self, task_id, result_uri):
        self.done[task_id] = result_uri


@pytest.mark.asyncio
async def test_worker_handles_message_and_is_idempotent() -> None:
    settings = Settings(task_queue="test.patents", dlq_queue="test.patents.dlq")
    repository = FakeRepository()
    app, broker = build_worker(
        settings,
        model_factory=FakeModel,
        store_factory=FakeStore,
        repository=repository,
    )
    for hook in app._on_startup_calling:
        await hook()
    message = TaskMessage(
        task_id=uuid4(),
        patents=[Patent(patent_id="EP1", title="AI", abstract="A classifier")],
    )
    async with TestRabbitBroker(broker) as test_broker:
        await test_broker.publish(message, queue=settings.task_queue)
        await test_broker.publish(message, queue=settings.task_queue)

    assert repository.done[message.task_id].endswith(f"{message.task_id}.json")
