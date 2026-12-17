import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from aio_pika.exceptions import DeliveryError
from pamqp.commands import Basic

from src.config import Settings
from src.messaging.broker import PipelineRuntime
from src.messaging.errors import PublishUncertainError, QueueFullError
from src.repositories.tasks import TaskPublication, TaskRepository
from src.schemas import Patent, TaskMessage


@pytest.fixture
def staged():
    message = TaskMessage(patents=[Patent(patent_id="EP1", title="AI", abstract="Classifier")])
    publication = AsyncMock(spec=TaskPublication)
    publication.stage.return_value = (True, True)
    repository = Mock(spec=TaskRepository)

    @asynccontextmanager
    async def publish_lock(task_id):
        assert task_id == message.task_id
        yield publication

    repository.publication.side_effect = publish_lock
    runtime = PipelineRuntime(Settings(publish_timeout_seconds=0.25), repository=repository)
    return runtime, message, publication


@pytest.mark.asyncio
async def test_confirms_once_and_skips_a_repeat(staged, monkeypatch) -> None:
    runtime, message, publication = staged
    send = AsyncMock(return_value=Basic.Ack())
    monkeypatch.setattr(runtime.publisher, "publish", send)
    publication.confirm.side_effect = OSError("database disconnected after publish")
    await runtime.submit(message)
    publication.confirm.assert_awaited_once()
    assert send.await_args.kwargs["correlation_id"] == str(message.task_id)

    publication.stage.return_value = (False, False)
    await runtime.submit(message)
    send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("created", [True, False])
async def test_broker_rejection_distinguishes_new_from_previously_staged(
    staged, monkeypatch, created
):
    runtime, message, publication = staged
    publication.stage.return_value = (created, True)
    monkeypatch.setattr(
        runtime.publisher, "publish", AsyncMock(side_effect=DeliveryError(None, Basic.Nack()))
    )
    with pytest.raises(QueueFullError if created else PublishUncertainError) as caught:
        await runtime.submit(message)
    assert type(caught.value) is (QueueFullError if created else PublishUncertainError)
    assert publication.remove_pending.await_count == int(created)
    assert publication.retry_later.await_count == int(not created)


@pytest.mark.asyncio
async def test_lost_confirmation_keeps_task_even_if_rescheduling_fails(staged, monkeypatch):
    runtime, message, publication = staged
    monkeypatch.setattr(runtime.publisher, "publish", AsyncMock(side_effect=TimeoutError))
    publication.retry_later.side_effect = OSError
    with pytest.raises(PublishUncertainError):
        await runtime.submit(message)
    publication.retry_later.assert_awaited_once()
    publication.remove_pending.assert_not_awaited()


@pytest.mark.asyncio
async def test_recovery_republishes_saved_messages_at_startup(staged, monkeypatch):
    runtime, message, publication = staged
    runtime.repository.due_publications.return_value = [message.task_id]
    publication.due_message.return_value = message
    confirmed = asyncio.Event()
    publication.confirm.side_effect = lambda: confirmed.set()
    for method in ("start", "stop", "ping"):
        monkeypatch.setattr(runtime.broker, method, AsyncMock(return_value=True))
    monkeypatch.setattr("src.messaging.broker.declare_task_topology", AsyncMock())
    publish = AsyncMock(return_value=True)
    monkeypatch.setattr(runtime.publisher, "publish", publish)

    await runtime.start()
    try:
        assert await runtime.is_ready()
        assert await runtime.readiness_error() is None
        await asyncio.wait_for(confirmed.wait(), timeout=1)
        publish.assert_awaited_once()
        assert publish.await_args.args == (message,)
        runtime.broker.ping.return_value = False
        assert await runtime.readiness_error() == "BrokerUnavailable"
        runtime.broker.ping.return_value = True
        runtime.recovery_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await runtime.recovery_task
        assert await runtime.readiness_error() == "PublicationRecoveryUnavailable"
    finally:
        await runtime.stop()
    assert not await runtime.is_ready()
