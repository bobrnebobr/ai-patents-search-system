import json
from unittest.mock import AsyncMock

import pytest
from litestar.testing import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pamqp.commands import Basic

from src import telemetry
from src.app import create_app
from src.config import Settings
from src.messaging.broker import PipelineRuntime, WorkerBroker
from src.messaging.subscribers import register_task_subscriber
from src.repositories.tasks import TaskPublication
from src.schemas import Patent, TaskMessage
from src.services.processing import ClassificationResources, ProcessingOutcome, TaskProcessor


@pytest.fixture
def collected_spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    runtime = telemetry.Telemetry("api", tracer_provider=provider)
    monkeypatch.setattr(telemetry, "_active", runtime)
    yield exporter
    runtime.close()


def new_message():
    return TaskMessage(
        patents=[Patent(patent_id="EP1234", title="Batteries", abstract="A battery system")]
    )


@pytest.mark.asyncio
async def test_recovered_publish_uses_original_trace_and_headers(collected_spans, monkeypatch):
    task = new_message()
    connection = AsyncMock()
    connection.fetchval.side_effect = [True]
    publication = TaskPublication(connection, task.task_id)
    runtime = PipelineRuntime(Settings(_env_file=None))
    send = AsyncMock(return_value=Basic.Ack())
    monkeypatch.setattr(runtime.publisher, "publish", send)

    with telemetry.span("POST /api/v1/tasks") as api:
        task.remember_publish_headers(telemetry.trace_headers())
        await publication.stage(task, 1)
        payload = connection.fetchval.await_args.args[-2]
        assert "_publish_headers" not in task.model_dump()
    connection.fetchval.side_effect = None
    connection.fetchval.return_value = payload
    restored = await publication.due_message()
    assert restored is not None
    await runtime.task_publisher.publish(restored)

    publish = collected_spans.get_finished_spans()[-1]
    assert publish.context.trace_id == api.get_span_context().trace_id
    assert publish.parent.span_id == api.get_span_context().span_id
    headers = send.await_args.kwargs["headers"]
    assert headers["traceparent"].split("-")[2] == f"{publish.context.span_id:016x}"
    assert send.await_args.kwargs["correlation_id"] == str(task.task_id)

    retry = new_message()
    retry.task_id = task.task_id
    connection.fetchval.return_value = None
    connection.fetchrow.return_value = {
        "message_fingerprint": None,
        "task_type": task.task_type,
        "publish_payload": payload,
        "needs_publish": True,
    }
    with telemetry.span("HTTP retry"):
        retry.remember_publish_headers(telemetry.trace_headers())
        assert await publication.stage(retry, 1) == (False, True)
        await runtime.task_publisher.publish(retry)
    resumed_publish = collected_spans.get_finished_spans()[-2]
    assert resumed_publish.context.trace_id == publish.context.trace_id
    assert retry.created_at == task.created_at


@pytest.mark.asyncio
async def test_inference_in_thread_is_child_of_process_and_error_safe(
    collected_spans,
    capsys,
):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from faststream.rabbit.testing import TestRabbitBroker

    from src.logging_config import setup_logging

    setup_logging("INFO", "worker")
    task = new_message()
    settings = Settings(_env_file=None, task_queue="telemetry.tasks")
    broker = WorkerBroker(settings)

    class BrokenModel:
        model_uri = "models:/classifier/7"

        def __init__(self):
            self.model_versions = {"classifier": self.model_uri}
            self.model_aliases = {"classifier": "champion"}

        def predict(self, _patents):
            raise RuntimeError("postgresql://db:secret@postgres/patents")

    @asynccontextmanager
    async def processing(_message, *, max_attempts):
        yield max_attempts

    repository = SimpleNamespace(
        processing=processing,
        get_task=AsyncMock(return_value=SimpleNamespace(status="FAILED")),
    )
    with ThreadPoolExecutor() as executor:
        processor = TaskProcessor(
            repository,
            ClassificationResources(BrokenModel, object),
            None,
            executor,
            max_attempts=3,
        )

        async def process(message):
            outcome = await processor.process(message)
            assert outcome is ProcessingOutcome.FAILED
            return outcome

        register_task_subscriber(broker, settings, process)
        with telemetry.span("publish") as publisher:
            headers = telemetry.trace_headers()
            headers.update({"x-delivery-count": 2, "patent-run-id": "batch1"})
        async with TestRabbitBroker(broker) as fake:
            await fake.publish(
                task,
                queue=settings.task_queue,
                correlation_id=str(task.task_id),
                headers=headers,
            )

    spans = {item.name: item for item in collected_spans.get_finished_spans()}
    inference = spans["inference"]
    process_span = spans["process"]
    assert inference.parent.span_id == process_span.context.span_id
    assert process_span.context.trace_id == publisher.get_span_context().trace_id
    assert process_span.attributes["task.attempt"] == 3
    assert inference.attributes["model.classifier.alias"] == "champion"
    assert process_span.status.status_code == StatusCode.ERROR
    assert {event.name for event in process_span.events} >= {"exception", "worker.task.dlq"}
    records = capsys.readouterr().out
    assert "secret" not in records
    errors = [json.loads(line) for line in records.splitlines() if "worker.task.failed" in line]
    assert errors[0]["trace_id"] == f"{inference.context.trace_id:032x}"
    assert errors[0]["run_id"] == "batch1"
    assert errors[0]["attempt"] == 3
    assert "predict" in errors[0]["stacktrace"]


def test_http_503_marks_the_task_request_span(collected_spans, capsys):
    app = create_app(settings=Settings(_env_file=None, pipeline_enabled=False))
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/tasks",
            json={
                "task_type": "CLASSIFY_PATENTS",
                "query": "batteries",
                "patents": [new_message().patents[0].model_dump(mode="json")],
            },
        )
    assert response.status_code == 503
    (request,) = collected_spans.get_finished_spans()
    assert request.name == "POST /api/v1/tasks"
    assert request.status.status_code == StatusCode.ERROR
    log = next(
        json.loads(line) for line in capsys.readouterr().out.splitlines() if "http.request" in line
    )
    assert log["trace_id"] == f"{request.context.trace_id:032x}"
    assert log["status_code"] == "503"
