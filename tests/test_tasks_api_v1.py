from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from litestar.testing import TestClient

from src.app import create_app
from src.config import Settings
from src.messaging.errors import PublishUncertainError
from src.repositories.health import PostgresHealthError
from src.repositories.tasks import TaskConflictError, TaskRepository
from src.schemas import PatentLabel, TaskMetrics, TaskResult, TaskState

CLASSIFY = {
    "task_type": "CLASSIFY_PATENTS",
    "patents": [{"patent_id": "EP1", "title": "AI", "abstract": "Classifier"}],
}


@pytest.fixture
def task_client():
    application = create_app(settings=Settings(pipeline_enabled=False, retry_after_seconds=7))
    runtime = SimpleNamespace(submit=AsyncMock(), repository=AsyncMock(spec=TaskRepository))
    with TestClient(app=application) as client:
        application.state.pipeline = runtime
        yield client, runtime


def test_classification_requires_nonblank_query(task_client):
    client, runtime = task_client
    assert client.post("/api/v1/tasks", json=CLASSIFY).status_code == 400
    assert client.post("/api/v1/tasks", json={**CLASSIFY, "query": "  "}).status_code == 400
    assert client.post("/process", json=[]).status_code == 400
    runtime.submit.assert_not_awaited()


def test_ambiguous_submission_uses_the_same_task_id_on_repeat(task_client):
    client, runtime = task_client
    request = {**CLASSIFY, "query": " classifiers "}
    headers = {"Idempotency-Key": "job-1"}
    runtime.submit.side_effect = [PublishUncertainError, None, TaskConflictError("conflict")]

    response = client.post("/api/v1/tasks", json=request, headers=headers)
    assert response.status_code == 504
    assert response.headers["retry-after"] == "7"

    accepted = client.post("/api/v1/tasks", json=request, headers=headers)
    assert accepted.status_code == 202
    assert accepted.json()["task_id"] == response.headers["x-task-id"]
    message = runtime.submit.await_args.args[0]
    assert message.query == message.patents[0].query == "classifiers"

    conflict = client.post("/api/v1/tasks", json={**request, "query": "different"}, headers=headers)
    assert conflict.status_code == 409
    assert (
        client.post("/api/v1/tasks", json=request, headers={"Idempotency-Key": " "}).status_code
        == 400
    )


def test_task_reads_expose_status_result_and_metrics(task_client):
    client, runtime = task_client
    now = datetime.now(UTC)
    task = TaskState(
        task_id=uuid4(),
        task_type="CLASSIFY_PATENTS",
        status="DONE",
        attempts=2,
        created_at=now,
        started_at=now,
        finished_at=now,
        result_uri="s3://test/result.json",
        error=None,
    )
    path = f"/api/v1/tasks/{task.task_id}"
    result = TaskResult(
        task_id=task.task_id,
        result_uri=task.result_uri,
        labels=[PatentLabel(patent_id="EP1", label="relevant", score=0.9)],
    )

    runtime.repository.get_task.return_value = None
    assert client.get(path).status_code == 404
    assert client.get(f"{path}/result").status_code == 404
    runtime.repository.get_task.return_value = task.model_copy(update={"status": "FAILED"})
    assert client.get(f"{path}/result").json()["status"] == "FAILED"
    runtime.repository.get_task.return_value = task
    runtime.repository.get_result.return_value = result
    assert client.get(path).json()["attempts"] == 2
    assert client.get(f"{path}/result").json()["labels"][0]["label"] == "relevant"

    runtime.repository.metrics.return_value = TaskMetrics(
        counts={"DONE": 1},
        oldest_pending_age_seconds=None,
        average_processing_seconds=0.25,
        last_successful_import_at=now,
    )
    assert client.get("/api/v1/tasks/metrics").json()["counts"] == {"DONE": 1}
    runtime.repository.get_task.side_effect = OSError
    assert client.get(path).status_code == 503


def test_readyz_reports_postgres_readiness_without_the_optional_pipeline(task_client, monkeypatch):
    client, _ = task_client
    postgres = AsyncMock(return_value="16.4")
    monkeypatch.setattr("src.services.health.postgres_version", postgres)
    assert client.get("/readyz").json()["status"] == "ok"
    postgres.side_effect = PostgresHealthError("OSError")
    assert client.get("/readyz").status_code == 503


@pytest.mark.parametrize(
    "fields",
    [
        {"title": "  "},
        {"metadata": {"source_language": "de"}},
        {"metadata": {"cpc_codes": "G06N"}},
        {"metadata": {"publication_date": "2026-02-30"}},
    ],
)
def test_index_rejects_invalid_patents_before_publication(task_client, fields):
    client, runtime = task_client
    patent = CLASSIFY["patents"][0] | fields
    response = client.post(
        "/api/v1/tasks", json={"task_type": "INDEX_PATENTS", "patents": [patent]}
    )
    assert response.status_code == 400
    runtime.submit.assert_not_awaited()


def test_index_accepts_valid_patents_without_a_query(task_client):
    client, runtime = task_client
    response = client.post("/api/v1/tasks", json={**CLASSIFY, "task_type": "INDEX_PATENTS"})
    assert response.status_code == 202
    runtime.submit.assert_awaited_once()


def test_index_rejects_conflicting_patents_before_publication(task_client):
    client, runtime = task_client
    patent = CLASSIFY["patents"][0]
    response = client.post(
        "/api/v1/tasks",
        json={"task_type": "INDEX_PATENTS", "patents": [patent, patent | {"title": "Another"}]},
    )
    assert response.status_code == 400
    runtime.submit.assert_not_awaited()
