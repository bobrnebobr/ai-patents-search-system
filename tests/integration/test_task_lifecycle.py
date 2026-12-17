import asyncio
from unittest.mock import patch
from uuid import uuid4

import asyncpg
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from litestar.testing import AsyncTestClient
from qdrant_client import models
from testcontainers.community.postgres import PostgresContainer
from testcontainers.community.qdrant import QdrantContainer
from testcontainers.community.rabbitmq import RabbitMqContainer

from src.app import create_app
from src.clients.qdrant import PatentSearchClient
from src.config import Settings
from src.messaging.topology import dead_letter_queue
from src.repositories.tasks import TaskRepository
from src.schemas import PatentLabel, TaskMessage, TaskResultReference
from src.schemas.indexing import (
    SPECTER_DIMENSION,
    SPECTER_ENCODER_VERSION,
    specter_collection_metadata,
)
from src.schemas.patents import InvalidIndexInput
from src.worker import build_worker


async def upgrade_head(url):
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", url)
    await asyncio.to_thread(command.upgrade, config, "head")


async def completed(client, task_path, *, expected="DONE"):
    async with asyncio.timeout(15):
        while True:
            state = (await client.get(task_path)).json()
            if state["status"] in {"DONE", "FAILED"}:
                assert state["status"] == expected, state
                return state
            await asyncio.sleep(0.05)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_migration_adopts_legacy_tasks_and_repeated_upgrade_preserves_them() -> None:
    with PostgresContainer("postgres:16-alpine", driver=None) as postgres:
        url = postgres.get_connection_url()
        task_id = uuid4()
        result_uri = "s3://test/legacy.json"
        connection = await asyncpg.connect(url)
        try:
            await connection.execute(
                """
                CREATE TABLE pipeline_tasks (
                    task_id UUID PRIMARY KEY,
                    status TEXT NOT NULL,
                    result_uri TEXT,
                    error TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    finished_at TIMESTAMPTZ
                )
                """
            )
            await connection.execute(
                "INSERT INTO pipeline_tasks (task_id, status, result_uri) VALUES ($1, 'DONE', $2)",
                task_id,
                result_uri,
            )
        finally:
            await connection.close()

        repository = TaskRepository(url)
        with pytest.raises(RuntimeError, match="alembic upgrade head"):
            await repository.initialize()
        await upgrade_head(url)
        await upgrade_head(url)
        await asyncio.gather(repository.initialize(), repository.initialize())
        state = await repository.get_task(task_id)
        assert state is not None
        assert (state.task_type, state.attempts, state.status) == ("CLASSIFY_PATENTS", 0, "DONE")
        result = await repository.get_result(task_id)
        assert type(result) is TaskResultReference
        assert result.result_uri == result_uri


@pytest.mark.integration
@pytest.mark.asyncio
async def test_invalid_queued_index_input_fails_without_retry() -> None:
    with PostgresContainer("postgres:16-alpine", driver=None) as postgres:
        url = postgres.get_connection_url()
        await upgrade_head(url)
        repository = TaskRepository(url)
        message = TaskMessage(
            task_type="INDEX_PATENTS",
            patents=[{"patent_id": "EP1", "title": "Title", "abstract": "Abstract"}],
        )
        with pytest.raises(InvalidIndexInput):
            async with repository.processing(message, max_attempts=3) as attempt:
                assert attempt == 1
                raise InvalidIndexInput("invalid input")

        state = await repository.get_task(message.task_id)
        assert state is not None
        assert state.status == "FAILED"
        assert state.attempts == 1
        assert state.finished_at is not None
        async with repository.processing(message, max_attempts=3) as attempt:
            assert attempt is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_from_cold_start_through_redelivery_and_search() -> None:
    with (
        PostgresContainer("postgres:16-alpine", driver=None) as postgres,
        RabbitMqContainer("rabbitmq:4.1-management-alpine") as rabbit,
        QdrantContainer("qdrant/qdrant:v1.19.2", api_key="integration-test-key") as qdrant,
    ):
        rabbit_params = rabbit.get_connection_params()
        credentials = rabbit_params.credentials
        settings = Settings(
            database_url=postgres.get_connection_url(),
            rabbitmq_url=f"amqp://{credentials.username}:{credentials.password}"
            f"@{rabbit_params.host}:{rabbit_params.port}/",
            qdrant_url=f"http://{qdrant.rest_host_address}",
            qdrant_api_key="integration-test-key",
            specter_collection="patents_specter3",
            pipeline_enabled=True,
            queue_max_length=3,
        )
        await upgrade_head(settings.database_url)
        namespace = uuid4()
        sdk = qdrant.get_async_client(check_compatibility=False, timeout=10)
        try:
            collection = settings.specter_collection
            await sdk.create_collection(
                collection,
                vectors_config=models.VectorParams(
                    size=SPECTER_DIMENSION, distance=models.Distance.COSINE
                ),
                metadata=specter_collection_metadata(namespace, "UPLOADED"),
            )

            class Model:
                model_uri = "models:/patent-classifier/1"

                def __init__(self) -> None:
                    self.model_versions = {
                        "encoder": "models:/patent-bi-encoder/1",
                        "classifier": self.model_uri,
                    }
                    self.classifications = 0

                def predict(self, patents):
                    if patents[0].patent_id == "EP-FAIL":
                        raise RuntimeError("private error detail")
                    if patents[0].patent_id == "EP-OVERFLOW":
                        return [PatentLabel(patent_id="EP-OVERFLOW", label="relevant", score=0.9)]
                    self.classifications += 1
                    if self.classifications == 1:
                        raise RuntimeError("transient classifier failure")
                    assert [patent.query for patent in patents] == ["battery recycling"]
                    return [PatentLabel(patent_id="EP1", label="relevant", score=0.9)]

            class IndexEncoder:
                encodings = 0

                def encode_documents(self, documents):
                    self.encodings += 1
                    return np.repeat(
                        np.eye(1, SPECTER_DIMENSION, dtype=np.float32), len(documents), axis=0
                    )

            class Store:
                def put(self, result):
                    return f"s3://test/labels/{result.task_id}.json"

            model = Model()
            encoder = IndexEncoder()
            worker, worker_broker = build_worker(
                settings,
                model_factory=lambda _: model,
                index_encoder_factory=lambda _: encoder,
                store_factory=lambda _: Store(),
            )
            application = create_app(settings=settings)
            patents = [{"patent_id": "EP1", "title": "Battery", "abstract": "Cell recycling"}]
            classification = {
                "task_type": "CLASSIFY_PATENTS",
                "query": "battery recycling",
                "patents": patents,
            }
            headers = {"Idempotency-Key": "classify-one"}
            async with AsyncTestClient(app=application) as client:
                assert (await client.get("/readyz")).status_code == 200
                publisher = application.state.pipeline.publisher
                publish = publisher.publish

                async def lose_confirm(*args, **kwargs):
                    await publish(*args, **kwargs)
                    raise TimeoutError

                with patch.object(publisher, "publish", side_effect=lose_confirm):
                    unknown = await client.post(
                        "/api/v1/tasks", json=classification, headers=headers
                    )
                assert unknown.status_code == 504
                task_id = unknown.headers["x-task-id"]
                path = f"/api/v1/tasks/{task_id}"
                assert (await client.get(path)).json()["status"] == "PENDING"
                assert (await client.get(f"{path}/result")).status_code == 409

                repeated = await client.post("/api/v1/tasks", json=classification, headers=headers)
                assert repeated.status_code == 202
                assert repeated.headers["location"] == path
                indexed = await client.post(
                    "/api/v1/tasks", json={"task_type": "INDEX_PATENTS", "patents": patents}
                )
                assert indexed.status_code == 202
                metric_path = "/api/v1/tasks/metrics"
                queued_before_rejection = []
                for _ in range(10):
                    pending = (await client.get(metric_path)).json()["counts"]["PENDING"]
                    overflow = await client.post(
                        "/api/v1/tasks",
                        json={
                            **classification,
                            "patents": [{**patents[0], "patent_id": "EP-OVERFLOW"}],
                        },
                    )
                    if overflow.status_code == 503:
                        break
                    assert overflow.status_code == 202
                    queued_before_rejection.append(overflow.headers["location"])
                else:
                    pytest.fail("RabbitMQ continued accepting messages beyond its queue limit")
                assert overflow.headers["retry-after"] == str(settings.retry_after_seconds)
                metrics = (await client.get(metric_path)).json()
                assert metrics["counts"]["PENDING"] == pending
                assert metrics["oldest_pending_age_seconds"] >= 0
                assert (await client.get(f"/api/v1/tasks/{uuid4()}")).status_code == 404

                await worker.start()
                try:
                    assert (await completed(client, path))["attempts"] == 2
                    result = (await client.get(f"{path}/result")).json()
                    assert result["labels"] == [
                        {"patent_id": "EP1", "label": "relevant", "score": 0.9}
                    ]
                    assert result["query"] == "battery recycling"
                    assert result["model_versions"] == model.model_versions
                    assert result["result_uri"] == f"s3://test/labels/{task_id}.json"

                    index_path = indexed.headers["location"]
                    await completed(client, index_path)
                    index_result = (await client.get(f"{index_path}/result")).json()
                    assert index_result["indexed_ids"] == ["EP1"]
                    assert index_result["model_versions"] == {"encoder": SPECTER_ENCODER_VERSION}
                    for queued_path in queued_before_rejection:
                        await completed(client, queued_path)

                    second_index = await client.post(
                        "/api/v1/tasks", json={"task_type": "INDEX_PATENTS", "patents": patents}
                    )
                    await completed(client, second_index.headers["location"])
                    assert model.classifications == 2
                    assert encoder.encodings == 1
                    assert (await sdk.count(collection, exact=True)).count == 1
                    search_vector = [1.0, *[0.0] * (SPECTER_DIMENSION - 1)]
                    found = await PatentSearchClient(sdk, collection, 5).search(search_vector, 5)
                    assert [patent.publication_id for patent in found] == ["EP1"]

                    failed = await client.post(
                        "/api/v1/tasks",
                        json={
                            **classification,
                            "patents": [{**patents[0], "patent_id": "EP-FAIL"}],
                        },
                    )
                    final = await completed(client, failed.headers["location"], expected="FAILED")
                    assert final["attempts"] == settings.max_delivery_attempts
                    assert final["error"] == "Processing failed (RuntimeError)"
                    dlq = await worker_broker.declare_queue(dead_letter_queue(settings))
                    async with asyncio.timeout(5):
                        message = await dlq.get(fail=False)
                        while message is None:
                            await asyncio.sleep(0.05)
                            message = await dlq.get(fail=False)
                    assert (
                        str(TaskMessage.model_validate_json(message.body).task_id)
                        == final["task_id"]
                    )
                    await message.reject(requeue=True)
                finally:
                    await worker.stop()
        finally:
            await sdk.close()
