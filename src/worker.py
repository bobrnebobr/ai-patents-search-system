import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from faststream import FastStream
from faststream.rabbit import RabbitBroker
from loguru import logger

from src.clients.qdrant_index import QdrantIndexClient
from src.clients.s3 import S3ResultStore
from src.config import Settings
from src.logging_config import setup_logging
from src.messaging.broker import WorkerBroker
from src.messaging.subscribers import register_task_subscriber
from src.ml.specter_index import SpecterDocumentEncoder
from src.repositories.tasks import TaskRepository
from src.schemas import TaskMessage
from src.services.indexing import IndexEncoder, PatentIndexer
from src.services.processing import (
    ClassificationResources,
    ProcessingOutcome,
    ResultStore,
    TaskProcessor,
    WorkerModel,
)
from src.telemetry import log_exception, start_telemetry


def create_classifier(settings: Settings) -> WorkerModel:
    from src.ml.classifier import LocalPatentClassifier, PatentClassifier

    if settings.model_backend == "local":
        return LocalPatentClassifier(settings)
    return PatentClassifier(settings)


def create_indexer(settings: Settings, encoder: IndexEncoder) -> PatentIndexer:
    return PatentIndexer(encoder, QdrantIndexClient(settings))


def build_worker(
    settings: Settings | None = None,
    *,
    model_factory: Callable[[Settings], WorkerModel] | None = None,
    index_encoder_factory: Callable[[Settings], IndexEncoder] | None = None,
    store_factory: Callable[[Settings], ResultStore] = S3ResultStore,
    index_factory: Callable[[Settings, IndexEncoder], PatentIndexer] = create_indexer,
    repository: TaskRepository | None = None,
) -> tuple[FastStream, RabbitBroker]:
    config = settings or Settings()
    broker = WorkerBroker(config)

    @asynccontextmanager
    async def logging_lifespan() -> AsyncIterator[None]:
        # FastStream logs startup before calling on_startup.
        setup_logging(config.log_level, "worker")
        yield

    app = FastStream(
        broker, logger=logging.getLogger("faststream.application"), lifespan=logging_lifespan
    )
    repo = repository or TaskRepository(config.database_url)
    selected_model_factory = model_factory or create_classifier
    executor = ThreadPoolExecutor(
        max_workers=config.worker_concurrency, thread_name_prefix="patent-worker"
    )
    classifier = ClassificationResources(
        lambda: selected_model_factory(config), lambda: store_factory(config)
    )
    processor: TaskProcessor
    indexer: PatentIndexer | None = None
    telemetry = None

    @app.on_startup
    async def initialize() -> None:
        nonlocal processor, indexer, telemetry
        setup_logging(config.log_level, "worker")
        telemetry = start_telemetry("worker")
        try:
            await repo.initialize()
            encoder = (
                index_encoder_factory(config)
                if index_encoder_factory is not None
                else SpecterDocumentEncoder(config.inference_threads)
            )
            indexer = index_factory(config, encoder)
            processor = TaskProcessor(
                repo, classifier, indexer, executor, max_attempts=config.max_delivery_attempts
            )
        except BaseException as error:
            log_exception("worker.startup.failed", error)
            try:
                await close_resources()
            except Exception as error:  # noqa: BLE001 - Preserve the startup error.
                log_exception("worker.startup.cleanup_failed", error)
            raise

    @app.on_shutdown
    async def begin_shutdown() -> None:
        logger.bind(event="worker.shutdown.start").info("Worker shutdown started")

    async def close_resources() -> None:
        try:
            if indexer is not None:
                await indexer.close()
        finally:
            try:
                await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)
                await asyncio.to_thread(classifier.close)
            finally:
                if telemetry is not None:
                    await asyncio.to_thread(telemetry.close)

    @app.after_shutdown
    async def close() -> None:
        await close_resources()
        logger.bind(event="worker.shutdown.end").info("Worker shutdown completed")

    async def process(message: TaskMessage) -> ProcessingOutcome:
        return await processor.process(message)

    register_task_subscriber(broker, config, process)
    return app, broker


app, broker = build_worker()


if __name__ == "__main__":
    setup_logging(Settings().log_level, "worker")
    try:
        asyncio.run(app.run())
    except Exception as error:  # noqa: BLE001 - Log safe stack traces at the process boundary.
        log_exception("worker.process.failed", error)
        raise SystemExit(1) from None
