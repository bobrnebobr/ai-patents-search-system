import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from faststream import FastStream
from faststream.rabbit import RabbitBroker
from loguru import logger

from src.clients.qdrant_index import QdrantIndexClient
from src.clients.s3 import S3ResultStore
from src.config import Settings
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
    app = FastStream(broker)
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

    @app.on_startup
    async def initialize() -> None:
        nonlocal processor, indexer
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
        except BaseException:
            try:
                await close()
            except Exception as error:  # noqa: BLE001 - Preserve the startup error.
                logger.warning(
                    "Could not clean up failed worker startup ({})", type(error).__name__
                )
            raise

    @app.after_shutdown
    async def close() -> None:
        try:
            if indexer is not None:
                await indexer.close()
        finally:
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)
            await asyncio.to_thread(classifier.close)

    async def process(message: TaskMessage) -> ProcessingOutcome:
        return await processor.process(message)

    register_task_subscriber(broker, config, process)
    return app, broker


app, broker = build_worker()
