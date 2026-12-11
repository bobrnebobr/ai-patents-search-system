import asyncio
from collections.abc import Callable

from faststream import AckPolicy, FastStream
from faststream.rabbit import RabbitBroker
from faststream.rabbit.schemas import Channel

from src.config import Settings
from src.pipeline.model import LocalPatentClassifier, PatentClassifier
from src.pipeline.repository import TaskRepository
from src.pipeline.schemas import TaskMessage, TaskResult
from src.pipeline.storage import RustFSResultStore
from src.pipeline.topology import dead_letter_queue, dlq_exchange, task_queue


def build_worker(
    settings: Settings | None = None,
    *,
    model_factory: Callable[[Settings], PatentClassifier | LocalPatentClassifier] | None = None,
    store_factory: Callable[[Settings], RustFSResultStore] = RustFSResultStore,
    repository: TaskRepository | None = None,
) -> tuple[FastStream, RabbitBroker]:
    config = settings or Settings()
    broker = RabbitBroker(
        config.rabbitmq_url,
        default_channel=Channel(prefetch_count=config.worker_concurrency),
        graceful_timeout=60.0,
    )
    app = FastStream(broker)
    repo = repository or TaskRepository(config.database_url)
    resources: dict[str, object] = {}
    selected_model_factory = model_factory
    if selected_model_factory is None:
        selected_model_factory = (
            LocalPatentClassifier if config.model_backend == "local" else PatentClassifier
        )

    @app.on_startup
    async def initialize() -> None:
        resources["model"] = await asyncio.to_thread(selected_model_factory, config)
        resources["store"] = await asyncio.to_thread(store_factory, config)
        await repo.initialize()

    broker.publisher(dead_letter_queue(config), exchange=dlq_exchange(), persist=True)

    @broker.subscriber(task_queue(config), ack_policy=AckPolicy.NACK_ON_ERROR)
    async def label_patents(message: TaskMessage) -> None:
        if await repo.result_uri(message.task_id) is not None:
            return
        model = resources["model"]
        store = resources["store"]
        labels = await asyncio.to_thread(model.predict, message.patents)
        result = TaskResult(
            task_id=message.task_id,
            labels=labels,
            model_uri=model.model_uri,
        )
        result_uri = await asyncio.to_thread(store.put, result)
        await repo.mark_done(message.task_id, result_uri)

    return app, broker


app, broker = build_worker()
