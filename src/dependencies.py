from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from litestar import Litestar
from litestar.datastructures import State
from litestar.di import NamedDependency, Provide
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from qdrant_client import AsyncQdrantClient

from src.clients.epo import EpoClient
from src.clients.epo_pdf import EpoPdfClient
from src.clients.errors import UpstreamUnavailableError
from src.clients.mlserver import EttinRerankerClient, SpecterEncoderClient
from src.clients.qdrant import PatentSearchClient
from src.config import Settings
from src.services.agent import PatentAgent, build_patent_agent
from src.services.health import HealthService
from src.services.patent_downloads import PatentDownloads
from src.services.search import PatentSearchService
from src.services.tasks import TaskService

DependencyMap = dict[str, Provide]


@asynccontextmanager
async def ml_clients_lifespan(app: Litestar) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    async with AsyncExitStack() as stack:
        app.state.patent_downloads = PatentDownloads()
        http = await stack.enter_async_context(
            httpx.AsyncClient(base_url=settings.mlserver_url, timeout=settings.mlserver_timeout)
        )
        qdrant = AsyncQdrantClient(
            url=settings.qdrant_url,
            port=settings.resolved_qdrant_port,
            api_key=settings.qdrant_api_key.get_secret_value() or None,
            timeout=settings.qdrant_timeout + 10,
            check_compatibility=False,
        )
        stack.push_async_callback(qdrant.close)
        app.state.encoder_client = SpecterEncoderClient(http, settings.specter_model_name)
        app.state.reranker_client = EttinRerankerClient(http, settings.reranker_model_name)
        app.state.patent_search_client = PatentSearchClient(
            qdrant, settings.specter_collection, settings.qdrant_timeout
        )
        if (
            settings.agent_llm_base_url
            and settings.agent_llm_model.strip()
            and settings.agent_llm_api_key.get_secret_value().strip()
        ):
            llm = await stack.enter_async_context(
                AsyncOpenAI(
                    base_url=str(settings.agent_llm_base_url),
                    api_key=settings.agent_llm_api_key.get_secret_value(),
                    timeout=settings.agent_timeout_seconds,
                    max_retries=0,
                )
            )
            model = OpenAIChatModel(
                settings.agent_llm_model.strip(),
                provider=OpenAICompatibleProvider("patent-agent", openai_client=llm),
            )
            epo_http = await stack.enter_async_context(
                httpx.AsyncClient(timeout=15.0, follow_redirects=False)
            )
            epo_key = settings.epo_ops_consumer_key.get_secret_value().strip()
            epo_secret = settings.epo_ops_consumer_secret.get_secret_value().strip()
            ops = (
                EpoClient(epo_http, epo_key, epo_secret, settings.epo_request_interval_seconds)
                if epo_key and epo_secret
                else None
            )
            app.state.patent_agent = build_patent_agent(
                model,
                settings.agent_timeout_seconds,
                pdf_client=EpoPdfClient(epo_http, ops),
                downloads=app.state.patent_downloads,
                download_timeout_seconds=settings.agent_pdf_timeout_seconds,
            )
        yield


def provide_encoder_client(state: State) -> SpecterEncoderClient:
    return state.encoder_client


def provide_patent_search_client(state: State) -> PatentSearchClient:
    return state.patent_search_client


def provide_reranker_client(state: State) -> EttinRerankerClient:
    return state.reranker_client


def provide_patent_search_service(
    encoder_client: NamedDependency[SpecterEncoderClient],
    patent_search_client: NamedDependency[PatentSearchClient],
    reranker_client: NamedDependency[EttinRerankerClient],
    settings: NamedDependency[Settings],
) -> PatentSearchService:
    return PatentSearchService(
        encoder_client,
        patent_search_client,
        reranker_client,
        rerank_candidates=settings.rerank_candidates,
    )


def provide_health_service(state: State, settings: NamedDependency[Settings]) -> HealthService:
    return HealthService(settings, state.get("pipeline"))


def provide_task_service(state: State) -> TaskService:
    runtime = state.get("pipeline")
    return TaskService(runtime, getattr(runtime, "repository", None))


def provide_patent_agent(state: State) -> PatentAgent:
    agent = state.get("patent_agent")
    if agent is None:
        raise UpstreamUnavailableError("Patent agent LLM is not configured")
    return agent


def provide_patent_downloads(state: State) -> PatentDownloads:
    return state.patent_downloads


def create_settings_provider(settings: Settings) -> Callable[[], Settings]:
    def provide_settings() -> Settings:
        return settings

    return provide_settings


def create_dependencies(settings: Settings) -> DependencyMap:
    return {
        "health_service": Provide(provide_health_service, sync_to_thread=False),
        "task_service": Provide(provide_task_service, sync_to_thread=False),
        "encoder_client": Provide(provide_encoder_client, sync_to_thread=False),
        "patent_search_client": Provide(provide_patent_search_client, sync_to_thread=False),
        "reranker_client": Provide(provide_reranker_client, sync_to_thread=False),
        "patent_search_service": Provide(provide_patent_search_service, sync_to_thread=False),
        "patent_agent": Provide(provide_patent_agent, sync_to_thread=False),
        "patent_downloads": Provide(provide_patent_downloads, sync_to_thread=False),
        "settings": Provide(
            create_settings_provider(settings),
            use_cache=True,
            sync_to_thread=False,
        ),
    }
