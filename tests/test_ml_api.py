from unittest.mock import AsyncMock

import pytest
from litestar import Litestar
from litestar.di import Provide
from litestar.testing import TestClient

from src.api.exception_handlers import EXCEPTION_HANDLERS
from src.api.ml import MLController
from src.app import create_app
from src.clients.errors import (
    UpstreamBadResponseError,
    UpstreamError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)
from src.clients.mlserver import EttinRerankerClient, SpecterEncoderClient
from src.clients.qdrant import PatentSearchClient
from src.config import Settings
from src.schemas import PatentMatch, PatentSearchResponse
from src.services.search import PatentSearchService


def test_patent_search_uses_injected_service() -> None:
    service = AsyncMock(spec=PatentSearchService)
    service.search.return_value = PatentSearchResponse(patents=[])
    app = Litestar(
        route_handlers=[MLController],
        dependencies={"patent_search_service": Provide(lambda: service, sync_to_thread=False)},
    )
    with TestClient(app=app) as client:
        response = client.post(
            "/api/v1/ml/patent-search/process",
            json={"text": "Battery recycling", "limit": 10},
        )

    assert response.status_code == 200
    assert response.json() == {"patents": []}
    service.search.assert_awaited_once_with("Battery recycling", 10)


def test_patent_search_orders_by_raw_score_and_preserves_cosine_and_ties() -> None:
    encoder = AsyncMock(spec=SpecterEncoderClient)
    search = AsyncMock(spec=PatentSearchClient)
    reranker = AsyncMock(spec=EttinRerankerClient)
    encoder.encode.return_value = [0.1]
    matches = [
        PatentMatch(publication_id="EP1", title="First", abstract="A", score=0.9),
        PatentMatch(publication_id="EP2", title="Second", abstract="B", score=0.8),
        PatentMatch(publication_id="EP3", title="Third", abstract="C", score=0.7),
    ]
    search.search.return_value = matches
    reranker.rerank.return_value = [-7.0, 3.0, 3.0]
    service = PatentSearchService(encoder, search, reranker, rerank_candidates=35)
    app = Litestar(
        route_handlers=[MLController],
        dependencies={"patent_search_service": Provide(lambda: service, sync_to_thread=False)},
    )
    with TestClient(app=app) as client:
        response = client.post(
            "/api/v1/ml/patent-search/process", json={"text": "Battery recycling", "limit": 2}
        )
    assert response.status_code == 200
    patents = response.json()["patents"]
    assert [patent["publication_id"] for patent in patents] == ["EP2", "EP3"]
    assert [patent["score"] for patent in patents] == [0.8, 0.7]
    assert [patent["rerank_score"] for patent in patents] == [3.0, 3.0]
    assert [patent["relevance_label"] for patent in patents] == [None, None]
    assert [patent["relevance_score"] for patent in patents] == [None, None]
    search.search.assert_awaited_once_with([0.1], 35)
    reranker.rerank.assert_awaited_once_with("Battery recycling", matches)


@pytest.mark.parametrize(
    ("error_type", "status"),
    [(UpstreamBadResponseError, 502), (UpstreamUnavailableError, 503), (UpstreamTimeoutError, 504)],
)
def test_patent_search_handles_upstream_errors(
    error_type: type[UpstreamError], status: int
) -> None:
    service = AsyncMock(spec=PatentSearchService)
    service.search.side_effect = error_type("External service failed")
    app = Litestar(
        exception_handlers=EXCEPTION_HANDLERS,
        route_handlers=[MLController],
        dependencies={"patent_search_service": Provide(lambda: service, sync_to_thread=False)},
    )
    with TestClient(app=app) as client:
        response = client.post(
            "/api/v1/ml/patent-search/process", json={"text": "Battery recycling"}
        )
    assert response.status_code == status
    assert response.json()["detail"] == "External service failed"


@pytest.mark.parametrize(
    "payload",
    [
        {"text": "   "},
        {"text": "Battery recycling", "limit": 0},
        {"text": "Battery recycling", "limit": 101},
        {"text": "x" * 20001},
        {},
    ],
)
def test_patent_search_validates_input(payload: dict) -> None:
    with TestClient(app=create_app(settings=Settings(_env_file=None))) as client:
        response = client.post("/api/v1/ml/patent-search/process", json=payload)

    assert response.status_code == 400


def test_patent_search_describes_its_english_contract() -> None:
    app = create_app(settings=Settings(_env_file=None))
    with TestClient(app=app) as client:
        schema = client.get("/schema/openapi.json").json()

    route = schema["paths"]["/api/v1/ml/patent-search/process"]["post"]
    assert "English-only" in route["description"]
