import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from litestar.testing import TestClient
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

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
from src.schemas.indexing import SPECTER_DIMENSION, specter_collection_metadata
from src.schemas.search import PatentMatch
from src.services.search import PatentSearchService


def valid_output(name: str, dimensions: list[int], data: list[float]) -> dict:
    return {"name": name, "datatype": "FP32", "shape": dimensions, "data": data}


def valid_patents() -> list[PatentMatch]:
    return [
        PatentMatch(publication_id="EP1", title="First", abstract="A", score=0.9),
        PatentMatch(publication_id="EP2", title="Second", abstract="B", score=0.8),
    ]


@pytest.mark.asyncio
async def test_specter_request_and_vector() -> None:
    vector = [0.125] * SPECTER_DIMENSION

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/models/specter3-small/infer"
        assert json.loads(request.content) == {
            "inputs": [
                {"name": "text", "datatype": "BYTES", "shape": [1], "data": ["Battery recycling"]}
            ]
        }
        return httpx.Response(
            200, json={"outputs": [valid_output("embeddings", [1, SPECTER_DIMENSION], vector)]}
        )

    async with httpx.AsyncClient(
        base_url="http://ml:8080", transport=httpx.MockTransport(respond)
    ) as http:
        assert (
            await SpecterEncoderClient(http, "specter3-small").encode("Battery recycling") == vector
        )


@pytest.mark.asyncio
async def test_ettin_request_and_raw_scores() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/models/ettin-reranker-32m/infer"
        assert json.loads(request.content) == {
            "inputs": [
                {"name": "query", "datatype": "BYTES", "shape": [2], "data": ["Solar", "Solar"]},
                {"name": "title", "datatype": "BYTES", "shape": [2], "data": ["First", "Second"]},
                {"name": "abstract", "datatype": "BYTES", "shape": [2], "data": ["A", "B"]},
            ]
        }
        return httpx.Response(200, json={"outputs": [valid_output("scores", [2], [-7.5, 2.0])]})

    async with httpx.AsyncClient(
        base_url="http://ml:8080", transport=httpx.MockTransport(respond)
    ) as http:
        assert await EttinRerankerClient(http, "ettin-reranker-32m").rerank(
            "Solar", valid_patents()
        ) == [-7.5, 2.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_type"),
    [
        (httpx.ReadTimeout("private"), UpstreamTimeoutError),
        (httpx.ConnectError("private"), UpstreamUnavailableError),
    ],
)
async def test_mlserver_transport_errors(error: Exception, expected_type: type[UpstreamError]):
    def respond(request: httpx.Request) -> httpx.Response:
        raise error

    async with httpx.AsyncClient(
        base_url="http://ml:8080", transport=httpx.MockTransport(respond)
    ) as http:
        with pytest.raises(expected_type) as caught:
            await SpecterEncoderClient(http, "specter").encode("query")
    assert "private" not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "error"),
    [
        (404, UpstreamUnavailableError),
        (503, UpstreamUnavailableError),
        (500, UpstreamBadResponseError),
    ],
)
async def test_mlserver_http_errors(status: int, error: type[UpstreamError]) -> None:
    async with httpx.AsyncClient(
        base_url="http://ml:8080",
        transport=httpx.MockTransport(lambda request: httpx.Response(status)),
    ) as http:
        with pytest.raises(error):
            await EttinRerankerClient(http, "ettin").rerank("query", valid_patents())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "shape", "data"),
    [
        ("other", [1, 640], [0.1] * 640),
        ("embeddings", [640], [0.1] * 640),
        ("embeddings", [1, 640], [0.1]),
        ("embeddings", [1, 640], ["0.1"] * 640),
        ("scores", [1, 2], [1.0, 2.0]),
        ("scores", [2], [1.0]),
        ("scores", [2], [True, 1.0]),
        ("scores", [2], [float("inf"), 1.0]),
    ],
)
async def test_mlserver_rejects_malformed_tensors(name: str, shape: list[int], data: list) -> None:
    body = json.dumps({"outputs": [valid_output(name, shape, data)]})
    async with httpx.AsyncClient(
        base_url="http://ml:8080",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=body)),
    ) as http:
        with pytest.raises(UpstreamBadResponseError):
            if name == "scores":
                await EttinRerankerClient(http, "ettin").rerank("query", valid_patents())
            else:
                await SpecterEncoderClient(http, "specter").encode("query")


@pytest.fixture
def sdk() -> AsyncMock:
    client = AsyncMock(spec=AsyncQdrantClient)
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors=models.VectorParams(size=SPECTER_DIMENSION, distance=models.Distance.COSINE)
            ),
            metadata=specter_collection_metadata(uuid4(), "UPLOADED"),
        )
    )
    client.query_points.return_value = SimpleNamespace(
        points=[
            models.ScoredPoint(
                id=1,
                version=1,
                score=0.8,
                payload={"publication_id": "EP123", "title": "Battery", "abstract": "Recycling"},
            )
        ]
    )
    return client


@pytest.mark.asyncio
async def test_qdrant_checks_provenance_and_maps_payload(sdk: AsyncMock) -> None:
    vector = [0.1] * SPECTER_DIMENSION
    result = await PatentSearchClient(sdk, "patents", timeout=5).search(vector, 5)
    assert result[0].publication_id == "EP123"
    assert result[0].score == 0.8
    sdk.get_collection.assert_awaited_once_with("patents")
    sdk.query_points.assert_awaited_once_with(
        collection_name="patents",
        query=vector,
        limit=5,
        with_payload=True,
        with_vectors=False,
        timeout=5,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("model_id", "BAAI/bge-m3"),
        ("model_revision", "old"),
        ("embedding_run_id", "not-a-uuid"),
        ("embedding_dimension", 1024),
        ("import_status", "IMPORTING"),
        ("document_format", "old"),
    ],
)
async def test_qdrant_rejects_incompatible_provenance(sdk: AsyncMock, key: str, value: str) -> None:
    sdk.get_collection.return_value.config.metadata[key] = value
    with pytest.raises(UpstreamUnavailableError, match="incompatible SPECTER3 provenance"):
        await PatentSearchClient(sdk, "patents").search([0.1], 1)
    sdk.query_points.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "error", "expected_type"),
    [
        (
            "get_collection",
            ResponseHandlingException(httpx.ReadTimeout("private")),
            UpstreamTimeoutError,
        ),
        (
            "query_points",
            ResponseHandlingException(httpx.ConnectError("private")),
            UpstreamUnavailableError,
        ),
        (
            "get_collection",
            UnexpectedResponse(403, "Forbidden", b"private", httpx.Headers()),
            UpstreamUnavailableError,
        ),
        (
            "query_points",
            UnexpectedResponse(504, "Timeout", b"private", httpx.Headers()),
            UpstreamTimeoutError,
        ),
    ],
)
async def test_qdrant_errors(
    sdk: AsyncMock, method: str, error: Exception, expected_type: type[UpstreamError]
) -> None:
    getattr(sdk, method).side_effect = error
    with pytest.raises(expected_type) as caught:
        await PatentSearchClient(sdk, "patents").search([0.1], 1)
    assert "private" not in str(caught.value)


@pytest.mark.asyncio
async def test_qdrant_rejects_invalid_payload(sdk: AsyncMock) -> None:
    sdk.query_points.return_value.points[0].payload = {}
    with pytest.raises(UpstreamBadResponseError):
        await PatentSearchClient(sdk, "patents").search([0.1], 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("limit", "candidates"), [(1, 30), (100, 100)])
async def test_search_does_not_rerank_empty_candidates(limit: int, candidates: int) -> None:
    encoder = AsyncMock(spec=SpecterEncoderClient)
    search = AsyncMock(spec=PatentSearchClient)
    reranker = AsyncMock(spec=EttinRerankerClient)
    encoder.encode.return_value = [0.1]
    search.search.return_value = []
    service = PatentSearchService(encoder, search, reranker)

    assert (await service.search("Battery recycling", limit)).patents == []

    search.search.assert_awaited_once_with([0.1], candidates)
    reranker.rerank.assert_not_awaited()


def test_clients_are_shared_and_closed_and_use_new_configuration() -> None:
    settings = Settings(
        _env_file=None, specter_model_name="specter-test", reranker_model_name="ettin-test"
    )
    app = create_app(settings=settings)
    with TestClient(app=app) as client:
        encoder = app.state.encoder_client
        reranker = app.state.reranker_client
        http = encoder.http
        assert reranker.http is http
        assert encoder.model_name == "specter-test"
        assert reranker.model_name == "ettin-test"
        assert app.state.patent_search_client.collection == "patents_specter3_small_v1"
        assert not http.is_closed
        assert client.get("/healthz").status_code == 200
        assert app.state.encoder_client is encoder
        assert app.state.reranker_client is reranker
    assert http.is_closed


def test_new_environment_ignores_legacy_model_settings(monkeypatch) -> None:
    monkeypatch.setenv("ENCODER_MODEL_NAME", "legacy")
    monkeypatch.setenv("CLASSIFIER_MODEL_NAME", "legacy")
    monkeypatch.setenv("SPECTER_COLLECTION", "new_patents")
    monkeypatch.setenv("RERANK_CANDIDATES", "45")
    settings = Settings(_env_file=None)
    assert settings.specter_model_name == "specter3-small"
    assert settings.reranker_model_name == "ettin-reranker-32m"
    assert settings.specter_collection == "new_patents"
    assert settings.rerank_candidates == 45


@pytest.mark.parametrize(
    "values",
    [
        {"specter_collection": " "},
        {"specter_collection": "same", "qdrant_collection": "same"},
        {"rerank_candidates": 0},
        {"rerank_candidates": 101},
    ],
)
def test_settings_reject_invalid_search_configuration(values: dict) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


@pytest.mark.asyncio
async def test_search_pipeline_with_local_qdrant_and_model_endpoints() -> None:
    collection = "test_specter"
    query = "Battery recycling"
    vector = [1.0, *([0.0] * (SPECTER_DIMENSION - 1))]
    candidate_vector = [0.8, 0.6, *([0.0] * (SPECTER_DIMENSION - 2))]
    requests: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if request.url.path == "/v2/models/specter3-small/infer":
            output = valid_output("embeddings", [1, SPECTER_DIMENSION], vector)
        else:
            assert request.url.path == "/v2/models/ettin-reranker-32m/infer"
            assert json.loads(request.content)["inputs"][1]["data"] == ["Battery", "Materials"]
            output = valid_output("scores", [2], [-3.0, 4.0])
        return httpx.Response(200, json={"outputs": [output]})

    sdk = AsyncQdrantClient(":memory:")
    try:
        await sdk.create_collection(
            collection,
            vectors_config=models.VectorParams(
                size=SPECTER_DIMENSION, distance=models.Distance.COSINE
            ),
            metadata=specter_collection_metadata(uuid4(), "UPLOADED"),
        )
        await sdk.upsert(
            collection,
            points=[
                models.PointStruct(
                    id=1,
                    vector=vector,
                    payload={"publication_id": "EP1", "title": "Battery", "abstract": "Recycling"},
                ),
                models.PointStruct(
                    id=2,
                    vector=candidate_vector,
                    payload={"publication_id": "EP2", "title": "Materials", "abstract": "Recovery"},
                ),
            ],
        )
        async with httpx.AsyncClient(
            base_url="http://ml:8080", transport=httpx.MockTransport(respond)
        ) as http:
            service = PatentSearchService(
                SpecterEncoderClient(http, "specter3-small"),
                PatentSearchClient(sdk, collection),
                EttinRerankerClient(http, "ettin-reranker-32m"),
            )
            result = await service.search(query, limit=1)
    finally:
        await sdk.close()

    assert requests == ["/v2/models/specter3-small/infer", "/v2/models/ettin-reranker-32m/infer"]
    assert [patent.publication_id for patent in result.patents] == ["EP2"]
    assert result.patents[0].score == pytest.approx(0.8)
    assert result.patents[0].rerank_score == 4.0
