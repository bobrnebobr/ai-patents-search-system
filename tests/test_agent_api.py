from unittest.mock import AsyncMock
from uuid import uuid4

from litestar.testing import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from src.app import create_app
from src.config import Settings
from src.schemas.search import PatentMatch
from src.services import patent_downloads
from src.services.agent import build_patent_agent

CHAT_PATH = "/api/v1/agent/chat"


def test_agent_searches_then_downloads_from_current_results(monkeypatch) -> None:
    pdf = AsyncMock()
    pdf.download.return_value = b"%PDF-1.7\n%%EOF\n"
    ids = ["EP3000000A1", "EP4000000A1"]
    patents = [
        PatentMatch(publication_id=id_, title=id_, abstract="Example", score=1) for id_ in ids
    ]

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(parts=[TextPart("Оригинал готов.")])
        return ModelResponse(
            parts=[
                ToolCallPart("search_patents", {"query_en": "battery packs"}),
                ToolCallPart("download_patent_pdf", {"position": 2}),
            ]
        )

    app = create_app(settings=Settings(_env_file=None, agent_llm_api_key=""))
    with TestClient(app=app) as client:
        app.state.patent_agent = build_patent_agent(
            FunctionModel(model), 5, pdf_client=pdf, downloads=app.state.patent_downloads
        )
        monkeypatch.setattr(app.state.encoder_client, "encode", AsyncMock(return_value=[0.1]))
        monkeypatch.setattr(
            app.state.patent_search_client, "search", AsyncMock(return_value=patents)
        )
        monkeypatch.setattr(app.state.reranker_client, "rerank", AsyncMock(return_value=[1.0, 0.9]))
        for history in (
            [],
            [
                {
                    "message": "Previous search",
                    "answer": "Results",
                    "sources": [
                        {"publication_id": "EP1000000A1", "title": "First"},
                        {"publication_id": "EP2000000A1", "title": "Second"},
                    ],
                }
            ],
        ):
            pdf.download.reset_mock()
            response = client.post(
                CHAT_PATH,
                json={"message": "Найди патенты и скачай второй", "history": history},
            )
            assert response.status_code == 200
            result = response.json()
            assert [source["publication_id"] for source in result["sources"]] == ids
            assert result["downloads"][0]["publication_id"] == ids[1]
            pdf.download.assert_awaited_once_with(ids[1])


def test_agent_returns_only_pdf_links_that_fit_together_in_cache(monkeypatch) -> None:
    monkeypatch.setattr(patent_downloads, "MAX_CACHE_BYTES", 32)
    pdf = AsyncMock()
    pdf.download.return_value = b"x" * 12

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            assert "cache is full" in str(messages[-1])
            return ModelResponse(parts=[TextPart("Два файла готовы.")])
        return ModelResponse(
            parts=[
                ToolCallPart("download_patent_pdf", {"publication_id": f"EP{number}A1"})
                for number in (1000000, 2000000, 3000000)
            ]
        )

    app = create_app(settings=Settings(_env_file=None, agent_llm_api_key=""))
    with TestClient(app=app) as client:
        app.state.patent_agent = build_patent_agent(
            FunctionModel(model), 5, pdf_client=pdf, downloads=app.state.patent_downloads
        )
        response = client.post(CHAT_PATH, json={"message": "Скачай три патента"})
        assert response.status_code == 200
        results = response.json()["downloads"]
        assert [item["publication_id"] for item in results] == ["EP1000000A1", "EP2000000A1"]
        for item in results:
            assert client.get(item["download_url"]).status_code == 200


def test_agent_downloads_second_publication_from_latest_results() -> None:
    pdf = AsyncMock()
    pdf.download.return_value = b"%PDF-1.7\n%%EOF\n"
    history = [
        {
            "message": "Find EP patents",
            "answer": "Initial results",
            "sources": [
                {"publication_id": "EP1000000A1", "title": "First"},
                {"publication_id": "EP2000000A1", "title": "Second"},
            ],
        },
        {
            "message": "Narrow the search",
            "answer": "Updated results",
            "sources": [
                {"publication_id": "US20260214865A1", "title": "First"},
                {"publication_id": "WO2026138695A1", "title": "Second"},
            ],
        },
        {"message": "Explain the results", "answer": "An explanation"},
    ]

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert "download_patent_pdf" in {tool.name for tool in info.function_tools}
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(parts=[TextPart("Оригинал готов.")])
        return ModelResponse(parts=[ToolCallPart("download_patent_pdf", {"position": 2})])

    app = create_app(settings=Settings(_env_file=None, agent_llm_api_key=""))
    with TestClient(app=app) as client:
        app.state.patent_agent = build_patent_agent(
            FunctionModel(model), 5, pdf_client=pdf, downloads=app.state.patent_downloads
        )
        response = client.post(
            CHAT_PATH, json={"message": "Скачай второй патент", "history": history}
        )
        assert response.status_code == 200
        result = response.json()
        assert result["search_queries"] == []
        (download,) = result["downloads"]
        assert download["publication_id"] == "WO2026138695A1"
        file = client.get(download["download_url"])
        assert file.status_code == 200
        assert file.content == pdf.download.return_value
        assert file.headers["content-disposition"] == 'attachment; filename="WO2026138695A1.pdf"'
        assert client.get(f"/api/v1/agent/downloads/{uuid4()}").status_code == 404

        history.append(
            {"message": "Search again", "answer": "No results", "search_performed": True}
        )
        empty = client.post(CHAT_PATH, json={"message": "Скачай второй патент", "history": history})
        assert empty.status_code == 200
        assert empty.json()["downloads"] == []
    pdf.download.assert_awaited_once_with("WO2026138695A1")


def test_agent_searches_in_english_and_returns_sources(monkeypatch) -> None:
    query = "liquid cooling for electric vehicle battery packs"
    patent = PatentMatch(
        publication_id="EP1234567A1",
        title="Battery cooling plate",
        abstract="Coolant flows through channels in the plate.",
        score=0.9,
    )

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert [tool.name for tool in info.function_tools] == ["search_patents"]
        if not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(parts=[ToolCallPart("search_patents", {"query_en": query})])
        assert patent.publication_id in str(messages[-1])
        return ModelResponse(parts=[TextPart(f"{patent.publication_id} описывает охлаждение.")])

    app = create_app(settings=Settings(_env_file=None, agent_llm_api_key=""))
    app.state.patent_agent = build_patent_agent(FunctionModel(model), timeout_seconds=5)
    with TestClient(app=app) as client:
        encoder = AsyncMock(return_value=[0.1])
        monkeypatch.setattr(app.state.encoder_client, "encode", encoder)
        monkeypatch.setattr(
            app.state.patent_search_client, "search", AsyncMock(return_value=[patent])
        )
        reranker = AsyncMock(return_value=[1.0])
        monkeypatch.setattr(app.state.reranker_client, "rerank", reranker)
        response = client.post(CHAT_PATH, json={"message": "Найди патенты про охлаждение батарей"})
        encoder.assert_awaited_once_with(query)
        reranker.assert_awaited_once_with(query, [patent])

    assert response.status_code == 200
    result = response.json()
    assert result["search_queries"] == [query]
    assert result["sources"] == [{"publication_id": patent.publication_id, "title": patent.title}]
    assert "охлаждение" in result["answer"]


def test_agent_round_trips_history_and_preserves_search_order(monkeypatch) -> None:
    first_question = "Найди патенты про охлаждение батарей"
    follow_up = "А только с жидкостным охлаждением?"
    first_query = "battery cooling"
    second_query = "liquid cooling for batteries"
    patents = [
        PatentMatch(publication_id="EP1234567A1", title="First", abstract="Plate", score=0.9),
        PatentMatch(publication_id="WO2026138695A1", title="Second", abstract="Coolant", score=0.8),
    ]

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.instructions and "exact English term in parentheses" in info.instructions
        parts = messages[-1].parts
        if any(isinstance(part, ToolReturnPart) for part in parts):
            return ModelResponse(parts=[TextPart("Два результата.")])
        assert isinstance(parts[-1], UserPromptPart)
        if parts[-1].content == first_question:
            return ModelResponse(parts=[ToolCallPart("search_patents", {"query_en": first_query})])

        assert first_question in str(messages)
        assert "1. EP1234567A1\n2. WO2026138695A1" in messages[1].parts[0].content
        return ModelResponse(parts=[ToolCallPart("search_patents", {"query_en": second_query})])

    app = create_app(settings=Settings(_env_file=None, agent_llm_api_key=""))
    app.state.patent_agent = build_patent_agent(FunctionModel(model), timeout_seconds=5)
    with TestClient(app=app) as client:
        encoder = AsyncMock(return_value=[0.1])
        monkeypatch.setattr(app.state.encoder_client, "encode", encoder)
        monkeypatch.setattr(
            app.state.patent_search_client, "search", AsyncMock(return_value=patents)
        )
        monkeypatch.setattr(app.state.reranker_client, "rerank", AsyncMock(return_value=[1.0, 0.9]))
        first = client.post(CHAT_PATH, json={"message": first_question})
        assert first.status_code == 200
        second = client.post(
            CHAT_PATH, json={"message": follow_up, "history": first.json()["history"]}
        )
    assert second.status_code == 200
    result = second.json()
    assert result["search_queries"] == [second_query]
    assert [turn["message"] for turn in result["history"]] == [first_question, follow_up]
    assert encoder.await_args_list[0].args == (first_query,)
    assert encoder.await_args_list[1].args == (second_query,)


def test_agent_returns_503_without_configuration() -> None:
    app = create_app(settings=Settings(_env_file=None, agent_llm_api_key=""))
    with TestClient(app=app) as client:
        response = client.post(CHAT_PATH, json={"message": "Find cooling patents"})
        health = client.get("/healthz")
    assert response.status_code == 503
    assert health.status_code == 200
