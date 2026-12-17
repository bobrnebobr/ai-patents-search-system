from typing import ClassVar

from litestar import Controller, post
from litestar.di import NamedDependency
from litestar.status_codes import HTTP_200_OK

from src.schemas import PatentSearchRequest, PatentSearchResponse
from src.services.search import PatentSearchService


class MLController(Controller):
    path = "/api/v1/ml"
    tags: ClassVar[list[str]] = ["ML"]

    @post(
        "/patent-search/process",
        status_code=HTTP_200_OK,
        summary="Search patents in English",
        description=(
            "English-only search. SPECTER3 retrieves candidates from Qdrant, "
            "then Ettin reranks the candidates by relevance."
        ),
    )
    async def search_patents(
        self,
        data: PatentSearchRequest,
        patent_search_service: NamedDependency[PatentSearchService],
    ) -> PatentSearchResponse:
        return await patent_search_service.search(data.text, data.limit)
