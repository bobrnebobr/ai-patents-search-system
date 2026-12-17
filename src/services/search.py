from typing import Protocol

from src.schemas.search import PatentMatch, PatentSearchResponse


class SearchEncoder(Protocol):
    async def encode(self, text: str) -> list[float]: ...


class PatentRetriever(Protocol):
    async def search(self, vector: list[float], limit: int) -> list[PatentMatch]: ...


class PatentReranker(Protocol):
    async def rerank(self, query: str, patents: list[PatentMatch]) -> list[float]: ...


class PatentSearchService:
    def __init__(
        self,
        encoder: SearchEncoder,
        search: PatentRetriever,
        reranker: PatentReranker,
        *,
        rerank_candidates: int = 30,
    ) -> None:
        self.encoder = encoder
        self.search_client = search
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates

    async def search(self, text: str, limit: int) -> PatentSearchResponse:
        vector = await self.encoder.encode(text)
        patents = await self.search_client.search(vector, max(self.rerank_candidates, limit))
        if not patents:
            return PatentSearchResponse(patents=[])

        scores = await self.reranker.rerank(text, patents)
        ranked = sorted(zip(scores, patents, strict=True), key=lambda item: -item[0])
        return PatentSearchResponse(
            patents=[
                patent.model_copy(
                    update={"rerank_score": score, "relevance_label": None, "relevance_score": None}
                )
                for score, patent in ranked[:limit]
            ]
        )
