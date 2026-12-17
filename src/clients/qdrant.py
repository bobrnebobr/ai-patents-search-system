import httpx
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from src.clients.errors import (
    UpstreamBadResponseError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)
from src.clients.qdrant_index import index_collection_info
from src.schemas.indexing import validate_specter_collection
from src.schemas.search import PatentMatch


class PatentSearchClient:
    def __init__(self, client: AsyncQdrantClient, collection: str, timeout: int = 300) -> None:
        self.client = client
        self.collection = collection
        self.timeout = timeout

    async def search(self, vector: list[float], limit: int) -> list[PatentMatch]:
        if not self.collection:
            raise UpstreamUnavailableError("Patent search collection is not configured")
        try:
            info = await self.client.get_collection(self.collection)
            try:
                validate_specter_collection(index_collection_info(info))
            except ValueError as exc:
                raise UpstreamUnavailableError(
                    "Patent search collection has incompatible SPECTER3 provenance"
                ) from exc
            result = await self.client.query_points(
                collection_name=self.collection,
                query=vector,
                limit=limit,
                with_payload=True,
                with_vectors=False,
                timeout=self.timeout,
            )
        except ResponseHandlingException as exc:
            if isinstance(exc.source, httpx.TimeoutException):
                raise UpstreamTimeoutError("Qdrant request timed out") from exc
            raise UpstreamUnavailableError("Qdrant is unavailable") from exc
        except UnexpectedResponse as exc:
            error_type = (
                UpstreamTimeoutError if exc.status_code == 504 else UpstreamUnavailableError
            )
            raise error_type("Qdrant search failed") from exc

        try:
            return [
                PatentMatch.model_validate({**(point.payload or {}), "score": point.score})
                for point in result.points
            ]
        except ValidationError as exc:
            raise UpstreamBadResponseError("Qdrant returned an invalid patent payload") from exc
