from dataclasses import replace
from typing import Any
from uuid import UUID

from qdrant_client import AsyncQdrantClient, models

from src.config import Settings
from src.schemas.indexing import (
    SPECTER_DIMENSION,
    IndexCollection,
    specter_collection_metadata,
    validate_specter_collection,
)


def index_collection_info(info: models.CollectionInfo) -> IndexCollection:
    config = info.config
    params = config.params.vectors
    return IndexCollection(
        metadata=config.metadata or {},
        dimension=params.size if isinstance(params, models.VectorParams) else None,
        cosine=isinstance(params, models.VectorParams)
        and params.distance == models.Distance.COSINE,
    )


class QdrantIndexClient:
    def __init__(self, settings: Settings, *, client: AsyncQdrantClient | None = None) -> None:
        self.collection = settings.specter_collection
        self.timeout = settings.qdrant_timeout
        self._client = client or AsyncQdrantClient(
            url=settings.qdrant_url,
            port=settings.resolved_qdrant_port,
            api_key=settings.qdrant_api_key.get_secret_value() or None,
            timeout=self.timeout + 10,
            check_compatibility=False,
        )

    async def close(self) -> None:
        await self._client.close()

    async def get_collection(self) -> IndexCollection:
        return index_collection_info(await self._client.get_collection(self.collection))

    async def create_import_collection(self, namespace: UUID, provenance: dict[str, Any]) -> None:
        if await self._client.collection_exists(self.collection):
            raise ValueError(f"Collection {self.collection!r} exists. Choose a new name or resume.")
        if not await self._client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(
                size=SPECTER_DIMENSION, distance=models.Distance.COSINE
            ),
            metadata={
                **provenance,
                **specter_collection_metadata(namespace, "IMPORTING"),
                "imported_rows": 0,
            },
            timeout=self.timeout,
        ):
            raise RuntimeError("Qdrant did not confirm collection creation")
        await self._validate_import_collection(namespace)

    async def _validate_import_collection(
        self, namespace: UUID | None = None
    ) -> tuple[UUID, dict[str, Any]]:
        info = await self.get_collection()
        if info.metadata.get("import_status") != "IMPORTING":
            raise ValueError("Collection is not in IMPORTING state")
        pending = replace(info, metadata={**info.metadata, "import_status": "UPLOADED"})
        found = validate_specter_collection(pending)
        if namespace is not None and found != namespace:
            raise ValueError("Collection namespace does not match the import")
        return found, info.metadata

    async def resume_import(
        self, provenance: dict[str, Any], expected_count: int
    ) -> tuple[UUID, int]:
        namespace, metadata = await self._validate_import_collection()
        if any(key not in metadata or metadata[key] != value for key, value in provenance.items()):
            raise ValueError("Collection was created for a different source parquet, mode or limit")
        checkpoint = metadata.get("imported_rows")
        if type(checkpoint) is not int or not 0 <= checkpoint <= expected_count:
            raise ValueError("Collection has an invalid import checkpoint")
        return namespace, checkpoint

    async def save_import_checkpoint(self, namespace: UUID, imported_rows: int) -> None:
        await self._validate_import_collection(namespace)
        if not await self._client.update_collection(
            self.collection, metadata={"imported_rows": imported_rows}, timeout=self.timeout
        ):
            raise RuntimeError("Qdrant did not confirm the import checkpoint")

    async def complete_import(self, namespace: UUID, expected_count: int) -> None:
        await self._validate_import_collection(namespace)
        count = await self._client.count(self.collection, exact=True, timeout=self.timeout)
        if count.count != expected_count:
            raise ValueError(f"Expected {expected_count} points, Qdrant contains {count.count}")
        if not await self._client.update_collection(
            self.collection, metadata={"import_status": "UPLOADED"}, timeout=self.timeout
        ):
            raise RuntimeError("Qdrant did not confirm import completion")
        if validate_specter_collection(await self.get_collection()) != namespace:
            raise ValueError("Uploaded collection namespace does not match the import")

    async def payloads(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        points = await self._client.retrieve(
            collection_name=self.collection, ids=ids, with_payload=True, with_vectors=False
        )
        return {str(point.id): point.payload or {} for point in points}

    async def write(
        self,
        *,
        payload_updates: dict[str, dict[str, Any]],
        upserts: dict[str, tuple[dict[str, Any], list[float]]],
    ) -> None:
        operations: list[models.UpdateOperation] = [
            models.SetPayloadOperation(
                set_payload=models.SetPayload(payload=payload, points=[point_id])
            )
            for point_id, payload in payload_updates.items()
        ]
        if upserts:
            points = [
                models.PointStruct(id=point_id, vector=vector, payload=payload)
                for point_id, (payload, vector) in upserts.items()
            ]
            operations.append(models.UpsertOperation(upsert=models.PointsList(points=points)))
        if not operations:
            return

        results = await self._client.batch_update_points(
            collection_name=self.collection,
            update_operations=operations,
            wait=True,
            timeout=self.timeout,
        )
        if len(results) != len(operations) or any(
            item.status != models.UpdateStatus.COMPLETED for item in results
        ):
            raise RuntimeError("Qdrant did not confirm all index writes")
