import asyncio
import hashlib
import json
from concurrent.futures import Executor
from contextvars import copy_context
from typing import Any, Protocol
from uuid import UUID, uuid5

import numpy as np

from src.repositories.tasks import TaskRepository
from src.schemas import Patent, PatentIndexRecord
from src.schemas.indexing import (
    SPECTER_DIMENSION,
    SPECTER_ENCODER_VERSION,
    IndexCollection,
    validate_specter_collection,
)
from src.schemas.patents import PAYLOAD_FIELDS, input_payload
from src.telemetry import inference_span

INDEX_BATCH_SIZE = 128


class IndexEncoder(Protocol):
    def encode_documents(self, documents: list[tuple[str, str]]) -> np.ndarray: ...


class IndexStorage(Protocol):
    collection: str

    async def close(self) -> None: ...

    async def get_collection(self) -> IndexCollection: ...

    async def payloads(self, ids: list[str]) -> dict[str, dict[str, Any]]: ...

    async def write(
        self,
        *,
        payload_updates: dict[str, dict[str, Any]],
        upserts: dict[str, tuple[dict[str, Any], list[float]]],
    ) -> None: ...


def content_hash(namespace: UUID, version: str, payload: dict[str, Any]) -> str:
    serial = json.dumps([1, str(namespace), version, payload], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serial.encode()).hexdigest()


class PatentIndexer:
    def __init__(self, model: IndexEncoder, storage: IndexStorage) -> None:
        self.model = model
        self.storage = storage
        self.collection = storage.collection

    async def close(self) -> None:
        await self.storage.close()

    encoder_version = SPECTER_ENCODER_VERSION

    def _encode_documents(self, documents: list[tuple[str, str]]) -> np.ndarray:
        with inference_span({"model.encoder.version": self.encoder_version}):
            return self.model.encode_documents(documents)

    async def collection_namespace(self) -> UUID:
        if not self.collection:
            raise ValueError("Index collection is not configured")
        return validate_specter_collection(await self.storage.get_collection())

    @staticmethod
    def _point_id(namespace: UUID, publication_id: str) -> str:
        return str(uuid5(namespace, publication_id))

    async def import_batch(
        self, patents: list[Patent], namespace: UUID, executor: Executor
    ) -> None:
        upserts = {
            self._point_id(namespace, patent.patent_id): input_payload(patent) for patent in patents
        }
        await self._write_vectors(upserts, executor)

    async def index(
        self, patents: list[Patent], repository: TaskRepository, executor: Executor
    ) -> list[PatentIndexRecord]:
        namespace = await self.collection_namespace()
        version = self.encoder_version
        records: dict[str, PatentIndexRecord] = {}
        payloads = {}
        for patent in patents:
            payload = input_payload(patent)
            digest = content_hash(namespace, version, payload)
            records[patent.patent_id] = PatentIndexRecord(
                patent=patent,
                collection=self.collection,
                content_hash=digest,
                encoder_version=version,
            )
            payloads[patent.patent_id] = payload

        indexed = await repository.indexed_hashes(self.collection, list(records))
        changed = [
            key for key, record in records.items() if indexed.get(key) != record.content_hash
        ]
        for start in range(0, len(changed), INDEX_BATCH_SIZE):
            batch = {
                self._point_id(namespace, key): payloads[key]
                for key in changed[start : start + INDEX_BATCH_SIZE]
            }
            await self._write_batch(batch, executor)
        return list(records.values())

    async def _write_batch(
        self,
        batch: dict[str, dict[str, Any]],
        executor: Executor,
    ) -> None:
        by_id = await self.storage.payloads(list(batch))
        upserts = {}
        payload_updates = {}
        for point_id, new in batch.items():
            old = by_id.get(point_id, {})
            old_title, old_abstract = old.get("title"), old.get("abstract")
            texts_match = (
                isinstance(old_title, str)
                and isinstance(old_abstract, str)
                and (old_title.strip(), old_abstract.strip()) == (new["title"], new["abstract"])
            )
            if (
                texts_match
                and old.get("encoder_version", self.encoder_version) == self.encoder_version
            ):
                if any(old.get(field) != value for field, value in new.items()):
                    payload_updates[point_id] = new
                continue
            # Keep metadata from the bulk import when the request omitted it.
            inherited = {key: old[key] for key in PAYLOAD_FIELDS if key in old}
            upserts[point_id] = {**inherited, **new}

        await self._write_vectors(upserts, executor, payload_updates=payload_updates)

    async def _write_vectors(
        self,
        upserts: dict[str, dict[str, Any]],
        executor: Executor,
        *,
        payload_updates: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        vector_updates = {}
        if upserts:
            documents = [(row["title"], row["abstract"]) for row in upserts.values()]
            vectors = await asyncio.get_running_loop().run_in_executor(
                executor, copy_context().run, self._encode_documents, documents
            )
            if (
                vectors.shape != (len(upserts), SPECTER_DIMENSION)
                or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)
            ):
                raise ValueError("Encoder vectors do not match the index collection")
            for (point_id, payload), vector in zip(upserts.items(), vectors, strict=True):
                payload.setdefault("cpc_codes", [])
                payload.setdefault("ipc_codes", [])
                payload["encoder_version"] = self.encoder_version
                vector_updates[point_id] = (payload, vector.tolist())
        await self.storage.write(payload_updates=payload_updates or {}, upserts=vector_updates)
