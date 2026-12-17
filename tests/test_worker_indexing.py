from concurrent.futures import ThreadPoolExecutor
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4, uuid5

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient, models

from scripts import index_specter3
from src.clients.qdrant_index import QdrantIndexClient
from src.config import Settings
from src.schemas import Patent, PatentMatch
from src.schemas.indexing import (
    SPECTER_DIMENSION,
    IndexCollection,
    specter_collection_metadata,
    validate_specter_collection,
)
from src.services.indexing import PatentIndexer


@pytest_asyncio.fixture
async def client():
    store = AsyncQdrantClient(":memory:")
    try:
        yield store
    finally:
        await store.close()


async def make_indexer(client):
    collection = "test_patents"
    namespace = uuid4()
    await client.create_collection(
        collection,
        models.VectorParams(size=SPECTER_DIMENSION, distance=models.Distance.COSINE),
        metadata=specter_collection_metadata(namespace, "UPLOADED"),
    )
    encoder = SimpleNamespace(
        encode_documents=Mock(
            side_effect=lambda documents: np.repeat(
                np.eye(1, SPECTER_DIMENSION, k=1, dtype=np.float32), len(documents), axis=0
            )
        )
    )
    settings = Settings(specter_collection=collection)
    storage = QdrantIndexClient(settings, client=client)
    return PatentIndexer(encoder, storage), namespace


@pytest.mark.asyncio
async def test_indexer_reuses_imported_ids_and_only_encodes_changed_texts(client) -> None:
    indexer, namespace = await make_indexer(client)
    imported_id = str(uuid5(namespace, "EP001"))
    new_id = str(uuid5(namespace, "EP002"))
    imported = Patent(
        patent_id="EP001", title="Imported", abstract="Original abstract", query="ignore me"
    )
    await client.upsert(
        indexer.collection,
        [
            models.PointStruct(
                id=imported_id,
                vector=[1.0, *[0.0] * (SPECTER_DIMENSION - 1)],
                payload={
                    "publication_id": "EP001",
                    "family_id": "DOCDB",
                    "title": " Imported ",
                    "abstract": "Original abstract",
                    "source_language": "en",
                    "cpc_codes": ["X"],
                },
            )
        ],
        wait=True,
    )
    added = Patent(
        patent_id="EP002",
        title="New",
        abstract="New abstract",
        query="ignore me too",
        metadata={"ipc_codes": ["Y"], "publication_date": "2026-03-26", "unused": 123},
    )
    repo = SimpleNamespace(indexed_hashes=AsyncMock(return_value={}))
    with ThreadPoolExecutor(max_workers=1) as executor:
        records = await indexer.index([imported, added], repo, executor)
        indexer.model.encode_documents.assert_called_once_with([("New", "New abstract")])

        repo.indexed_hashes.return_value = {
            item.patent.patent_id: item.content_hash for item in records
        }
        repeated = imported.model_copy(update={"query": "different query"})
        same = await indexer.index([repeated, added], repo, executor)
        assert [item.content_hash for item in same] == [item.content_hash for item in records]
        indexer.model.encode_documents.assert_called_once()

        modified = imported.model_copy(update={"abstract": "Revised abstract"})
        await indexer.index([modified], repo, executor)
        assert indexer.model.encode_documents.call_args.args == (
            [("Imported", "Revised abstract")],
        )
        indexer.model.encode_documents.reset_mock()
        repo.indexed_hashes.return_value = {}
        # A retry after Qdrant succeeds but before PG commits also reuses the vector.
        await indexer.index([modified], repo, executor)
        indexer.model.encode_documents.assert_not_called()

    saved = await client.retrieve(indexer.collection, [imported_id, new_id], with_vectors=True)
    by_id = {point.id: point for point in saved}
    assert len(by_id) == 2
    old_point = by_id[imported_id]
    assert old_point.vector == [0.0, 1.0, *[0.0] * (SPECTER_DIMENSION - 2)]
    assert old_point.payload["family_id"] == "DOCDB"
    assert old_point.payload["cpc_codes"] == ["X"]
    match = PatentMatch.model_validate({**by_id[new_id].payload, "score": 1})
    assert match.publication_id == "EP002" and match.ipc_codes == ["Y"]
    assert by_id[new_id].payload["publication_date"] == "2026-03-26T00:00:00Z"
    assert not {"query", "unused", "relevance_score"}.intersection(by_id[new_id].payload)


@pytest.mark.asyncio
async def test_indexer_checks_provenance_and_input_before_writing(client) -> None:
    indexer, _namespace = await make_indexer(client)
    repo = SimpleNamespace(indexed_hashes=AsyncMock(return_value={}))
    patent = Patent(
        patent_id="A",
        title="Titel",
        abstract="Deutscher Text",
        metadata={"source_language": "de"},
    )

    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(ValueError, match="requires English"):
            await indexer.index([patent], repo, executor)
        await client.update_collection(indexer.collection, metadata={"model_revision": "different"})
        with pytest.raises(ValueError, match="model_revision"):
            await indexer.index([patent], repo, executor)

    repo.indexed_hashes.assert_not_awaited()
    indexer.model.encode_documents.assert_not_called()
    assert (await client.count(indexer.collection)).count == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_dimension", 640.0),
        ("model_id", "BAAI/bge-m3"),
        ("model_revision", "different"),
        ("max_seq_length", 2048),
        ("normalize_embeddings", 1),
        ("document_format", "different"),
        ("import_status", "IMPORTING"),
        ("embedding_run_id", "invalid"),
    ],
)
def test_specter_validator_rejects_mismatched_metadata(field, value):
    metadata = specter_collection_metadata(uuid4(), "UPLOADED")
    metadata[field] = value
    with pytest.raises(ValueError, match=field):
        validate_specter_collection(IndexCollection(metadata, SPECTER_DIMENSION, True))


@pytest.mark.asyncio
async def test_import_resumes_after_checkpoint_and_does_not_modify_existing_collection(
    client, tmp_path, monkeypatch
):
    path = tmp_path / "input.parquet"
    rows = [
        {
            **dict.fromkeys(index_specter3.PAYLOAD_COLUMNS),
            "publication_id": f"EP{index}",
            "title": f"Title {index}",
            "abstract": f"Abstract {index}",
            "publication_date": date(2026, 10, 1),
            "cpc_codes": ["A"],
        }
        for index in range(4)
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    monkeypatch.setattr(index_specter3, "INDEX_BATCH_SIZE", 2)
    settings = Settings(specter_collection="resume_test")
    storage = QdrantIndexClient(settings, client=client)
    calls = []

    def encode(documents):
        calls.append(documents)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return np.repeat(np.eye(1, SPECTER_DIMENSION, dtype=np.float32), len(documents), axis=0)

    indexer = PatentIndexer(SimpleNamespace(encode_documents=encode), storage)
    with path.open("rb") as stream:
        parquet = pq.ParquetFile(stream)

        with pytest.raises(RuntimeError, match="interrupted"):
            await index_specter3.index_corpus(
                storage, indexer, parquet, limit=3, source_sha256="hash"
            )
        metadata = (await storage.get_collection()).metadata
        assert metadata["import_status"] == "IMPORTING"
        assert metadata["imported_rows"] == 2

        with pytest.raises(ValueError, match="exists"):
            await index_specter3.index_corpus(
                storage, indexer, parquet, limit=3, source_sha256="hash"
            )
        with pytest.raises(ValueError, match="different source"):
            await index_specter3.index_corpus(
                storage, indexer, parquet, limit=4, source_sha256="hash", resume=True
            )
        with pytest.raises(ValueError, match="different source"):
            await index_specter3.index_corpus(
                storage, indexer, parquet, limit=3, source_sha256="changed", resume=True
            )
        assert (
            await index_specter3.index_corpus(
                storage, indexer, parquet, limit=3, source_sha256="hash", resume=True
            )
            == 3
        )
        with pytest.raises(ValueError, match="IMPORTING"):
            await index_specter3.index_corpus(
                storage, indexer, parquet, limit=3, source_sha256="hash", resume=True
            )

    namespace = validate_specter_collection(await storage.get_collection())
    first_id = str(uuid5(namespace, "EP0"))
    payload = (await storage.payloads([first_id]))[first_id]
    assert payload["publication_date"] == "2026-10-01T00:00:00Z"
    assert payload["cpc_codes"] == ["A"]
    assert calls == [
        [("Title 0", "Abstract 0"), ("Title 1", "Abstract 1")],
        [("Title 2", "Abstract 2")],
        [("Title 2", "Abstract 2")],
    ]


@pytest.mark.asyncio
async def test_import_can_create_an_empty_collection_without_loading_the_encoder(client):
    settings = Settings(specter_collection="empty_collection")
    storage = QdrantIndexClient(settings, client=client)
    encoder = SimpleNamespace(encode_documents=Mock())
    indexer = PatentIndexer(encoder, storage)
    assert (
        await index_specter3.index_corpus(storage, indexer, None, limit=None, source_sha256=None)
        == 0
    )
    encoder.encode_documents.assert_not_called()
    assert validate_specter_collection(await storage.get_collection())
