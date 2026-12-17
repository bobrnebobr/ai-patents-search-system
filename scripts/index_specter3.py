import argparse
import asyncio
import fcntl
import hashlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import gettempdir
from typing import Any
from uuid import uuid4

import pyarrow.parquet as pq

from src.clients.qdrant_index import QdrantIndexClient
from src.config import Settings
from src.ml.specter3 import DEFAULT_MODEL_PATH
from src.ml.specter_index import SpecterDocumentEncoder
from src.schemas import Patent
from src.schemas.patents import PAYLOAD_FIELDS
from src.services.indexing import INDEX_BATCH_SIZE, PatentIndexer

DEFAULT_PARQUET = Path("data/processed/epo_english_v1/patents_search.parquet")
PAYLOAD_COLUMNS = ["publication_id", "title", "abstract", *PAYLOAD_FIELDS]


def _patent(row: dict[str, Any]) -> Patent:
    metadata = {field: row[field] for field in PAYLOAD_FIELDS if row[field] is not None}
    if "publication_date" in metadata:
        metadata["publication_date"] = metadata["publication_date"].isoformat()
    return Patent(
        patent_id=row["publication_id"],
        title=row["title"],
        abstract=row["abstract"],
        metadata=metadata,
    )


@contextmanager
def _import_lock(settings: Settings) -> Iterator[None]:
    target = f"{settings.qdrant_url}:{settings.resolved_qdrant_port}/{settings.specter_collection}"
    key = hashlib.sha256(target.encode()).hexdigest()
    lock = Path(gettempdir()) / f"patent-radar-specter-import-{key}.lock"
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another local import is running for this collection") from error
        yield


async def index_corpus(
    storage: QdrantIndexClient,
    indexer: PatentIndexer,
    parquet: pq.ParquetFile | None,
    *,
    limit: int | None,
    source_sha256: str | None,
    resume: bool = False,
) -> int:
    expected_count = 0 if parquet is None else parquet.metadata.num_rows
    if limit is not None:
        expected_count = min(expected_count, limit)
    if parquet is not None and expected_count <= 0:
        raise ValueError("Expected at least one patent in the source parquet file")

    provenance = {
        "import_mode": "empty" if parquet is None else "parquet",
        "source_sha256": source_sha256 or "",
        "source_limit": limit or 0,
        "source_rows": expected_count,
    }
    if resume:
        namespace, checkpoint = await storage.resume_import(provenance, expected_count)
    else:
        namespace, checkpoint = uuid4(), 0
        await storage.create_import_collection(namespace, provenance)
    seen: set[str] = set()
    if parquet is not None:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="specter-import") as executor:
            for batch in parquet.iter_batches(batch_size=INDEX_BATCH_SIZE, columns=PAYLOAD_COLUMNS):
                remaining = expected_count - len(seen)
                patents = [_patent(row) for row in batch.slice(0, remaining).to_pylist()]
                ids = {patent.patent_id for patent in patents}
                if len(ids) != len(patents) or ids.intersection(seen):
                    raise ValueError("Duplicate publication ID in source parquet file")
                already_indexed = max(0, checkpoint - len(seen))
                seen.update(ids)
                if already_indexed < len(patents):
                    await indexer.import_batch(patents[already_indexed:], namespace, executor)
                    await storage.save_import_checkpoint(namespace, len(seen))
                    print(f"{storage.collection}: indexed {len(seen)}/{expected_count}", flush=True)
                if len(seen) == expected_count:
                    break
        if len(seen) != expected_count:
            raise ValueError(f"Expected {expected_count} source rows, read {len(seen)}")
    await storage.complete_import(namespace, expected_count)
    return expected_count


async def _run(args: argparse.Namespace) -> None:
    configured = Settings()
    settings = Settings(specter_collection=args.collection) if args.collection else configured
    if args.limit is not None and settings.specter_collection == configured.specter_collection:
        raise ValueError("--limit requires a separate --collection for the smoke index")

    with _import_lock(settings):
        if args.empty:
            await _index(settings, args, None, None)
        else:
            if not args.model_path.is_dir():
                raise FileNotFoundError(f"Local SPECTER3 checkpoint not found at {args.model_path}")
            with args.parquet.open("rb") as stream:
                sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
                parquet = pq.ParquetFile(stream)
                try:
                    missing = set(PAYLOAD_COLUMNS).difference(parquet.schema_arrow.names)
                    if missing:
                        columns = ", ".join(sorted(missing))
                        raise ValueError(f"Source parquet file is missing columns: {columns}")
                    await _index(settings, args, parquet, sha256)
                finally:
                    parquet.close()


async def _index(
    settings: Settings,
    args: argparse.Namespace,
    parquet: pq.ParquetFile | None,
    sha256: str | None,
) -> None:
    storage = QdrantIndexClient(settings)
    encoder = SpecterDocumentEncoder(settings.inference_threads, args.model_path)
    indexer = PatentIndexer(encoder, storage)
    try:
        count = await index_corpus(
            storage, indexer, parquet, limit=args.limit, source_sha256=sha256, resume=args.resume
        )
        print(f"{storage.collection}: UPLOADED ({count} patents)")
    finally:
        await indexer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a new SPECTER3-small Qdrant collection.")
    parser.add_argument("--collection", help="New collection name (defaults to SPECTER_COLLECTION)")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET, help="Local patent corpus")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, help="Index at most this many rows for a smoke run")
    mode.add_argument("--empty", action="store_true", help="Create an empty collection for tasks")
    parser.add_argument("--resume", action="store_true", help="Continue the same unfinished import")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
