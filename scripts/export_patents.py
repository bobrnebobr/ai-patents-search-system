import argparse
import asyncio
import os
from datetime import date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from qdrant_client import AsyncQdrantClient

from src.config import Settings
from src.schemas.patents import PAYLOAD_FIELDS, Patent, input_payload

PAGE_SIZE = 512
_REQUIRED_FIELDS = ("publication_id", "title", "abstract")
_DATE_FIELD = "publication_date"
_FIELD_TYPES = {
    _DATE_FIELD: pa.date32(),
    "cpc_codes": pa.list_(pa.string()),
    "ipc_codes": pa.list_(pa.string()),
}
_SCHEMA = pa.schema(
    [
        pa.field(
            field, _FIELD_TYPES.get(field, pa.string()), nullable=field not in _REQUIRED_FIELDS
        )
        for field in (*_REQUIRED_FIELDS, *PAYLOAD_FIELDS)
    ]
)


class PatentExportError(RuntimeError):
    pass


def _publication_date(value: object) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return datetime.fromisoformat(value).date()
    raise ValueError("Invalid publication date")


def _row(payload: dict[str, Any]) -> dict[str, Any]:
    patent = Patent(
        patent_id=payload["publication_id"],
        title=payload["title"],
        abstract=payload["abstract"],
        metadata={
            field: payload[field]
            for field in (*PAYLOAD_FIELDS, "language")
            if payload.get(field) is not None
        },
    )
    row = input_payload(patent)
    row[_DATE_FIELD] = _publication_date(payload.get(_DATE_FIELD))
    return row


async def export_patents(
    client: AsyncQdrantClient, collection: str, output: Path, *, timeout: int
) -> int:
    if not collection.strip():
        raise PatentExportError("Set QDRANT_COLLECTION to the legacy collection.")
    if output.exists() or output.is_symlink():
        raise PatentExportError("The output already exists.")
    expected = (await client.count(collection, exact=True, timeout=timeout)).count
    if expected <= 0:
        raise PatentExportError("The source collection is empty.")

    with NamedTemporaryFile(dir=output.parent, delete=False) as temporary_file:
        temporary = Path(temporary_file.name)
    seen: set[str] = set()
    try:
        with pq.ParquetWriter(temporary, _SCHEMA) as writer:
            offset = None
            previous_offsets: set[int | str] = set()
            while True:
                points, next_offset = await client.scroll(
                    collection,
                    offset=offset,
                    limit=PAGE_SIZE,
                    with_payload=[*_SCHEMA.names, "language"],
                    with_vectors=False,
                    timeout=timeout,
                )
                if not points and next_offset is not None:
                    raise PatentExportError("The source returned an empty intermediate page.")
                try:
                    rows = [_row(point.payload or {}) for point in points]
                    page = pa.Table.from_pylist(rows, schema=_SCHEMA)
                except (KeyError, ValueError, TypeError, pa.ArrowInvalid, pa.ArrowTypeError):
                    raise PatentExportError("A source patent has invalid payload fields.") from None
                ids = {row["publication_id"] for row in rows}
                if len(ids) != len(rows) or seen.intersection(ids):
                    raise PatentExportError("The source contains duplicate publication IDs.")
                seen.update(ids)
                if len(seen) > expected:
                    raise PatentExportError("The source count changed during export.")
                if rows:
                    writer.write_table(page)
                if next_offset is None:
                    break
                if next_offset in previous_offsets:
                    raise PatentExportError("The source returned a repeated pagination cursor.")
                previous_offsets.add(next_offset)
                offset = next_offset

        actual = (await client.count(collection, exact=True, timeout=timeout)).count
        if not (expected == actual == len(seen)):
            raise PatentExportError("The source count did not match the exported publication IDs.")
        try:
            os.link(temporary, output)
        except FileExistsError:
            raise PatentExportError("The output already exists.") from None
        return actual
    finally:
        temporary.unlink()


async def _run(output: Path) -> int:
    settings = Settings()
    collection = settings.qdrant_collection.get_secret_value()
    if not collection.strip():
        raise PatentExportError("Set QDRANT_COLLECTION to the legacy collection.")
    output.parent.mkdir(parents=True, exist_ok=True)
    client = AsyncQdrantClient(
        url=settings.qdrant_url,
        port=settings.resolved_qdrant_port,
        api_key=settings.qdrant_api_key.get_secret_value() or None,
        timeout=settings.qdrant_timeout + 10,
        check_compatibility=False,
    )
    try:
        return await export_patents(client, collection, output, timeout=settings.qdrant_timeout)
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the legacy Qdrant patent payloads.")
    parser.add_argument("--output", type=Path, required=True, help="New local Parquet file")
    args = parser.parse_args()
    try:
        count = asyncio.run(_run(args.output))
    except PatentExportError as error:
        parser.exit(1, f"{error}\n")
    except Exception:  # noqa: BLE001 - Upstream exceptions can include connection credentials.
        parser.exit(1, "Patent export failed while reading Qdrant or writing the local file.\n")
    print(f"Exported {count} patents.")


if __name__ == "__main__":
    main()
