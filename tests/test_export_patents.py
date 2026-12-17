import sys
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pyarrow.parquet as pq
import pytest
from qdrant_client import AsyncQdrantClient

from scripts import export_patents as script
from scripts.index_specter3 import PAYLOAD_COLUMNS, _patent


def _point(publication_id: str, **fields) -> SimpleNamespace:
    payload = {"publication_id": publication_id, "title": "Title", "abstract": "Abstract", **fields}
    return SimpleNamespace(payload=payload)


@pytest.fixture
def client() -> AsyncMock:
    return AsyncMock(spec=AsyncQdrantClient)


@pytest.mark.asyncio
async def test_export_streams_full_collection_in_import_format(tmp_path, client: AsyncMock) -> None:
    output = tmp_path / "patents.parquet"
    client.count.side_effect = [SimpleNamespace(count=3), SimpleNamespace(count=3)]
    client.scroll.side_effect = [
        (
            [
                _point(
                    "EP1",
                    publication_date="2026-04-04T23:30:00-03:00",
                    source_language="en-GB",
                    cpc_codes=["A01"],
                    family_id="F1",
                ),
                _point("EP2", publication_date=date(2026, 3, 5), ipc_codes=[]),
            ],
            0,
        ),
        ([_point("EP3")], None),
    ]

    assert await script.export_patents(client, "old", output, timeout=7) == 3

    assert client.mock_calls == [
        call.count("old", exact=True, timeout=7),
        call.scroll(
            "old",
            offset=None,
            limit=script.PAGE_SIZE,
            with_payload=[*PAYLOAD_COLUMNS, "language"],
            with_vectors=False,
            timeout=7,
        ),
        call.scroll(
            "old",
            offset=0,
            limit=script.PAGE_SIZE,
            with_payload=[*PAYLOAD_COLUMNS, "language"],
            with_vectors=False,
            timeout=7,
        ),
        call.count("old", exact=True, timeout=7),
    ]
    with pq.ParquetFile(output) as parquet:
        table = parquet.read()
        assert table.column_names == PAYLOAD_COLUMNS
        assert parquet.num_row_groups == 2
    patents = [_patent(row) for row in table.to_pylist()]
    assert [patent.patent_id for patent in patents] == ["EP1", "EP2", "EP3"]
    assert patents[0].metadata == {
        "publication_date": "2026-04-04",
        "source_language": "en",
        "cpc_codes": ["A01"],
        "family_id": "F1",
    }
    assert patents[1].metadata["publication_date"] == "2026-03-05"
    assert patents[2].metadata == {"source_language": "en"}
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("counts", "pages", "error"),
    [
        ([0], [], "empty"),
        ([2, 2], [([_point("EP1")], None)], "did not match"),
        ([1, 2], [([_point("EP1")], None)], "did not match"),
        ([1], [([], 77)], "empty intermediate page"),
        ([2], [([_point("EP1")], 77), ([_point("EP2")], 77)], "repeated pagination cursor"),
        ([2], [([_point("EP1")], 1), ([_point("EP1")], None)], "duplicate publication IDs"),
        ([1], [([_point("EP1", publication_date="bad")], None)], "invalid payload"),
        ([1], [([_point("EP1", cpc_codes="A01")], None)], "invalid payload"),
        ([1], [([_point(" ")], None)], "invalid payload"),
    ],
)
async def test_export_does_not_publish_incomplete_or_invalid_data(
    tmp_path, client: AsyncMock, counts: list[int], pages: list, error: str
) -> None:
    output = tmp_path / "patents.parquet"
    client.count.side_effect = [SimpleNamespace(count=count) for count in counts]
    client.scroll.side_effect = pages

    with pytest.raises(script.PatentExportError, match=error):
        await script.export_patents(client, "old", output, timeout=7)

    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_export_does_not_overwrite_existing_file(tmp_path, client: AsyncMock) -> None:
    output = tmp_path / "patents.parquet"
    output.write_text("existing")
    with pytest.raises(script.PatentExportError, match="already exists"):
        await script.export_patents(client, "old", output, timeout=7)
    assert output.read_text() == "existing"
    client.count.assert_not_awaited()


@pytest.mark.asyncio
async def test_export_does_not_overwrite_file_created_during_scroll(
    tmp_path, client: AsyncMock
) -> None:
    output = tmp_path / "patents.parquet"

    async def scroll(*args, **kwargs):
        output.write_text("other writer")
        return [_point("EP1")], None

    client.count.return_value = SimpleNamespace(count=1)
    client.scroll.side_effect = scroll
    with pytest.raises(script.PatentExportError, match="already exists"):
        await script.export_patents(client, "old", output, timeout=7)

    assert output.read_text() == "other writer"
    assert list(tmp_path.iterdir()) == [output]


def test_export_cli_reads_only_legacy_collection_and_hides_credentials(
    tmp_path, client: AsyncMock, monkeypatch, capsys
) -> None:
    output = tmp_path / "patents.parquet"
    monkeypatch.setattr(sys, "argv", ["export_patents", "--output", str(output)])
    monkeypatch.setenv("QDRANT_COLLECTION", "legacy-patents")
    monkeypatch.setenv("SPECTER_COLLECTION", "new-display")
    monkeypatch.setenv("QDRANT_API_KEY", "sensitive-value")
    monkeypatch.setattr(script, "AsyncQdrantClient", Mock(return_value=client))
    client.count.side_effect = OSError("sensitive-value from downstream")
    with pytest.raises(SystemExit) as caught:
        script.main()
    assert caught.value.code == 1
    assert "sensitive-value" not in capsys.readouterr().err
    assert client.count.await_args.args == ("legacy-patents",)
    client.close.assert_awaited_once()
    assert not output.exists()
