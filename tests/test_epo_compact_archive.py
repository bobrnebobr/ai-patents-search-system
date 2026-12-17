import json
from datetime import date
from hashlib import sha256
from unittest.mock import AsyncMock, Mock
from uuid import NAMESPACE_URL, uuid5

import pytest

from src.clients.epo import EpoError, EpoPage
from src.clients.s3 import S3Archive
from src.config import Settings
from src.messaging.errors import QueueFullError
from src.services.ingestion import EpoImporter

DAY = date(2026, 9, 2)
WO = "pd=20260902 and pn=WO"
US = "pd=20260902 and pn=US"
XML_EMPTY = b"<fault><code>SERVER.EntityNotFound</code></fault>"
JSON_EMPTY = b'{"fault":{"code":{"$":"SERVER.EntityNotFound"}}}'


class Archive:
    def __init__(self):
        self.objects = {}

    def read(self, key):
        return self.objects.get(key)

    def write(self, key, content):
        self.objects[key] = content

    def uri(self, key):
        return f"s3://mock/{key}"


def encoded_page(begin, compact):
    if compact:
        return json.dumps(
            {
                "ops:world-patent-data": {
                    "ops:biblio-search": {
                        "@total-result-count": "3",
                        "ops:range": {"@begin": begin, "@end": begin},
                        "ops:search-result": {
                            "exchange-document": {
                                "@country": "WO",
                                "@doc-number": f"2026000{begin}",
                                "@kind": "A1",
                                "bibliographic-data": {
                                    "invention-title": {"@lang": "en", "$": "Title"},
                                },
                                "abstract": {"@lang": "en", "$": "Abstract"},
                            },
                        },
                    },
                },
            }
        ).encode()
    return f"""
    <world-patent-data>
      <biblio-search total-result-count="3">
        <range begin="{begin}" end="{begin}"/>
        <search-result>
          <exchange-document country="WO" doc-number="2026000{begin}" kind="A1">
            <bibliographic-data>
              <invention-title lang="en">Title</invention-title>
            </bibliographic-data>
            <abstract lang="en">Abstract</abstract>
          </exchange-document>
        </search-result>
      </biblio-search>
    </world-patent-data>
    """.encode()


@pytest.mark.asyncio
@pytest.mark.parametrize("compact", [False, True])
async def test_switch_resume_keeps_archived_order_and_task_identity(compact):
    archive = Archive()
    runs = Mock(advance=AsyncMock())
    publisher = Mock(submit=AsyncMock(side_effect=[None, QueueFullError("full")]))
    settings = Settings(_env_file=None, epo_compact=compact, epo_publish_retry_limit=1)
    first = Mock(
        fetch=AsyncMock(
            side_effect=[
                EpoPage.parse(encoded_page(1, compact), 1, 1),
                EpoPage.parse(encoded_page(2, compact), 2, 2),
            ],
        ),
    )
    importer = EpoImporter(settings, first, archive, publisher, runs)
    with pytest.raises(QueueFullError):
        await importer._import_day(DAY, 13, 1)
    runs.advance.assert_awaited_once_with(13, 2)
    rejected = publisher.submit.await_args.args[0]

    empty = XML_EMPTY if not compact else JSON_EMPTY
    restarted = Mock(
        fetch=AsyncMock(
            side_effect=[
                EpoPage.parse(encoded_page(3, not compact), 3, 3),
                EpoPage.parse(empty, 1, 100),
            ],
        ),
    )
    publisher.submit.reset_mock(side_effect=True)
    importer = EpoImporter(
        settings.model_copy(update={"epo_compact": not compact}),
        restarted,
        archive,
        publisher,
        runs,
    )
    await importer._import_day(DAY, 13, 2)

    assert [call.args for call in restarted.fetch.await_args_list] == [(WO, 3, 102), (US, 1, 100)]
    assert [call.args for call in runs.advance.await_args_list] == [
        (13, 2),
        (13, 3),
        (13, 4),
        (13, 5),
    ]
    retried, following = [call.args[0] for call in publisher.submit.await_args_list]
    assert [message.patents[0].patent_id for message in (retried, following)] == [
        "WO20260002A1",
        "WO20260003A1",
    ]
    assert retried.task_id == rejected.task_id
    assert retried.patents == rejected.patents

    query_id = sha256(WO.encode()).hexdigest()[:20]
    old_key = (
        f"raw/epo/v2/{DAY}/{query_id}/0002.json"
        if compact
        else f"raw/epo/v1/{DAY}/{query_id}/0002-0101.xml"
    )
    uri = archive.uri(old_key)
    field = "raw_json_uri" if compact else "raw_xml_uri"
    assert retried.patents[0].metadata[field] == uri
    assert retried.task_id == uuid5(NAMESPACE_URL, f"ai-patent-radar:epo:{uri}")
    us_id = sha256(US.encode()).hexdigest()[:20]
    empty_key = (
        f"raw/epo/v2/{DAY}/{us_id}/0001.json"
        if compact
        else f"raw/epo/v1/{DAY}/{us_id}/0001-0100.xml"
    )
    assert archive.objects[empty_key] == empty


@pytest.mark.asyncio
async def test_failed_fetch_does_not_archive():
    archive = Archive()
    importer = EpoImporter(
        Settings(_env_file=None, epo_compact=True),
        Mock(fetch=AsyncMock(side_effect=EpoError("truncated OPS page"))),
        archive,
        Mock(),
        Mock(),
    )
    with pytest.raises(EpoError, match="truncated"):
        await importer._archive_page(DAY, WO)
    assert archive.objects == {}


def test_json_archive_uses_json_content_type(monkeypatch):
    client = Mock()
    monkeypatch.setattr("src.clients.s3.create_s3_client", lambda _: client)
    archive = S3Archive(Settings(_env_file=None))
    key = f"raw/epo/v2/{DAY}/query/0001.json"
    archive.write(key, JSON_EMPTY)
    client.put_object.assert_called_once_with(
        Bucket=archive.bucket,
        Key=key,
        Body=JSON_EMPTY,
        ContentType="application/json",
    )
