import asyncio
from contextlib import asynccontextmanager, closing
from datetime import date
from hashlib import sha256
from threading import Event
from unittest.mock import AsyncMock, Mock
from uuid import NAMESPACE_URL, uuid5

import asyncpg
import httpx
import pytest
from alembic import command
from alembic.config import Config
from pydantic import ValidationError
from testcontainers.community.postgres import PostgresContainer

from src.clients.epo import EpoClient, EpoError, EpoPage
from src.config import Settings
from src.jobs import sync_epo
from src.messaging.errors import QueueFullError
from src.repositories.import_runs import ImportRun, ImportRuns
from src.repositories.tasks import TaskRepository
from src.services.ingestion import SOURCE, EpoImporter

DAY = date(2026, 9, 2)
EMPTY = b"<fault><code>SERVER.EntityNotFound</code></fault>"


def _document(number, kind="A1", epodoc="", language="en"):
    return f"""
    <exchange-document country="WO" doc-number="{number}" kind="{kind}" family-id="37">
      <bibliographic-data>
        <publication-reference>
          <document-id document-id-type="epodoc"><doc-number>{epodoc}</doc-number></document-id>
        </publication-reference>
        <invention-title xml:lang="{language}">English title</invention-title>
      </bibliographic-data>
      <abstract lang="de">Deutsches Abstract</abstract>
      <abstract lang="en"><p>An English abstract</p></abstract>
    </exchange-document>
    """


def _page(total, begin, end, *documents):
    return f"""
    <ops:world-patent-data xmlns:ops="http://ops.epo.org" xmlns="http://www.epo.org/exchange">
      <ops:biblio-search total-result-count="{total}">
        <ops:range begin="{begin}" end="{end}"/>
        <ops:search-result><exchange-documents>{"".join(documents)}</exchange-documents>
        </ops:search-result>
      </ops:biblio-search>
    </ops:world-patent-data>
    """.encode()


@pytest.mark.asyncio
async def test_ops_authentication_ranges_and_404():
    seen = []

    def handle(request):
        seen.append(request)
        if request.method == "POST":
            assert request.headers["Authorization"].startswith("Basic ")
            assert request.content == b"grant_type=client_credentials"
            return httpx.Response(200, json={"access_token": "fixture_token", "expires_in": 300})
        assert request.headers["Authorization"] == "Bearer fixture_token"
        assert request.url.params["q"] == "pd=20260902 and pn=WO"
        assert request.headers["X-OPS-Range"] == "1-100"
        if len(seen) == 2:
            return httpx.Response(401)
        if len(seen) == 4:
            return httpx.Response(
                200,
                content=_page(
                    3,
                    1,
                    3,
                    _document("20260001", epodoc="WO20260001A1"),
                    _document("20260002"),
                    _document("20260003", language="de"),
                ),
            )
        if len(seen) == 5:
            return httpx.Response(404, content=EMPTY)
        return httpx.Response(404, content=b"<fault><code>CLIENT.NotFound</code></fault>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client = EpoClient(http, "fixture", "fixture", 0)
        page = await client.fetch("pd=20260902 and pn=WO", 1, 100)
        assert page.end == 3
        assert [publication.epodoc for publication in page.publications] == ["WO20260001A1", "", ""]
        assert [title.language for title in page.publications[2].titles] == ["de"]
        assert [text.text for text in page.publications[0].abstracts] == [
            "Deutsches Abstract",
            "An English abstract",
        ]
        empty_page = await client.fetch("pd=20260902 and pn=WO", 1, 100)
        assert empty_page.content == EMPTY
        assert not empty_page.total
        with pytest.raises(httpx.HTTPStatusError):
            await client.fetch("pd=20260902 and pn=WO", 1, 100)


class _Archive:
    def __init__(self, _settings=None):
        self.content = {}

    def read(self, key):
        return self.content.get(key)

    def write(self, key, content):
        self.content[key] = content

    def uri(self, key):
        return f"s3://mock/{key}"

    def close(self):
        pass


class _Ops:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    async def fetch(self, query, begin, end):
        self.calls.append((query, begin))
        return EpoPage.parse(self.pages[(query, begin)], begin, end)


class _Runs:
    def __init__(self):
        self.status = "running"
        self.next_start = 1

    async def claim(self, _day, _scheduled):
        return ImportRun(13, self.status, self.next_start)

    async def advance(self, _run_id, next_start):
        self.next_start = next_start

    async def finish(self, _run_id, error=None):
        self.status = "failed" if error else "succeeded"


@pytest.mark.asyncio
async def test_cancelled_import_waits_for_archive_read_before_closing_client():
    loop = asyncio.get_running_loop()
    read_started = asyncio.Event()
    release_read = Event()
    read_finished = Event()
    close_calls = []

    class BlockingArchive(_Archive):
        def read(self, key):
            loop.call_soon_threadsafe(read_started.set)
            release_read.wait()
            read_finished.set()
            return EMPTY

        def close(self):
            close_calls.append(read_finished.is_set())

    async def import_day():
        with closing(BlockingArchive()) as archive:
            importer = EpoImporter(Settings(_env_file=None), _Ops({}), archive, None, _Runs())
            await importer.synchronize(DAY, DAY, scheduled=True)

    task = asyncio.create_task(import_day())
    try:
        await asyncio.wait_for(read_started.wait(), timeout=2)
        task.cancel()
        await asyncio.sleep(0)
        assert not close_calls
    finally:
        release_read.set()
        await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert close_calls == [True]


@pytest.mark.asyncio
async def test_resume_after_rejected_publish_reuses_archive_task_id_and_dedup():
    class Publisher:
        def __init__(self):
            self.messages = []

        async def submit(self, message):
            self.messages.append(message)
            if len(self.messages) == 2:
                raise QueueFullError("queue full")

    wo = "pd=20260902 and pn=WO"
    us = "pd=20260902 and pn=US"
    ops = _Ops(
        {
            (wo, 1): _page(
                101,
                1,
                100,
                _document("20260001", epodoc="WO20260001A1"),
                _document("20260003", language="de"),
            ),
            (wo, 101): _page(101, 101, 101, _document("20260001"), _document("20260002")),
            (us, 1): EMPTY,
        }
    )
    archive = _Archive()
    runtime = Publisher()
    runs = _Runs()
    importer = EpoImporter(
        Settings(_env_file=None, epo_publish_retry_limit=1), ops, archive, runtime, runs
    )
    with pytest.raises(QueueFullError):
        await importer.synchronize(DAY, DAY, False)
    assert runs.status == "failed"
    assert runs.next_start == 2
    assert len(archive.content) == 2

    await importer.synchronize(DAY, DAY, False)
    assert runs.status == "succeeded"
    assert runs.next_start == 4
    first, rejected, resumed = runtime.messages
    assert rejected.task_id == resumed.task_id
    assert resumed.task_type == "INDEX_PATENTS"
    assert [patent.patent_id for patent in first.patents] == ["WO20260001A1"]
    assert first.patents[0].abstract == "An English abstract"
    assert first.patents[0].metadata["publication_date"] == "2026-09-02"
    query_id = sha256(wo.encode()).hexdigest()[:20]
    archive_uri = f"s3://mock/raw/epo/v1/{DAY}/{query_id}/0001-0100.xml"
    assert first.patents[0].metadata["raw_xml_uri"] == archive_uri
    assert first.task_id == uuid5(NAMESPACE_URL, f"ai-patent-radar:epo:{archive_uri}")
    assert [patent.patent_id for patent in resumed.patents] == ["WO20260002A1"]
    assert ops.calls == [(wo, 1), (wo, 101), (us, 1)]
    assert archive.content[next(iter(archive.content))] == ops.pages[(wo, 1)]


@pytest.mark.asyncio
async def test_oversized_query_with_inconsistent_partition_does_not_checkpoint():
    wo = "pd=20260902 and pn=WO"
    term = "spn=WO20260*"
    ops = _Ops(
        {
            (wo, 1): _page(2501, 1, 100, _document("20260001", epodoc="WO20260001")),
            (f"({wo}) and {term}", 1): _page(1500, 1, 100),
            (f"({wo}) not {term}", 1): _page(1000, 1, 100),
        }
    )
    runs = _Runs()
    importer = EpoImporter(Settings(_env_file=None), ops, _Archive(), None, runs)
    with pytest.raises(EpoError, match="partition totals changed"):
        await importer.synchronize(DAY, DAY, False)
    assert runs.status == "failed"
    assert runs.next_start == 1


def test_settings_support_mlflow_alias_and_qdrant_https():
    assert Settings(_env_file=None).model_backend == "mlflow"
    assert Settings(_env_file=None).resolved_qdrant_port == 6333
    assert (
        Settings(_env_file=None, qdrant_url="https://vectors.invalid").resolved_qdrant_port == 443
    )
    assert (
        Settings(_env_file=None, qdrant_url="https://vectors.invalid:9443").resolved_qdrant_port
        == 9443
    )
    with pytest.raises(ValidationError, match="must be a model alias"):
        Settings(_env_file=None, encoder_model_uri="models:/encoder/6")
    Settings(_env_file=None, model_backend="local", encoder_model_uri="")


@pytest.mark.asyncio
async def test_active_import_prevents_creating_clients(monkeypatch):
    connection = Mock(fetchval=AsyncMock(return_value=False))
    disconnected = False

    @asynccontextmanager
    async def connect(_database_url):
        nonlocal disconnected
        try:
            yield connection
        finally:
            disconnected = True

    runtime, epo, archive = Mock(), Mock(), Mock()
    monkeypatch.setattr(sync_epo, "connect", connect)
    monkeypatch.setattr(sync_epo, "PipelineRuntime", runtime)
    monkeypatch.setattr(sync_epo, "EpoClient", epo)
    monkeypatch.setattr(sync_epo, "S3Archive", archive)
    settings = Settings(
        _env_file=None, epo_ops_consumer_key="fixture", epo_ops_consumer_secret="fixture"
    )

    await sync_epo.synchronize(settings, None, DAY, scheduled=True)

    for client in (runtime, epo, archive):
        client.assert_not_called()
    assert disconnected


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fresh_postgres_migration_lock_and_daily_watermark(monkeypatch):
    requests = []

    class Runtime:
        def __init__(self, settings):
            self.repository = TaskRepository(settings.database_url)

        async def start(self):
            await self.repository.initialize()

        async def stop(self):
            pass

    class EmptyOps:
        def __init__(self, *_args):
            pass

        async def fetch(self, query, begin, end):
            requests.append(query)
            return EpoPage.parse(EMPTY, begin, end)

    monkeypatch.setattr(sync_epo, "PipelineRuntime", Runtime)
    monkeypatch.setattr(sync_epo, "EpoClient", EmptyOps)
    monkeypatch.setattr(sync_epo, "S3Archive", _Archive)
    with PostgresContainer("postgres:16-alpine", driver=None) as postgres:
        settings = Settings(
            _env_file=None,
            database_url=postgres.get_connection_url(),
            epo_ops_consumer_key="fixture",
            epo_ops_consumer_secret="fixture",
            s3_endpoint="https://unused.invalid",
            s3_access_key="fixture",
            s3_secret_key="fixture",
        )
        config = Config("alembic.ini")
        config.set_main_option("sqlalchemy.url", settings.database_url)
        await asyncio.to_thread(command.upgrade, config, "head")

        await sync_epo.synchronize(settings, None, DAY, scheduled=True)
        conn = await asyncpg.connect(settings.database_url)
        try:
            runs = ImportRuns(conn, SOURCE)
            assert await runs.lock()
            next_day = date(2026, 9, 3)
            assert (await runs.schedule_dates(next_day)).last_success == DAY
            await sync_epo.synchronize(settings, None, next_day, scheduled=True)
            rows = await conn.fetch("SELECT date_from, status, next_start FROM import_runs")
            assert [tuple(row) for row in rows] == [(DAY, "succeeded", 3)]
        finally:
            await conn.close()

        requests_after_first_import = requests.copy()
        await sync_epo.synchronize(settings, None, DAY, scheduled=True)
        assert requests == requests_after_first_import

        catchup_end = date(2026, 9, 5)
        await sync_epo.synchronize(settings, None, catchup_end, scheduled=True)
        conn = await asyncpg.connect(settings.database_url)
        try:
            rows = await conn.fetch("SELECT date_from, status FROM import_runs ORDER BY date_from")
            assert [tuple(row) for row in rows] == [
                (DAY, "succeeded"),
                (next_day, "succeeded"),
                (date(2026, 9, 4), "succeeded"),
                (catchup_end, "succeeded"),
            ]
        finally:
            await conn.close()
