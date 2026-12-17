import asyncio
import logging
import re
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import date, timedelta
from hashlib import sha256
from time import perf_counter
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

from src.clients.epo import (
    MAX_RESULTS_PER_QUERY,
    PAGE_SIZE,
    EpoClient,
    EpoError,
    EpoPage,
    LocalizedText,
    Publication,
)
from src.config import Settings
from src.logging_config import task_context
from src.messaging.errors import QueueFullError
from src.repositories.import_runs import ImportRuns
from src.schemas import Patent, TaskMessage
from src.services.tasks import TaskSubmissionPort
from src.telemetry import add_event, metrics, span

LOGGER = logging.getLogger(__name__)
SOURCE = "epo"
AUTHORITIES = ("WO", "US")


class Archive(Protocol):
    def read(self, key: str) -> bytes | None: ...

    def write(self, key: str, content: bytes) -> None: ...

    def uri(self, key: str) -> str: ...


async def _run_archive_io[T, **P](
    operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    task = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Keep the archive client open until the in-flight thread has finished.
        await asyncio.gather(task, return_exceptions=True)
        raise


def default_publication_day(today: date, lag_days: int) -> date:
    return today - timedelta(days=lag_days)


def manual_range(
    start: date | None, end: date | None, today: date, lag_days: int
) -> tuple[date | None, date]:
    end = end or default_publication_day(today, lag_days)
    if end >= today:
        raise ValueError("--to must be a closed UTC publication day")
    if start and start > end:
        raise ValueError("--from cannot be later than --to")
    return start, end


async def acquire_import_lock(runs: ImportRuns) -> bool:
    if await runs.lock():
        return True
    LOGGER.info("Another EPO import is running")
    return False


async def resolve_import_start(
    runs: ImportRuns, start: date | None, end: date, *, scheduled: bool
) -> date | None:
    if start is None:
        start = end
        if scheduled:
            dates = await runs.schedule_dates(end)
            candidates = []
            if dates.last_success is not None:
                candidates.append(dates.last_success + timedelta(days=1))
            if dates.first_incomplete is not None:
                candidates.append(dates.first_incomplete)
            start = min(candidates, default=end)
    if start > end:
        LOGGER.info("EPO import is current through %s", end)
        return None
    return start


def _english(values: tuple[LocalizedText, ...]) -> str:
    return next(
        (value.text for value in values if value.language.lower() == "en" and value.text), ""
    )


def _publication_id(publication: Publication) -> str:
    # Match the dataset builder's epodoc + kind rule and its docdb fallback.
    if publication.epodoc:
        if publication.epodoc.endswith(publication.kind):
            return publication.epodoc
        return publication.epodoc + publication.kind
    if publication.country and publication.number:
        return f"{publication.country}{publication.number}{publication.kind}"
    raise EpoError("English OPS publication has no publication identifier")


def _patents(page: EpoPage, publication_date: date, archive_uri: str) -> Iterator[Patent]:
    archive_field = "raw_json_uri" if page.is_json else "raw_xml_uri"
    for publication in page.publications:
        title = _english(publication.titles)
        abstract = _english(publication.abstracts)
        if not title or not abstract:
            continue
        patent_id = _publication_id(publication)
        try:
            published = date.fromisoformat(publication.published)
        except ValueError:
            published = publication_date
        yield Patent(
            patent_id=patent_id,
            title=title,
            abstract=abstract,
            metadata={
                "source": SOURCE,
                "publication_id": patent_id,
                "publication_date": published.isoformat(),
                "publication_authority": publication.country or None,
                "document_number": publication.number or None,
                "document_kind": publication.kind or None,
                "family_id": publication.family_id,
                archive_field: archive_uri,
            },
        )


def _split_terms(page: EpoPage) -> Iterator[str]:
    for publication in page.publications:
        number = publication.epodoc
        if re.fullmatch(r"[A-Z]{2}[0-9]{4,12}[A-Z]?", number):
            start = max(3, len(number.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")) - 3)
            yield from (f"spn={number[:length]}*" for length in range(start, len(number) + 1))
            return


class EpoImporter:
    def __init__(
        self,
        settings: Settings,
        epo: EpoClient,
        archive: Archive,
        publisher: TaskSubmissionPort,
        runs: ImportRuns,
    ) -> None:
        self.settings = settings
        self.epo = epo
        self.archive = archive
        self.publisher = publisher
        self.runs = runs

    async def _archive_page(self, day: date, query: str, begin: int = 1) -> tuple[EpoPage, str]:
        end = min(begin + PAGE_SIZE - 1, MAX_RESULTS_PER_QUERY)
        query_id = sha256(query.encode()).hexdigest()[:20]
        xml_key = f"raw/epo/v1/{day}/{query_id}/{begin:04d}-{end:04d}.xml"
        json_key = f"raw/epo/v2/{day}/{query_id}/{begin:04d}.json"
        keys = (json_key, xml_key) if self.settings.epo_compact else (xml_key, json_key)
        for key in keys:
            content = await _run_archive_io(self.archive.read, key)
            if content is not None:
                page = EpoPage.parse(content, begin, end)
                return page, self.archive.uri(key)

        page = await self.epo.fetch(query, begin, end)
        key = json_key if page.is_json else xml_key
        await _run_archive_io(self.archive.write, key, page.content)
        return page, self.archive.uri(key)

    async def _query_pages(
        self, day: date, query: str, head: tuple[EpoPage, str]
    ) -> AsyncIterator[tuple[EpoPage, str]]:
        first_page, _ = head
        if first_page.total > MAX_RESULTS_PER_QUERY:
            # Use two disjoint publication-number queries, then verify the counts match.
            for term in _split_terms(first_page):
                if term in query:
                    continue
                left_query = f"({query}) and {term}"
                left = await self._archive_page(day, left_query)
                if not 0 < left[0].total < first_page.total:
                    continue
                right_query = f"({query}) not {term}"
                right = await self._archive_page(day, right_query)
                if left[0].total + right[0].total != first_page.total:
                    raise EpoError(f"OPS partition totals changed for {query!r}")
                async for page in self._query_pages(day, left_query, left):
                    yield page
                async for page in self._query_pages(day, right_query, right):
                    yield page
                return
            raise EpoError(f"Cannot partition {first_page.total} OPS results for {query!r}")

        yield head
        end = first_page.end
        while end < first_page.total:
            page, uri = await self._archive_page(day, query, end + 1)
            if page.total != first_page.total:
                raise EpoError(f"OPS result count changed while paging {query!r}")
            yield page, uri
            end = page.end

    async def _submit(self, message: TaskMessage) -> None:
        with (
            task_context(message.task_id),
            span(
                "source.task",
                attributes={"task.id": str(message.task_id), "task.type": message.task_type},
            ),
        ):
            for attempt in range(1, self.settings.epo_publish_retry_limit + 1):
                try:
                    await self.publisher.submit(message)
                    metrics().source_published.add(1)
                    return
                except QueueFullError:
                    if attempt == self.settings.epo_publish_retry_limit:
                        raise
                    if attempt == 1 or attempt % 10 == 0:
                        LOGGER.info("Waiting for queue capacity (attempt %s)", attempt)
                    delay = self.settings.retry_after_seconds
                    add_event("source.backpressure", {"attempt": attempt, "wait_seconds": delay})
                    started = perf_counter()
                    try:
                        await asyncio.sleep(delay)
                    finally:
                        metrics().source_wait.record(perf_counter() - started)

    async def _import_day(self, day: date, run_id: int, next_start: int) -> None:
        seen: set[str] = set()
        position = 1
        enqueued = 0
        for authority in AUTHORITIES:
            query = f"pd={day:%Y%m%d} and pn={authority}"
            head = await self._archive_page(day, query)
            async for page, uri in self._query_pages(day, query, head):
                patents = []
                for patent in _patents(page, day, uri):
                    if patent.patent_id not in seen:
                        seen.add(patent.patent_id)
                        patents.append(patent)
                if position >= next_start:
                    if patents:
                        await self._submit(
                            TaskMessage(
                                task_id=uuid5(NAMESPACE_URL, f"ai-patent-radar:epo:{uri}"),
                                task_type="INDEX_PATENTS",
                                patents=patents,
                            )
                        )
                        enqueued += len(patents)
                    await self.runs.advance(run_id, position + 1)
                    LOGGER.info(
                        "EPO %s page %s committed (%s English publications)",
                        day,
                        position,
                        len(patents),
                    )
                position += 1
        if position < next_start:
            raise EpoError(f"Archived OPS pages for {day} do not reach checkpoint {next_start}")
        LOGGER.info("EPO %s enqueued %s new publications", day, enqueued)

    async def synchronize(self, start: date, end: date, scheduled: bool) -> None:
        LOGGER.info("Importing EPO publications from %s through %s", start, end)
        day = start
        while day <= end:
            run = await self.runs.claim(day, scheduled)
            if run.status != "succeeded":
                try:
                    await self._import_day(day, run.id, run.next_start)
                except Exception as error:
                    await self.runs.finish(run.id, str(error)[:2000])
                    raise
                await self.runs.finish(run.id)
            day += timedelta(days=1)
