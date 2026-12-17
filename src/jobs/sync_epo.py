import argparse
import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, closing
from datetime import UTC, date, datetime

import httpx

from src.clients.epo import EpoChallengeError, EpoClient, EpoError
from src.clients.s3 import S3Archive
from src.config import Settings
from src.logging_config import setup_logging
from src.messaging.broker import PipelineRuntime
from src.repositories.import_runs import ImportRuns
from src.repositories.postgres import connect
from src.services.ingestion import (
    SOURCE,
    EpoImporter,
    _english,
    acquire_import_lock,
    default_publication_day,
    manual_range,
    resolve_import_start,
)
from src.telemetry import start_telemetry


def _epo_credentials(settings: Settings) -> tuple[str, str]:
    key = settings.epo_ops_consumer_key.get_secret_value()
    secret = settings.epo_ops_consumer_secret.get_secret_value()
    if not key or not secret:
        raise ValueError("Configure EPO_OPS_CONSUMER_KEY and EPO_OPS_CONSUMER_SECRET")
    return key, secret


@asynccontextmanager
async def _epo_client(settings: Settings, credentials: tuple[str, str]) -> AsyncIterator[EpoClient]:
    transport = (
        httpx.AsyncHTTPTransport(local_address=settings.epo_local_address)
        if settings.epo_local_address
        else None
    )
    async with httpx.AsyncClient(timeout=60, transport=transport) as http:
        epo_options = {"compact": True} if settings.epo_compact else {}
        yield EpoClient(http, *credentials, settings.epo_request_interval_seconds, **epo_options)


async def _check_connection(settings: Settings, credentials: tuple[str, str]) -> bool:
    async with _epo_client(settings, credentials) as epo:
        page = await epo.fetch("pn=US12538899", 1, 5)
    return any(
        f"{publication.country}{publication.number}{publication.kind}" == "US12538899B1"
        and _english(publication.titles).strip()
        and _english(publication.abstracts).strip()
        for publication in page.publications
    )


async def run_default_sync(settings: Settings) -> None:
    end = default_publication_day(datetime.now(UTC).date(), settings.epo_publication_lag_days)
    await synchronize(settings, None, end, scheduled=True)


async def synchronize(
    settings: Settings, start: date | None, end: date, *, scheduled: bool
) -> None:
    credentials = _epo_credentials(settings)

    resources = AsyncExitStack()
    try:
        connection = await resources.enter_async_context(connect(settings.database_url))
        runs = ImportRuns(connection, SOURCE)
        if not await acquire_import_lock(runs):
            return
        runtime = PipelineRuntime(settings)
        resources.push_async_callback(runtime.stop)
        await runtime.start()
        start = await resolve_import_start(runs, start, end, scheduled=scheduled)
        if start is None:
            return

        epo = await resources.enter_async_context(_epo_client(settings, credentials))
        archive = resources.enter_context(closing(S3Archive(settings)))
        importer = EpoImporter(settings, epo, archive, runtime, runs)
        await importer.synchronize(start, end, scheduled)
    finally:
        # A stop signal may arrive after the import has already begun closing resources.
        cleanup = asyncio.create_task(resources.aclose())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await asyncio.gather(cleanup, return_exceptions=True)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import a closed EPO publication day or backfill an inclusive date range."
    )
    parser.add_argument("--from", type=date.fromisoformat, dest="start", help="First YYYY-MM-DD")
    parser.add_argument("--to", type=date.fromisoformat, dest="end", help="Last YYYY-MM-DD")
    parser.add_argument("--check", action="store_true", help="Check the EPO OPS connection")
    args = parser.parse_args()
    if args.check and (args.start is not None or args.end is not None):
        parser.error("--check cannot be combined with --from or --to")
    settings = Settings()
    telemetry = None
    if not args.check:
        setup_logging(settings.log_level, "epo-sync")
        telemetry = start_telemetry("epo-sync")
    try:
        if args.check:
            try:
                credentials = _epo_credentials(settings)
            except ValueError as error:
                parser.error(str(error))
            try:
                valid = asyncio.run(_check_connection(settings, credentials))
            except EpoChallengeError as error:
                sys.exit(str(error))
            except httpx.HTTPStatusError as error:
                sys.exit(f"EPO OPS check failed (HTTP {error.response.status_code}).")
            except httpx.RequestError:
                sys.exit("EPO OPS check failed while connecting or reading the response.")
            except (EpoError, ValueError):
                sys.exit("EPO OPS check failed during authorization or response validation.")
            if not valid:
                sys.exit("EPO OPS check did not find US12538899B1 with English title and abstract.")
            print("EPO OPS check passed for US12538899B1.")
        elif args.start is None and args.end is None:
            asyncio.run(run_default_sync(settings))
        else:
            try:
                start, end = manual_range(
                    args.start,
                    args.end,
                    datetime.now(UTC).date(),
                    settings.epo_publication_lag_days,
                )
            except ValueError as error:
                parser.error(str(error))
            asyncio.run(synchronize(settings, start, end, scheduled=False))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    finally:
        if telemetry is not None:
            telemetry.close()


if __name__ == "__main__":
    main()
