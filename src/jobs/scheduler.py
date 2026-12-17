import asyncio
import logging
import signal
from collections.abc import Callable, Coroutine
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from src.config import Settings
from src.jobs.sync_epo import run_default_sync
from src.logging_config import setup_logging
from src.telemetry import start_telemetry

LOGGER = logging.getLogger(__name__)
JOB_ID = "epo_sync"
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def build_scheduler(
    settings: Settings,
    *,
    callback: Callable[[Settings], Coroutine[Any, Any, None]] | None = None,
) -> AsyncIOScheduler:
    try:
        timezone = ZoneInfo(settings.epo_sync_timezone)
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise ValueError(f"Invalid EPO_SYNC_TIMEZONE: {settings.epo_sync_timezone!r}") from error

    scheduler = AsyncIOScheduler(timezone=timezone)
    scheduler.add_job(
        callback or run_default_sync,
        CronTrigger(
            hour=settings.epo_sync_hour, minute=settings.epo_sync_minute, timezone=timezone
        ),
        args=(settings,),
        id=JOB_ID,
        coalesce=True,
        max_instances=1,
        misfire_grace_time=3600,
    )
    return scheduler


async def run_scheduler(settings: Settings) -> None:
    loop = asyncio.get_running_loop()
    stopping = asyncio.Event()
    active_import: asyncio.Task[None] | None = None

    async def import_job(settings: Settings) -> None:
        nonlocal active_import
        if stopping.is_set():
            return
        active_import = asyncio.create_task(run_default_sync(settings))
        try:
            await active_import
        except asyncio.CancelledError:
            if not stopping.is_set():
                raise
        finally:
            active_import = None

    scheduler = build_scheduler(settings, callback=import_job)
    for stop_signal in STOP_SIGNALS:
        loop.add_signal_handler(stop_signal, stopping.set)
    try:
        scheduler.start()
        LOGGER.info("Next EPO import at %s", scheduler.get_job(JOB_ID).next_run_time)
        await stopping.wait()
    finally:
        stopping.set()
        if scheduler.running:
            scheduler.pause()
            try:
                if active_import is not None:
                    active_import.cancel()
                    await asyncio.gather(active_import, return_exceptions=True)
            finally:
                # AsyncIOScheduler dispatches shutdown through the event loop.
                scheduler.shutdown(wait=False)
                await asyncio.sleep(0)
        for stop_signal in STOP_SIGNALS:
            loop.remove_signal_handler(stop_signal)


def main() -> None:
    settings = Settings()
    setup_logging(settings.log_level, "scheduler")
    telemetry = start_telemetry("scheduler")
    try:
        asyncio.run(run_scheduler(settings))
    finally:
        telemetry.close()


if __name__ == "__main__":
    main()
