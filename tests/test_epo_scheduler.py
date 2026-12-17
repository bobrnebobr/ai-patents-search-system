import asyncio
import signal
from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, Mock, call

import pytest
from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from pydantic import ValidationError

from src.config import Settings
from src.jobs import scheduler as scheduler_module
from src.jobs import sync_epo
from src.jobs.scheduler import build_scheduler


@pytest.mark.parametrize(
    ("env", "timezone", "expected_fire_time"),
    [
        ({}, "Europe/Moscow", datetime(2026, 6, 2, 0, 15, tzinfo=UTC)),
        (
            {
                "EPO_SYNC_HOUR": "6",
                "EPO_SYNC_MINUTE": "40",
                "EPO_SYNC_TIMEZONE": "America/New_York",
            },
            "America/New_York",
            datetime(2026, 6, 1, 10, 40, tzinfo=UTC),
        ),
    ],
)
@pytest.mark.asyncio
async def test_daily_schedule_starts_at_next_cron_time(
    monkeypatch, env, timezone, expected_fire_time
):
    for name in ("EPO_SYNC_HOUR", "EPO_SYNC_MINUTE", "EPO_SYNC_TIMEZONE"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    scheduler = build_scheduler(Settings(_env_file=None))

    before_start = datetime.now(UTC)
    scheduler.start()
    try:
        after_start = datetime.now(UTC)
        assert isinstance(scheduler, AsyncIOScheduler)
        (job,) = scheduler.get_jobs()
        assert job.id == "epo_sync"
        assert isinstance(job.trigger, CronTrigger)
        assert str(job.trigger.timezone) == timezone
        assert (
            job.trigger.get_next_fire_time(None, datetime(2026, 6, 1, 8, tzinfo=UTC))
            == expected_fire_time
        )
        assert job.next_run_time in {
            job.trigger.get_next_fire_time(None, before_start),
            job.trigger.get_next_fire_time(None, after_start),
        }
        assert job.max_instances == 1
        assert job.coalesce is True
    finally:
        scheduler.shutdown()
        await asyncio.sleep(0)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("epo_sync_hour", -1),
        ("epo_sync_hour", 24),
        ("epo_sync_minute", -1),
        ("epo_sync_minute", 60),
    ],
)
def test_rejects_out_of_range_schedule_settings(setting, value):
    with pytest.raises(ValidationError, match=setting):
        Settings(_env_file=None, **{setting: value})


def test_rejects_unknown_schedule_timezone():
    settings = Settings(_env_file=None, epo_sync_timezone="Invalid/Timezone")

    with pytest.raises(ValueError, match="EPO_SYNC_TIMEZONE"):
        build_scheduler(settings)


@pytest.mark.asyncio
async def test_scheduled_job_recomputes_publication_lag_from_utc_on_every_run(monkeypatch):
    settings = Settings(_env_file=None, epo_publication_lag_days=3)
    clock = Mock()
    clock.now.side_effect = [
        datetime(2026, 1, 2, 23, 45, tzinfo=UTC),
        datetime(2026, 1, 3, 0, 15, tzinfo=UTC),
    ]
    synchronize = AsyncMock()
    monkeypatch.setattr(sync_epo, "datetime", clock)
    monkeypatch.setattr(sync_epo, "synchronize", synchronize)
    scheduler = build_scheduler(settings)
    events = asyncio.Queue()
    scheduler.add_listener(events.put_nowait, EVENT_JOB_EXECUTED | EVENT_JOB_ERROR)
    scheduler.start(paused=True)
    try:
        assert synchronize.await_count == 0
        scheduler.resume()
        for _ in range(2):
            scheduler.modify_job("epo_sync", next_run_time=datetime.now(UTC))
            event = await asyncio.wait_for(events.get(), timeout=1)
            assert event.exception is None
    finally:
        scheduler.shutdown()
        await asyncio.sleep(0)

    assert clock.now.call_args_list == [call(UTC), call(UTC)]
    assert synchronize.await_args_list == [
        call(settings, None, date(2025, 12, 30), scheduled=True),
        call(settings, None, date(2025, 12, 31), scheduled=True),
    ]


@pytest.mark.asyncio
async def test_sigterm_waits_for_active_import_cleanup(monkeypatch):
    settings = Settings(_env_file=None)
    started = asyncio.Event()
    cleaning_up = asyncio.Event()
    release_cleanup = asyncio.Event()
    signal_handlers = {}
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", signal_handlers.__setitem__)
    monkeypatch.setattr(loop, "remove_signal_handler", signal_handlers.pop)

    async def active_import(job_settings):
        assert job_settings is settings
        started.set()
        try:
            await asyncio.Future()
        finally:
            cleaning_up.set()
            await release_cleanup.wait()

    def build_due_scheduler(settings, **kwargs):
        scheduler = build_scheduler(settings, **kwargs)
        scheduler.get_job("epo_sync").modify(next_run_time=datetime.now(UTC))
        return scheduler

    monkeypatch.setattr(scheduler_module, "run_default_sync", active_import)
    monkeypatch.setattr(scheduler_module, "build_scheduler", build_due_scheduler)
    task = asyncio.create_task(scheduler_module.run_scheduler(settings))
    try:
        async with asyncio.timeout(2):
            await started.wait()
            signal_handlers[signal.SIGTERM]()
            await cleaning_up.wait()
            assert not task.done()
            release_cleanup.set()
            await task
        assert not signal_handlers
    finally:
        release_cleanup.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
