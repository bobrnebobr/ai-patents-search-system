import sys
from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, Mock

import pytest

from src.config import Settings
from src.jobs import sync_epo


@pytest.fixture
def sync_entrypoint(monkeypatch):
    settings = Settings.model_construct(epo_publication_lag_days=2)
    clock = Mock()
    clock.now.return_value = datetime(2026, 1, 2, 0, 30, tzinfo=UTC)
    synchronize = AsyncMock()
    monkeypatch.setattr(sync_epo, "Settings", lambda: settings)
    monkeypatch.setattr(sync_epo, "datetime", clock)
    monkeypatch.setattr(sync_epo, "synchronize", synchronize)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["sync_epo", *args])
        sync_epo.main()

    return run, settings, clock, synchronize


def test_cli_defaults_to_scheduled_import_with_two_day_utc_lag(sync_entrypoint):
    run, settings, clock, synchronize = sync_entrypoint

    run()

    clock.now.assert_called_once_with(UTC)
    synchronize.assert_awaited_once_with(settings, None, date(2025, 12, 31), scheduled=True)


def test_cli_preserves_both_ends_of_manual_range(sync_entrypoint):
    run, settings, _, synchronize = sync_entrypoint

    run("--from", "2025-12-29", "--to", "2026-01-01")

    synchronize.assert_awaited_once_with(
        settings, date(2025, 12, 29), date(2026, 1, 1), scheduled=False
    )


def test_cli_rejects_today_before_starting_import(sync_entrypoint, capsys):
    run, _, _, synchronize = sync_entrypoint

    with pytest.raises(SystemExit) as caught:
        run("--to", "2026-01-02")

    assert caught.value.code == 2
    assert "--to must be a closed UTC publication day" in capsys.readouterr().err
    synchronize.assert_not_called()
