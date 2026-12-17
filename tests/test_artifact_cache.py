from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

import pytest

from src.ml import artifact_cache

TRACKING_URI = "https://mlflow.invalid"
ENCODER_URI = "models:/encoder/7"


def test_model_cache_reuses_one_complete_download_between_replicas(tmp_path, monkeypatch):
    def download(*, artifact_uri, tracking_uri, dst_path):
        assert tracking_uri == TRACKING_URI
        path = Path(dst_path) / "model"
        path.mkdir()
        (path / "MLmodel").write_text(artifact_uri)
        (path / "weights").write_text("fixture")
        return str(path)

    start = Barrier(2)
    downloader = Mock(side_effect=download)
    monkeypatch.setattr(artifact_cache, "download_artifacts", downloader)

    def load():
        start.wait(timeout=5)
        return artifact_cache.cached_model_path(tmp_path, TRACKING_URI, ENCODER_URI)

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(load) for _ in range(2)]
        first, second = [job.result(timeout=5) for job in jobs]

    assert first == second
    assert (first / "MLmodel").read_text() == ENCODER_URI
    assert (first / "weights").read_text() == "fixture"
    downloader.assert_called_once()

    updated = artifact_cache.cached_model_path(tmp_path, TRACKING_URI, "models:/encoder/8")
    assert updated != first
    assert downloader.call_count == 2


def test_incomplete_model_download_is_not_cached(tmp_path, monkeypatch):
    def incomplete(*, dst_path, **_kwargs):
        return dst_path

    monkeypatch.setattr(artifact_cache, "download_artifacts", incomplete)
    with pytest.raises(ValueError, match="expected model directory"):
        artifact_cache.cached_model_path(tmp_path, TRACKING_URI, ENCODER_URI)
    assert all(not path.is_dir() for path in tmp_path.iterdir())
