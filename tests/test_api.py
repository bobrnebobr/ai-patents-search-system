from litestar.testing import TestClient

from src.app import create_app
from src.config import Settings
from src.pipeline.runtime import QueueFullError


class FakePipeline:
    def __init__(self, *, full: bool = False) -> None:
        self.full = full
        self.messages = []

    async def submit(self, message) -> None:
        if self.full:
            raise QueueFullError
        self.messages.append(message)


def test_healthz_returns_ok() -> None:
    with TestClient(app=create_app(settings=Settings(pipeline_enabled=False))) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_version_returns_injected_version() -> None:
    settings = Settings(
        app_version="0.1.0",
        app_commit_sha="test-commit",
        pipeline_enabled=False,
    )

    with TestClient(app=create_app(settings=settings)) as client:
        response = client.get("/api/v1/version")

    assert response.status_code == 200
    assert response.json() == {
        "version": "0.1.0",
        "commit_sha": "test-commit",
    }


def test_healthz_includes_request_id() -> None:
    with TestClient(app=create_app(settings=Settings(pipeline_enabled=False))) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.headers["x-request-id"]


def test_process_accepts_patent_batch() -> None:
    application = create_app(settings=Settings(pipeline_enabled=False))
    pipeline = FakePipeline()
    with TestClient(app=application) as client:
        application.state.pipeline = pipeline
        response = client.post(
            "/process",
            json=[{"patent_id": "EP1", "title": "AI", "abstract": "Classifier"}],
        )

    assert response.status_code == 202
    assert response.json()["status"] == "PENDING"
    assert pipeline.messages[0].patents[0].patent_id == "EP1"


def test_process_sheds_load_with_retry_after() -> None:
    application = create_app(settings=Settings(pipeline_enabled=False, retry_after_seconds=7))
    with TestClient(app=application) as client:
        application.state.pipeline = FakePipeline(full=True)
        response = client.post(
            "/process",
            json=[{"patent_id": "EP1", "title": "AI", "abstract": "Classifier"}],
        )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "7"


def test_process_returns_503_when_pipeline_is_disabled() -> None:
    application = create_app(settings=Settings(pipeline_enabled=False))
    with TestClient(app=application) as client:
        response = client.post(
            "/process",
            json=[{"patent_id": "EP1", "title": "AI", "abstract": "Classifier"}],
        )

    assert response.status_code == 503
