"""Run the classification worker with deterministic inference and controlled failures."""

import asyncio
from time import sleep
from typing import ClassVar

import numpy as np

from src.config import Settings
from src.schemas import Patent, PatentLabel, TaskResult
from src.worker import build_worker


class SyntheticClassifier:
    model_uri = "demo://synthetic/classifier@fixture"
    model_versions: ClassVar = {"classifier": "demo://synthetic/classifier/1"}
    model_aliases: ClassVar = {"classifier": "fixture"}

    def __init__(self, settings: Settings) -> None:
        self.delay = settings.inference_delay_seconds

    def predict(self, patents: list[Patent]) -> list[PatentLabel]:
        sleep(self.delay)
        if any(patent.patent_id.startswith("SYNTHETIC-FAIL-") for patent in patents):
            raise RuntimeError("Controlled inference failure for the retry and DLQ check")
        return [PatentLabel(patent_id=patent.patent_id, label="relevant") for patent in patents]


class NoIndexEncoder:
    def __init__(self, _settings: Settings) -> None:
        pass

    def encode_documents(self, _documents: list[tuple[str, str]]) -> np.ndarray:
        raise RuntimeError("The synthetic worker only classifies patents")


class SyntheticResultStore:
    def __init__(self, _settings: Settings) -> None:
        pass

    def put(self, result: TaskResult) -> str:
        return f"demo://synthetic/results/{result.task_id}"


if __name__ == "__main__":
    app, _broker = build_worker(
        model_factory=SyntheticClassifier,
        index_encoder_factory=NoIndexEncoder,
        store_factory=SyntheticResultStore,
    )
    asyncio.run(app.run())
