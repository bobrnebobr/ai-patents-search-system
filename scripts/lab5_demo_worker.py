"""Run the real worker's delivery and database path with controlled inference for Lab 5."""

import asyncio
from time import sleep
from typing import ClassVar

import numpy as np

from src.config import Settings
from src.schemas import Patent, PatentLabel, TaskResult
from src.worker import build_worker


class DemoClassifier:
    model_uri = "demo://lab5/classifier@fixture"
    model_versions: ClassVar = {"classifier": "demo://lab5/classifier/1"}
    model_aliases: ClassVar = {"classifier": "fixture"}

    def __init__(self, settings: Settings) -> None:
        self.delay = settings.inference_delay_seconds

    def predict(self, patents: list[Patent]) -> list[PatentLabel]:
        sleep(self.delay)
        if any(patent.patent_id.startswith("LAB5-POISON-") for patent in patents):
            raise RuntimeError("Controlled inference failure for the Lab 5 dead-letter demo")
        return [PatentLabel(patent_id=patent.patent_id, label="relevant") for patent in patents]


class NoIndexEncoder:
    def __init__(self, _settings: Settings) -> None:
        pass

    def encode_documents(self, _documents: list[tuple[str, str]]) -> np.ndarray:
        raise RuntimeError("The Lab 5 fixture worker only classifies patents")


class DemoResultStore:
    def __init__(self, _settings: Settings) -> None:
        pass

    def put(self, result: TaskResult) -> str:
        return f"demo://lab5/results/{result.task_id}"


if __name__ == "__main__":
    app, _broker = build_worker(
        model_factory=DemoClassifier,
        index_encoder_factory=NoIndexEncoder,
        store_factory=DemoResultStore,
    )
    asyncio.run(app.run())
