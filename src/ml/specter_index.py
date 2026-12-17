from pathlib import Path
from threading import Lock

import numpy as np
import torch

from src.ml.specter3 import DEFAULT_MODEL_PATH, Specter3Small
from src.schemas.indexing import SPECTER_MAX_LENGTH


class SpecterDocumentEncoder:
    def __init__(self, threads: int, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.threads = threads
        self.model_path = model_path
        self._model: Specter3Small | None = None
        self._lock = Lock()

    def encode_documents(self, documents: list[tuple[str, str]]) -> np.ndarray:
        with self._lock:
            if self._model is None:
                torch.set_num_threads(self.threads)
                self._model = Specter3Small(
                    model_path=self.model_path, batch_size=4, max_length=SPECTER_MAX_LENGTH
                )
            return self._model.encode_documents(documents)
