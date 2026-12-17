import asyncio
import os
from collections.abc import Callable
from threading import Lock

import numpy as np
import torch
from mlserver import MLModel
from mlserver.errors import InferenceError
from mlserver.types import InferenceRequest, InferenceResponse, ResponseOutput

from src.ml.ettin import EttinReranker
from src.ml.specter3 import Specter3Small

_LOAD_LOCK = Lock()


def _load_model[T](factory: Callable[[], T]) -> T:
    with _LOAD_LOCK:
        torch.set_num_threads(int(os.environ.get("INFERENCE_THREADS", "4")))
        return factory()


def _inputs(request: InferenceRequest, *names: str) -> list[list[str]]:
    by_name = {item.name: item for item in request.inputs}
    if set(by_name) != set(names) or len(request.inputs) != len(names):
        raise InferenceError(f"Expected inputs: {', '.join(names)}")

    columns = []
    for name in names:
        item = by_name[name]
        data = item.data.root
        if (
            item.datatype != "BYTES"
            or not isinstance(data, list)
            or item.shape != [len(data)]
            or any(not isinstance(value, str) for value in data)
        ):
            raise InferenceError(f"{name} must be a BYTES vector of strings with shape [N]")
        columns.append(data)
    if any(len(column) != len(columns[0]) for column in columns[1:]):
        raise InferenceError("Input vectors must have the same length")
    return columns


def _response(model_name: str, output_name: str, vectors: np.ndarray) -> InferenceResponse:
    return InferenceResponse(
        model_name=model_name,
        outputs=[
            ResponseOutput(
                name=output_name,
                datatype="FP32",
                shape=list(vectors.shape),
                data=vectors.ravel().tolist(),
            )
        ],
    )


class Specter3Runtime(MLModel):
    async def load(self) -> bool:
        self.encoder = await asyncio.to_thread(_load_model, Specter3Small)
        self.lock = Lock()
        self.ready = True
        return self.ready

    def _encode(self, texts: list[str]) -> np.ndarray:
        with self.lock:
            return self.encoder.encode_queries(texts)

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        (texts,) = _inputs(payload, "text")
        embeddings = await asyncio.to_thread(self._encode, texts)
        return _response(self.name, "embeddings", embeddings)


class EttinRuntime(MLModel):
    async def load(self) -> bool:
        self.reranker = await asyncio.to_thread(_load_model, EttinReranker)
        self.ready = True
        return self.ready

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        queries, titles, abstracts = _inputs(payload, "query", "title", "abstract")
        pairs = list(zip(queries, titles, abstracts, strict=True))
        scores = await asyncio.to_thread(self.reranker.score, pairs)
        return _response(self.name, "scores", scores)
