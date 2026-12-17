from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.schemas.indexing import SPECTER_DIMENSION as DIMENSION
from src.schemas.indexing import SPECTER_MAX_LENGTH
from src.schemas.indexing import SPECTER_MODEL_ID as MODEL_ID
from src.schemas.indexing import SPECTER_REVISION as REVISION

__all__ = [
    "DEFAULT_MODEL_PATH",
    "DIMENSION",
    "MODEL_ID",
    "QUERY_PREFIX",
    "REVISION",
    "Specter3Small",
]

DEFAULT_MODEL_PATH = Path("data/models") / f"specter3-small-{REVISION}"

QUERY_PREFIX = (
    "Instruct: Given a query, find relevant patents using their title and abstract.\nQuery: "
)


class Specter3Small:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        *,
        device: str = "cpu",
        batch_size: int = 4,
        max_length: int = SPECTER_MAX_LENGTH,
    ) -> None:
        if not model_path.is_dir():
            raise FileNotFoundError(f"Local {MODEL_ID} checkpoint not found at {model_path}")
        if batch_size < 1 or max_length < 1:
            raise ValueError("Batch size and maximum sequence length must be positive")
        self.batch_size = batch_size
        model_kwargs = {"attn_implementation": "eager"}
        if device.split(":", 1)[0] == "cpu":
            model_kwargs["dtype"] = "float32"
        self.model = SentenceTransformer(
            str(model_path.resolve()),
            device=device,
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs=model_kwargs,
        )
        self.model.max_seq_length = max_length

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        return self._encode([f"{QUERY_PREFIX}{query}" for query in queries])

    def encode_documents(self, documents: list[tuple[str, str]]) -> np.ndarray:
        return self._encode(
            [f"Title: {title}\n\nAbstract: {abstract}" for title, abstract in documents]
        )

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, DIMENSION), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            prompt="",
            batch_size=self.batch_size,
            normalize_embeddings=False,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        result = np.asarray(vectors, dtype=np.float32)
        if result.shape != (len(texts), DIMENSION):
            raise ValueError(f"{MODEL_ID} must return {DIMENSION} values per embedding")
        if not np.isfinite(result).all():
            raise ValueError(f"{MODEL_ID} returned non-finite embeddings")
        scale = np.max(np.abs(result), axis=1, keepdims=True)
        if np.any(scale == 0):
            raise ValueError(f"{MODEL_ID} returned embeddings with zero norm")
        scaled = result / scale
        return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
