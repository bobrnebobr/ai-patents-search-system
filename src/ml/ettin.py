from pathlib import Path
from threading import Lock

import numpy as np
from sentence_transformers import CrossEncoder
from torch.nn import Identity

MODEL_ID = "cross-encoder/ettin-reranker-32m-v1"
REVISION = "b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd"
DEFAULT_MODEL_PATH = Path("data/models") / f"ettin-{REVISION}"


class EttinReranker:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        *,
        batch_size: int = 4,
        max_length: int = 1024,
    ) -> None:
        if not model_path.is_dir():
            raise FileNotFoundError(f"Local {MODEL_ID} checkpoint not found at {model_path}")
        if batch_size < 1 or max_length < 1:
            raise ValueError("Batch size and maximum sequence length must be positive")
        self.batch_size = batch_size
        self.lock = Lock()
        self.model = CrossEncoder(
            str(model_path.resolve()),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"dtype": "float32"},
            processor_kwargs={"model_max_length": max_length},
            activation_fn=Identity(),
        )

    def score(self, pairs: list[tuple[str, str, str]]) -> np.ndarray:
        if not pairs:
            return np.empty(0, dtype=np.float32)
        texts = [(query, f"{title}\n\n{abstract}") for query, title, abstract in pairs]
        with self.lock:
            scores = self.model.predict(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        result = np.asarray(scores, dtype=np.float32)
        if result.shape not in {(len(texts),), (len(texts), 1)}:
            raise ValueError(f"{MODEL_ID} must return one score per pair")
        if not np.isfinite(result).all():
            raise ValueError(f"{MODEL_ID} returned non-finite scores")
        return result.reshape(-1)
