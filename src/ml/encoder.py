from collections import OrderedDict
from threading import Lock

import numpy as np

from src.config import Settings


class CachedEncoder:
    def __init__(self, settings: Settings) -> None:
        self.batch_size = settings.encoder_batch_size
        self.cache_size = settings.embedding_cache_size
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()
        # A registered SentenceTransformer shares its tokenizer across handler threads.
        self.lock = Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        with self.lock:
            result = {}
            for text in dict.fromkeys(texts):
                if text in self.cache:
                    result[text] = self.cache[text]
                    self.cache.move_to_end(text)
            missing = [text for text in dict.fromkeys(texts) if text not in result]
            for start in range(0, len(missing), self.batch_size):
                batch = missing[start : start + self.batch_size]
                vectors = np.asarray(self._encode_batch(batch), dtype=np.float32)
                if (
                    vectors.ndim != 2
                    or len(vectors) != len(batch)
                    or not np.isfinite(vectors).all()
                ):
                    raise ValueError("Encoder returned invalid embeddings")
                for text, vector in zip(batch, vectors, strict=True):
                    result[text] = vector
                    if self.cache_size:
                        self.cache[text] = vector.copy()
                        if len(self.cache) > self.cache_size:
                            self.cache.popitem(last=False)
            return np.stack([result[text] for text in texts])

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError
