import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as functional
from sentence_transformers import SentenceTransformer

from src.config import Settings
from src.ml.encoder import CachedEncoder
from src.ml.preprocessing import classification_text
from src.ml.registry import load_registered_models
from src.schemas import Patent, PatentLabel


class PatentClassifier(CachedEncoder):
    """Loads both MLflow aliases once; predict() is deliberately synchronous."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        torch.set_num_threads(settings.inference_threads)
        self.encoder, self.classifier, self.model_versions, self.encoder_tags = (
            load_registered_models(settings)
        )
        self.model_uri = self.model_versions["classifier"]
        self.model_aliases = {
            "encoder": settings.encoder_model_uri.rsplit("@", 1)[-1],
            "classifier": settings.classifier_model_uri.rsplit("@", 1)[-1],
        }
        self.delay = settings.inference_delay_seconds

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.encoder.predict(pd.DataFrame({"text": texts})))

    def predict(self, patents: list[Patent]) -> list[PatentLabel]:
        if not patents:
            return []
        if self.delay:
            time.sleep(self.delay)
        texts: list[str] = []
        for patent in patents:
            texts.extend((patent.query, classification_text(patent.title, patent.abstract)))
        vectors = self.encode(texts)
        pairs = np.concatenate((vectors[0::2], vectors[1::2]), axis=1)
        prediction = self.classifier.predict({"embeddings": pairs})
        labels: list[PatentLabel] = []
        for patent, (_, row) in zip(patents, prediction.iterrows(), strict=True):
            score = row.get("score", row.get("probability", row.get("p_relevant")))
            labels.append(
                PatentLabel(
                    patent_id=patent.patent_id,
                    label=str(row["label"]),
                    score=float(score) if score is not None else None,
                )
            )
        return labels


class PairHead(nn.Module):
    def __init__(self, dim: int, hidden: int, n_classes: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * dim + 1, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, query: torch.Tensor, patent: torch.Tensor) -> torch.Tensor:
        cosine = functional.cosine_similarity(query, patent, dim=-1).unsqueeze(-1)
        features = torch.cat(((query - patent).abs(), query * patent, cosine), dim=-1)
        return self.net(features)


class LocalPatentClassifier(CachedEncoder):
    """Local equivalent of the two registered MLflow models, used without downloads."""

    model_uri = "local://patent-classifier"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        encoder_path = Path(settings.local_encoder_path)
        checkpoint_path = Path(settings.local_classifier_path)
        metadata_path = Path(settings.local_classifier_meta_path)
        if not encoder_path.exists() or not checkpoint_path.exists() or not metadata_path.exists():
            raise FileNotFoundError("local encoder/head artifacts are missing; check LOCAL_*_PATH")
        torch.set_num_threads(settings.inference_threads)
        self.encoder = SentenceTransformer(str(encoder_path), device="cpu")
        self.model_versions = {"encoder": "local://bge-m3", "classifier": self.model_uri}
        self.encoder_tags = {"max_seq_length": str(self.encoder.max_seq_length)}
        if settings.local_encoder_revision:
            self.encoder_tags["hf_revision"] = settings.local_encoder_revision
            self.model_versions["encoder"] += f"@{settings.local_encoder_revision}"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        architecture = checkpoint["arch"]
        self.dimension = int(architecture["dim"])
        self.head = PairHead(
            dim=self.dimension,
            hidden=int(architecture["hidden"]),
            n_classes=int(architecture["n_classes"]),
            dropout=float(architecture["dropout"]),
        )
        self.head.load_state_dict(checkpoint["state_dict"])
        self.head.eval()
        with metadata_path.open(encoding="utf-8") as source:
            self.threshold = float(json.load(source)["threshold_relevant"])
        self.delay = settings.inference_delay_seconds

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        return self.encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def predict(self, patents: list[Patent]) -> list[PatentLabel]:
        if not patents:
            return []
        if self.delay:
            time.sleep(self.delay)
        texts: list[str] = []
        for patent in patents:
            texts.extend((patent.query, classification_text(patent.title, patent.abstract)))
        embeddings = self.encode(texts)
        query = torch.from_numpy(embeddings[0::2])
        patent = torch.from_numpy(embeddings[1::2])
        with torch.no_grad():
            probabilities = functional.softmax(self.head(query, patent), dim=-1).numpy()
        labels: list[PatentLabel] = []
        names = ("not_relevant", "uncertain", "relevant")
        for item, probability in zip(patents, probabilities, strict=True):
            index = 2 if probability[2] >= self.threshold else int(probability[:2].argmax())
            labels.append(
                PatentLabel(
                    patent_id=item.patent_id,
                    label=names[index],
                    score=float(probability[2]),
                )
            )
        return labels
