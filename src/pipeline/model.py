import json
import os
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as functional
from sentence_transformers import SentenceTransformer

from src.config import Settings
from src.pipeline.schemas import Patent, PatentLabel


class PatentClassifier:
    """Loads both MLflow aliases once; predict() is deliberately synchronous."""

    def __init__(self, settings: Settings) -> None:
        os.environ["MLFLOW_TRACKING_USERNAME"] = settings.mlflow_tracking_username
        os.environ["MLFLOW_TRACKING_PASSWORD"] = settings.mlflow_tracking_password
        os.environ["MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD"] = "false"
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        self.encoder: Any = mlflow.pyfunc.load_model(settings.encoder_model_uri)
        self.classifier: Any = mlflow.pyfunc.load_model(settings.classifier_model_uri)
        self.model_uri = settings.classifier_model_uri
        self.delay = settings.inference_delay_seconds

    def predict(self, patents: list[Patent]) -> list[PatentLabel]:
        if self.delay:
            time.sleep(self.delay)
        texts: list[str] = []
        for patent in patents:
            texts.extend((patent.query, f"{patent.title}\n{patent.abstract}"))
        vectors = np.asarray(self.encoder.predict(pd.DataFrame({"text": texts})))
        pairs = np.stack(
            [np.concatenate((vectors[i], vectors[i + 1])) for i in range(0, len(vectors), 2)]
        ).astype("float32")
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


class LocalPatentClassifier:
    """Local equivalent of the two registered MLflow models, used without downloads."""

    model_uri = "local://patent-classifier"

    def __init__(self, settings: Settings) -> None:
        encoder_path = Path(settings.local_encoder_path)
        checkpoint_path = Path(settings.local_classifier_path)
        metadata_path = Path(settings.local_classifier_meta_path)
        if not encoder_path.exists() or not checkpoint_path.exists() or not metadata_path.exists():
            raise FileNotFoundError("local encoder/head artifacts are missing; check LOCAL_*_PATH")
        torch.set_num_threads(settings.inference_threads)
        self.encoder = SentenceTransformer(str(encoder_path), device="cpu")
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

    def predict(self, patents: list[Patent]) -> list[PatentLabel]:
        if self.delay:
            time.sleep(self.delay)
        texts: list[str] = []
        for patent in patents:
            texts.extend((patent.query, f"{patent.title}. {patent.abstract}"))
        embeddings = self.encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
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
