import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.integration
def test_mlflow_aliases_resolve_and_reuse_local_artifacts(tmp_path):
    script = Path(__file__).resolve()
    environment = {
        "HOME": str(tmp_path),
        "PATH": os.defpath,
        "PYTHONPATH": str(script.parents[2]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "MLFLOW_ENABLE_TELEMETRY": "false",
        "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false",
    }
    subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        cwd=tmp_path,
        env=environment,
        check=True,
        timeout=120,
    )


def _local_registry_smoke(directory: Path) -> None:
    import mlflow
    import numpy as np
    import pandas as pd
    from mlflow.pyfunc import PythonModel

    from src.config import Settings
    from src.ml.classifier import PatentClassifier
    from src.schemas import Patent

    class Encoder(PythonModel):
        def predict(self, context, model_input, params=None):
            return np.tile([1.0, 0.0], (len(model_input), 1))

    class Classifier(PythonModel):
        def predict(self, context, model_input, params=None):
            assert model_input["embeddings"].shape == (1, 4)
            return pd.DataFrame({"label": ["relevant"], "score": [0.9]})

    registry_uri = f"sqlite:///{directory / 'registry.db'}"
    mlflow.set_tracking_uri(registry_uri)
    mlflow.set_registry_uri(registry_uri)
    experiment = mlflow.create_experiment(
        "aliases", artifact_location=(directory / "models").as_uri()
    )
    registry = mlflow.MlflowClient()
    with mlflow.start_run(experiment_id=experiment):
        for name, toy in (("tiny-encoder", Encoder()), ("tiny-classifier", Classifier())):
            logged = mlflow.pyfunc.log_model(name=name, python_model=toy, pip_requirements=[])
            version = mlflow.register_model(logged.model_uri, name)
            registry.set_registered_model_alias(name, "champion", version.version)
    registry.set_model_version_tag("tiny-encoder", "1", "hf_revision", "local-revision")

    cache = directory / "model-cache"
    settings = Settings(
        _env_file=None,
        mlflow_tracking_uri=registry_uri,
        ml_model_cache_dir=str(cache),
        encoder_model_uri="models:/tiny-encoder@champion",
        classifier_model_uri="models:/tiny-classifier@champion",
        inference_delay_seconds=0,
    )
    worker = PatentClassifier(settings)
    assert worker.model_versions == {
        "encoder": "models:/tiny-encoder/1",
        "classifier": "models:/tiny-classifier/1",
    }
    assert worker.encoder_tags["hf_revision"] == "local-revision"
    assert len(list(cache.glob("*/MLmodel"))) == 2

    with patch("src.ml.artifact_cache.download_artifacts", side_effect=AssertionError):
        reloaded = PatentClassifier(settings)
    assert reloaded.model_versions == worker.model_versions
    patent = Patent(patent_id="TEST-1", title="Battery", abstract="Recycling", query="Battery")
    label = reloaded.predict([patent])[0]
    assert (label.patent_id, label.label, label.score) == ("TEST-1", "relevant", 0.9)


if __name__ == "__main__":
    with patch("socket.socket.connect", side_effect=AssertionError("Unexpected socket connection")):
        _local_registry_smoke(Path(sys.argv[1]))
