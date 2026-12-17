import os
from pathlib import Path

import mlflow
from mlflow.pyfunc import PyFuncModel, load_model

from src.config import Settings
from src.ml.artifact_cache import cached_model_path


def resolve_model_uri(client: mlflow.MlflowClient, uri: str) -> tuple[str, dict[str, str]]:
    """Resolve an alias before loading so the logged version is the one actually used."""
    if not uri.startswith("models:/"):
        return uri, {}
    model_path = uri.removeprefix("models:/")
    if "@" in model_path:
        name, alias = model_path.rsplit("@", 1)
        model = client.get_model_version_by_alias(name, alias)
    else:
        name, separator, version = model_path.rpartition("/")
        if not separator or not version.isdecimal():
            raise ValueError("Registered MLflow models must use an alias or numeric version")
        model = client.get_model_version(name, version)
    return f"models:/{model.name}/{model.version}", dict(model.tags or {})


def load_registered_models(
    settings: Settings,
) -> tuple[PyFuncModel, PyFuncModel, dict[str, str], dict[str, str]]:
    os.environ["MLFLOW_TRACKING_USERNAME"] = settings.mlflow_tracking_username
    os.environ["MLFLOW_TRACKING_PASSWORD"] = settings.mlflow_tracking_password
    os.environ["MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD"] = "false"
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = mlflow.MlflowClient()
    encoder_uri, encoder_tags = resolve_model_uri(client, settings.encoder_model_uri)
    classifier_uri, _ = resolve_model_uri(client, settings.classifier_model_uri)
    encoder = load_model(_artifact_location(settings, encoder_uri))
    classifier = load_model(_artifact_location(settings, classifier_uri))
    tags = {**(encoder.metadata.metadata or {}), **encoder_tags}
    backend = getattr(encoder.unwrap_python_model(), "encoder", None)
    if backend is not None:
        tags["max_seq_length"] = str(backend.max_seq_length)
    return encoder, classifier, {"encoder": encoder_uri, "classifier": classifier_uri}, tags


def _artifact_location(settings: Settings, uri: str) -> str:
    if settings.ml_model_cache_dir:
        return str(
            cached_model_path(Path(settings.ml_model_cache_dir), settings.mlflow_tracking_uri, uri)
        )
    return uri
