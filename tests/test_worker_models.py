from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pandas as pd

from src.config import Settings
from src.ml import classifier as model
from src.ml import registry as model_registry
from src.schemas import Patent


def test_worker_pins_mlflow_aliases_and_encodes_repeated_text_once(monkeypatch) -> None:
    settings = Settings(
        _env_file=None,
        ml_model_cache_dir=None,
        encoder_batch_size=3,
        embedding_cache_size=5,
        inference_delay_seconds=0,
    )
    for name in (
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
        "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD",
    ):
        monkeypatch.setenv(name, "")
    encoder_uri = "models:/patent-bi-encoder/7"
    classifier_uri = "models:/patent-classifier/11"
    registry = Mock()
    registry.get_model_version_by_alias.side_effect = [
        SimpleNamespace(name="patent-bi-encoder", version="7", tags={"hf_revision": "revision"}),
        SimpleNamespace(name="patent-classifier", version="11", tags={}),
    ]
    encoder = Mock()
    encoder.metadata.metadata = {"qdrant_collection": "test_patents"}
    encoder.unwrap_python_model.return_value = SimpleNamespace(
        encoder=SimpleNamespace(max_seq_length=1024)
    )
    encoder.predict.side_effect = lambda frame: np.ones((len(frame), 2), dtype=np.float32)
    classifier = Mock()
    classifier.predict.side_effect = lambda inputs: pd.DataFrame(
        [{"label": "relevant", "p_relevant": 0.9} for _ in inputs["embeddings"]]
    )
    load = Mock(side_effect={encoder_uri: encoder, classifier_uri: classifier}.__getitem__)
    monkeypatch.setattr(model_registry.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(model_registry.mlflow, "MlflowClient", Mock(return_value=registry))
    monkeypatch.setattr(model_registry, "load_model", load)
    monkeypatch.setattr(model.torch, "set_num_threads", Mock())

    worker = model.PatentClassifier(settings)
    first = Patent(patent_id="A", query="query", title="Alpha", abstract="About Alpha")
    second = Patent(patent_id="B", query="query", title="Beta", abstract="About Beta")
    assert worker.predict([first, second])[0].score == 0.9
    assert worker.predict([second])[0].patent_id == "B"
    assert worker.encode(["Alpha. About Alpha"]).shape == (1, 2)

    assert registry.get_model_version_by_alias.call_args_list == [
        call("patent-bi-encoder", "champion"),
        call("patent-classifier", "champion"),
    ]
    assert load.call_args_list == [call(encoder_uri), call(classifier_uri)]
    assert worker.model_versions == {"encoder": encoder_uri, "classifier": classifier_uri}
    assert worker.encoder_tags == {
        "qdrant_collection": "test_patents",
        "hf_revision": "revision",
        "max_seq_length": "1024",
    }
    encoder.predict.assert_called_once()
    assert encoder.predict.call_args.args[0]["text"].tolist() == [
        "query",
        "Alpha. About Alpha",
        "Beta. About Beta",
    ]
    assert classifier.predict.call_args.args[0]["embeddings"].shape == (1, 4)


def test_local_classifier_preserves_training_text_and_loads_local_head(tmp_path, monkeypatch):
    encoder = Mock(max_seq_length=1024)
    encoder.encode.side_effect = lambda texts, **_kwargs: np.ones((len(texts), 2), dtype=np.float32)
    load_encoder = Mock(return_value=encoder)
    monkeypatch.setattr(model, "SentenceTransformer", load_encoder)
    monkeypatch.setattr(model.torch, "set_num_threads", Mock())
    encoder_path = tmp_path / "encoder"
    encoder_path.mkdir()
    classifier_path = tmp_path / "classifier.pt"
    metadata_path = tmp_path / "classifier.json"
    settings = Settings(
        _env_file=None,
        local_encoder_path=str(encoder_path),
        local_classifier_path=str(classifier_path),
        local_classifier_meta_path=str(metadata_path),
        local_encoder_revision="test-revision",
        inference_delay_seconds=0,
    )
    metadata_path.write_text('{"threshold_relevant": 0.3}', encoding="utf-8")
    head = model.PairHead(dim=2, hidden=4, n_classes=3, dropout=0)
    for parameter in head.parameters():
        model.torch.nn.init.zeros_(parameter)
    model.torch.save(
        {
            "arch": {"dim": 2, "hidden": 4, "n_classes": 3, "dropout": 0},
            "state_dict": head.state_dict(),
        },
        classifier_path,
    )

    worker = model.LocalPatentClassifier(settings)
    assert worker.model_versions["encoder"] == "local://bge-m3@test-revision"
    assert worker.predict([]) == []
    labels = worker.predict(
        [Patent(patent_id="A", query="query", title=" Alpha ", abstract=" About Alpha ")]
    )

    load_encoder.assert_called_once_with(str(encoder_path), device="cpu")
    assert encoder.encode.call_args.args == (["query", " Alpha .  About Alpha "],)
    assert labels[0].label == "relevant"
