from unittest.mock import Mock, call

import numpy as np
import pytest

from src.ml import specter3


def test_specter_uses_local_checkpoint_and_distinct_formats(tmp_path, monkeypatch) -> None:
    model = Mock()
    model.encode.side_effect = lambda texts, **_kwargs: 3 * np.eye(len(texts), specter3.DIMENSION)
    load = Mock(return_value=model)
    monkeypatch.setattr(specter3, "SentenceTransformer", load)
    adapter = specter3.Specter3Small(tmp_path, device="mps", batch_size=2, max_length=128)

    queries = adapter.encode_queries(["solar storage", "wind power"])
    documents = adapter.encode_documents([("System", "Describes energy storage")])

    load.assert_called_once_with(
        str(tmp_path.resolve()),
        device="mps",
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"attn_implementation": "eager"},
    )
    assert model.max_seq_length == 128
    encode_options = {
        "prompt": "",
        "batch_size": 2,
        "normalize_embeddings": False,
        "convert_to_numpy": True,
        "show_progress_bar": False,
    }
    assert model.encode.call_args_list == [
        call(
            [
                "Instruct: Given a query, find relevant patents using their title and abstract."
                "\nQuery: solar storage",
                "Instruct: Given a query, find relevant patents using their title and abstract."
                "\nQuery: wind power",
            ],
            **encode_options,
        ),
        call(["Title: System\n\nAbstract: Describes energy storage"], **encode_options),
    ]
    assert queries.shape == (2, 640)
    assert documents.shape == (1, 640)
    for result in (queries, documents):
        assert result.dtype == np.float32
        np.testing.assert_array_equal(np.linalg.norm(result, axis=1), 1)


def test_specter_returns_empty_embeddings_without_model_call(tmp_path, monkeypatch) -> None:
    model = Mock()
    monkeypatch.setattr(specter3, "SentenceTransformer", Mock(return_value=model))
    adapter = specter3.Specter3Small(tmp_path)

    for result in (adapter.encode_queries([]), adapter.encode_documents([])):
        assert result.shape == (0, 640)
        assert result.dtype == np.float32
    model.encode.assert_not_called()


def test_specter_requires_local_checkpoint(tmp_path, monkeypatch) -> None:
    load = Mock()
    monkeypatch.setattr(specter3, "SentenceTransformer", load)

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        specter3.Specter3Small(tmp_path / "missing")

    load.assert_not_called()


def test_specter_cpu_loads_with_float32(tmp_path, monkeypatch) -> None:
    load = Mock()
    monkeypatch.setattr(specter3, "SentenceTransformer", load)

    specter3.Specter3Small(tmp_path)

    assert load.call_args.kwargs["device"] == "cpu"
    assert load.call_args.kwargs["model_kwargs"] == {
        "attn_implementation": "eager",
        "dtype": "float32",
    }


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        (np.ones((1, 639)), "640 values per embedding"),
        (np.ones((2, 640)), "640 values per embedding"),
        (np.full((1, 640), np.nan), "non-finite"),
        (np.full((1, 640), np.inf), "non-finite"),
        (np.zeros((1, 640)), "zero norm"),
    ],
)
def test_specter_rejects_invalid_embeddings(tmp_path, monkeypatch, vectors, message) -> None:
    model = Mock()
    model.encode.return_value = vectors
    monkeypatch.setattr(specter3, "SentenceTransformer", Mock(return_value=model))
    adapter = specter3.Specter3Small(tmp_path)

    with pytest.raises(ValueError, match=message):
        adapter.encode_queries(["solar storage"])
