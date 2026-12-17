import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest

from scripts.search_specter3 import main


def test_search_ranks_only_the_selected_documents(tmp_path, monkeypatch, capsys):
    corpus_path = tmp_path / "patents.parquet"
    model_path = tmp_path / "model"
    pl.DataFrame(
        {
            "publication_id": ["EP1", "EP2", "EP3", "EP4"],
            "title": ["First", "Second", "Third", "Outside limit"],
            "abstract": ["A", "B", "C", "D"],
        }
    ).write_parquet(corpus_path)
    encoder = Mock()
    encoder.encode_queries.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
    encoder.encode_documents.return_value = np.array(
        [[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]], dtype=np.float32
    )
    make_encoder = Mock(return_value=encoder)
    monkeypatch.setitem(
        sys.modules,
        "src.ml.specter3",
        SimpleNamespace(Specter3Small=make_encoder, DEFAULT_MODEL_PATH=Path("default-model")),
    )

    main(
        [
            "--query",
            "  recycling  ",
            "--corpus",
            str(corpus_path),
            "--model-path",
            str(model_path),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--limit",
            "3",
            "--top-k",
            "2",
        ]
    )

    make_encoder.assert_called_once_with(model_path, device="cpu", batch_size=2)
    encoder.encode_queries.assert_called_once_with(["recycling"])
    encoder.encode_documents.assert_called_once_with(
        [("First", "A"), ("Second", "B"), ("Third", "C")]
    )
    assert json.loads(capsys.readouterr().out) == [
        {"publication_id": "EP2", "title": "Second", "score": 1.0},
        {"publication_id": "EP1", "title": "First", "score": 0.0},
    ]


def test_help_works_without_the_model(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "src.ml.specter3", None)

    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0
    assert "--query" in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [["--query", " "], ["--query", "patent", "--limit", "0"]])
def test_search_rejects_invalid_arguments(arguments, monkeypatch):
    monkeypatch.setitem(sys.modules, "src.ml.specter3", None)

    with pytest.raises(SystemExit) as exc_info:
        main(arguments)

    assert exc_info.value.code == 2
