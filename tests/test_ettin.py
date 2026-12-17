from unittest.mock import Mock

import numpy as np
import pytest
from torch.nn import Identity

from src.ml import ettin


def test_ettin_scores_pairs_with_raw_logits(tmp_path, monkeypatch) -> None:
    model = Mock()
    model.predict.return_value = [[-2.5], [1.25]]
    load = Mock(return_value=model)
    monkeypatch.setattr(ettin, "CrossEncoder", load)
    reranker = ettin.EttinReranker(tmp_path)

    scores = reranker.score([("query", "First", "One"), ("query", "Second", "Two")])

    assert load.call_args.args == (str(tmp_path.resolve()),)
    options = dict(load.call_args.kwargs)
    assert isinstance(options.pop("activation_fn"), Identity)
    assert options == {
        "device": "cpu",
        "local_files_only": True,
        "trust_remote_code": False,
        "model_kwargs": {"dtype": "float32"},
        "processor_kwargs": {"model_max_length": 1024},
    }
    model.predict.assert_called_once_with(
        [("query", "First\n\nOne"), ("query", "Second\n\nTwo")],
        batch_size=4,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    np.testing.assert_array_equal(scores, [-2.5, 1.25])
    assert scores.dtype == np.float32
    assert reranker.score([]).shape == (0,)
    model.predict.assert_called_once()


@pytest.mark.parametrize(
    ("scores", "error"),
    [
        ([[0, 0]], "one score per pair"),
        ([float("nan")], "non-finite scores"),
    ],
)
def test_ettin_rejects_invalid_scores(tmp_path, monkeypatch, scores, error) -> None:
    model = Mock()
    model.predict.return_value = scores
    monkeypatch.setattr(ettin, "CrossEncoder", Mock(return_value=model))
    reranker = ettin.EttinReranker(tmp_path)

    with pytest.raises(ValueError, match=error):
        reranker.score([("query", "title", "abstract")])


def test_ettin_requires_local_checkpoint(tmp_path, monkeypatch) -> None:
    load = Mock()
    monkeypatch.setattr(ettin, "CrossEncoder", load)

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        ettin.EttinReranker(tmp_path / "missing")

    load.assert_not_called()
