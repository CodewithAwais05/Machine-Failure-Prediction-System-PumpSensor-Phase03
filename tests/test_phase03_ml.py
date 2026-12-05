from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src import config
from src.phase03_ml import (DenseClassifier, LSTMClassifier, TrainingConfig, WindowDataset,
                            load_model, predict_rows, prepare_data, train_model)


def _frame(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(17)
    target = np.zeros(n, dtype=np.int8)
    for start in (50, 120, 190, 260, 330):
        target[start:start + 5] = 1
    return pd.DataFrame({
        config.TIME_COL: pd.date_range("2020-01-01", periods=n, freq="min"),
        config.STATUS_COL: "NORMAL",
        config.TARGET: target,
        "sensor_00": rng.normal(size=n),
        "sensor_01": rng.normal(size=n),
        "future_failure_hint": target.astype(float),
        "deviation_roll_mean": rng.normal(size=n),
    })


def test_network_forward_shapes():
    x = torch.zeros(4, 3)
    assert DenseClassifier(3, 8, 1, 0.1)(x).shape == (4,)
    assert DenseClassifier(3, 8, 3, 0.1)(x).shape == (4,)
    assert LSTMClassifier(3, 8, 2, 0.1)(torch.zeros(4, 5, 3)).shape == (4,)


def test_partitions_are_chronological_and_only_raw_sensors_are_features():
    data = prepare_data(_frame(), sequence_length=4)
    assert data["features"] == ["sensor_00", "sensor_01"]
    train, validation, test = (data["bounds"][k] for k in ("train", "validation", "test"))
    assert train[1] == validation[0]
    assert validation[1] == test[0]
    assert train[1] < validation[1] < test[1]
    assert all(data["y"][a:b].min() == 0 and data["y"][a:b].max() == 1 for a, b in (train, validation, test))


def test_lstm_windows_do_not_cross_partition_boundaries():
    x = np.arange(60, dtype=np.float32).reshape(20, 3)
    y = np.zeros(20, dtype=np.int64)
    ds = WindowDataset(x, y, 7, 14, 4)
    window, _ = ds[0]
    assert window[:, 0].tolist() == [21.0, 24.0, 27.0, 30.0]
    assert ds.indices.min() >= 7
    assert ds.indices.max() < 14


@pytest.mark.parametrize("architecture", ["ANN", "DNN", "LSTM"])
def test_training_saves_loads_and_predicts(tmp_path, monkeypatch, architecture):
    from src import phase03_ml

    monkeypatch.setattr(phase03_ml, "PHASE03_DIR", tmp_path / "phase03")
    monkeypatch.setattr(phase03_ml, "LATEST_FILE", tmp_path / "phase03" / "latest.json")
    cfg = TrainingConfig(architecture=architecture, hidden_units=8, hidden_layers=2,
                         dropout=0.1, epochs=2, batch_size=32, patience=2,
                         sequence_length=4, seed=7)
    result = train_model(cfg, frame=_frame())
    model, metadata, prep = load_model(result["artifact_path"])
    assert metadata["architecture"] == architecture
    assert model is not None and prep["scaler"] is not None
    assert {"Logistic Regression", "Random Forest", architecture}.issubset(result["metrics"])
    assert result["metrics"][architecture]["pr_auc"] is not None
    assert len({metric["test_rows"] for metric in result["metrics"].values()}) == 1
    scored = _frame().iloc[:8][metadata["features"]]
    predictions = predict_rows(result["artifact_path"], scored)
    assert np.isfinite(predictions).all()
    expected = len(scored) - 3 if architecture == "LSTM" else len(scored)
    assert len(predictions) == expected
    if architecture == "LSTM":
        unsorted = _frame().iloc[[5, 1, 3]][metadata["features"] + [config.TIME_COL]]
        with pytest.raises(ValueError, match="chronological order"):
            predict_rows(result["artifact_path"], unsorted)

