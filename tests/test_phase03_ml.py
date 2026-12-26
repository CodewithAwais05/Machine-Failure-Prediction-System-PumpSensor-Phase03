from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src import config
from src.phase03_ml import (DenseClassifier, TrainingConfig, load_model,
                            predict_rows, prepare_data, train_model)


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


def test_partitions_are_chronological_and_only_raw_sensors_are_features():
    data = prepare_data(_frame())
    assert data["features"] == ["sensor_00", "sensor_01"]
    train, validation, test = (data["bounds"][k] for k in ("train", "validation", "test"))
    assert train[1] == validation[0]
    assert validation[1] == test[0]
    assert train[1] < validation[1] < test[1]
    assert all(data["y"][a:b].min() == 0 and data["y"][a:b].max() == 1 for a, b in (train, validation, test))



@pytest.mark.parametrize("architecture", ["ANN"])
def test_training_saves_loads_and_predicts(tmp_path, monkeypatch, architecture):
    from src import phase03_ml

    monkeypatch.setattr(phase03_ml, "PHASE03_DIR", tmp_path / "phase03")
    monkeypatch.setattr(phase03_ml, "LATEST_FILE", tmp_path / "phase03" / "latest.json")
    cfg = TrainingConfig(architecture=architecture, hidden_units=8, hidden_layers=2,
                         dropout=0.1, epochs=2, batch_size=32, patience=2,
                         seed=7)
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
    assert len(predictions) == len(scored)

def test_knn_training_saves_loads_and_predicts(tmp_path, monkeypatch):
    from sklearn.neighbors import KNeighborsClassifier
    from src import phase03_ml

    monkeypatch.setattr(phase03_ml, "PHASE03_DIR", tmp_path / "phase03")
    monkeypatch.setattr(phase03_ml, "LATEST_FILE", tmp_path / "phase03" / "latest.json")
    cfg = TrainingConfig(architecture="KNN", seed=7)
    result = train_model(cfg, frame=_frame())

    model, metadata, prep = load_model(result["artifact_path"])
    assert metadata["architecture"] == "KNN"
    assert isinstance(model, KNeighborsClassifier)
    assert prep["scaler"] is not None
    assert {"KNN", "Logistic Regression", "Decision Tree",
            "Random Forest", "Hist Gradient Boosting"}.issubset(result["metrics"])
    test_row_counts = {metric["test_rows"] for metric in result["metrics"].values()}
    assert len(test_row_counts) == 1

    scored = _frame().iloc[:8][metadata["features"]]
    predictions = predict_rows(result["artifact_path"], scored)
    assert len(predictions) == len(scored)
    assert np.isfinite(predictions).all()
    assert ((predictions >= 0) & (predictions <= 1)).all()


def test_phase03_keeps_ann_and_knn_as_supported_architectures():
    from src.phase03_ml import ARCHITECTURES

    assert ARCHITECTURES == ("ANN", "KNN")

