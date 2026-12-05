"""Compatibility entry points for the retired Phase-03 prototype.

All training and inference are delegated to :mod:`src.phase03_ml`; this module
keeps old imports working without its former random split or synthetic-data
fallback. MLflow and Optuna are not required by the Phase-03 implementation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.phase03_ml import (ARCHITECTURES, LATEST_FILE, TrainingConfig,
                            predict_rows, prepare_data, train_model)

FEATURE_COLUMNS = list(config.SENSOR_COLS)
HAS_MLFLOW = False
HAS_OPTUNA = False


def load_phase03_dataset() -> tuple[pd.DataFrame, list[str], str, bool]:
    """Load the genuine Phase-02 training data (the final flag is always false)."""
    data = prepare_data()
    return data["frame"], data["features"], config.TARGET, False


def train_pytorch_model(
    *, epochs: int = 20, batch_size: int = 256, learning_rate: float = 1e-3,
    hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2,
    weight_decay: float = 1e-4, test_size: float = 0.2, seed: int = 42,
    experiment_name: str = "Phase03_PyTorch_Pump_Failure", run_name: str | None = None,
    use_optuna: bool = False, n_trials: int = 8, architecture: str = "DNN",
) -> dict[str, Any]:
    """Old call signature routed into the current chronological trainer.

    ``test_size`` and the tracking arguments are accepted for call
    compatibility; split policy remains the Phase-02 event-based policy.
    """
    del test_size, experiment_name, run_name, n_trials
    if use_optuna:
        raise ValueError("Optuna tuning is not part of the Phase-03 CPU workflow.")
    if architecture not in ARCHITECTURES:
        raise ValueError(f"architecture must be one of {ARCHITECTURES}")
    return train_model(TrainingConfig(
        architecture=architecture, epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, hidden_units=hidden_dim,
        hidden_layers=num_layers, dropout=dropout, weight_decay=weight_decay,
        seed=seed,
    ))


def predict_with_pytorch(feature_values: dict[str, float]) -> dict[str, Any]:
    """Backward-compatible single-reading prediction for a saved ANN/DNN."""
    if not LATEST_FILE.exists():
        raise FileNotFoundError("No Phase-03 model is saved. Train a model in Deep Learning / Phase-03 first.")
    latest = json.loads(LATEST_FILE.read_text(encoding="utf-8"))
    metadata = json.loads((Path(latest["path"]) / "metadata.json").read_text(encoding="utf-8"))
    if metadata["architecture"] == "LSTM":
        raise ValueError("LSTM prediction requires a chronological sensor history, not a single row.")
    probability = float(predict_rows(latest["path"], pd.DataFrame([feature_values]))[0])
    return {"failure_probability": probability,
            "predicted_failure": int(probability >= metadata.get("threshold", 0.5)),
            "risk_label": "WARNING" if probability >= metadata.get("threshold", 0.5) else "NORMAL"}


def list_mlflow_runs(experiment_name: str = "", max_results: int = 15) -> pd.DataFrame:
    """Return an empty table; experiment tracking is intentionally not enabled."""
    del experiment_name, max_results
    return pd.DataFrame()


def load_saved_pytorch_metadata() -> dict[str, Any] | None:
    if not LATEST_FILE.exists():
        return None
    try:
        latest = json.loads(LATEST_FILE.read_text(encoding="utf-8"))
        return json.loads((Path(latest["path"]) / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError):
        return None
