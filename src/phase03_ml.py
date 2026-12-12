"""Leakage-safe CPU PyTorch models for the Phase-03 pump failure workflow.

Phase-03 deliberately consumes the Phase-02 labelled training CSV and its
24-hour target. Splits are chronological and artifacts live separately from
the classical Phase-02 model directory.
"""
from __future__ import annotations

import json
import hashlib
import random
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src import config
from src.ml.data import assert_no_leakage, event_split_index, load_processed
from src.mlflow_tracking import log_phase03_run, log_phase03_trial

DEVICE = torch.device("cpu")
PHASE03_DIR = config.BASE_DIR / "outputs" / "phase03_models"
LATEST_FILE = PHASE03_DIR / "latest.json"
ARCHITECTURES = ("ANN", "CNN", "KNN", "LSTM", "DNN")


@dataclass
class TrainingConfig:
    architecture: str = "ANN"
    hidden_units: int = 64
    hidden_layers: int = 2
    dropout: float = 0.2
    epochs: int = 20
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    patience: int = 5
    sequence_length: int = 12
    seed: int = config.RANDOM_STATE


class DenseClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_units: int, hidden_layers: int, dropout: float):
        super().__init__()
        blocks: list[nn.Module] = []
        width = input_size
        for _ in range(hidden_layers):
            blocks.extend([nn.Linear(width, hidden_units), nn.ReLU(), nn.Dropout(dropout)])
            width = hidden_units
        blocks.append(nn.Linear(width, 1))
        self.layers = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


class CNNClassifier(nn.Module):
    """1D convolutional classifier over chronological sensor windows."""
    def __init__(self, input_size: int, hidden_units: int, dropout: float):
        super().__init__()
        channels = max(16, hidden_units)
        self.features = nn.Sequential(
            nn.Conv1d(input_size, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x.transpose(1, 2))).squeeze(-1)


class LSTMClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_units: int, hidden_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_units, num_layers=hidden_layers,
                            batch_first=True, dropout=dropout if hidden_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_units, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.lstm(x)
        return self.output(self.dropout(sequence[:, -1, :])).squeeze(-1)


class WindowDataset(Dataset):
    """Sequence windows whose complete rows stay inside one partition."""
    def __init__(self, x: np.ndarray, y: np.ndarray, start: int, stop: int, length: int):
        self.x, self.y = x, y
        self.indices = np.arange(start + length - 1, stop, dtype=np.int64)
        if not len(self.indices):
            raise ValueError(f"Partition has fewer than {length} rows for LSTM windows.")
        self.length = length

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = int(self.indices[item])
        return (torch.from_numpy(self.x[end - self.length + 1:end + 1]),
                torch.tensor(self.y[end], dtype=torch.float32))


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def prepare_data(frame: pd.DataFrame | None = None, sequence_length: int = 12) -> dict[str, Any]:
    """Load Phase-02 data and create chronological train/validation/test splits.

    The existing event-based test split is kept. Validation is a later slice
    of the training period. The imputer and scaler are fitted on train only.
    """
    # The dedicated Phase-02 training extract is the source used by its model
    # trainer and contains the full event set. The pipeline preview CSV can be
    # a partial run and may contain only one target class.
    if frame is None and not config.TRAIN_CSV.exists():
        raise FileNotFoundError("Phase-02 training data is missing. Run the Phase-02 Train / Compare Models page first to build training_features.csv.")
    df = load_processed(path=config.TRAIN_CSV) if frame is None else frame.copy()
    if config.TARGET not in df or config.TIME_COL not in df or config.STATUS_COL not in df:
        raise ValueError("Phase-03 requires the Phase-02 timestamp, status, and target columns.")
    df = df.sort_values(config.TIME_COL, kind="stable").reset_index(drop=True)
    df = df.loc[~df[config.STATUS_COL].astype(str).str.upper().isin(config.MODEL_EXCLUDE_STATUS)].reset_index(drop=True)
    forbidden = set(config.LEAKY_COLS) | {config.TIME_COL, config.STATUS_COL}
    # A raw sensor whitelist blocks rolling, future-derived, and target-adjacent inputs.
    features = [c for c in config.SENSOR_COLS if c in df.columns and c not in forbidden
                and pd.api.types.is_numeric_dtype(df[c])]
    assert_no_leakage(features)
    if not features:
        raise ValueError("No allowed numeric sensor features were found.")
    y = pd.to_numeric(df[config.TARGET], errors="coerce").to_numpy(dtype=np.int64)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Phase-02 target must contain only binary 0/1 labels.")
    cut_test, events, test_events = event_split_index(y, config.TEST_EVENT_FRACTION)
    cut_val_local, _, _ = event_split_index(y[:cut_test], 0.25)
    cut_val = cut_val_local
    boundaries = {"train": (0, cut_val), "validation": (cut_val, cut_test), "test": (cut_test, len(df))}
    for part, (start, stop) in boundaries.items():
        if stop <= start or len(np.unique(y[start:stop])) < 2:
            raise ValueError(f"Chronological {part} partition lacks both target classes; more failure events are needed.")

    raw = df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    train_start, train_stop = boundaries["train"]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(imputer.fit_transform(raw[train_start:train_stop])).astype(np.float32)
    x_all = scaler.transform(imputer.transform(raw)).astype(np.float32)
    aligned = {"train": (train_start, train_stop), "validation": boundaries["validation"], "test": boundaries["test"]}
    details = {
        "rows": {k: b - a for k, (a, b) in boundaries.items()},
        "positive_rows": {k: int(y[a:b].sum()) for k, (a, b) in boundaries.items()},
        "events": int(events), "test_events": int(test_events),
        "train_end": str(df[config.TIME_COL].iloc[cut_val - 1]),
        "validation_end": str(df[config.TIME_COL].iloc[cut_test - 1]),
        "test_start": str(df[config.TIME_COL].iloc[cut_test]),
        "test_evaluation_start": str(df[config.TIME_COL].iloc[min(cut_test + sequence_length - 1, len(df) - 1)]),
        "sequence_length": int(sequence_length),
        "target": config.TARGET, "target_mode": config.TARGET_MODE,
        "horizon_minutes": config.HORIZON_MIN, "split": "chronological, event-based test; chronological validation",
        "data_fingerprint": hashlib.sha256(
            pd.util.hash_pandas_object(df[[config.TIME_COL, *features, config.TARGET]], index=False)
            .to_numpy().tobytes()
        ).hexdigest(),
    }
    return {"frame": df, "features": features, "y": y, "x": x_all, "raw": raw,
            "bounds": aligned, "imputer": imputer, "scaler": scaler, "details": details,
            "sequence_length": int(sequence_length)}


def _metrics(y: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    pred = (probs >= threshold).astype(np.int8)
    cm = confusion_matrix(y, pred, labels=[0, 1]).tolist()
    if len(np.unique(y)) > 1:
        roc_x, roc_y, _ = roc_curve(y, probs)
        pr_y, pr_x, _ = precision_recall_curve(y, probs)
        roc_auc = float(roc_auc_score(y, probs))
        pr_auc = float(average_precision_score(y, probs))
    else:
        roc_x, roc_y, pr_x, pr_y = [], [], [], []
        roc_auc = pr_auc = None
    def compact(values: np.ndarray, limit: int = 2000) -> list[float]:
        stride = max(1, int(np.ceil(len(values) / limit)))
        sampled = values[::stride]
        if len(sampled) and sampled[-1] != values[-1]:
            sampled = np.append(sampled, values[-1])
        return np.asarray(sampled, dtype=float).tolist()

    return {"accuracy": float(accuracy_score(y, pred)),
            "test_rows": int(len(y)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": roc_auc, "pr_auc": pr_auc, "confusion_matrix": cm,
            "roc_curve": {"fpr": compact(np.asarray(roc_x)), "tpr": compact(np.asarray(roc_y))},
            "pr_curve": {"recall": compact(np.asarray(pr_x)), "precision": compact(np.asarray(pr_y))},
            "threshold": float(threshold)}


def _model(arch: str, n_features: int, cfg: TrainingConfig) -> nn.Module:
    if arch == "ANN":
        return DenseClassifier(n_features, cfg.hidden_units, 1, cfg.dropout)
    if arch == "DNN":
        return DenseClassifier(n_features, cfg.hidden_units, cfg.hidden_layers, cfg.dropout)
    if arch == "CNN":
        return CNNClassifier(n_features, cfg.hidden_units, cfg.dropout)
    if arch == "LSTM":
        return LSTMClassifier(n_features, cfg.hidden_units, cfg.hidden_layers, cfg.dropout)
    raise ValueError(f"Unsupported architecture: {arch}")


def _predict_nn(model: nn.Module, x: np.ndarray, y: np.ndarray, bounds: tuple[int, int],
                arch: str, seq_len: int, batch_size: int) -> tuple[np.ndarray, np.ndarray, float]:
    start, stop = bounds
    if arch in ("CNN", "LSTM"):
        ds = WindowDataset(x, y, start, stop, seq_len)
        indices = ds.indices
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        y_eval = y[indices]
        model.eval(); begin = time.perf_counter(); outputs = []
        with torch.inference_mode():
            for xb, _ in loader:
                outputs.extend(torch.sigmoid(model(xb)).cpu().numpy().tolist())
        return y_eval, np.asarray(outputs, dtype=np.float32), time.perf_counter() - begin
    xx, yy = x[start:stop], y[start:stop]
    model.eval(); begin = time.perf_counter(); outputs = []
    with torch.inference_mode():
        for i in range(0, len(xx), batch_size):
            outputs.extend(torch.sigmoid(model(torch.from_numpy(xx[i:i + batch_size]))).cpu().numpy().tolist())
    return yy, np.asarray(outputs, dtype=np.float32), time.perf_counter() - begin


def _train_knn(cfg: TrainingConfig, data: dict[str, Any]) -> dict[str, Any]:
    """Train a bounded CPU-friendly KNN model and evaluate a deterministic test sample."""
    x, y, bounds = data["x"], data["y"], data["bounds"]
    train_start, train_stop = bounds["train"]
    test_start, test_stop = bounds["test"]
    eval_start = test_start + cfg.sequence_length - 1
    x_train, y_train = x[train_start:train_stop], y[train_start:train_stop]
    x_test, y_test = x[eval_start:test_stop], y[eval_start:test_stop]

    # KNN stores its reference vectors; cap the set to protect CPU/RAM usage.
    rng = np.random.default_rng(cfg.seed)
    max_train = min(2500, len(y_train))
    if len(y_train) > max_train:
        selected_parts = []
        for label in (0, 1):
            indices = np.flatnonzero(y_train == label)
            quota = max(1, int(round(max_train * len(indices) / len(y_train))))
            if len(indices) > quota:
                indices = np.sort(rng.choice(indices, size=quota, replace=False))
            selected_parts.append(indices)
        selected = np.sort(np.concatenate(selected_parts))
        if len(selected) > max_train:
            selected = np.sort(rng.choice(selected, size=max_train, replace=False))
        x_fit, y_fit = x_train[selected], y_train[selected]
    else:
        x_fit, y_fit = x_train, y_train
    if len(np.unique(y_fit)) < 2:
        raise ValueError("KNN training sample must contain both target classes.")

    # Bound exact neighbour search on the held-out test partition.
    max_test = 5000
    if len(y_test) > max_test:
        test_indices = np.linspace(0, len(y_test) - 1, max_test, dtype=np.int64)
        x_eval, y_eval = x_test[test_indices], y_test[test_indices]
    else:
        x_eval, y_eval = x_test, y_test

    estimator = KNeighborsClassifier(
        n_neighbors=min(7, len(y_fit)), weights="distance", algorithm="brute", n_jobs=1,
    )
    started = time.perf_counter()
    estimator.fit(x_fit, y_fit)
    train_seconds = time.perf_counter() - started
    started = time.perf_counter()
    probabilities = estimator.predict_proba(x_eval)[:, 1]
    inference_seconds = time.perf_counter() - started
    results = {"KNN": {
        **_metrics(y_eval, probabilities),
        "training_seconds": train_seconds,
        "inference_seconds": inference_seconds,
        "evaluation_note": f"Deterministic sample: {len(y_eval):,} test rows; reference set: {len(y_fit):,} train rows.",
    }}

    # Retain the same classical comparison baselines on the KNN evaluation sample.
    for name, baseline in (
        ("Logistic Regression", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=500, random_state=cfg.seed))),
        ("Decision Tree", DecisionTreeClassifier(
            class_weight="balanced", max_depth=12, min_samples_leaf=10, random_state=cfg.seed)),
        ("Random Forest", RandomForestClassifier(
            n_estimators=60, max_depth=12, min_samples_leaf=10,
            class_weight="balanced_subsample", n_jobs=1, random_state=cfg.seed)),
        ("Hist Gradient Boosting", HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=100, max_leaf_nodes=15,
            early_stopping=False, random_state=cfg.seed)),
    ):
        started = time.perf_counter()
        baseline.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        baseline_prob = baseline.predict_proba(x_eval)[:, 1]
        infer_seconds = time.perf_counter() - started
        results[name] = {
            **_metrics(y_eval, baseline_prob),
            "training_seconds": fit_seconds,
            "inference_seconds": infer_seconds,
        }

    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-knn"
    artifact_dir = PHASE03_DIR / version
    artifact_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(estimator, artifact_dir / "estimator.joblib")
    joblib.dump({"imputer": data["imputer"], "scaler": data["scaler"]}, artifact_dir / "preprocessor.joblib")
    metadata = {
        "version": version, "architecture": "KNN",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg), "features": data["features"], "target": config.TARGET,
        "threshold": 0.5, "device": "CPU",
        "dataset": {
            **data["details"],
            "knn_reference_rows": int(len(y_fit)),
            "knn_test_evaluation_rows": int(len(y_eval)),
            "knn_evaluation_note": "Deterministic sample of at most 5,000 test rows and 2,500 reference rows for CPU-friendly exact neighbour search.",
        },
        "history": [], "metrics": results, "selected_test_metrics": results["KNN"],
        "artifact_path": str(artifact_dir),
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    LATEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    LATEST_FILE.write_text(json.dumps({"version": version, "path": str(artifact_dir)}), encoding="utf-8")
    try:
        metadata["mlflow"] = log_phase03_run(metadata, artifact_dir, estimator)
    except Exception as exc:
        metadata["mlflow"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def train_model(cfg: TrainingConfig, frame: pd.DataFrame | None = None,
                progress_callback: Callable[[int, int, float, float], None] | None = None,
                validation_only: bool = False,
                tuning_results: dict[str, Any] | None = None) -> dict[str, Any]:
    if cfg.architecture not in ARCHITECTURES:
        raise ValueError(f"architecture must be one of {ARCHITECTURES}")
    if cfg.epochs < 1 or cfg.batch_size < 2 or cfg.hidden_units < 4 or cfg.hidden_layers < 1:
        raise ValueError("epochs, batch size, hidden units, or hidden layers are out of range.")
    if cfg.sequence_length < 2 and cfg.architecture == "LSTM":
        raise ValueError("LSTM sequence length must be at least 2.")
    _seed_everything(cfg.seed)
    data = prepare_data(frame=frame, sequence_length=cfg.sequence_length)
    x, y, bounds = data["x"], data["y"], data["bounds"]
    train_bounds, val_bounds, test_bounds = bounds["train"], bounds["validation"], bounds["test"]
    arch = cfg.architecture
    if arch == "KNN":
        return _train_knn(cfg, data)
    if arch in ("CNN", "LSTM"):
        tr = WindowDataset(x, y, *train_bounds, cfg.sequence_length)
        va = WindowDataset(x, y, *val_bounds, cfg.sequence_length)
        train_loader = DataLoader(tr, batch_size=cfg.batch_size, shuffle=True)
        val_loader = DataLoader(va, batch_size=cfg.batch_size, shuffle=False)
    else:
        tx, ty = x[slice(*train_bounds)], y[slice(*train_bounds)]
        vx, vy = x[slice(*val_bounds)], y[slice(*val_bounds)]
        train_loader = DataLoader(TensorDataset(torch.from_numpy(tx), torch.from_numpy(ty.astype(np.float32))),
                                  batch_size=cfg.batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(torch.from_numpy(vx), torch.from_numpy(vy.astype(np.float32))),
                                batch_size=cfg.batch_size, shuffle=False)

    model = _model(arch, x.shape[1], cfg).to(DEVICE)
    train_y = y[slice(*train_bounds)]
    positives = max(float(train_y.sum()), 1.0)
    pos_weight = torch.tensor([min((len(train_y) - positives) / positives, 50.0)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    history: list[dict[str, float]] = []
    best_loss, best_state, stale = float("inf"), None, 0
    started = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train(); loss_sum = 0.0; count = 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb.float())
            loss.backward(); optimizer.step()
            loss_sum += loss.item() * len(yb); count += len(yb)
        model.eval(); val_sum = 0.0; val_count = 0
        with torch.inference_mode():
            for xb, yb in val_loader:
                val_sum += criterion(model(xb), yb.float()).item() * len(yb); val_count += len(yb)
        train_loss = loss_sum / max(count, 1); val_loss = val_sum / max(val_count, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if progress_callback is not None:
            progress_callback(epoch, cfg.epochs, train_loss, val_loss)
        if val_loss < best_loss - 1e-6:
            best_loss, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    train_seconds = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict(best_state)

    best_epoch = (
        min(history, key=lambda row: row["val_loss"])["epoch"]
        if history else 0
    )
    if validation_only:
        # Hyperparameter trials stop here: they use only the validation partition.
        # The held-out test partition is untouched until the selected configuration is retrained.
        return {
            "architecture": arch,
            "config": asdict(cfg),
            "history": history,
            "best_validation_loss": float(best_loss),
            "best_epoch": int(best_epoch),
            "epochs_completed": len(history),
        }

    common_offset = cfg.sequence_length - 1
    nn_test_bounds = test_bounds if arch in ("CNN", "LSTM") else (test_bounds[0] + common_offset, test_bounds[1])
    y_test, probabilities, inference_seconds = _predict_nn(model, x, y, nn_test_bounds, arch,
                                                            cfg.sequence_length, cfg.batch_size)
    nn_metrics = _metrics(y_test, probabilities)
    results: dict[str, Any] = {arch: {**nn_metrics, "training_seconds": train_seconds,
                                       "inference_seconds": inference_seconds}}
    # Classical baselines use precisely the same split and the same test target rows.
    test_start, test_stop = test_bounds
    eval_start = test_start + common_offset
    x_train = x[slice(*train_bounds)]; y_train = y[slice(*train_bounds)]
    x_test, y_test_common = x[eval_start:test_stop], y[eval_start:test_stop]
    for name, estimator in (
        ("Logistic Regression", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
          StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500, random_state=cfg.seed))),
        ("Decision Tree", DecisionTreeClassifier(class_weight="balanced", max_depth=12,
          min_samples_leaf=10, random_state=cfg.seed)),
        ("Random Forest", RandomForestClassifier(n_estimators=60, max_depth=12, min_samples_leaf=10,
          class_weight="balanced_subsample", n_jobs=1, random_state=cfg.seed)),
        ("Hist Gradient Boosting", HistGradientBoostingClassifier(class_weight="balanced", max_iter=100,
          max_leaf_nodes=15, early_stopping=False, random_state=cfg.seed)),
    ):
        started = time.perf_counter(); estimator.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter(); prob = estimator.predict_proba(x_test)[:, 1]
        infer_seconds = time.perf_counter() - started
        results[name] = {**_metrics(y_test_common, prob), "training_seconds": fit_seconds,
                         "inference_seconds": infer_seconds}

    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{arch.lower()}"
    artifact_dir = PHASE03_DIR / version
    artifact_dir.mkdir(parents=True, exist_ok=False)
    torch.save({"state_dict": model.state_dict(), "architecture": arch,
                "input_size": int(x.shape[1]), "config": asdict(cfg)}, artifact_dir / "weights.pt")
    joblib.dump({"imputer": data["imputer"], "scaler": data["scaler"]}, artifact_dir / "preprocessor.joblib")
    metadata = {"version": version, "architecture": arch, "created_at": datetime.now(timezone.utc).isoformat(),
                "config": asdict(cfg), "features": data["features"], "target": config.TARGET,
                "threshold": 0.5, "device": str(DEVICE), "torch_version": torch.__version__,
                "dataset": data["details"], "history": history, "metrics": results,
                "selected_test_metrics": nn_metrics, "artifact_path": str(artifact_dir),
                "tuning": tuning_results or {}}
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    LATEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    LATEST_FILE.write_text(json.dumps({"version": version, "path": str(artifact_dir)}), encoding="utf-8")
    try:
        metadata["mlflow"] = log_phase03_run(metadata, artifact_dir, model)
    except Exception as exc:
        metadata["mlflow"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata



def tune_and_train(
    cfg: TrainingConfig,
    frame: pd.DataFrame | None = None,
    progress_callback: Callable[[int, int, float, float], None] | None = None,
) -> dict[str, Any]:
    """Run validation-only trials, then fit the selected configuration and test once.

    KNN remains a separately logged classical baseline; neural architectures use
    three bounded CPU-friendly trials selected by minimum validation loss.
    """
    if cfg.architecture == "KNN":
        return train_model(cfg, frame=frame, progress_callback=progress_callback)

    candidates = [
        {
            "hidden_units": max(16, cfg.hidden_units // 2),
            "learning_rate": cfg.learning_rate,
            "dropout": cfg.dropout,
        },
        {
            "hidden_units": cfg.hidden_units,
            "learning_rate": cfg.learning_rate,
            "dropout": cfg.dropout,
        },
        {
            "hidden_units": min(128, cfg.hidden_units * 2),
            "learning_rate": cfg.learning_rate / 2.0,
            "dropout": min(0.5, cfg.dropout + 0.1),
        },
    ]
    unique_candidates = []
    seen = set()
    for candidate in candidates:
        key = (
            candidate["hidden_units"],
            candidate["learning_rate"],
            candidate["dropout"],
        )
        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)

    trial_epochs = min(cfg.epochs, 6)
    trials = []
    for trial_number, params in enumerate(unique_candidates, start=1):
        trial_cfg = replace(
            cfg,
            **params,
            epochs=trial_epochs,
            patience=min(cfg.patience, 2),
        )
        trial = train_model(
            trial_cfg,
            frame=frame,
            validation_only=True,
        )
        record = {
            "trial": trial_number,
            **params,
            "epochs": trial["epochs_completed"],
            "best_epoch": trial["best_epoch"],
            "validation_loss": trial["best_validation_loss"],
        }
        trials.append(record)
        try:
            log_phase03_trial(
                cfg.architecture,
                trial_number,
                {**params, "epochs": trial_epochs, "seed": cfg.seed},
                trial["best_validation_loss"],
                trial["best_epoch"],
            )
        except Exception:
            # A tracking outage must not discard a valid validation result.
            pass

    best = min(trials, key=lambda item: item["validation_loss"])
    selected_params = {
        "hidden_units": int(best["hidden_units"]),
        "learning_rate": float(best["learning_rate"]),
        "dropout": float(best["dropout"]),
    }
    tuning = {
        "selection_metric": "minimum validation loss",
        "n_trials": len(trials),
        "trial_epochs": trial_epochs,
        "search_space": {
            "hidden_units": sorted({int(item["hidden_units"]) for item in trials}),
            "learning_rate": sorted({float(item["learning_rate"]) for item in trials}),
            "dropout": sorted({float(item["dropout"]) for item in trials}),
        },
        "trials": trials,
        "best_params": selected_params,
    }
    final_cfg = replace(cfg, **selected_params)
    result = train_model(
        final_cfg,
        frame=frame,
        progress_callback=progress_callback,
        tuning_results=tuning,
    )
    return result


def list_models() -> list[dict[str, Any]]:
    found = []
    if not PHASE03_DIR.exists():
        return found
    for meta_path in sorted(PHASE03_DIR.glob("*/metadata.json"), reverse=True):
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            found.append({"version": metadata["version"], "architecture": metadata["architecture"],
                          "created_at": metadata["created_at"], "path": str(meta_path.parent),
                          "metrics": metadata.get("metrics", {}), "dataset": metadata.get("dataset", {}),
                          "features": metadata.get("features", []),
                          "sequence_length": metadata.get("config", {}).get("sequence_length")})
        except (OSError, ValueError, KeyError):
            continue
    return found


def load_model(path: str | Path) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    folder = Path(path)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    prep = joblib.load(folder / "preprocessor.joblib")
    if metadata.get("architecture") == "KNN":
        return joblib.load(folder / "estimator.joblib"), metadata, prep
    checkpoint = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    cfg = TrainingConfig(**checkpoint["config"])
    model = _model(checkpoint["architecture"], checkpoint["input_size"], cfg)
    model.load_state_dict(checkpoint["state_dict"]); model.eval()
    return model, metadata, prep


def predict_rows(path: str | Path, rows: pd.DataFrame) -> np.ndarray:
    model, metadata, prep = load_model(path)
    features = metadata["features"]
    if metadata["architecture"] in ("CNN", "LSTM") and config.TIME_COL in rows.columns:
        timestamps = pd.to_datetime(rows[config.TIME_COL], errors="coerce")
        if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
            raise ValueError("CNN/LSTM CSV timestamps must be valid and in chronological order.")
    missing = [c for c in features if c not in rows]
    if missing:
        raise ValueError(f"Input is missing sensor feature columns: {missing}")
    raw = rows[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    x = prep["scaler"].transform(prep["imputer"].transform(raw)).astype(np.float32)
    if metadata["architecture"] == "KNN":
        return model.predict_proba(x)[:, 1]
    if metadata["architecture"] in ("CNN", "LSTM"):
        length = int(metadata["config"]["sequence_length"])
        if len(x) < length:
            raise ValueError(f"{metadata['architecture']} needs at least {length} chronological sensor rows; received {len(x)}.")
        windows = np.stack([x[i - length + 1:i + 1] for i in range(length - 1, len(x))])
        with torch.inference_mode():
            return torch.sigmoid(model(torch.from_numpy(windows))).numpy()
    with torch.inference_mode():
        return torch.sigmoid(model(torch.from_numpy(x))).numpy()

