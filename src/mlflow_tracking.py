"""MLflow experiment tracking for Phase 03.

Uses MLFLOW_TRACKING_URI when configured. For local viva demonstrations it
falls back to a persistent project-local file store under outputs/phase03_mlruns.
Remote credentials are read from MLflow's standard environment variables.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DEFAULT_TRACKING_DIR = Path(__file__).resolve().parents[1] / "outputs" / "phase03_mlruns"
EXPERIMENT_NAME = "PumpSensor-Phase03"


def get_tracking_uri() -> str:
    configured = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if configured:
        return configured
    DEFAULT_TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_TRACKING_DIR.resolve().as_uri()


def _get_mlflow():
    import mlflow

    mlflow.set_tracking_uri(get_tracking_uri())
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = mlflow.create_experiment(EXPERIMENT_NAME)
    else:
        experiment_id = experiment.experiment_id
    return mlflow, experiment_id


def _safe_params(values: dict[str, Any]) -> dict[str, str]:
    return {
        str(key): str(value)
        for key, value in values.items()
        if value is not None and isinstance(value, (str, int, float, bool))
    }


def log_phase03_trial(
    architecture: str,
    trial_number: int,
    params: dict[str, Any],
    validation_loss: float,
    best_epoch: int,
) -> str:
    """Log one validation-only tuning trial; no held-out test data is used."""
    mlflow, experiment_id = _get_mlflow()
    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=f"{architecture}-validation-trial-{trial_number}",
    ):
        mlflow.log_params(_safe_params({
            "phase": "03",
            "run_type": "hyperparameter_trial",
            "architecture": architecture,
            "trial_number": trial_number,
            **params,
        }))
        mlflow.log_metrics({
            "validation_loss": float(validation_loss),
            "best_epoch": float(best_epoch),
        })
        mlflow.set_tags({
            "project": "PumpSensor",
            "phase": "03",
            "selection_metric": "validation_loss",
            "test_set_used": "false",
        })
        return mlflow.active_run().info.run_id


def log_phase03_run(
    metadata: dict[str, Any],
    artifact_dir: str | Path,
    model_obj: Any = None,
) -> dict[str, Any]:
    """Log final model, preprocessing artifacts, metadata and held-out metrics."""
    mlflow, experiment_id = _get_mlflow()
    artifact_dir = Path(artifact_dir)

    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=str(metadata.get("version", "phase03-run")),
    ):
        run_id = mlflow.active_run().info.run_id
        metadata["mlflow"] = {
            "status": "logged",
            "run_id": run_id,
            "experiment_name": EXPERIMENT_NAME,
            "tracking_uri": get_tracking_uri(),
        }
        (artifact_dir / "metadata.json").write_text(
            __import__("json").dumps(metadata, indent=2, default=str),
            encoding="utf-8",
        )

        params = dict(metadata.get("config", {}))
        params.update({
            "phase": "03",
            "architecture": metadata.get("architecture"),
            "target": metadata.get("target"),
            "split_strategy": metadata.get("dataset", {}).get("split"),
            "seed": metadata.get("config", {}).get("seed"),
        })
        mlflow.log_params(_safe_params(params))

        selected = metadata.get("selected_test_metrics", {})
        metric_names = (
            "accuracy", "precision", "recall", "f1", "roc_auc",
            "pr_auc", "threshold", "training_seconds", "inference_seconds",
        )
        metrics = {
            f"test_{name}": float(selected[name])
            for name in metric_names
            if isinstance(selected.get(name), (int, float))
        }
        history = metadata.get("history", [])
        if history:
            metrics["best_validation_loss"] = float(
                min(row["val_loss"] for row in history)
            )
            metrics["best_epoch"] = float(
                min(history, key=lambda row: row["val_loss"])["epoch"]
            )
        if metrics:
            mlflow.log_metrics(metrics)

        mlflow.set_tags({
            "project": "PumpSensor",
            "phase": "03",
            "data_fingerprint": str(metadata.get("dataset", {}).get("data_fingerprint", "")),
            "target_mode": str(metadata.get("dataset", {}).get("target_mode", "")),
        })

        # The complete, reloadable model bundle is always stored as an artifact.
        mlflow.log_artifacts(str(artifact_dir), artifact_path="phase03_model")

        # Also log the native MLflow model flavor for convenient inspection/loading.
        if model_obj is not None:
            try:
                if metadata.get("architecture") == "KNN":
                    mlflow.sklearn.log_model(model_obj, artifact_path="model")
                else:
                    mlflow.pytorch.log_model(model_obj, artifact_path="model")
            except Exception as exc:
                mlflow.set_tag("native_model_flavor_status", f"artifact-only: {type(exc).__name__}")
        return metadata["mlflow"]


def list_recent_runs(max_results: int = 30) -> list[dict[str, Any]]:
    """Return compact experiment records for the Streamlit MLflow panel."""
    mlflow, experiment_id = _get_mlflow()
    client = mlflow.tracking.MlflowClient()
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=max_results,
    )
    records = []
    for run in runs:
        records.append({
            "run_id": run.info.run_id,
            "run_name": run.data.tags.get("mlflow.runName", ""),
            "status": run.info.status,
            "start_time": run.info.start_time,
            "architecture": run.data.params.get("architecture", ""),
            "run_type": run.data.params.get("run_type", "final_model"),
            "validation_loss": run.data.metrics.get("validation_loss"),
            "test_pr_auc": run.data.metrics.get("test_pr_auc"),
            "test_recall": run.data.metrics.get("test_recall"),
            "test_f1": run.data.metrics.get("test_f1"),
        })
    return records


def download_run_artifacts(run_id: str) -> Path:
    """Download the reloadable model bundle logged by a Phase-03 run."""
    mlflow, _ = _get_mlflow()
    location = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="phase03_model",
    )
    return Path(location)
