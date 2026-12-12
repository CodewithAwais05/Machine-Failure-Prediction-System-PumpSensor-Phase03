"""Load a selected MLflow model artifact and make one live prediction.

Examples:
    python -m scripts.phase03_mlflow_demo
    python -m scripts.phase03_mlflow_demo --run-id <MLflow-run-id>
"""
from __future__ import annotations

import argparse

from src.mlflow_tracking import download_run_artifacts, list_recent_runs
from src.phase03_ml import load_model, predict_rows, prepare_data


def main() -> int:
    parser = argparse.ArgumentParser(description="Load a logged PumpSensor Phase-03 MLflow model.")
    parser.add_argument("--run-id", default=None, help="MLflow run ID; defaults to the latest final model run.")
    args = parser.parse_args()

    runs = list_recent_runs()
    model_runs = [run for run in runs if run.get("run_type") != "hyperparameter_trial"]
    if args.run_id:
        selected = next((run for run in model_runs if run["run_id"] == args.run_id), None)
        if selected is None:
            raise ValueError(f"No final model run found for run ID {args.run_id}.")
    else:
        if not model_runs:
            raise RuntimeError("No final MLflow model run found. Train a Phase-03 model first.")
        selected = model_runs[0]

    artifact_dir = download_run_artifacts(selected["run_id"])
    model, metadata, _preprocessor = load_model(artifact_dir)
    data = prepare_data()
    sequence_length = int(metadata.get("config", {}).get("sequence_length", 1))
    required_rows = (
        sequence_length
        if metadata.get("architecture") in ("CNN", "LSTM")
        else 1
    )
    sample = data["frame"].tail(required_rows).copy()
    probabilities = predict_rows(artifact_dir, sample)
    if not len(probabilities):
        raise RuntimeError("The logged model returned no predictions for the selected sample.")

    print("Phase 03 — MLflow logged-model prediction")
    print(f"Run ID: {selected['run_id']}")
    print(f"Architecture: {metadata['architecture']}")
    print(f"Sample rows: {len(sample)}")
    print(f"Failure probability: {float(probabilities[-1]):.4%}")
    print("Model and preprocessing artifacts were downloaded from MLflow.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
