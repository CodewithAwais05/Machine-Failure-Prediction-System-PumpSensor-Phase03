from __future__ import annotations

import json

from src.mlflow_tracking import (
    download_run_artifacts,
    list_recent_runs,
    log_phase03_run,
    log_phase03_trial,
)


def test_validation_trial_is_logged_to_local_mlflow(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tmp_path.as_uri())

    run_id = log_phase03_trial(
        architecture="ANN",
        trial_number=1,
        params={"hidden_units": 32, "learning_rate": 0.001, "seed": 42},
        validation_loss=0.37,
        best_epoch=4,
    )

    runs = list_recent_runs()
    trial = next(run for run in runs if run["run_id"] == run_id)
    assert trial["run_type"] == "hyperparameter_trial"
    assert trial["architecture"] == "ANN"
    assert trial["validation_loss"] == 0.37


def test_final_model_bundle_can_be_downloaded_from_mlflow(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tmp_path.as_uri())
    artifact_dir = tmp_path / "model_bundle"
    artifact_dir.mkdir()
    (artifact_dir / "weights.pt").write_bytes(b"test model weights")

    metadata = {
        "version": "test-ann-run",
        "architecture": "ANN",
        "target": "breakdown_flag",
        "config": {"seed": 42, "hidden_units": 32, "learning_rate": 0.001},
        "dataset": {"split": "chronological"},
        "selected_test_metrics": {"pr_auc": 0.12, "recall": 0.75, "f1": 0.18},
        "history": [{"epoch": 1, "train_loss": 0.5, "val_loss": 0.4}],
    }

    tracking = log_phase03_run(metadata, artifact_dir)
    assert tracking["status"] == "logged"
    assert tracking["run_id"]

    downloaded = download_run_artifacts(tracking["run_id"])
    assert (downloaded / "weights.pt").read_bytes() == b"test model weights"
    logged_metadata = json.loads((downloaded / "metadata.json").read_text(encoding="utf-8"))
    assert logged_metadata["mlflow"]["run_id"] == tracking["run_id"]
