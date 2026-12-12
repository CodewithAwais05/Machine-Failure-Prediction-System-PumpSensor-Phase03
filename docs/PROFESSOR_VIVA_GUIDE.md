# Phase 03 — Professor Viva & Rubric Guide

This guide follows the PyTorch + MLflow rubric. Use the metrics and artifacts from the exact run you demonstrate; never quote sample or stale scores as current results.

## 1. Data and model (1 mark)

Phase 03 uses the Phase-02 processed training extract and the binary `breakdown_flag` target. The split is chronological:

- Training is the earliest partition.
- Validation is a later slice of the training period.
- Testing is the final event-based held-out period.
- The imputer and scaler are fitted on training rows only, then applied to validation/test rows.

The `Dataset` / `DataLoader` provide batches:

- ANN/DNN input: `(batch_size, n_features)`; output logits: `(batch_size,)`.
- CNN/LSTM input: `(batch_size, sequence_length, n_features)`.
- CNN transposes the sequence tensor to `(batch_size, n_features, sequence_length)` for `Conv1d`.
- LSTM keeps `(batch_size, sequence_length, n_features)` and uses the final time step's hidden representation.
- KNN is a classical ML baseline, not a neural network.

The loss is `BCEWithLogitsLoss` because the target is binary and the model emits raw logits. The implementation uses a capped positive-class weight to reduce the effect of the rare failure-window class. Do not apply a sigmoid before this loss; sigmoid is used when converting logits to probabilities for inference.

Useful source file: `src/phase03_ml.py`.

## 2. Training loop (1 mark)

For each training batch:

1. `optimizer.zero_grad(set_to_none=True)` clears gradients from the previous batch.
2. `model(xb)` performs the forward pass and returns logits.
3. `criterion(logits, yb.float())` calculates binary classification loss.
4. `loss.backward()` calculates gradients with backpropagation.
5. `optimizer.step()` updates the model parameters.

Validation calls `model.eval()` to disable training-only behavior such as dropout and uses `torch.inference_mode()` so gradients are not recorded. The best validation-loss weights are restored before final held-out test evaluation.

Overfitting is visible when training loss continues to fall while validation loss stops improving or rises. Early stopping tracks validation loss, stops after the configured patience, and restores the best validation checkpoint.

## 3. Hyperparameter tuning (1 mark)

For ANN/CNN/LSTM/DNN, the app runs three bounded validation-only trials. The candidate configurations vary:

- Hidden units: approximately half, the selected value, and up to twice the selected value (bounded to 128).
- Learning rate: selected value and half the selected value.
- Dropout: selected value and a slightly higher value (capped at 0.5).
- Trial epochs are capped at six to keep CPU training practical; the final selected configuration uses the requested maximum epochs and early stopping.

The selection metric is **minimum validation loss**. Each trial is logged as a separate MLflow run with its parameters, validation loss and best epoch. The held-out test partition is not evaluated during the trials. After selecting the best configuration, the final training run evaluates the held-out test partition once.

KNN is a classical baseline and is trained/logged separately; it is not included in the neural-network tuning loop.

Useful source files: `src/phase03_ml.py`, `src/phase03_ui.py`.

## 4. MLflow tracking (1 mark)

The experiment name is `PumpSensor-Phase03`. The MLflow UI lists validation-trial and final-model runs. Final runs log:

- Architecture and hyperparameters.
- Test accuracy, precision, recall, F1, ROC-AUC and PR-AUC (where defined).
- Best validation loss and best epoch.
- Model weights/estimator, preprocessing objects, metadata and training history as artifacts.
- A native PyTorch or scikit-learn model flavor when supported by the installed MLflow version.

Run `python -m scripts.phase03_mlflow_demo` to download the latest final model bundle from MLflow, reload its model and preprocessing artifacts, and produce a prediction from a live sample of the current processed dataset. Pass `--run-id <id>` to choose a specific final run.

### Open the MLflow UI locally

After training at least one model:

```bash
mlflow ui --backend-store-uri outputs/phase03_mlruns --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` and select the `PumpSensor-Phase03` experiment.

### Persistent Streamlit Cloud tracking

The default file-based tracking store is suitable for local development and viva demonstrations. Streamlit Cloud's local filesystem is not a durable experiment database. For persistent cloud runs, configure a remote MLflow tracking server and set these values in Streamlit Secrets (do not commit them):

```toml
MLFLOW_TRACKING_URI = "https://your-mlflow-tracking-server"
MLFLOW_TRACKING_USERNAME = "your-username"
MLFLOW_TRACKING_PASSWORD = "your-access-token"
```

The username/password are optional if the selected tracking server uses a different authentication mechanism. Never paste a real token into GitHub or a public README.

## 5. Results (1 mark)

Use the selected final run's test metrics and loss history in `outputs/phase03_models/<version>/metadata.json` or the MLflow UI.

- Explain the test PR-AUC relative to the positive-class base rate.
- Interpret precision and recall together; high recall can create many false alarms.
- Read the confusion matrix as actual rows and predicted columns.
- Point to the epoch with the minimum validation loss. If training loss keeps decreasing after validation loss begins rising, explain how early stopping and best-checkpoint restoration address overfitting.

## Live demonstration checklist

1. Show the train/validation/test split and trace one batch's tensor shapes for the selected architecture.
2. Explain `zero_grad`, forward, loss, backward and optimizer step.
3. Show the three validation-only hyperparameter trials, ranges, run count and selected configuration.
4. Open the MLflow UI, compare trial/final runs, and inspect parameters, metrics and artifacts.
5. Run `python -m scripts.phase03_mlflow_demo` and predict one live sample using the selected logged MLflow model.
6. Explain the held-out test metrics and identify the best validation-loss epoch.
