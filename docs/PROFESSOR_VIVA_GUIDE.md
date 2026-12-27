# Phase 03 — Professor Viva & Rubric Guide

This guide describes the current Phase-03 implementation. Use metrics and artifacts from the exact run demonstrated during the viva; do not quote sample or stale scores as current results.

## 1. Data and model (1 mark)

Phase 03 uses the Phase-02 processed training extract and the binary `breakdown_flag` target. The data is sorted chronologically and divided into:

- Training: the earliest partition.
- Validation: a later slice of the pre-test training period.
- Testing: the final event-based held-out period.

The feature list is restricted to allowed numeric raw sensor columns. Timestamp, status, target-adjacent and leakage-prone columns are excluded. The median imputer and standard scaler are fitted using training rows only, then applied to the complete dataset.

The current Phase-03 model selector supports **ANN** and **KNN**:

- **ANN (Artificial Neural Network):** a feed-forward, fully connected PyTorch network. Its input is `(batch_size, n_features)`. Each configurable hidden layer applies a linear transformation, ReLU activation and dropout. The final linear layer emits one raw logit per row, giving an output shape of `(batch_size,)`.
- **KNN (K-Nearest Neighbors):** a classical machine-learning baseline, not a neural network. It uses scaled sensor features and distance-weighted neighbour voting.

CNN, LSTM and DNN are not selectable architectures in the current Phase-03 implementation. Do not describe them as implemented Phase-03 models in the viva.

The ANN uses `BCEWithLogitsLoss` because the target is binary and the network emits raw logits. A capped positive-class weight helps address the rare failure-window class. A sigmoid is applied when logits are converted to probabilities for inference.

Useful source file: `src/phase03_ml.py`.

## 2. ANN training loop (1 mark)

For each training batch:

1. `optimizer.zero_grad(set_to_none=True)` clears gradients from the previous batch.
2. `model(xb)` performs the forward pass and returns logits.
3. `criterion(logits, yb.float())` calculates binary classification loss.
4. `loss.backward()` calculates gradients through backpropagation.
5. `optimizer.step()` updates the model parameters.

During validation, `model.eval()` disables training-only behavior such as dropout, and `torch.inference_mode()` prevents gradient recording. The implementation tracks validation loss and restores the weights from the best validation-loss epoch.

Overfitting can occur when training loss continues to fall while validation loss stops improving or rises. Early stopping monitors validation loss and stops training after the configured patience; the best validation checkpoint is restored.

KNN does not use this neural-network training loop. It fits a scikit-learn neighbour classifier separately.

## 3. Hyperparameter tuning (1 mark)

The ANN tuning workflow runs up to three bounded, validation-only candidate trials. Duplicate candidate configurations are removed. The candidates vary:

- Hidden units: approximately half the selected value (with a lower bound), the selected value, and up to twice the selected value (capped at 128).
- Learning rate: the selected value and, in the third candidate, half that value.
- Dropout: the selected value and, in the third candidate, a value increased by 0.1 and capped at 0.5.

Trial epochs are capped at six, and trial early-stopping patience is capped at two. The selected configuration is the one with the **minimum validation loss**. Each completed trial is logged as a separate MLflow run when tracking is available. A tracking failure does not discard the validation result.

After selection, the ANN is trained again with the selected parameters and the requested maximum epoch setting, using early stopping. The held-out test partition is not evaluated during validation-only trials; it is evaluated during the final training run.

KNN is trained and logged separately. It is not part of the ANN hyperparameter-tuning loop.

Useful source files: `src/phase03_ml.py`, `src/phase03_ui.py`.

## 4. MLflow tracking (1 mark)

The experiment name is `PumpSensor-Phase03`. MLflow records validation-trial runs for ANN tuning and final model runs. Final runs log relevant configuration parameters, held-out test metrics, and model-bundle artifacts.

The final model bundle includes the saved model or estimator, preprocessing objects and metadata. Where supported and successfully logged, a native PyTorch or scikit-learn MLflow model flavor is also recorded. The reloadable artifact bundle is the primary project artifact.

The local default tracking store is `outputs/phase03_mlruns`. If `MLFLOW_TRACKING_URI` is configured, the application uses that tracking server instead. Remote credentials should be supplied through the runtime environment or Streamlit Secrets, never committed to the repository.

### Open the MLflow UI locally

After a model run has been logged, start the local UI with:

```bash
mlflow ui --backend-store-uri outputs/phase03_mlruns --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` and select the `PumpSensor-Phase03` experiment.

For persistent cloud tracking, configure a remote MLflow tracking server and set the required values in Streamlit Secrets (do not commit credentials):

```toml
MLFLOW_TRACKING_URI = "https://your-mlflow-tracking-server"
MLFLOW_TRACKING_USERNAME = "your-username"
MLFLOW_TRACKING_PASSWORD = "your-access-token"
```

Username and password are optional when the selected tracking server uses another authentication mechanism.

## 5. Results (1 mark)

Use the selected saved run's actual test metrics and loss history from its `metadata.json` file or the MLflow UI. Do not use invented, example or older values.

When explaining results:

- Interpret test PR-AUC in relation to the positive-class base rate.
- Interpret precision and recall together; high recall may also produce more false alarms.
- Read the confusion matrix with actual labels as rows and predicted labels as columns.
- Identify the epoch with the minimum validation loss.
- Explain how early stopping and best-checkpoint restoration help address overfitting.

The ANN and KNN paths use CPU-friendly evaluation behavior. For the exact evaluated row count and any KNN sampling details, refer to the dataset metadata recorded for the run rather than assuming all runs use an identical evaluation procedure.

## Live demonstration checklist

1. Show the chronological train/validation/test split and explain why only allowed raw sensor features are used.
2. Select ANN and trace its input shape, hidden layers, logits and binary loss; explain the training-loop steps and early stopping.
3. Show the ANN validation-only tuning trials, their candidate parameters, validation losses and selected configuration.
4. Select KNN and explain neighbour-based classification as a classical baseline, not a neural network.
5. Open the MLflow UI and inspect available trial/final runs, parameters, metrics and artifacts.
6. Open the saved run's metadata and explain its actual held-out test metrics, evaluation row counts and best validation-loss epoch.
7. Demonstrate saved-model prediction only using the project's supported prediction workflow and an appropriate sensor input.
