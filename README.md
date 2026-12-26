<div align="center">

# PumpSensor — Advanced Predictive Maintenance & Deep Learning

**Phase 03 · PyTorch Neural Networks · Classical ML Benchmarking · MLflow**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

[**Open Phase-03 Live Dashboard**](https://machine-failure-prediction-system-pumpsensor-phase03.streamlit.app/) · [Phase-01](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor) · [Phase-02](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase02)

</div>

## Table of contents

- [Overview](#overview)
- [Phase 03 objectives](#phase-03-objectives)
- [Models and architectures](#models-and-architectures)
- [System workflow](#system-workflow)
- [Data and prediction objective](#data-and-prediction-objective)
- [Training and evaluation](#training-and-evaluation)
- [MLflow experiment tracking](#mlflow-experiment-tracking)
- [Streamlit dashboard](#streamlit-dashboard)
- [Application screenshots](#application-screenshots)
- [Technology stack](#technology-stack)
- [Getting started](#getting-started)
- [Automated quality checks](#automated-quality-checks)
- [Three-phase project structure](#three-phase-project-structure)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Author and academic context](#author-and-academic-context)

## Overview

PumpSensor Phase 03 extends the industrial pump predictive-maintenance project with advanced machine-learning experiments and PyTorch-based neural networks. It builds on the processed sensor data and early-warning target established in the earlier phases, and provides a Streamlit interface for training, comparing and evaluating different model architectures.

The Phase-03 workflow is CPU-first and includes MLflow experiment tracking. It compares neural-network approaches with a K-Nearest Neighbors (KNN) benchmark.

## Phase 03 objectives

- Extend the existing predictive-maintenance workflow with deep learning.
- Train and evaluate multiple neural-network architectures using PyTorch.
- Compare neural approaches with a classical KNN baseline.
- Use chronological, event-based validation to respect time-dependent sensor data.
- Tune model configurations using validation data.
- Monitor training and evaluation metrics.
- Track experiments and model artifacts with MLflow.
- Integrate model training, comparison and inference into the Streamlit dashboard.

## Models and architectures

The Phase-03 model selector provides three model choices:

| Model | Category | Description |
|---|---|---|
| **ANN** | Deep Learning | Feed-forward Artificial Neural Network |
| **LSTM** | Deep Learning | Long Short-Term Memory network for sequential dependencies |
| **KNN** | Classical ML | K-Nearest Neighbors benchmark based on nearby observations |

**Important:** KNN is a classical machine-learning algorithm, not a neural network. It is included as a comparative baseline alongside the PyTorch architectures.

**Architecture note:** DNN is no longer a selectable Phase-03 model. Its former training path used the same dense classifier implementation as ANN, so the duplicate option has been removed; ANN still supports configurable multiple hidden layers.

The dashboard displays a model-faithful architecture diagram for the selected model. ANN shows individual input, hidden and output neurons with fully connected weighted links, while LSTM shows recurrent cells and their input, forget and output gates. Dense diagrams render every configured input, hidden and output neuron, together with every fully connected weight link. KNN is shown as a neighbour-search and voting workflow, not as a neural network.

## System workflow

```text
Phase-02 processed sensor dataset
              |
              v
Feature and target preparation
              |
              v
Chronological / event-based split
              |
              v
Select model architecture
       _______|________________
      |       |       |
      ANN     LSTM    KNN
      |       |       |
      |    PyTorch training
      |    and validation
      |____________________
              |
              v
Model comparison on held-out test data
              |
              v
Metrics, curves and confusion matrix
              |
              v
MLflow experiment and artifact tracking
              |
              v
Saved model + Streamlit inference interface
```

## Data and prediction objective

The project uses the [Pump Sensor Data dataset](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data), containing time-stamped industrial pump measurements and machine operating states.

Phase 03 uses the processed training data and 24-hour early-warning target from the Phase-02 workflow. The interface reports the target horizon and chronological test period for the prepared dataset.

The dataset is highly imbalanced and contains relatively few breakdown events. Precision-recall performance, recall, precision and confusion matrices are therefore important when comparing models.

## Training and evaluation

The Phase-03 interface allows the user to select an architecture and configure supported training parameters, including hidden units, layer count, maximum epochs, batch size and learning rate.

The model comparison view reports metrics such as:

- PR-AUC
- ROC-AUC
- Precision
- Recall
- F1-score
- Accuracy
- Confusion matrix
- Training and inference time

ROC and precision-recall curves are available where the evaluation data supports them. Models are compared on the same chronological test partition for a given run.

## MLflow experiment tracking

MLflow is included for experiment tracking and model lifecycle support. It can be used to organize model runs and record relevant parameters, metrics and artifacts.

Configure the tracking URI and any required authentication values for your MLflow tracking server in the runtime environment. Do not place credentials directly in source code or commit them to GitHub.

## Streamlit dashboard

Phase 03 is presented through the PumpSensor Streamlit application. Its deep-learning view includes:

- Model architecture selection (ANN, LSTM and KNN).
- Neuron-level ANN diagrams with input, hidden and output layers, individual neuron nodes and weighted connections.
- Model-specific LSTM gate/cell diagrams; KNN is visualized separately as a classical ML workflow.
- Training configuration controls.
- Training and validation monitoring.
- Held-out model comparison.
- ROC and precision-recall visualizations.
- Confusion-matrix reporting.
- Saved-model prediction support.

The dashboard also retains the broader predictive-maintenance workflow, including pipeline execution, run history, classical model training and prediction pages.

## Application screenshots

The screenshots below provide a visual reference for the Phase 03 dashboard and its interface.

<details>
<summary>View Phase 03 application screenshots</summary>

![Phase 03 screenshot 1](docs/screenshots/1.png)
![Phase 03 screenshot 2](docs/screenshots/2.png)
![Phase 03 screenshot 3](docs/screenshots/3.png)
![Phase 03 screenshot 4](docs/screenshots/4.png)
![Phase 03 screenshot 5](docs/screenshots/5.png)
![Phase 03 screenshot 6](docs/screenshots/6.png)
![Phase 03 screenshot 7](docs/screenshots/7.png)
![Phase 03 screenshot 8](docs/screenshots/8.png)
![Phase 03 screenshot 9](docs/screenshots/9.png)
![Phase 03 screenshot 10](docs/screenshots/10.png)

</details>

## Technology stack

| Area | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy, SciPy |
| Classical machine learning | Scikit-learn, KNN |
| Deep learning | PyTorch |
| Experiment tracking | MLflow |
| API | Flask |
| Data storage | Parquet, PyArrow |
| Visualization | Matplotlib |
| Dashboard | Streamlit |
| Model persistence | Joblib, PyTorch, MLflow |

## Getting started

### Requirements

- Python version supported by the repository runtime
- Git
- Access to the configured sensor-data API and processed training data

The requirements file installs a CPU-only PyTorch wheel to avoid downloading CUDA libraries in the Streamlit deployment environment.

### Installation

```bash
git clone https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase03.git
cd Machine-Failure-Prediction-System-PumpSensor-Phase03

python -m venv .venv
```

Activate the environment:

**Windows**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Configure environment

The application loads local environment variables and can read supported values from Streamlit Secrets. Configure the values required by your API and MLflow setup, such as:

```env
PUMPSENSOR_API_KEY=replace_with_your_own_secret
PUMPSENSOR_API_URL=http://127.0.0.1:5000
MLFLOW_TRACKING_URI=your_mlflow_tracking_uri
```

Only set MLflow username/password variables if your tracking server requires authentication. Never commit API keys, access tokens or passwords to GitHub.

### Run locally

```bash
streamlit run app.py
```

For local use, ensure the configured API and processed Phase-02 training data are available. For Streamlit Community Cloud, configure the required secrets and ensure the remote data/API dependencies are accessible from the deployed app.

## Repository structure

The main Phase 03 files are organized as follows:

| Path | Purpose |
|---|---|
| `app.py` | Streamlit application entry point |
| `src/phase03_ui.py` | Phase 03 dashboard and model-selection interface |
| `src/phase03_ml.py` | Phase 03 model training and evaluation workflow |
| `src/neural_ui.py` | Neural-network architecture visualization components |
| `src/pytorch_mlflow.py` | PyTorch and MLflow integration utilities |
| `src/mlflow_tracking.py` | Experiment-tracking helpers |
| `src/ml/` | Shared classical ML data, pipeline, training and prediction modules |
| `src/api.py` | Flask data API |
| `src/api_client.py` | Authenticated API client |
| `data/` | Sensor and processed data used by the application |
| `docs/` | Project documentation and viva guide |
| `docs/screenshots/` | Dashboard screenshots |
| `tests/` | Automated tests |
| `.github/workflows/` | GitHub Actions quality workflow |
| `Report/` | Academic project report |

## Automated quality checks

GitHub Actions runs the Phase 03 quality workflow when code is pushed to `main` or a pull request targets `main`.

The workflow uses Python 3.12 and performs these checks:

```bash
python -m compileall -q app.py src tests
pytest -q tests/test_mlflow_tracking.py
```

The compile step checks Python syntax across the application, source modules and tests. The targeted Pytest command runs the MLflow tracking tests. These checks do not replace a full end-to-end evaluation of the deployed dashboard.

Review individual runs in the repository's [GitHub Actions tab](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase03/actions).

## Three-phase project structure

| Phase | Responsibility | Repository |
|---|---|---|
| **01** | API extraction, ETL, data validation, preprocessing and EDA | [Phase-01 repository](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor) |
| **02** | Scikit-learn model training, validation, evaluation and prediction | [Phase-02 repository](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase02) |
| **03 — This repository** | PyTorch ANN and LSTM, plus KNN benchmarking with MLflow | Current repository |

## Limitations and responsible use

- The number of breakdown events is small relative to normal observations, which can make model metrics sensitive to the chronological split.
- Deep-learning models require careful tuning and should be compared against simpler baselines.
- KNN is a classical ML comparator; it should not be described as a neural-network architecture.
- CPU training may take longer than GPU training, depending on model configuration and dataset size.
- Predictions are estimates and should support—not replace—engineering inspection and maintenance decisions.

## Author and academic context

Developed as part of an Artificial Intelligence academic project by **Team NEXORA**.

**Project:** PumpSensor — Predictive Maintenance and Machine Failure Prediction System.
