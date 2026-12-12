# 🏭 PumpSensor

### Predictive Maintenance & Machine Failure Prediction System

**Phase 03 · Advanced Machine Learning & PyTorch Deep Learning**

An end-to-end industrial predictive maintenance platform built with ETL, Scikit-learn, and PyTorch (ANN, DNN, CNN & LSTM) with MLflow experiment tracking, delivered through an interactive Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-API-000000?style=for-the-badge&logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Quick links:** [Overview](#-overview) · [Features](#-key-features) · [Dataset](#-dataset) · [Architecture](#-system-architecture) · [Getting Started](#-getting-started) · [Evaluation](#-model-evaluation) · [Professor Viva Guide](docs/PROFESSOR_VIVA_GUIDE.md) · [Author](#-author)

---

## 📌 Overview

**PumpSensor** analyzes industrial pump sensor measurements, identifies failure patterns, and predicts machine breakdowns before they occur.

It turns raw sensor data into actionable predictions through a structured workflow that combines data engineering, exploratory analysis, classical machine learning, and deep learning, all accessible from a single Streamlit dashboard.

The project is built in three progressive phases. **This repository contains Phase 03.**

| Phase | Focus | Scope |
| :---: | ----- | ----- |
| **01** | Data Engineering | ETL, EDA, data cleaning, preprocessing |
| **02** | Machine Learning | Scikit-learn training, evaluation, prediction |
| **03** | Advanced ML & Deep Learning | KNN, PyTorch ANN/DNN/CNN/LSTM, validation-based hyperparameter tuning, MLflow tracking |

---

## 🧭 Development Phases

### Phase 01 – ETL, EDA & Data Preprocessing

Establishes the data engineering foundation by transforming raw sensor measurements into clean, structured, analysis-ready datasets.

- Data extraction, validation, and inspection
- Missing-value identification and handling
- Duplicate detection and removal
- Data cleaning and transformation
- Sensor distribution, statistical, and correlation analysis
- Data visualization
- Processed dataset preparation for machine learning

**Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn

### Phase 02 – Scikit-learn Machine Learning

Applies classical machine learning to the processed data to train, evaluate, and compare predictive models.

- Machine learning data preparation and feature engineering
- Train/test dataset creation
- Model training and comparison
- Hyperparameter optimization (where implemented)
- Classification metrics and model evaluation
- Model persistence
- Manual and batch failure prediction

**Technologies:** Python, Pandas, NumPy, Scikit-learn, Joblib

### Phase 03 – Advanced ML & PyTorch Deep Learning

Extends the platform with neural networks and a KNN baseline to explore different approaches to failure prediction.

- PyTorch neural network development
- Training and validation monitoring
- Validation-based hyperparameter search and model comparison
- MLflow experiment tracking, artifact logging, and logged-model loading
- Deep learning predictions integrated into the Streamlit dashboard

| Model | Category | Purpose |
| ----- | -------- | ------- |
| **ANN** | Deep Learning | Feed-forward artificial neural network |
| **DNN** | Deep Learning | Deeper feed-forward neural network |
| **KNN** | Classical ML | Classification based on neighboring observations |
| **CNN** | Deep Learning | Learning patterns through convolutional operations |
| **LSTM** | Deep Learning | Learning sequential and temporal dependencies |

**Technologies:** Python, PyTorch, Scikit-learn, MLflow, NumPy, Pandas, Streamlit

---

## ✨ Key Features

| Area | Highlights |
| ---- | ---------- |
| **Data Engineering** | Structured ETL workflow: extraction, cleaning, validation, transformation, processed dataset generation |
| **Exploratory Analysis** | Sensor distributions, missing-value visualization, statistical summaries, correlations, machine status analysis |
| **Classical ML** | Multiple Scikit-learn classifiers with training, comparison, evaluation, and model persistence |
| **Deep Learning** | PyTorch ANN, DNN, CNN and LSTM with validation-based tuning, loss monitoring, evaluation, and model saving/loading |
| **KNN Baseline** | Similarity-based approach for comparing predictions against other models |
| **Flask API** | Backend access to the sensor data layer: API key authentication, latest/random/time-range retrieval, partition-based access, dataset statistics (depending on configured endpoints) |
| **Parquet Storage** | Column-oriented, partitioned storage for efficient analytical access |
| **Streamlit Dashboard** | One interface for pipelines, model training, deep learning, run history, and manual prediction |

---

## 🛠️ Technology Stack

| Category | Technologies |
| -------- | ------------ |
| Language | Python |
| Data Engineering | ETL |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Classical ML | Scikit-learn (including KNN) |
| Deep Learning | PyTorch (ANN, DNN, CNN, LSTM) |
| Experiment Tracking | MLflow |
| Backend API | Flask |
| Data Storage | Parquet |
| Dashboard | Streamlit |
| Model Persistence / Experiment Tracking | Joblib, PyTorch, MLflow |
| Testing | Pytest |
| Version Control | Git, GitHub |

---

## 📊 Dataset

The project uses the **[Pump Sensor Data](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)** dataset from Kaggle.

| Property | Details |
| -------- | ------- |
| Observations | ~220,320 |
| Sensor columns | 52 |
| Other fields | Timestamp, machine operational status |
| Status classes | `NORMAL`, `RECOVERING`, `BROKEN` |

**Prediction objective:** Identify patterns in sensor readings that indicate impending breakdowns, supporting an early-warning approach to proactive maintenance. The data is highly imbalanced, so preprocessing, validation, and metric selection are critical.

---

## 🏗️ System Architecture

```text
                    RAW DATASET
                         │
                         ▼
          ┌─────────────────────────────┐
          │  PHASE 01: DATA ENGINEERING │
          │        ETL  ·  EDA          │
          └──────────────┬──────────────┘
                         ▼
              CLEANED & PROCESSED DATA
                         │
                         ▼
          ┌─────────────────────────────┐
          │  PHASE 02: MACHINE LEARNING │
          │  Scikit-learn training,     │
          │  evaluation, prediction     │
          └──────────────┬──────────────┘
                         ▼
          ┌─────────────────────────────┐
          │  PHASE 03: ADVANCED ML & DL │
          │     KNN  ·  CNN  ·  LSTM    │
          └──────────────┬──────────────┘
                         ▼
                  MODEL COMPARISON
                         │
                         ▼
                    PREDICTION
                         │
                         ▼
                STREAMLIT DASHBOARD
```

---

## 📁 Project Structure

```text
Machine-Failure-Prediction-System-PumpSensor-Phase03/
├── Report/                 # Project report
├── data/raw/               # Raw dataset location
├── docs/screenshots/       # Dashboard screenshots
├── src/                    # Source code (pipeline, models, utilities)
├── tests/                  # Test suite
├── app.py                  # Streamlit dashboard entry point
├── pytest.ini              # Pytest configuration
├── requirements.txt        # Core dependencies
├── requirements-ml.txt     # Machine learning dependencies
├── LICENSE                 # MIT License
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.12
- Git

### 1. Clone the repository

```bash
git clone https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase03.git
cd Machine-Failure-Prediction-System-PumpSensor-Phase03
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

| Shell | Activation command |
| ----- | ------------------ |
| Windows (CMD / PowerShell) | `venv\Scripts\activate` |
| Git Bash | `source venv/Scripts/activate` |
| macOS / Linux | `source venv/bin/activate` |

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install -r requirements-ml.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root if your configuration requires it:

```env
PUMPSENSOR_API_KEY=your_api_key_here
```

> [!IMPORTANT]
> Keep credentials private and make sure `.env` is listed in `.gitignore`.

### 5. Download the dataset

Download the data from [Kaggle](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) and place it in `data/raw/`.

### 6. Launch the application

```bash
streamlit run app.py
```

Open the local URL shown in your terminal.

### 7. Run the tests (optional)

```bash
pytest
```

---

## 🖥️ Application Modules

| Module | Description |
| ------ | ----------- |
| **Run Pipeline** | Executes data processing and analysis workflows |
| **Train / Compare Models** | Trains and evaluates classical ML models |
| **Deep Learning / Phase 03** | Runs PyTorch neural network workflows and validation-based tuning |
| **MLflow experiment tracking** | Compares tuning/final runs, parameters, metrics, artifacts, and reloads a logged model for prediction |
| **Run History** | Provides access to past executions |
| **Manual Prediction** | Generates predictions from manually entered sensor readings |

---


### MLflow experiment tracking

Phase 03 logs validation-only tuning trials and final model runs to the `PumpSensor-Phase03` MLflow experiment. Model weights/estimators, preprocessing artifacts, metadata, and metrics are logged together.

Local MLflow UI:

```bash
mlflow ui --backend-store-uri outputs/phase03_mlruns --host 127.0.0.1 --port 5000
```

For persistent Streamlit Cloud experiment history, configure a remote tracking server using `MLFLOW_TRACKING_URI` and the required authentication variables in Streamlit Secrets. The default local file store is not persistent across Streamlit Cloud restarts.

To download a logged final model and make a live sample prediction, run `python -m scripts.phase03_mlflow_demo` (or pass `--run-id <id>`).


## Professor Viva Guide

See [docs/PROFESSOR_VIVA_GUIDE.md](docs/PROFESSOR_VIVA_GUIDE.md) for the professor's Phase 03 PyTorch + MLflow rubric, implementation walkthrough, and live demonstration checklist.

## 📈 Model Evaluation

| Metric | What it measures |
| ------ | ---------------- |
| Accuracy | Overall classification correctness |
| Precision | Reliability of positive predictions |
| Recall | Ability to catch actual breakdowns |
| F1-score | Balance between precision and recall |
| ROC-AUC | Ranking performance across thresholds |
| PR-AUC | Performance under class imbalance |
| Training / Validation Loss | Neural network optimization and generalization |

> [!NOTE]
> Because breakdowns are rare, accuracy alone is misleading. Precision, recall, F1-score, and PR-AUC give a more realistic picture of a model's practical value.

---

## ⚙️ Engineering Considerations

- **Class imbalance:** Breakdown events are rare, so evaluation and threshold selection need care.
- **Temporal dependencies:** Sensor readings are time-ordered; use chronological splitting to avoid data leakage.
- **Generalization:** Compare training performance against validation and test results.
- **Compute:** PyTorch training runs on CPU; training time depends on architecture, data size, and hardware.
- **Prediction reliability:** Weigh the cost of missed failures against the cost of false alarms.

---

## 🔭 Future Development

- Advanced time-series architectures
- Additional deep learning models
- Hyperparameter optimization
- Model explainability
- Real-time industrial sensor integration
- Automated retraining and model monitoring
- Production deployment

---

## 🎓 Learning Outcomes

- ETL, data cleaning, and preprocessing
- Exploratory Data Analysis
- Classical machine learning with Scikit-learn, including KNN
- Neural network development with PyTorch (CNN, LSTM)
- Model evaluation and comparison on imbalanced data
- Flask API development and Parquet data storage
- Interactive dashboards with Streamlit
- Modular Python application design
- Git and GitHub workflows

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👤 Author

**Muhammad Awais Raza**
AI Engineering Student · Machine Learning & Deep Learning Enthusiast

[![GitHub](https://img.shields.io/badge/GitHub-CodewithAwais05-181717?style=flat-square&logo=github)](https://github.com/CodewithAwais05)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-codewithawais05-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/codewithawais05/)

---

## 🙏 Acknowledgements

- [Pump Sensor Data – Kaggle](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Flask Documentation](https://flask.palletsprojects.com/)

---

*From Raw Industrial Data to Intelligent Predictive Maintenance* · © 2026 Muhammad Awais Raza