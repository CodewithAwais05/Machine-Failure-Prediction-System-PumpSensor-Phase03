# PumpSensor – Predictive Maintenance & Machine Failure Prediction System

\<p align="center">   \<strong>An End-to-End Predictive Maintenance Platform Powered by Machine Learning, PyTorch Deep Learning, Flask API, and Streamlit\</strong> \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.12-blue?logo=python](https://img.shields.io/badge/Python-3.12-blue?logo=python)" />   \<img src="[https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)" />   \<img src="[https://img.shields.io/badge/Deep%20Learning-PyTorch-red?logo=pytorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-red?logo=pytorch)" />   \<img src="[https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit)" />   \<img src="[https://img.shields.io/badge/API-Flask-black?logo=flask](https://img.shields.io/badge/API-Flask-black?logo=flask)" />   \<img src="[https://img.shields.io/badge/Storage-Parquet-blue](https://img.shields.io/badge/Storage-Parquet-blue)" />   \<img src="[https://img.shields.io/badge/Status-Phase%2003-success](https://img.shields.io/badge/Status-Phase%2003-success)" /> \</p>

---

## Overview

**PumpSensor** is an end-to-end predictive maintenance and machine failure prediction system designed to analyze industrial pump sensor readings, identify potential failure patterns, and support proactive maintenance decisions.

The project transforms raw industrial sensor data into meaningful insights through a structured data engineering and artificial intelligence workflow.

It combines:

- Data extraction, transformation, and loading (ETL).
- Exploratory Data Analysis (EDA).
- Classical Machine Learning using Scikit-learn.
- Deep Learning using PyTorch.
- Neural network training and model comparison.
- Parquet-based data storage.
- Flask-based API integration with API key authentication.
- Interactive Streamlit dashboard.
- Manual and batch-based failure prediction.

The project is developed incrementally across three phases, with each phase introducing additional capabilities and extending the existing system.

## Project Evolution

| Phase    | Main Focus                                                     | Key Technologies                     |
| -------- | -------------------------------------------------------------- | ------------------------------------ |
| Phase 01 | Initial machine failure prediction system                      | Python, Pandas, Scikit-learn         |
| Phase 02 | ETL, EDA, classical ML, API integration and structured storage | Python, Scikit-learn, Flask, Parquet |
| Phase 03 | Deep learning and neural network integration                   | PyTorch, Neural Networks, Streamlit  |

### Phase 01 – Initial Prediction System

Established the foundation for predictive maintenance using industrial pump sensor data and machine learning techniques.

### Phase 02 – Data Engineering & Machine Learning

Extended the original system with a more structured and modular architecture.

Key additions included:

- Dedicated ETL pipeline.
- Exploratory Data Analysis.
- Data transformation and feature engineering.
- Multiple classical machine learning algorithms.
- Model evaluation and comparison.
- Model persistence.
- Parquet-based data storage.
- Flask API for data access.
- API key authentication.
- Dashboard integration and project monitoring.

### Phase 03 – Deep Learning Integration

Introduces PyTorch-based neural networks to extend the predictive capabilities of the existing system.

Key additions include:

- Deep learning data preparation.
- Neural network architecture implementation.
- Configurable training workflows.
- Model training using PyTorch.
- Performance evaluation.
- Neural network model comparison.
- Trained model persistence and loading.
- Deep learning-based failure prediction.
- Integration with the existing Streamlit dashboard.

Phase 03 preserves the classical machine learning implementation from Phase 02, allowing both approaches to coexist within the same platform.

---

## Key Features

### 1. Data Engineering & ETL

A structured data processing workflow designed to transform raw sensor measurements into model-ready datasets.

- Data extraction from the available data source.
- API-based data retrieval.
- Data validation and preprocessing.
- Missing-value handling.
- Feature transformation.
- Processed data storage.
- Reusable ETL workflows.

### 2. Exploratory Data Analysis

Provides an analytical understanding of industrial pump sensor data.

- Sensor distribution analysis.
- Missing-value analysis.
- Correlation analysis.
- Machine status distribution.
- Statistical summaries.
- Data visualization.
- Identification of potentially useful sensor patterns.

### 3. Classical Machine Learning

The Phase 02 machine learning pipeline provides a baseline for comparing traditional algorithms.

Implemented model families include:

- Logistic Regression.
- Decision Tree.
- Random Forest.
- Gradient Boosting.

The workflow includes model training, validation, evaluation, comparison, and persistence.

### 4. PyTorch Deep Learning – Phase 03

The main addition in Phase 03 is a dedicated deep learning workflow using PyTorch.

Capabilities include:

- Neural network data preparation.
- Configurable training parameters.
- Neural network architecture selection.
- Training and validation workflows.
- Loss monitoring.
- Model evaluation.
- Model comparison.
- Saving and loading trained models.
- Prediction using trained neural networks.

The deep learning module is designed to keep data preparation, architectures, training, evaluation, and prediction logically separated.

### 5. Flask API Integration

The backend API provides controlled access to processed sensor data.

Features include:

- API key authentication.
- Latest sensor data retrieval.
- Random sensor data retrieval.
- Time-range data retrieval.
- Partition-based data access.
- Dataset statistics.
- Parquet-backed data retrieval.

The API separates data access from the dashboard and supports communication between application components.

### 6. Parquet Data Storage

The system uses Parquet files for structured and efficient storage of processed sensor data.

Benefits include:

- Column-oriented storage.
- Efficient analytical reads.
- Partition-based data access.
- Reduced unnecessary data loading.
- Support for repeated data extraction workflows.

### 7. Interactive Streamlit Dashboard

A centralized interface for accessing the project's different capabilities.

The dashboard integrates the following workflows:

- Run Pipeline.
- Train and Compare Models.
- Deep Learning / Phase 03.
- Run History.
- Manual Prediction.

The deep learning section provides an interface for preparing data, configuring training, training neural networks, comparing models, inspecting evaluation results, and generating predictions.

---

## Technology Stack

| Category                   | Technologies                    |
| -------------------------- | ------------------------------- |
| Programming Language       | Python                          |
| Data Processing            | Pandas, NumPy                   |
| Data Visualization         | Matplotlib, Seaborn             |
| Classical Machine Learning | Scikit-learn                    |
| Deep Learning              | PyTorch                         |
| Backend API                | Flask                           |
| Data Storage               | Apache Parquet                  |
| Dashboard                  | Streamlit                       |
| Model Persistence          | Joblib, PyTorch model artifacts |
| API Security               | API Key Authentication          |
| Configuration              | Environment Variables           |
| Version Control            | Git & GitHub                    |

---

## Dataset

The project uses the **Pump Sensor Data** dataset, available on Kaggle.

**Dataset:** [Pump Sensor Data – Kaggle](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)

The dataset contains industrial pump measurements collected from multiple sensors over time.

### Dataset Characteristics

- Approximately 220,320 sensor observations.
- 52 sensor columns.
- Timestamp information.
- Machine operational status.
- Three operational states:
  - `NORMAL`
  - `RECOVERING`
  - `BROKEN`

The dataset is highly imbalanced because actual breakdown observations are extremely rare.

This makes predictive maintenance a challenging classification problem and makes evaluation metrics such as Precision, Recall, F1-score, ROC-AUC, and Precision-Recall AUC particularly important.

### Target Prediction

The system focuses on identifying potential machine breakdowns using sensor measurements and an early-warning prediction approach.

The target engineering and prediction horizon are controlled through the project's configuration.

---

## Project Architecture

The system follows a modular architecture in which different components are responsible for specific tasks.

```text
                  PUMPSENSOR PLATFORM
                          |
                          v
                  DATA SOURCE
                          |
                          v
                  FLASK API SERVER
                          |
                  API KEY AUTHENTICATION
                          |
                          v
                   PARQUET STORAGE
                          |
                          v
                  DATA EXTRACTION
                          |
                          v
                   ETL PIPELINE
                          |
                 +--------+--------+
                 |                 |
                 v                 v
              EDA MODULE       DATA PREPARATION
                                   |
                         +---------+---------+
                         |                   |
                         v                   v
                  CLASSICAL ML          DEEP LEARNING
                  (PHASE 02)             (PHASE 03)
                         |                   |
                         v                   v
                  MODEL TRAINING       PYTORCH TRAINING
                         |                   |
                         v                   v
                  MODEL EVALUATION     MODEL EVALUATION
                         |                   |
                         +---------+---------+
                                   |
                                   v
                            PREDICTION
                                   |
                                   v
                          STREAMLIT DASHBOARD
```

---

## Installation & Setup

Follow these instructions to run PumpSensor locally.

### 1. Clone the Repository

```bash
git clone https://github.com/CodewithAwais05/YOUR-PHASE03-REPOSITORY.git

cd YOUR-PHASE03-REPOSITORY
```

Replace the repository URL and folder name with your actual Phase 03 repository details.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

For Git Bash:

```bash
source venv/Scripts/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root if required by your configuration.

```env
PUMPSENSOR_API_KEY=your_api_key_here
```

Use the same API key configured for the Flask API and its client.

**Important:** Never commit your real API key, passwords, or other secrets to GitHub. Keep `.env` in `.gitignore`.

### 5. Configure the Dataset

Download the original dataset from Kaggle:

[Download Pump Sensor Dataset](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)

Place the dataset in the directory expected by the project's configuration.

Ensure the required Parquet partitions and processed datasets are generated or available before running dependent workflows.

### 6. Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

---

## Application Workflows

### Run Pipeline

Execute the data processing and analysis workflow.

This section is responsible for running the required ETL and EDA operations.

### Train / Compare Models

Access the classical machine learning workflow inherited from Phase 02.

Train and evaluate the available traditional machine learning algorithms.

### Deep Learning / Phase 03

Access the PyTorch-based deep learning workflow.

The module provides the functionality to:

1. Prepare training data.
2. Configure training parameters.
3. Select an available neural network architecture.
4. Train the selected architecture.
5. Monitor training progress.
6. Evaluate model performance.
7. Compare trained neural network models.
8. Save trained models.
9. Generate failure predictions.

### Run History

Review previously recorded application and model execution information.

### Manual Prediction

Provide sensor readings manually to generate a machine failure prediction using the available trained prediction workflow.

---

## Model Evaluation

Predictive maintenance requires careful evaluation because machine breakdowns are significantly less frequent than normal operating observations.

The project considers metrics such as:

| Metric          | Purpose                                              |
| --------------- | ---------------------------------------------------- |
| Accuracy        | Overall classification correctness                   |
| Precision       | Reliability of positive predictions                  |
| Recall          | Ability to identify actual breakdown cases           |
| F1-score        | Balance between precision and recall                 |
| ROC-AUC         | Ranking performance across classification thresholds |
| PR-AUC          | Performance under severe class imbalance             |
| Training Loss   | Monitoring neural network optimization               |
| Validation Loss | Monitoring generalization during training            |

**Important:** A high accuracy score alone does not guarantee an effective predictive maintenance model. False alarms and missed breakdowns must also be considered.

---

## Important Engineering Considerations

### Class Imbalance

Actual machine breakdowns are extremely rare in the original dataset. This can make neural network training difficult and can lead to misleading accuracy scores.

### Temporal Data

Sensor measurements are collected over time. Chronological data splitting and appropriate preprocessing are important to avoid information leakage.

### Model Generalization

A model that performs well on training data may not generalize to unseen operational conditions.

### CPU-Based Training

The deep learning workflow is designed to support CPU execution. Training time depends on the selected architecture, dataset size, and hardware configuration.

### Prediction Thresholds

Prediction thresholds should be selected based on the maintenance requirements and the trade-off between missed breakdowns and false alarms.

---

## Repository Structure

The following is a conceptual overview of the main project components. Refer to the actual repository for the complete file structure.

```text
PumpSensor/
│
├── app.py
│
├── src/
│   ├── config.py
│   │
│   ├── ml/
│   │   ├── data.py
│   │   ├── models.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── predict.py
│   │   └── pipelines.py
│   │
│   ├── phase03_ml.py
│   │
│   ├── deep_learning/
│   │   ├── dataset.py
│   │   ├── preprocessing.py
│   │   ├── ann.py
│   │   ├── dnn.py
│   │   ├── trainer.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   │
│   ├── api.py
│   ├── api_client.py
│   └── parquet_store.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── outputs/
│   ├── models/
│   ├── reports/
│   └── figures/
│
├── requirements.txt
├── .gitignore
├── .env
└── README.md
```

*Note: This illustrates the logical organization of the system. Individual filenames and directories may differ in the actual implementation.*

---

## Future Improvements

Potential future development directions include:

- Advanced LSTM-based time-series modeling.
- More sophisticated temporal neural network architectures.
- Hyperparameter optimization.
- Improved handling of rare breakdown events.
- Model explainability and sensor contribution analysis.
- Real-time sensor data integration.
- Model monitoring and performance tracking.
- Automated retraining workflows.
- Production deployment and containerization.

---

## Project Objectives

PumpSensor demonstrates the practical application of several important AI and software engineering concepts:

- Building modular Python applications.
- Designing ETL workflows.
- Processing real-world industrial sensor data.
- Implementing classical machine learning.
- Developing neural networks with PyTorch.
- Training and evaluating deep learning models.
- Building REST API services.
- Working with Parquet data storage.
- Integrating backend services with interactive dashboards.
- Managing project versions using Git and GitHub.

---

## Author

**Muhammad Awais Raza**

AI Engineering Student | Machine Learning & Deep Learning Enthusiast

**GitHub:** [@CodewithAwais05](https://github.com/CodewithAwais05)

**LinkedIn:** [codewithawais05](https://www.linkedin.com/in/codewithawais05/)

---

## Acknowledgements

- [Pump Sensor Dataset – Kaggle](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Flask Documentation](https://flask.palletsprojects.com/)

---

\<p align="center">
&#x20; \<strong>Built with Python, Machine Learning, Deep Learning, and a passion for Artificial Intelligence.\</strong>
\</p>

\<p align="center">
&#x20; © 2026 Muhammad Awais Raza. All rights reserved.
\</p>
