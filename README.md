# PumpSensor – Predictive Maintenance & Machine Failure Prediction System


## Overview

**PumpSensor** is an end-to-end Predictive Maintenance and Machine Failure Prediction System developed to analyze industrial pump sensor measurements, identify potential failure patterns, and predict machine breakdowns before they occur.

The platform transforms raw industrial sensor data into meaningful insights through a structured data engineering and artificial intelligence workflow.

It combines data preprocessing, exploratory data analysis, classical machine learning, and deep learning to build an integrated predictive maintenance solution.

The project is developed in three progressive phases:

- **Phase 01 – Data Engineering:** ETL, EDA, data cleaning, and preprocessing.
- **Phase 02 – Machine Learning:** Scikit-learn algorithms, model training, evaluation, and predictions.
- **Phase 03 – Advanced ML & Deep Learning:** Machine learning integration and PyTorch-based neural networks, including CNN and LSTM architectures.

The objective is to demonstrate the complete journey from raw industrial data to intelligent machine failure prediction.

---

## Project Evolution – Three Development Phases

\<details>
\<summary>\<strong>Phase 01 – ETL, EDA & Data Preprocessing\</strong>\</summary>

The first phase establishes the data engineering foundation of PumpSensor.

Its primary responsibility is to transform raw industrial sensor measurements into clean, structured, and analysis-ready datasets.

**Key Features:**

- Data extraction from the original dataset.
- Data validation and inspection.
- Exploratory Data Analysis (EDA).
- Missing-value identification and handling.
- Duplicate detection and removal where appropriate.
- Data cleaning.
- Data preprocessing and transformation.
- Sensor distribution analysis.
- Statistical analysis.
- Correlation analysis.
- Data visualization.
- Preparation of processed datasets for machine learning.

**Main Technologies:**

Python, Pandas, NumPy, Matplotlib, Seaborn.

\</details>

\<details>
\<summary>\<strong>Phase 02 – Scikit-learn Machine Learning\</strong>\</summary>

The second phase introduces classical machine learning to the processed sensor data.

It focuses on developing predictive models, training different algorithms, evaluating their performance, and generating machine failure predictions.

**Key Features:**

- Machine learning data preparation.
- Feature engineering.
- Training and testing datasets.
- Classical ML model implementation.
- Model training and comparison.
- Hyperparameter optimization where implemented.
- Model evaluation.
- Classification metrics.
- Model persistence.
- Failure prediction.
- Manual and batch prediction workflows.

**Main Technologies:**

Python, Pandas, NumPy, Scikit-learn, Joblib.

\</details>

\<details>
\<summary>\<strong>Phase 03 – Advanced Machine Learning & PyTorch Deep Learning\</strong>\</summary>

The third phase extends the existing predictive maintenance platform by introducing advanced machine learning and deep learning techniques.

It combines traditional ML approaches with PyTorch-based neural network architectures to explore different approaches to industrial machine failure prediction.

**Key Features:**

- Integration of classical machine learning workflows.
- PyTorch-based deep learning implementation.
- Neural network architecture development.
- CNN (Convolutional Neural Network).
- LSTM (Long Short-Term Memory).
- KNN (K-Nearest Neighbors) machine learning approach.
- Model training and evaluation.
- Training and validation monitoring.
- Model comparison.
- Model persistence and loading.
- Deep learning-based predictions.
- Integration with the existing Streamlit dashboard.

**Model Categories:**

| Model | Category                   | Main Purpose                                       |
| ----- | -------------------------- | -------------------------------------------------- |
| KNN   | Classical Machine Learning | Classification based on neighboring observations   |
| CNN   | Deep Learning              | Learning patterns through convolutional operations |
| LSTM  | Deep Learning              | Learning sequential and temporal dependencies      |

**Main Technologies:**

Python, PyTorch, Scikit-learn, NumPy, Pandas, Streamlit.

\</details>

---

## Key Features

### 1. Data Engineering & Processing

- Structured ETL workflow.
- Raw sensor data extraction.
- Data cleaning and validation.
- Missing-value handling.
- Data transformation.
- Feature preparation.
- Processed dataset generation.

### 2. Exploratory Data Analysis

- Sensor distribution analysis.
- Missing-value visualization.
- Statistical summaries.
- Correlation analysis.
- Machine operational status analysis.
- Data visualization and pattern identification.

### 3. Classical Machine Learning

- Scikit-learn integration.
- Multiple classification algorithms.
- Model training and comparison.
- Model evaluation.
- Feature preprocessing.
- Prediction on unseen observations.
- Trained model persistence.

### 4. PyTorch Deep Learning

- Neural network development.
- CNN architecture.
- LSTM architecture.
- Configurable training workflows.
- Training and validation.
- Loss monitoring.
- Model evaluation.
- Model saving and loading.
- Deep learning predictions.

### 5. KNN Machine Learning

K-Nearest Neighbors provides an additional classical machine learning approach for comparing predictions based on the similarity of sensor observations.

### 6. Flask API & Data Integration

The backend API supports communication with the sensor data storage layer.

Depending on the configured endpoints, its capabilities include:

- API key authentication.
- Latest sensor data retrieval.
- Random sensor data retrieval.
- Time-range data retrieval.
- Partition-based data access.
- Dataset statistics.

### 7. Parquet Storage

- Column-oriented data storage.
- Efficient analytical data access.
- Partition-based organization.
- Reduced unnecessary data loading.

### 8. Interactive Streamlit Dashboard

A centralized interface for interacting with the complete predictive maintenance system.

The application provides access to:

- Run Pipeline.
- Train / Compare Models.
- Deep Learning / Phase 03.
- Run History.
- Manual Prediction.

---

## Technology Stack

| Category                   | Technologies        |
| -------------------------- | ------------------- |
| Programming Language       | Python              |
| Data Engineering           | ETL                 |
| Data Processing            | Pandas, NumPy       |
| Data Visualization         | Matplotlib, Seaborn |
| Classical Machine Learning | Scikit-learn        |
| Deep Learning Framework    | PyTorch             |
| Neural Networks            | CNN, LSTM           |
| Classification Algorithm   | KNN                 |
| Backend API                | Flask               |
| Data Storage               | Parquet             |
| Dashboard                  | Streamlit           |
| Model Persistence          | Joblib, PyTorch     |
| Version Control            | Git, GitHub         |

---

## Dataset

The project uses the **Pump Sensor Data** dataset.

**Dataset Source:** [Pump Sensor Data – Kaggle](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)

The dataset contains industrial pump sensor readings collected over time.

### Dataset Characteristics

- Approximately 220,320 observations.
- 52 sensor measurement columns.
- Timestamp information.
- Machine operational status.
- Multiple operational states:
  - `NORMAL`
  - `RECOVERING`
  - `BROKEN`

### Prediction Objective

The primary objective is to identify patterns in sensor measurements that indicate potential machine breakdowns.

The system uses an early-warning prediction approach to support proactive maintenance decisions.

The prediction task involves highly imbalanced industrial data, making appropriate preprocessing, validation, and evaluation essential.

---

## System Architecture

```text
                  PUMPSENSOR PLATFORM
                          |
                          v
                    RAW DATASET
                          |
                          v
              PHASE 01: DATA ENGINEERING
                          |
                  +-------+-------+
                  |               |
                  v               v
                 ETL             EDA
                  |               |
                  +-------+-------+
                          |
                          v
                CLEANED & PROCESSED DATA
                          |
                          v
              PHASE 02: MACHINE LEARNING
                          |
                   SCIKIT-LEARN
                          |
                  MODEL TRAINING
                          |
                  MODEL EVALUATION
                          |
                     PREDICTION
                          |
                          v
            PHASE 03: ADVANCED ML & DL
                          |
               +----------+----------+
               |          |          |
               v          v          v
              KNN         CNN       LSTM
               |          |          |
               |       PYTORCH       |
               |          |          |
               +----------+----------+
                          |
                          v
                  MODEL COMPARISON
                          |
                          v
                      PREDICTION
                          |
                          v
                STREAMLIT DASHBOARD
```

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/CodewithAwais05/YOUR-PHASE03-REPOSITORY.git

cd YOUR-PHASE03-REPOSITORY
```

Replace the repository placeholder with your actual GitHub repository name.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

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

Create a `.env` file if required by your project configuration.

```env
PUMPSENSOR_API_KEY=your_api_key_here
```

Keep your API credentials private and ensure `.env` is excluded from Git commits.

### 5. Download the Dataset

Download the original dataset from:

[Pump Sensor Data – Kaggle](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)

Place the dataset in the directory specified by the project configuration.

### 6. Launch the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

---

## Application Modules

| Module                   | Description                                                  |
| ------------------------ | ------------------------------------------------------------ |
| Run Pipeline             | Executes data processing and analysis workflows              |
| Train / Compare Models   | Trains and evaluates classical ML models                     |
| Deep Learning / Phase 03 | Runs PyTorch neural network workflows                        |
| Run History              | Provides access to execution history                         |
| Manual Prediction        | Generates predictions from manually supplied sensor readings |

---

## Model Evaluation

Model performance is evaluated using appropriate classification metrics.

| Metric          | Description                                |
| --------------- | ------------------------------------------ |
| Accuracy        | Overall classification correctness         |
| Precision       | Reliability of positive predictions        |
| Recall          | Ability to identify actual breakdown cases |
| F1-score        | Balance between precision and recall       |
| ROC-AUC         | Classification ranking performance         |
| PR-AUC          | Performance under class imbalance          |
| Training Loss   | Neural network training optimization       |
| Validation Loss | Model performance on validation data       |

Because machine breakdowns are rare, accuracy alone is not sufficient to evaluate predictive performance.

Precision, Recall, F1-score, and PR-AUC are particularly important for understanding the practical usefulness of a predictive maintenance model.

---

## Engineering Considerations

**Class Imbalance:** Actual breakdown observations are rare, requiring careful model evaluation and threshold selection.

**Temporal Dependencies:** Sensor readings are time-dependent. Appropriate chronological splitting and preprocessing are important to avoid data leakage.

**Model Generalization:** Training performance should be compared with validation and testing performance.

**Computational Requirements:** PyTorch training supports CPU execution, while training time depends on model architecture, dataset size, and available hardware.

**Prediction Reliability:** A predictive maintenance system should consider the consequences of missed failures and false alarms.

---

## Future Development

Potential improvements include:

- More advanced time-series architectures.
- Additional deep learning models.
- Hyperparameter optimization.
- Model explainability.
- Real-time industrial sensor integration.
- Automated model retraining.
- Model monitoring.
- Production deployment.
- Improved predictive maintenance strategies.

---

## Learning Outcomes & Project Objectives

PumpSensor demonstrates practical implementation of:

- ETL and data engineering.
- Exploratory Data Analysis.
- Data cleaning and preprocessing.
- Classical machine learning.
- Scikit-learn model development.
- Neural network development.
- PyTorch model training.
- CNN and LSTM architectures.
- KNN classification.
- Model evaluation and comparison.
- Flask API development.
- Parquet data storage.
- Interactive dashboard development.
- Modular Python application architecture.
- Git and GitHub version control.

---

## Author

**Muhammad Awais Raza**

AI Engineering Student | Machine Learning & Deep Learning Enthusiast

- **GitHub:** [@CodewithAwais05](https://github.com/CodewithAwais05)
- **LinkedIn:** [codewithawais05](https://www.linkedin.com/in/codewithawais05/)

---

## Acknowledgements

- [Pump Sensor Dataset – Kaggle](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Flask Documentation](https://flask.palletsprojects.com/)

---

\<p align="center">   \<strong>From Raw Industrial Data to Intelligent Predictive Maintenance.\</strong> \</p>

\<p align="center">   Built with Python, Machine Learning, PyTorch, and a passion for Artificial Intelligence. \</p>

\<p align="center">
&#x20; © 2026 Muhammad Awais Raza
\</p>
