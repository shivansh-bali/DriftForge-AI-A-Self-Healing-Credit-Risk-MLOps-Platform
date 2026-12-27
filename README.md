# DriftForge AI
### Credit Risk Monitoring and Automated Retraining System

DriftForge AI is an end-to-end MLOps project built to simulate the lifecycle of a machine learning model in a production environment.

The system focuses on monitoring a credit risk model after deployment, identifying changes in incoming data, tracking model performance, and automating retraining when necessary.

It combines a prediction API, monitoring pipelines, model versioning, experiment tracking, and a frontend dashboard.

## Overview

The project covers the following parts of the ML lifecycle:

- Real-time credit default prediction using a FastAPI service.
- Logging of prediction inputs, outputs, and timestamps.
- Detection of data drift in incoming production data.
- Monitoring of model performance using ROC-AUC and Recall.
- Automated retraining using historical and production data.
- Evaluation of candidate models before promotion.
- Model versioning and experiment tracking with MLflow.
- Dashboard for monitoring model health and retraining activity.
- CI/CD pipeline for automated validation and builds.

## Architecture

The system follows this workflow:

```text
Frontend (React)
       |
       v
Prediction API (FastAPI)
       |
       v
  ML Model
       |
       v
Prediction Logging
       |
       v
Monitoring Pipelines
(Data Drift / Performance)
       |
       v
   Trigger Engine
       |
       v
Retraining Pipeline
       |
       v
Model Evaluation
       |
       v
Model Registry (MLflow)
       |
       v
Updated Production Model
```

## Main Components

### 1. Prediction API
- Built using FastAPI.
- Accepts loan-related inputs and returns credit default probabilities.
- Converts prediction probabilities into risk classifications.

### 2. Prediction Logging
- Records incoming prediction requests and model outputs.
- Stores timestamps and relevant input features.
- Provides data for subsequent monitoring and retraining.

### 3. Drift Detection
- Uses Evidently to monitor changes in incoming feature distributions.
- Calculates the percentage of features showing drift.
- Generates drift reports to identify potential changes in production data.

### 4. Model Performance Monitoring
- Tracks metrics such as ROC-AUC and Recall.
- Evaluates model performance using production outcomes when available.
- Helps identify potential concept drift and model degradation.

### 5. Automated Retraining
- Combines historical training data with newly collected production data.
- Trains a candidate model when monitoring conditions trigger retraining.
- Compares the candidate against the current production model.
- Promotes the candidate only when it satisfies the evaluation criteria.

### 6. Model Versioning and Experiment Tracking
- Maintains versioned model artifacts.
- Uses MLflow to track experiments, parameters, metrics, and artifacts.
- Keeps track of retraining runs and model evaluation results.

### 7. Monitoring Dashboard
Built using Streamlit to display:
- Data drift reports.
- Model performance metrics.
- Prediction statistics.
- Model versions.
- Retraining history.

### 8. Frontend
A React-based interface that allows users to:
- Enter loan details.
- Generate credit risk predictions.
- View prediction probabilities and risk classifications.
- Trigger monitoring and retraining workflows.

## Technology Stack

| Component | Technology |
|---|---|
| Backend API | FastAPI |
| Machine Learning | Scikit-learn |
| Drift Monitoring | Evidently |
| Experiment Tracking | MLflow |
| Monitoring Dashboard | Streamlit |
| Frontend | React, Tailwind CSS |
| Automation | Python |
| CI/CD | GitHub Actions |
| Containerization | Docker |

## Project Structure

```text
ml-drift-system/
│
├── api/                  # FastAPI prediction service
├── monitoring/           # Drift and performance monitoring
├── retraining/           # Retraining and evaluation pipeline
├── dashboard/            # Streamlit monitoring dashboard
├── frontend/             # React frontend
├── models/               # Versioned model artifacts
├── logs/                 # Prediction logs
├── run_system.py         # Monitoring/retraining orchestrator
├── requirements.txt
└── .github/
    └── workflows/        # GitHub Actions workflows
```

## Running Locally

**1. Start the prediction API**

```bash
uvicorn api.main:app --reload
```

API documentation: http://127.0.0.1:8000/docs

**2. Start MLflow**

```bash
mlflow ui
```

MLflow UI: http://127.0.0.1:5000

**3. Start the monitoring dashboard**

```bash
streamlit run dashboard/app.py
```

Dashboard: http://localhost:8501

**4. Start the frontend**

```bash
cd frontend
npm install
npm run dev
```

Frontend: http://localhost:5173

**5. Run monitoring and retraining**

```bash
python run_system.py
```

## Metrics

The system tracks:

- Feature-level data drift.
- Percentage of drifted features.
- ROC-AUC and Recall.
- Prediction distribution.
- Model version and retraining history.

## Future Improvements

- Deployment on AWS or GCP.
- Kubernetes-based orchestration.
- Integration with a feature store.
- Automated Slack and email alerts.
- A/B testing for model versions.
- Real-time monitoring and model serving.

## About

DriftForge AI was built to explore the practical aspects of deploying and maintaining machine learning systems beyond initial model training.

The project brings together model serving, monitoring, experiment tracking, automated retraining, and frontend integration in a single system.
