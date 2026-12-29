# FraudShield AI

## Project Overview

FraudShield AI is a financial fraud detection system
that combines rule-based risk assessment, customer
behavior analysis and machine learning to identify
potentially suspicious financial transactions.

## Objectives

- Detect suspicious financial transactions.
- Analyze customer spending behavior.
- Identify statistical anomalies.
- Compare machine learning models.
- Generate automated risk assessment reports.
- Visualize transaction risk through a dashboard.

## Technologies

- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Streamlit

## Machine Learning Models

- Isolation Forest
- Random Forest

Random Forest was selected based on its higher
validation F1 score.

## Dataset

5,000 synthetic financial transactions,
including approximately 2% fraudulent transactions.

## Final Test Results

| Metric | Random Forest |
|---|---:|
| Accuracy | 96.60% |
| Precision | 29.41% |
| Recall | 50.00% |
| F1 Score | 37.04% |

## Key Features

- Transaction risk scoring
- Customer behavior analysis
- Anomaly detection
- Feature engineering
- Model optimization
- Model comparison
- Transaction prediction
- Interactive dashboard
- Automated reports
- Basic model verification tests

## Project Structure

- data: Transaction datasets
- src: Python source code
- models: Trained machine learning models
- reports: Analysis results and visualizations
- dashboard: Streamlit application
- tests: Model verification

## Limitations

The model is trained on synthetic data.
Its predictions are not proof of actual fraud.
Class imbalance makes accuracy alone misleading.
Further validation on real financial data is needed
before production deployment.

## Author

Aissatou Maimouna Diop

Computer Science Student
Canadian University Dubai

## Project Status

Version 1.0 - Educational prototype

