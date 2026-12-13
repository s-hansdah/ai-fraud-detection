# AI-Based Financial Fraud Detection: Model Comparison
Compares Logistic Regression, Random Forest, XGBoost, and a combined soft-voting ensemble (LR + RF + XGBoost, weights 1:1:2).

## Dataset
Input data must contain the same feature columns used for training (without `Class`).

## Install
`pip install -r requirements.txt`

## Train and compare
`python fraud_detection.py train --data creditcard_2023.csv`

The code uses stratified 70% train / 15% validation / 15% test splits. It addresses imbalance with class weights and XGBoost `scale_pos_weight`. Each model's classification threshold is selected on validation data by F1, then all models are evaluated on the same untouched test set. Results are ranked by PR-AUC and saved to `artifacts/model_comparison.csv`; model bundles and `metrics.json` are also saved.

## Predict
`python fraud_detection.py predict --model artifacts/combined_soft_voting.joblib --data creditcard_unseen.csv --output predictions.csv`
