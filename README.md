# Credit Card Fraud Detection (Random Forest & XGBoost)

End-to-end machine learning pipeline for detecting fraudulent credit card transactions on `creditcard.csv` using **Random Forest** and **XGBoost**, with leakage-free preprocessing, class-imbalance handling, validation threshold tuning, diagnostic plots, CLI inference, and an interactive Streamlit dashboard.

## Project Structure

- `src/data.py` — Deduplication, cyclical time (`HourSin`, `HourCos`) and `LogAmount` feature engineering, stratified train/val/test split, and `RobustScaler` fit strictly on training data.
- `src/models.py` — `RandomForestClassifier` (`class_weight="balanced_subsample"`), `XGBClassifier` (`scale_pos_weight`, `eval_metric="aucpr"`), and F1-optimal threshold tuning on the validation split.
- `src/evaluate.py` — Imbalanced classification metrics (PR-AUC, ROC-AUC, F1, Precision, Recall, Confusion Matrix) and plots saved to `reports/figures/`.
- `src/predict.py` — `FraudPredictor` class and CLI for single-JSON or batch-CSV scoring.
- `train.py` — End-to-end training & evaluation script.
- `app.py` — Streamlit dashboard for viewing evaluation metrics/plots and running live single or batch predictions.
- `tests/test_pipeline.py` — Pytest suite covering preprocessing, training, and inference.

## Quickstart

### 1. Train & Evaluate Models
```bash
python train.py
```
Outputs:
- Saved model bundles in `artifacts/` (`random_forest.joblib`, `xgboost.joblib`, `best_model.joblib`)
- Metrics report in `reports/metrics.json`
- Diagnostic plots in `reports/figures/` (`roc_pr_curves.png`, `confusion_matrices.png`, `feature_importance.png`)

### 2. Score Transactions (CLI)
Single transaction JSON:
```bash
python -m src.predict --json '{"Time": 406.0, "V1": -1.35, ..., "Amount": 149.62}'
```

Batch CSV:
```bash
python -m src.predict --input-csv transactions.csv --output-csv predictions.csv
```

### 3. Launch Streamlit Dashboard
```bash
streamlit run app.py
```

### 4. Run Tests
```bash
python -m pytest -v
```
