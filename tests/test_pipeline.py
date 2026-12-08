"""Unit and integration tests for the fraud detection pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import RAW_FEATURE_COLUMNS, load_and_prepare_data
from src.predict import FraudPredictor
from train import train_and_evaluate


def _make_synthetic_csv(path: Path, n_rows: int = 200, n_fraud: int = 20) -> None:
    rng = np.random.default_rng(42)
    data = {col: rng.normal(0, 1, size=n_rows) for col in RAW_FEATURE_COLUMNS}
    data["Time"] = np.linspace(0, 86400, n_rows)
    data["Amount"] = np.abs(rng.normal(50, 30, size=n_rows))
    y = np.zeros(n_rows, dtype=int)
    y[:n_fraud] = 1
    # Make fraud rows separable on V14 and V17
    data["V14"][:n_fraud] -= 4.0
    data["V17"][:n_fraud] -= 4.0
    data["Class"] = y
    pd.DataFrame(data).to_csv(path, index=False)


def test_load_and_prepare_data_splits_and_scales(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic.csv"
    _make_synthetic_csv(csv_path)

    splits = load_and_prepare_data(csv_path, test_size=0.2, val_size=0.1, random_state=42)
    assert splits.X_train.shape[1] == 33
    assert splits.X_val.shape[1] == 33
    assert splits.X_test.shape[1] == 33
    assert splits.y_train.sum() > 0
    assert splits.y_val.sum() > 0
    assert splits.y_test.sum() > 0


def test_end_to_end_train_and_predict(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic.csv"
    _make_synthetic_csv(csv_path, n_rows=240, n_fraud=24)

    artifacts_dir = tmp_path / "artifacts"
    reports_dir = tmp_path / "reports"
    report = train_and_evaluate(
        csv_path=csv_path,
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        random_state=42,
    )

    assert report["best_model"] in {"random_forest", "xgboost"}
    assert (artifacts_dir / "best_model.joblib").exists()
    assert (reports_dir / "metrics.json").exists()
    assert (reports_dir / "figures" / "roc_pr_curves.png").exists()

    predictor = FraudPredictor(artifacts_dir / "best_model.joblib")
    sample = {col: 0.0 for col in RAW_FEATURE_COLUMNS}
    sample["Time"] = 1200.0
    sample["Amount"] = 75.0
    pred = predictor.predict_one(sample)
    assert 0.0 <= pred["fraud_probability"] <= 1.0
    assert isinstance(pred["is_fraud"], bool)
    assert 0.0 <= pred["confidence"] <= 1.0
    assert pred["confidence_level"] in {"High", "Medium", "Low"}
