"""End-to-end training script for Random Forest and XGBoost fraud detectors."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import joblib

from src.data import load_and_prepare_data
from src.evaluate import compute_metrics, save_comparison_plots
from src.models import build_random_forest, build_xgboost, find_optimal_threshold


def train_and_evaluate(
    csv_path: str | Path = "creditcard.csv",
    artifacts_dir: str | Path = "artifacts",
    reports_dir: str | Path = "reports",
    random_state: int = 42,
) -> dict:
    """Train Random Forest & XGBoost, tune thresholds, evaluate, and save artifacts."""
    artifacts_path = Path(artifacts_dir)
    reports_path = Path(reports_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading and preparing data from {csv_path}...")
    splits = load_and_prepare_data(csv_path=csv_path, random_state=random_state)
    print(
        f"Train: {splits.X_train.shape} (fraud={int(splits.y_train.sum())}) | "
        f"Val: {splits.X_val.shape} (fraud={int(splits.y_val.sum())}) | "
        f"Test: {splits.X_test.shape} (fraud={int(splits.y_test.sum())})"
    )

    models = {
        "random_forest": build_random_forest(random_state=random_state),
        "xgboost": build_xgboost(splits.y_train, random_state=random_state),
    }

    results: dict[str, dict] = {}
    metrics_summary: dict[str, dict] = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        t0 = time.perf_counter()
        if name == "xgboost":
            model.fit(
                splits.X_train,
                splits.y_train,
                eval_set=[(splits.X_val, splits.y_val)],
                verbose=False,
            )
        else:
            model.fit(splits.X_train, splits.y_train)
        elapsed = time.perf_counter() - t0

        val_proba = model.predict_proba(splits.X_val)[:, 1]
        best_threshold = find_optimal_threshold(splits.y_val, val_proba, beta=1.0)

        test_proba = model.predict_proba(splits.X_test)[:, 1]
        test_metrics = compute_metrics(splits.y_test, test_proba, threshold=best_threshold)
        test_metrics["train_seconds"] = round(elapsed, 2)

        results[name] = {
            "model": model,
            "y_test_proba": test_proba,
            "metrics": test_metrics,
        }
        metrics_summary[name] = test_metrics

        joblib.dump(
            {
                "model": model,
                "scaler": splits.scaler,
                "feature_names": splits.feature_names,
                "threshold": best_threshold,
                "model_name": name,
            },
            artifacts_path / f"{name}.joblib",
        )
        print(
            f"{name} -> PR-AUC: {test_metrics['pr_auc']:.4f} | "
            f"ROC-AUC: {test_metrics['roc_auc']:.4f} | "
            f"F1: {test_metrics['f1']:.4f} | "
            f"Precision: {test_metrics['precision']:.4f} | "
            f"Recall: {test_metrics['recall']:.4f} | "
            f"Threshold: {best_threshold:.4f} ({elapsed:.1f}s)"
        )

    # Select best model by PR-AUC (primary metric for extreme class imbalance)
    best_name = max(metrics_summary, key=lambda k: metrics_summary[k]["pr_auc"])
    best_bundle = joblib.load(artifacts_path / f"{best_name}.joblib")
    joblib.dump(best_bundle, artifacts_path / "best_model.joblib")

    report = {
        "best_model": best_name,
        "dataset": {
            "train_rows": int(len(splits.y_train)),
            "train_fraud": int(splits.y_train.sum()),
            "val_rows": int(len(splits.y_val)),
            "val_fraud": int(splits.y_val.sum()),
            "test_rows": int(len(splits.y_test)),
            "test_fraud": int(splits.y_test.sum()),
            "num_features": len(splits.feature_names),
        },
        "models": metrics_summary,
    }
    (reports_path / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    save_comparison_plots(
        results=results,
        y_test=splits.y_test,
        feature_names=splits.feature_names,
        output_dir=reports_path / "figures",
    )
    print(f"\nBest model: {best_name} (saved to {artifacts_path / 'best_model.joblib'})")
    print(f"Metrics and plots saved to {reports_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Random Forest and XGBoost fraud detectors.")
    parser.add_argument("--data", default="creditcard.csv", help="Path to creditcard.csv")
    parser.add_argument("--artifacts", default="artifacts", help="Directory for saved models")
    parser.add_argument("--reports", default="reports", help="Directory for metrics and plots")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    train_and_evaluate(
        csv_path=args.data,
        artifacts_dir=args.artifacts,
        reports_dir=args.reports,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
