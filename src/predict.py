"""Inference utilities and CLI for credit card fraud prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data import transform_features


def _confidence_level(confidence: float) -> str:
    """Map predicted-class probability to a human-readable confidence tier."""
    if confidence >= 0.90:
        return "High"
    if confidence >= 0.70:
        return "Medium"
    return "Low"


class FraudPredictor:
    """Wrapper around a saved model bundle for single or batch fraud scoring."""

    def __init__(self, bundle_path: str | Path = "artifacts/best_model.joblib") -> None:
        bundle = joblib.load(bundle_path)
        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.feature_names: list[str] = bundle["feature_names"]
        self.threshold: float = float(bundle["threshold"])
        self.model_name: str = bundle.get("model_name", "unknown")

    def predict_df(
        self, df: pd.DataFrame, threshold: float | None = None
    ) -> pd.DataFrame:
        """Return fraud probability and binary prediction for each row in df."""
        thr = self.threshold if threshold is None else float(threshold)
        X = transform_features(df, scaler=self.scaler, feature_names=self.feature_names)
        proba = self.model.predict_proba(X)[:, 1]
        is_fraud = (proba >= thr).astype(int)
        confidence = np.where(is_fraud == 1, proba, 1.0 - proba)
        confidence_level = [_confidence_level(float(c)) for c in confidence]
        out = pd.DataFrame(
            {
                "fraud_probability": proba,
                "is_fraud": is_fraud,
                "confidence": confidence,
                "confidence_level": confidence_level,
                "threshold": thr,
                "model": self.model_name,
            }
        )
        return out

    def predict_one(
        self, transaction: dict[str, Any], threshold: float | None = None
    ) -> dict[str, Any]:
        """Score a single transaction dictionary."""
        df = pd.DataFrame([transaction])
        res = self.predict_df(df, threshold=threshold).iloc[0]
        return {
            "fraud_probability": float(res["fraud_probability"]),
            "is_fraud": bool(res["is_fraud"]),
            "confidence": float(res["confidence"]),
            "confidence_level": str(res["confidence_level"]),
            "threshold": float(res["threshold"]),
            "model": str(res["model"]),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score transactions for credit card fraud.")
    parser.add_argument("--model", default="artifacts/best_model.joblib", help="Path to joblib bundle")
    parser.add_argument("--input-csv", help="Path to CSV of transactions to score")
    parser.add_argument("--output-csv", help="Where to save batch predictions")
    parser.add_argument("--json", help="Single transaction JSON string")
    parser.add_argument("--threshold", type=float, default=None, help="Optional custom threshold")
    args = parser.parse_args()

    predictor = FraudPredictor(args.model)

    if args.json:
        tx = json.loads(args.json)
        result = predictor.predict_one(tx, threshold=args.threshold)
        print(json.dumps(result, indent=2))
        return

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        preds = predictor.predict_df(df, threshold=args.threshold)
        combined = pd.concat([df.reset_index(drop=True), preds], axis=1)
        if args.output_csv:
            combined.to_csv(args.output_csv, index=False)
            print(f"Saved {len(combined)} predictions to {args.output_csv}")
        else:
            print(
                combined[
                    ["fraud_probability", "is_fraud", "confidence", "confidence_level"]
                ]
                .head(20)
                .to_string(index=False)
            )
        return

    parser.error("Provide either --json or --input-csv.")


if __name__ == "__main__":
    main()
