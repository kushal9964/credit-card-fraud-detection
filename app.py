"""Streamlit dashboard for Credit Card Fraud Detection (Random Forest & XGBoost)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import FraudPredictor

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="🛡️", layout="wide")
st.title("Credit Card Fraud Detection (Random Forest & XGBoost)")

ARTIFACTS_DIR = Path("artifacts")
REPORTS_DIR = Path("reports")


@st.cache_resource
def load_predictor(model_path: str) -> FraudPredictor:
    return FraudPredictor(model_path)


def render_predict_section() -> None:
    st.header("Live Fraud Prediction")
    available = sorted(ARTIFACTS_DIR.glob("*.joblib"))
    if not available:
        st.warning("No trained models found in `artifacts/`. Run `python train.py` first.")
        return

    col_model, col_thr = st.columns([1, 1])
    with col_model:
        model_choice = st.selectbox(
            "Select Model",
            options=[p.name for p in available],
            index=0,
        )
    predictor = load_predictor(str(ARTIFACTS_DIR / model_choice))
    with col_thr:
        custom_thr = st.slider(
            "Decision Threshold",
            min_value=0.01,
            max_value=0.99,
            value=float(round(predictor.threshold, 3)),
            step=0.01,
        )

    mode = st.radio("Input Mode", ["Upload Batch CSV", "Single Transaction JSON"], horizontal=True)
    if mode == "Upload Batch CSV":
        uploaded = st.file_uploader(
            "Upload transactions CSV (with Time, V1..V28, Amount)", type=["csv"]
        )
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            preds = predictor.predict_df(df, threshold=custom_thr)
            result = pd.concat([df.reset_index(drop=True), preds], axis=1)
            fraud_only = result[result["is_fraud"] == 1].sort_values(
                "fraud_probability", ascending=False
            )
            st.success(
                f"Scored {len(result):,} transactions — Flagged {len(fraud_only):,} as fraud."
            )
            if fraud_only.empty:
                st.info("No fraudulent transactions detected.")
            else:
                st.subheader("Flagged Fraud Confidence Breakdown")
                tier_counts = (
                    fraud_only["confidence_level"]
                    .value_counts()
                    .reindex(["High", "Medium", "Low"], fill_value=0)
                )
                c1, c2, c3 = st.columns(3)
                c1.metric("High Confidence", int(tier_counts["High"]))
                c2.metric("Medium Confidence", int(tier_counts["Medium"]))
                c3.metric("Low Confidence", int(tier_counts["Low"]))
                st.bar_chart(tier_counts, height=220)

                st.dataframe(
                    fraud_only,
                    use_container_width=True,
                    column_config={
                        "confidence": st.column_config.ProgressColumn(
                            "Confidence",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                        "fraud_probability": st.column_config.ProgressColumn(
                            "Fraud Probability",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.4f",
                        ),
                    },
                )
                st.download_button(
                    "Download Fraud Predictions CSV",
                    data=fraud_only.to_csv(index=False).encode("utf-8"),
                    file_name="fraud_predictions.csv",
                    mime="text/csv",
                )
    else:
        default_tx = {
            "Time": 406.0,
            **{f"V{i}": 0.0 for i in range(1, 29)},
            "Amount": 149.62,
        }
        raw_json = st.text_area(
            "Transaction JSON", value=json.dumps(default_tx, indent=2), height=240
        )
        if st.button("Predict Fraud Risk"):
            try:
                tx = json.loads(raw_json)
                res = predictor.predict_one(tx, threshold=custom_thr)
                if res["is_fraud"]:
                    st.error(f"FRAUD DETECTED ({res['confidence_level']} Confidence)")
                else:
                    st.success(f"LEGITIMATE ({res['confidence_level']} Confidence)")

                m1, m2, m3 = st.columns(3)
                m1.metric("Confidence", f"{res['confidence']:.2%}", delta=res["confidence_level"])
                m2.metric("Fraud Probability", f"{res['fraud_probability']:.4f}")
                m3.metric("Threshold", f"{res['threshold']:.4f}")

                st.caption("Confidence Level")
                st.progress(min(max(float(res["confidence"]), 0.0), 1.0))
                st.json(res)
            except Exception as exc:
                st.error(f"Invalid input: {exc}")


def render_metrics_section() -> None:
    st.header("Model Evaluation & Metrics")
    metrics_file = REPORTS_DIR / "metrics.json"
    if not metrics_file.exists():
        st.warning("No training report found yet. Run `python train.py` first.")
        return

    report = json.loads(metrics_file.read_text(encoding="utf-8"))
    st.subheader(f"Best Model: `{report['best_model']}` (selected by PR-AUC)")

    ds = report["dataset"]
    st.caption(
        f"Dataset splits — Train: {ds['train_rows']:,} ({ds['train_fraud']} fraud) | "
        f"Val: {ds['val_rows']:,} ({ds['val_fraud']} fraud) | "
        f"Test: {ds['test_rows']:,} ({ds['test_fraud']} fraud) | "
        f"Features: {ds['num_features']}"
    )

    cols = st.columns(len(report["models"]))
    for col, (name, m) in zip(cols, report["models"].items()):
        with col:
            st.markdown(f"### {name}")
            st.metric("PR-AUC (Avg Precision)", f"{m['pr_auc']:.4f}")
            st.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
            st.metric("F1 Score", f"{m['f1']:.4f}")
            st.write(
                f"**Precision:** {m['precision']:.4f} | "
                f"**Recall:** {m['recall']:.4f} | "
                f"**Threshold:** {m['threshold']:.4f}"
            )

    fig_dir = REPORTS_DIR / "figures"
    for fname, caption in [
        ("roc_pr_curves.png", "ROC and Precision-Recall Curves"),
        ("confusion_matrices.png", "Confusion Matrices on Held-Out Test Set"),
        ("feature_importance.png", "Top 15 Feature Importances"),
    ]:
        fpath = fig_dir / fname
        if fpath.exists():
            st.image(str(fpath), caption=caption, use_container_width=True)


render_predict_section()
st.divider()
render_metrics_section()
