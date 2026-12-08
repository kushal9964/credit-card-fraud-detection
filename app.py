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


def render_metrics_tab() -> None:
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


def render_predict_tab() -> None:
    available = sorted(ARTIFACTS_DIR.glob("*.joblib"))
    if not available:
        st.warning("No trained models found in `artifacts/`. Run `python train.py` first.")
        return

    model_choice = st.selectbox(
        "Select Model",
        options=[p.name for p in available],
        index=0,
    )
    predictor = load_predictor(str(ARTIFACTS_DIR / model_choice))
    custom_thr = st.slider(
        "Decision Threshold",
        min_value=0.01,
        max_value=0.99,
        value=float(round(predictor.threshold, 3)),
        step=0.01,
    )

    mode = st.radio("Input Mode", ["Upload Batch CSV", "Single Transaction JSON"], horizontal=True)
    if mode == "Upload Batch CSV":
        uploaded = st.file_uploader("Upload transactions CSV (with Time, V1..V28, Amount)", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            preds = predictor.predict_df(df, threshold=custom_thr)
            result = pd.concat([df.reset_index(drop=True), preds], axis=1)
            fraud_count = int(result["is_fraud"].sum())
            st.success(f"Scored {len(result):,} transactions — Flagged {fraud_count:,} as fraud.")
            st.dataframe(result.sort_values("fraud_probability", ascending=False).head(100))
            st.download_button(
                "Download Predictions CSV",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="fraud_predictions.csv",
                mime="text/csv",
            )
    else:
        default_tx = {
            "Time": 406.0,
            **{f"V{i}": 0.0 for i in range(1, 29)},
            "Amount": 149.62,
        }
        raw_json = st.text_area("Transaction JSON", value=json.dumps(default_tx, indent=2), height=260)
        if st.button("Predict Fraud Risk"):
            try:
                tx = json.loads(raw_json)
                res = predictor.predict_one(tx, threshold=custom_thr)
                if res["is_fraud"]:
                    st.error(
                        f"FRAUD DETECTED — Confidence: {res['confidence_level']} "
                        f"({res['confidence']:.2%}) | Fraud Prob: {res['fraud_probability']:.4f}"
                    )
                else:
                    st.success(
                        f"LEGITIMATE — Confidence: {res['confidence_level']} "
                        f"({res['confidence']:.2%}) | Fraud Prob: {res['fraud_probability']:.4f}"
                    )
                st.json(res)
            except Exception as exc:
                st.error(f"Invalid input: {exc}")


tab_eval, tab_pred = st.tabs(["Model Evaluation", "Live Scoring"])
with tab_eval:
    render_metrics_tab()
with tab_pred:
    render_predict_tab()
