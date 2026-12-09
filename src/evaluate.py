"""Evaluation metrics and diagnostic plotting for fraud detection models."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5
) -> dict[str, float | list[list[int]]]:
    """Compute imbalanced-classification metrics at a given threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }


def save_comparison_plots(
    results: dict[str, dict],
    y_test: np.ndarray,
    feature_names: list[str],
    output_dir: str | Path,
) -> None:
    """Save ROC, Precision-Recall, Confusion Matrix, and Feature Importance plots."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for name, info in results.items():
        y_proba = info["y_test_proba"]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {info['metrics']['roc_auc']:.4f})")

        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        axes[1].plot(rec, prec, label=f"{name} (AP = {info['metrics']['pr_auc']:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    baseline = float(np.mean(y_test))
    axes[1].axhline(baseline, color="k", linestyle="--", alpha=0.5, label=f"Baseline ({baseline:.4f})")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 4.5))
    if len(results) == 1:
        axes = [axes]

    for ax, (name, info) in zip(axes, results.items()):
        cm = np.array(info["metrics"]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name}\n(thr={info['metrics']['threshold']:.3f})")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Legit", "Fraud"])
        ax.set_yticklabels(["Legit", "Fraud"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(results), figsize=(6.5 * len(results), 5.5))
    if len(results) == 1:
        axes = [axes]

    for ax, (name, info) in zip(axes, results.items()):
        importances = np.asarray(info["model"].feature_importances_)
        top_idx = np.argsort(importances)[-15:]
        ax.barh([feature_names[i] for i in top_idx], importances[top_idx], color="#2b6cb0")
        ax.set_title(f"{name} - Top 15 Features")
        ax.set_xlabel("Importance")
        ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close(fig)
