"""Model builders and threshold tuning for Random Forest and XGBoost."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier


def build_random_forest(random_state: int = 42, n_jobs: int = -1) -> RandomForestClassifier:
    """Create a class-balanced Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=n_jobs,
        random_state=random_state,
    )


def build_xgboost(
    y_train: np.ndarray, random_state: int = 42, n_jobs: int = -1
) -> XGBClassifier:
    """Create an XGBoost classifier tuned for imbalanced fraud detection."""
    neg_count = int(np.sum(y_train == 0))
    pos_count = max(int(np.sum(y_train == 1)), 1)
    scale_pos_weight = neg_count / pos_count

    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=n_jobs,
        random_state=random_state,
    )


def find_optimal_threshold(
    y_true: np.ndarray, y_proba: np.ndarray, beta: float = 1.0
) -> float:
    """Select probability threshold maximizing F-beta score on validation data."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    if len(thresholds) == 0:
        return 0.5

    p = precisions[:-1]
    r = recalls[:-1]
    beta_sq = beta**2
    denom = beta_sq * p + r
    f_scores = np.where(denom > 0, (1.0 + beta_sq) * p * r / denom, 0.0)
    best_idx = int(np.argmax(f_scores))
    return float(thresholds[best_idx])
