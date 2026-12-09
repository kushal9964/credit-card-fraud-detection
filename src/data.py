"""Data loading, feature engineering, and leakage-free splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

RAW_FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET_COLUMN = "Class"


@dataclass
class DatasetSplits:
    """Container for preprocessed train, validation, and test splits."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    scaler: RobustScaler


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical time and log-scaled amount features without mutating input."""
    out = df.copy()
    hour = (out["Time"] / 3600.0) % 24.0
    out["HourSin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["HourCos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["LogAmount"] = np.log1p(np.clip(out["Amount"], a_min=0.0, a_max=None))
    return out


def load_and_prepare_data(
    csv_path: str | Path,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    drop_duplicates: bool = True,
) -> DatasetSplits:
    """Load creditcard.csv, engineer features, split stratified, and scale."""
    df = pd.read_csv(csv_path)

    required = set(RAW_FEATURE_COLUMNS) | {TARGET_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)

    df = engineer_features(df)
    feature_names = [col for col in df.columns if col != TARGET_COLUMN]

    X = df[feature_names].to_numpy(dtype=np.float32)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=relative_val_size,
        stratify=y_train_val,
        random_state=random_state,
    )

    scaler = RobustScaler()
    scale_cols = [
        feature_names.index("Time"),
        feature_names.index("Amount"),
        feature_names.index("LogAmount"),
    ]
    X_train[:, scale_cols] = scaler.fit_transform(X_train[:, scale_cols])
    X_val[:, scale_cols] = scaler.transform(X_val[:, scale_cols])
    X_test[:, scale_cols] = scaler.transform(X_test[:, scale_cols])

    return DatasetSplits(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        scaler=scaler,
    )


def transform_features(
    df: pd.DataFrame, scaler: RobustScaler, feature_names: list[str]
) -> np.ndarray:
    """Apply the same feature engineering and fitted scaler for inference."""
    engineered = engineer_features(df)
    missing = [col for col in feature_names if col not in engineered.columns]
    if missing:
        raise ValueError(f"Missing features for inference: {missing}")

    X = engineered[feature_names].to_numpy(dtype=np.float32)
    scale_cols = [
        feature_names.index("Time"),
        feature_names.index("Amount"),
        feature_names.index("LogAmount"),
    ]
    X[:, scale_cols] = scaler.transform(X[:, scale_cols])
    return X
