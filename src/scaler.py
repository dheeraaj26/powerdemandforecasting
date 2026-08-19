"""
Phase 5 — Feature scaling with MinMaxScaler.

Neural networks train more stably when inputs sit in a bounded range (typically
[0, 1]). We fit the scaler ONLY on training data to avoid data leakage from
future validation/test rows into the scaling parameters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import FEATURE_COLUMNS_PATH, METADATA_COLUMNS, SCALER_PATH, TARGET_COLUMN


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Return model input columns — every numeric column except the target.

    Keeping this in one function ensures train, evaluate, and predict all use
    the identical feature set.
    """
    excluded = METADATA_COLUMNS | {TARGET_COLUMN}
    feature_cols = [
        col
        for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not feature_cols:
        raise ValueError("No numeric feature columns found for scaling.")
    return feature_cols


def fit_scalers(
    train_features: pd.DataFrame,
    train_target: pd.Series,
) -> dict[str, Any]:
    """
    Fit separate MinMaxScalers for features (X) and target (y).

    The target scaler lets us train on normalised demand and inverse-transform
    predictions back to GWh for reporting and the Streamlit dashboard.
    """
    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    feature_scaler.fit(train_features.values)
    target_scaler.fit(train_target.values.reshape(-1, 1))

    return {"feature_scaler": feature_scaler, "target_scaler": target_scaler}


def transform_features(scaler_bundle: dict[str, Any], features: pd.DataFrame) -> np.ndarray:
    """Scale feature matrix using a fitted feature scaler."""
    return scaler_bundle["feature_scaler"].transform(features.values)


def transform_target(scaler_bundle: dict[str, Any], target: pd.Series | np.ndarray) -> np.ndarray:
    """Scale target vector to (n, 1)."""
    values = np.asarray(target).reshape(-1, 1)
    return scaler_bundle["target_scaler"].transform(values)


def inverse_transform_target(scaler_bundle: dict[str, Any], scaled_target: np.ndarray) -> np.ndarray:
    """Convert scaled model outputs back to GWh."""
    reshaped = np.asarray(scaled_target).reshape(-1, 1)
    return scaler_bundle["target_scaler"].inverse_transform(reshaped).ravel()


def save_scaler_bundle(
    scaler_bundle: dict[str, Any],
    feature_columns: list[str],
    scaler_path: Path | None = None,
    feature_columns_path: Path | None = None,
) -> None:
    """Persist scalers and feature column order for inference."""
    scaler_out = scaler_path or SCALER_PATH
    columns_out = feature_columns_path or FEATURE_COLUMNS_PATH
    scaler_out.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(scaler_bundle, scaler_out)
    joblib.dump(feature_columns, columns_out)


def load_scaler_bundle(
    scaler_path: Path | None = None,
    feature_columns_path: Path | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Load persisted scalers and feature columns."""
    scaler_in = scaler_path or SCALER_PATH
    columns_in = feature_columns_path or FEATURE_COLUMNS_PATH

    if not scaler_in.is_file():
        raise FileNotFoundError(f"Scaler not found: {scaler_in.resolve()}. Train the model first.")
    if not columns_in.is_file():
        raise FileNotFoundError(
            f"Feature column list not found: {columns_in.resolve()}. Train the model first."
        )

    scaler_bundle = joblib.load(scaler_in)
    feature_columns = joblib.load(columns_in)
    return scaler_bundle, feature_columns
