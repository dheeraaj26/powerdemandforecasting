"""
Phase 6 — Sequence generation for BiLSTM.

Converts tabular daily rows into 3-D tensors: each sample is a 30-day window of
scaled features, and the label is the next day's scaled demand.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from src.config import LOOKBACK_DAYS, TARGET_COLUMN


def create_sequences(
    features: np.ndarray,
    target: np.ndarray,
    lookback: int = LOOKBACK_DAYS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (X, y) sequence pairs from aligned feature and target arrays.

    Example with lookback=30:
        X[i] = features[i : i+30]   shape (30, n_features)
        y[i] = target[i+30]         scalar next-day demand

    Time order is preserved — never shuffle before splitting.
    """
    if len(features) != len(target):
        raise ValueError("Features and target must have the same number of rows.")
    if len(features) <= lookback:
        raise ValueError(
            f"Need more than {lookback} rows to create sequences; got {len(features)}."
        )

    x_sequences: list[np.ndarray] = []
    y_sequences: list[float] = []

    for idx in range(lookback, len(features)):
        x_sequences.append(features[idx - lookback : idx])
        y_sequences.append(float(target[idx]))

    return np.array(x_sequences, dtype=np.float32), np.array(y_sequences, dtype=np.float32)


def time_series_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split DataFrame chronologically into train / validation / test.

    Random shuffling would leak future demand into training — unacceptable for
    time-series forecasting.
    """
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1.0")

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Split produced empty partition (train={len(train_df)}, "
            f"val={len(val_df)}, test={len(test_df)}). Need more data."
        )

    return train_df, val_df, test_df
