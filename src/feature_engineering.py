"""
Phase 3 — Feature engineering.

Transforms the merged daily dataset into model-ready features: calendar
signals, heat-stress indicators, demand lags, and rolling statistics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DROP_WEATHER_COLUMNS,
    EL_NINO_YEARS,
    ENGINEERED_DATASET_PATH,
    FINAL_DATASET_PATH,
    IMD_HEATWAVE_THRESHOLD_C,
    LAG_PERIODS,
    MIN_ROWS_AFTER_FEATURES,
    ROLLING_WINDOW,
    TARGET_COLUMN,
    WEATHER_RENAME_MAP,
)


def compute_heat_index_celsius(temp_c: pd.Series, dewpoint_c: pd.Series) -> pd.Series:
    """
    Approximate daily heat index (C) from air temperature and dew point.

    Steps:
    1. Convert dew point + temperature to relative humidity (Magnus).
    2. Apply the Rothfusz regression (defined for Fahrenheit).
    3. Convert the result back to Celsius.

    This replaces UTCI (unavailable in NASA POWER) as a heat-stress proxy for
    heatwave demand forecasting.
    """
    rh = (100.0 * np.exp((17.625 * dewpoint_c) / (243.04 + dewpoint_c))
          / np.exp((17.625 * temp_c) / (243.04 + temp_c))).clip(1, 100)

    temp_f = temp_c * 9.0 / 5.0 + 32.0
    hi = (
        -42.379
        + 2.04901523 * temp_f
        + 10.14333127 * rh
        - 0.22475541 * temp_f * rh
        - 6.83783e-3 * temp_f ** 2
        - 5.481717e-2 * rh ** 2
        + 1.22874e-3 * temp_f ** 2 * rh
        + 8.5282e-4 * temp_f * rh ** 2
        - 1.99e-6 * temp_f ** 2 * rh ** 2
    )

    # Rothfusz adjustments for low/high humidity extremes.
    low_rh = (rh < 13) & (temp_f >= 80) & (temp_f <= 112)
    hi = np.where(low_rh, hi - ((13 - rh) / 4) * np.sqrt((17 - np.abs(temp_f - 95)) / 17), hi)

    high_rh = (rh > 85) & (temp_f >= 80) & (temp_f <= 87)
    hi = np.where(high_rh, hi + ((rh - 85) / 10) * ((87 - temp_f) / 5), hi)

    return pd.Series((hi - 32.0) * 5.0 / 9.0, index=temp_c.index)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode seasonality and weekday effects explicitly for the BiLSTM."""
    result = df.copy()
    result["Year"] = result["date"].dt.year
    result["Month"] = result["date"].dt.month
    result["Day"] = result["date"].dt.day
    result["Weekday"] = result["date"].dt.dayofweek
    result["Quarter"] = result["date"].dt.quarter
    result["Weekend"] = (result["Weekday"] >= 5).astype(int)
    return result


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add temperature range, heat index, and IMD heatwave flag."""
    result = df.copy()
    result["Temperature_Range"] = result["Max_Temperature"] - result["Min_Temperature"]

    result["Heat_Index"] = compute_heat_index_celsius(
        result["Avg_Temperature"],
        result["Dew_Point"],
    )

    # IMD plains heatwave: daily maximum temperature >= 40 C.
    result["Heatwave"] = (result["Max_Temperature"] >= IMD_HEATWAVE_THRESHOLD_C).astype(int)
    return result


def add_demand_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lag and rolling statistics on Energy_Demand.

    Lags give the model direct memory of recent demand; rolling stats capture
    weekly level and volatility — both are strong predictors during heatwaves.
    """
    result = df.sort_values("date").copy()

    for lag in LAG_PERIODS:
        result[f"lag_{lag}"] = result[TARGET_COLUMN].shift(lag)

    result[f"rolling_mean_{ROLLING_WINDOW}"] = (
        result[TARGET_COLUMN].shift(1).rolling(window=ROLLING_WINDOW).mean()
    )
    result[f"rolling_std_{ROLLING_WINDOW}"] = (
        result[TARGET_COLUMN].shift(1).rolling(window=ROLLING_WINDOW).std()
    )

    return result


def print_feature_summary(before_rows: int, after_rows: int, df: pd.DataFrame) -> None:
    """Print row-count impact of lag/rolling NaN drops."""
    separator = "=" * 72
    print(separator)
    print("PHASE 3 — FEATURE ENGINEERING SUMMARY")
    print(separator)
    print(f"Rows before lag/rolling drop : {before_rows:,}")
    print(f"Rows after lag/rolling drop  : {after_rows:,}")
    print(f"Rows removed                 : {before_rows - after_rows:,}")
    print(f"Date range                   : {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Heatwave days                : {int(df['Heatwave'].sum()):,}")
    if "el_nino_flag" in df.columns:
        print(f"El Nino days                 : {int(df['el_nino_flag'].sum()):,}")
    print(f"Columns                      : {len(df.columns)}")
    print(separator)

    if after_rows < MIN_ROWS_AFTER_FEATURES:
        print(
            f"WARNING: Only {after_rows:,} rows remain (minimum {MIN_ROWS_AFTER_FEATURES:,}). "
            "Do not train until this is resolved."
        )
    else:
        print(f"OK: {after_rows:,} rows available for modelling.")
    print(separator)


def run_feature_engineering(
    input_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Load final_dataset.csv, engineer features, drop NaN rows, and save output.
    """
    in_path = Path(input_path) if input_path else FINAL_DATASET_PATH
    out_path = Path(output_path) if output_path else ENGINEERED_DATASET_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.is_file():
        raise FileNotFoundError(
            f"Input dataset not found: {in_path.resolve()}. Run preprocessing first."
        )

    df = pd.read_csv(in_path, parse_dates=["date"])
    if df.empty:
        raise ValueError(f"Input dataset is empty: {in_path.resolve()}")

    rename_cols = {k: v for k, v in WEATHER_RENAME_MAP.items() if k in df.columns}
    if rename_cols:
        df = df.rename(columns=rename_cols)
    drop_cols = [col for col in DROP_WEATHER_COLUMNS if col in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    df["year"] = df["date"].dt.year
    df["el_nino_flag"] = df["year"].isin(EL_NINO_YEARS).astype(int)

    before_rows = len(df)
    df = add_calendar_features(df)
    df = add_weather_features(df)
    df = add_demand_history_features(df)

    df = df.dropna().reset_index(drop=True)
    after_rows = len(df)

    print_feature_summary(before_rows, after_rows, df)

    if after_rows < MIN_ROWS_AFTER_FEATURES:
        raise RuntimeError(
            f"Only {after_rows} rows after feature engineering "
            f"(minimum {MIN_ROWS_AFTER_FEATURES}). Aborting."
        )

    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path.resolve()}")
    print(f"Shape : {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def main() -> None:
    """CLI entry point."""
    try:
        run_feature_engineering()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\nFEATURE ENGINEERING FAILED: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
