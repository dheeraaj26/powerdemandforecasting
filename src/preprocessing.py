"""
Phase 2 — Data cleaning and preprocessing.

Loads NASA POWER weather and POSOCO Maharashtra demand, renames columns to
human-readable names, handles missing values, inner-joins on date, and saves
the merged dataset used by all downstream modules.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED_DIR,
    DROP_WEATHER_COLUMNS,
    FINAL_DATASET_PATH,
    MIN_ROWS_AFTER_FEATURES,
    TARGET_COLUMN,
    WEATHER_RENAME_MAP,
)
from src.utils import load_nasa_power_csv, load_posoco_power_csv

MIN_ACCEPTABLE_MERGED_ROWS = MIN_ROWS_AFTER_FEATURES


def compute_relative_humidity(temp_c: pd.Series, dewpoint_c: pd.Series) -> pd.Series:
    """
    Derive relative humidity (%) from temperature and dew point.

    NASA POWER does not ship humidity directly; dew point and air temperature
    are enough to estimate RH via the Magnus formula, which is standard in
    meteorological feature pipelines.
    """
    numerator = np.exp((17.625 * dewpoint_c) / (243.04 + dewpoint_c))
    denominator = np.exp((17.625 * temp_c) / (243.04 + temp_c))
    return (100.0 * numerator / denominator).clip(0, 100)


def clean_weather_columns(weather: pd.DataFrame) -> pd.DataFrame:
    """Drop redundant wind components and apply readable column names."""
    df = weather.copy()
    drop_cols = [col for col in DROP_WEATHER_COLUMNS if col in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    rename_cols = {k: v for k, v in WEATHER_RENAME_MAP.items() if k in df.columns}
    df = df.rename(columns=rename_cols)
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing weather values with time-aware interpolation.

    Short gaps in satellite reanalysis are common; linear interpolation along
    the date index preserves temporal continuity better than row-wise mean fill.
    Rows with missing target demand are dropped because the label is required.
    """
    result = df.sort_values("date").copy()
    weather_cols = [
        col
        for col in result.columns
        if col not in {"date", TARGET_COLUMN}
    ]

    for col in weather_cols:
        result[col] = pd.to_numeric(result[col], errors="coerce")

    result[weather_cols] = result[weather_cols].interpolate(method="linear", limit_direction="both")
    result = result.dropna(subset=[TARGET_COLUMN])

    remaining_na = result[weather_cols].isna().sum().sum()
    if remaining_na:
        raise ValueError(
            f"{remaining_na} missing weather value(s) remain after interpolation. "
            "Inspect raw NASA POWER export for extended outages."
        )

    return result.reset_index(drop=True)


def merge_weather_and_power(weather: pd.DataFrame, power: pd.DataFrame) -> pd.DataFrame:
    """Inner-join weather and demand on calendar date."""
    if weather.empty:
        raise ValueError("Weather DataFrame is empty — cannot merge.")
    if power.empty:
        raise ValueError("Power demand DataFrame is empty — cannot merge.")

    merged = pd.merge(weather, power, on="date", how="inner")
    if merged.empty:
        raise ValueError(
            "Inner join produced zero rows. Weather and power date ranges do not overlap. "
            f"Weather: {weather['date'].min()} to {weather['date'].max()}. "
            f"Power: {power['date'].min()} to {power['date'].max()}."
        )

    return merged.sort_values("date").reset_index(drop=True)


def print_merge_summary(
    weather: pd.DataFrame,
    power: pd.DataFrame,
    merged: pd.DataFrame,
) -> None:
    """Print before/after row counts and date ranges for manual verification."""
    separator = "=" * 72
    print(separator)
    print("PHASE 2 — DATA PREPROCESSING SUMMARY")
    print(separator)

    print("\n[1] NASA POWER Weather (raw load)")
    print(f"    Rows        : {len(weather):,}")
    print(f"    Date range  : {weather['date'].min().date()} to {weather['date'].max().date()}")

    print("\n[2] POSOCO Maharashtra EnergyMet (raw load)")
    print(f"    Rows        : {len(power):,}")
    print(f"    Date range  : {power['date'].min().date()} to {power['date'].max().date()}")
    print(f"    Target col  : {TARGET_COLUMN} (GWh)")

    print("\n[3] After merge + cleaning")
    print(f"    Rows        : {len(merged):,}")
    print(f"    Date range  : {merged['date'].min().date()} to {merged['date'].max().date()}")
    print(f"    Columns     : {list(merged.columns)}")

    stats = merged[TARGET_COLUMN]
    print(f"\n[4] Target stats ({TARGET_COLUMN}, GWh)")
    print(f"    Min / Max   : {stats.min():.2f} / {stats.max():.2f}")
    print(f"    Mean / Std  : {stats.mean():.2f} / {stats.std():.2f}")

    print(separator)
    if len(merged) >= MIN_ACCEPTABLE_MERGED_ROWS:
        print(f"OK: {len(merged):,} rows — suitable for deep learning.")
    else:
        print(f"WARNING: Only {len(merged):,} rows (minimum {MIN_ACCEPTABLE_MERGED_ROWS:,}).")
    print(separator)


def run_preprocessing(
    weather_path: Path | str | None = None,
    power_path: Path | str | None = None,
    output_path: Path | str | None = None,
    project_root: Path | str | None = None,
) -> pd.DataFrame:
    """
    End-to-end preprocessing pipeline.

    Returns the cleaned merged DataFrame and writes final_dataset.csv.
    """
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_path = Path(output_path) if output_path else FINAL_DATASET_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    weather_raw = load_nasa_power_csv(file_path=weather_path, project_root=root)
    power = load_posoco_power_csv(file_path=power_path, project_root=root)

    weather = clean_weather_columns(weather_raw)
    merged = merge_weather_and_power(weather, power)

    merged["Humidity"] = compute_relative_humidity(
        merged["Avg_Temperature"],
        merged["Dew_Point"],
    )

    merged = handle_missing_values(merged)
    print_merge_summary(weather_raw, power, merged)

    merged.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path.resolve()}")
    print(f"Shape : {merged.shape[0]:,} rows x {merged.shape[1]} columns")

    if len(merged) < MIN_ACCEPTABLE_MERGED_ROWS:
        raise RuntimeError(
            f"Merged dataset has {len(merged)} rows, below minimum "
            f"{MIN_ACCEPTABLE_MERGED_ROWS}. Aborting."
        )

    return merged


def main() -> None:
    """CLI entry point."""
    try:
        run_preprocessing()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\nPREPROCESSING FAILED: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
