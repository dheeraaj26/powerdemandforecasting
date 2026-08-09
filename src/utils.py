"""
Shared data-loading utilities for the Maharashtra power-demand forecasting pipeline.

NASA POWER and POSOCO exports use incompatible formats (metadata headers vs.
wide multi-state tables). Centralising loaders here keeps preprocessing focused
on merge logic rather than format quirks.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# NASA POWER marks unavailable or out-of-range values with this sentinel.
NASA_POWER_MISSING_VALUE = -999

# POSOCO column names in the Robbie Andrew compiled dataset.
POSOCO_DATE_COLUMN = "yyyymmdd"
POSOCO_MAHARASHTRA_DEMAND_COLUMN = "Maharashtra: EnergyMet"
TARGET_DEMAND_COLUMN = "Energy_Demand"

# Canonical weather columns retained after loading NASA POWER data.
WEATHER_COLUMNS = [
    "date",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "T2MDEW",
    "U10M",
    "V10M",
    "WS10M",
    "ALLSKY_SFC_SW_DWN",
    "CLOUD_AMT",
]


def detect_nasa_power_header_row(file_path: Path | str) -> int:
    """
    Locate the row index (0-based) where NASA POWER daily CSV headers begin.

    NASA POWER prepends metadata blocks (-BEGIN HEADER- … -END HEADER-) before
    the real column names. Hard-coding skiprows breaks when NASA changes header
    length, so we scan the file for the line that starts with YEAR,MO,DY.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Weather file not found: {path.resolve()}")

    with path.open(encoding="utf-8", errors="replace") as handle:
        for row_index, line in enumerate(handle):
            stripped = line.strip()
            if stripped.startswith("YEAR,MO,DY") or stripped.startswith("YEAR, MO, DY"):
                return row_index

    raise ValueError(
        f"Could not find NASA POWER header row (YEAR,MO,DY) in {path.resolve()}. "
        "Verify the file is a NASA POWER daily CSV export."
    )


def load_nasa_power_csv(
    file_path: Path | str | None = None,
    project_root: Path | str | None = None,
) -> pd.DataFrame:
    """
    Load a NASA POWER daily weather CSV into a analysis-ready DataFrame.

    Combines YEAR/MO/DY into a single date column and replaces NASA's -999
    missing sentinel with NaN so downstream merges and feature engineering do
    not treat invalid readings as real temperatures.
    """
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    path = Path(file_path) if file_path else root / "data" / "raw" / "weather.csv"

    header_row = detect_nasa_power_header_row(path)
    df = pd.read_csv(path, skiprows=header_row)

    required_cols = {"YEAR", "MO", "DY"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"NASA POWER CSV at {path.resolve()} is missing columns {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )

    if df.empty:
        raise ValueError(f"NASA POWER CSV at {path.resolve()} contains no data rows.")

    df["date"] = pd.to_datetime(
        {"year": df["YEAR"], "month": df["MO"], "day": df["DY"]},
        errors="coerce",
    )
    invalid_dates = df["date"].isna().sum()
    if invalid_dates:
        raise ValueError(
            f"NASA POWER CSV has {invalid_dates} row(s) with unparseable YEAR/MO/DY values."
        )

    df = df.replace(NASA_POWER_MISSING_VALUE, pd.NA)

    keep_cols = [col for col in WEATHER_COLUMNS if col in df.columns]
    missing_weather = set(WEATHER_COLUMNS) - set(keep_cols)
    if missing_weather:
        raise ValueError(
            f"NASA POWER CSV is missing expected weather columns: {sorted(missing_weather)}"
        )

    return df[keep_cols].sort_values("date").reset_index(drop=True)


def load_posoco_power_csv(
    file_path: Path | str | None = None,
    project_root: Path | str | None = None,
) -> pd.DataFrame:
    """
    Load POSOCO/Grid-India daily energy data and extract Maharashtra demand only.

    The compiled POSOCO file lists every Indian state/region across hundreds of
    columns. We keep only the date and Maharashtra daily energy met (GWh) so the
    merge stays lean and the target variable matches the project brief.
    """
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    path = Path(file_path) if file_path else root / "data" / "raw" / "power.csv"

    if not path.is_file():
        raise FileNotFoundError(f"Power demand file not found: {path.resolve()}")

    try:
        df = pd.read_csv(
            path,
            usecols=[POSOCO_DATE_COLUMN, POSOCO_MAHARASHTRA_DEMAND_COLUMN],
        )
    except ValueError as exc:
        raise ValueError(
            f"POSOCO CSV at {path.resolve()} does not contain expected columns "
            f"'{POSOCO_DATE_COLUMN}' and '{POSOCO_MAHARASHTRA_DEMAND_COLUMN}'. "
            "Verify the file matches the Robbie Andrew POSOCO compilation."
        ) from exc

    if df.empty:
        raise ValueError(f"POSOCO CSV at {path.resolve()} contains no data rows.")

    df["date"] = pd.to_datetime(df[POSOCO_DATE_COLUMN].astype(str), format="%Y%m%d", errors="coerce")
    df[TARGET_DEMAND_COLUMN] = pd.to_numeric(
        df[POSOCO_MAHARASHTRA_DEMAND_COLUMN],
        errors="coerce",
    )

    result = df[["date", TARGET_DEMAND_COLUMN]].dropna(subset=["date", TARGET_DEMAND_COLUMN])
    if result.empty:
        raise ValueError(
            f"No valid Maharashtra demand rows found in {path.resolve()}. "
            "Check that 'Maharashtra: EnergyMet' contains numeric GWh values."
        )

    return result.sort_values("date").reset_index(drop=True)
