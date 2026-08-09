"""
Phase 4 — Exploratory Data Analysis (EDA).

Generates publication-quality plots and a text report from the engineered
dataset so we understand demand patterns, heatwave effects, and feature
relationships before training the BiLSTM.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    ENGINEERED_DATASET_PATH,
    FINAL_DATASET_PATH,
    GRAPHS_DIR,
    REPORTS_DIR,
    TARGET_COLUMN,
)

sns.set_theme(style="whitegrid", palette="muted")


def load_eda_dataset(path: Path | None = None) -> pd.DataFrame:
    """Prefer engineered data; fall back to final merged dataset."""
    engineered = path or ENGINEERED_DATASET_PATH
    if engineered.is_file():
        return pd.read_csv(engineered, parse_dates=["date"])

    if FINAL_DATASET_PATH.is_file():
        print("Engineered dataset not found — using final_dataset.csv for EDA.")
        return pd.read_csv(FINAL_DATASET_PATH, parse_dates=["date"])

    raise FileNotFoundError(
        "No processed dataset found. Run preprocessing and feature engineering first."
    )


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path) -> Path:
    """Save Pearson correlation heatmap for numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(14, 10))
    corr = numeric_df.corr(numeric_only=True)
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.5, annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    path = output_dir / "correlation_heatmap.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_temperature_trend(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot daily max temperature over time."""
    plt.figure(figsize=(14, 5))
    plt.plot(df["date"], df["Max_Temperature"], linewidth=0.8, color="tomato")
    plt.title("Daily Maximum Temperature Trend — Maharashtra")
    plt.xlabel("Date")
    plt.ylabel("Max Temperature (C)")
    plt.tight_layout()
    path = output_dir / "temperature_trend.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_demand_trend(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot daily electricity demand over time."""
    plt.figure(figsize=(14, 5))
    plt.plot(df["date"], df[TARGET_COLUMN], linewidth=0.8, color="steelblue")
    plt.title("Daily Electricity Demand Trend — Maharashtra")
    plt.xlabel("Date")
    plt.ylabel("Energy Demand (GWh)")
    plt.tight_layout()
    path = output_dir / "demand_trend.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_monthly_demand(df: pd.DataFrame, output_dir: Path) -> Path:
    """Boxplot of demand grouped by calendar month."""
    plot_df = df.copy()
    plot_df["Month"] = plot_df["date"].dt.month
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=plot_df, x="Month", y=TARGET_COLUMN)
    plt.title("Monthly Electricity Demand Distribution")
    plt.xlabel("Month")
    plt.ylabel("Energy Demand (GWh)")
    plt.tight_layout()
    path = output_dir / "monthly_demand_boxplot.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_demand_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """Histogram + KDE of daily demand."""
    plt.figure(figsize=(10, 6))
    sns.histplot(df[TARGET_COLUMN], kde=True, bins=40, color="steelblue")
    plt.title("Daily Electricity Demand Distribution")
    plt.xlabel("Energy Demand (GWh)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    path = output_dir / "demand_distribution.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_demand_vs_temperature(df: pd.DataFrame, output_dir: Path) -> Path:
    """Scatterplot of demand vs max temperature."""
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x="Max_Temperature", y=TARGET_COLUMN, alpha=0.35, s=20)
    plt.title("Electricity Demand vs Maximum Temperature")
    plt.xlabel("Max Temperature (C)")
    plt.ylabel("Energy Demand (GWh)")
    plt.tight_layout()
    path = output_dir / "demand_vs_temperature.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_heatwave_analysis(df: pd.DataFrame, output_dir: Path) -> Path:
    """Compare average demand on heatwave vs non-heatwave days."""
    if "Heatwave" not in df.columns:
        df = df.copy()
        df["Heatwave"] = (df["Max_Temperature"] >= 40).astype(int)

    summary = df.groupby("Heatwave")[TARGET_COLUMN].mean().reset_index()
    summary["Heatwave"] = summary["Heatwave"].map({0: "Normal", 1: "Heatwave"})

    plt.figure(figsize=(8, 6))
    sns.barplot(data=summary, x="Heatwave", y=TARGET_COLUMN, palette="OrRd")
    plt.title("Average Demand: Heatwave vs Normal Days")
    plt.ylabel("Average Energy Demand (GWh)")
    plt.tight_layout()
    path = output_dir / "heatwave_analysis.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def analyze_missing_values(df: pd.DataFrame, output_dir: Path) -> Path:
    """Bar chart of missing values per column."""
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    plt.figure(figsize=(10, max(4, len(missing) * 0.4)))
    if missing.empty:
        plt.text(0.5, 0.5, "No missing values detected", ha="center", va="center")
        plt.axis("off")
    else:
        sns.barplot(x=missing.values, y=missing.index, orient="h")
        plt.title("Missing Values by Column")
        plt.xlabel("Count")
    plt.tight_layout()
    path = output_dir / "missing_values.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def detect_outliers_iqr(series: pd.Series) -> pd.Series:
    """Return boolean mask for IQR outliers."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return (series < lower) | (series > upper)


def plot_outliers(df: pd.DataFrame, output_dir: Path) -> Path:
    """Boxplot of demand with IQR outlier annotation."""
    outlier_mask = detect_outliers_iqr(df[TARGET_COLUMN])
    plt.figure(figsize=(10, 6))
    sns.boxplot(y=df[TARGET_COLUMN], color="steelblue")
    plt.title(f"Demand Outliers (IQR flag count: {int(outlier_mask.sum())})")
    plt.ylabel("Energy Demand (GWh)")
    plt.tight_layout()
    path = output_dir / "demand_outliers.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def write_eda_report(df: pd.DataFrame, report_path: Path) -> None:
    """Save a plain-text EDA summary for the project report."""
    lines = [
        "EXPLORATORY DATA ANALYSIS REPORT",
        "=" * 40,
        f"Rows               : {len(df):,}",
        f"Date range         : {df['date'].min().date()} to {df['date'].max().date()}",
        f"Demand mean (GWh)  : {df[TARGET_COLUMN].mean():.2f}",
        f"Demand std  (GWh)  : {df[TARGET_COLUMN].std():.2f}",
        f"Demand min  (GWh)  : {df[TARGET_COLUMN].min():.2f}",
        f"Demand max  (GWh)  : {df[TARGET_COLUMN].max():.2f}",
        "",
        "Top correlations with Energy_Demand:",
    ]

    numeric_df = df.select_dtypes(include=[np.number])
    if TARGET_COLUMN in numeric_df.columns:
        corr = numeric_df.corr(numeric_only=True)[TARGET_COLUMN].drop(TARGET_COLUMN)
        for feature, value in corr.abs().sort_values(ascending=False).head(10).items():
            lines.append(f"  {feature:25s} : {corr[feature]:+.3f}")

    if "Heatwave" in df.columns:
        normal = df.loc[df["Heatwave"] == 0, TARGET_COLUMN].mean()
        heat = df.loc[df["Heatwave"] == 1, TARGET_COLUMN].mean()
        lines.extend(
            [
                "",
                f"Average demand (normal days)   : {normal:.2f} GWh",
                f"Average demand (heatwave days) : {heat:.2f} GWh",
            ]
        )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_eda(
    input_path: Path | str | None = None,
    graphs_dir: Path | str | None = None,
    reports_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Generate all EDA plots and report."""
    graphs = Path(graphs_dir) if graphs_dir else GRAPHS_DIR
    reports = Path(reports_dir) if reports_dir else REPORTS_DIR
    graphs.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    df = load_eda_dataset(Path(input_path) if input_path else None)

    plots = [
        plot_correlation_heatmap(df, graphs),
        plot_temperature_trend(df, graphs),
        plot_demand_trend(df, graphs),
        plot_monthly_demand(df, graphs),
        plot_demand_distribution(df, graphs),
        plot_demand_vs_temperature(df, graphs),
        plot_heatwave_analysis(df, graphs),
        analyze_missing_values(df, graphs),
        plot_outliers(df, graphs),
    ]

    report_path = reports / "eda_report.txt"
    write_eda_report(df, report_path)

    print("=" * 72)
    print("PHASE 4 — EDA COMPLETE")
    print("=" * 72)
    for plot in plots:
        print(f"Saved plot : {plot}")
    print(f"Saved report: {report_path.resolve()}")
    print("=" * 72)
    return df


def main() -> None:
    """CLI entry point."""
    try:
        run_eda()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nEDA FAILED: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
