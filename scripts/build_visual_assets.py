"""
Script to generate presentation-grade visual assets for the repository README and docs.
"""

from __future__ import annotations

import shutil
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
OUTPUTS_DIR = ROOT / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"

ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def draw_model_architecture():
    """Create a sleek visual diagram of the stacked BiLSTM architecture."""
    fig, ax = plt.subplots(figsize=(12, 10), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 11)
    ax.axis("off")

    # Dark modern canvas style
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    # Title
    ax.text(
        5.0, 10.4,
        "Bidirectional LSTM Deep Learning Architecture",
        fontsize=18, fontweight="bold", color="#f8fafc", ha="center"
    )
    ax.text(
        5.0, 9.9,
        "Daily Maharashtra Electricity Demand Forecasting  |  Input Lookback: 30 Days",
        fontsize=11, color="#94a3b8", ha="center"
    )

    layers = [
        {
            "name": "Input Layer",
            "desc": "Tensor Shape: (Batch Size, 30 Days, 21 Features)\nWeather (NASA) + Calendar + Demand Lags (1,3,7) & Rolling (7d)",
            "color": "#1e293b",
            "border": "#38bdf8",
            "y": 8.7,
            "h": 0.85
        },
        {
            "name": "Bidirectional LSTM Layer 1",
            "desc": "128 Units (Forward 64 + Backward 64) | return_sequences=True\nCaptures forward & reverse temporal dependencies across 30 days",
            "color": "#1e1e38",
            "border": "#818cf8",
            "y": 7.3,
            "h": 0.85
        },
        {
            "name": "Dropout Regularization (0.30)",
            "desc": "Prevents co-adaptation of features during heatwave peak variations",
            "color": "#2a1e35",
            "border": "#f472b6",
            "y": 6.0,
            "h": 0.65
        },
        {
            "name": "Bidirectional LSTM Layer 2",
            "desc": "64 Units (Forward 32 + Backward 32) | Collapses sequence into dense state\nEncodes high-level temporal dynamics into final representation vector",
            "color": "#1e1e38",
            "border": "#818cf8",
            "y": 4.8,
            "h": 0.85
        },
        {
            "name": "Dropout Regularization (0.30)",
            "desc": "Second dropout barrier for robust generalisation on unseen climate years",
            "color": "#2a1e35",
            "border": "#f472b6",
            "y": 3.6,
            "h": 0.65
        },
        {
            "name": "Dense Feature Extraction Layer",
            "desc": "32 Units | ReLU Activation | Learns non-linear feature combinations",
            "color": "#192e27",
            "border": "#34d399",
            "y": 2.4,
            "h": 0.75
        },
        {
            "name": "Output Layer & Inverse Transformation",
            "desc": "Dense(1, Linear) -> Scaled Demand in [0, 1] -> Inverse MinMaxScaler\nFinal Output: Next-Day Energy Demand (GWh)",
            "color": "#312015",
            "border": "#fb923c",
            "y": 1.1,
            "h": 0.85
        },
    ]

    for i, lyr in enumerate(layers):
        y = lyr["y"]
        h = lyr["h"]
        # Draw box
        rect = patches.FancyBboxPatch(
            (1.2, y - h/2), 7.6, h,
            boxstyle="round,pad=0.12,rounding_size=0.15",
            linewidth=2.2, edgecolor=lyr["border"], facecolor=lyr["color"]
        )
        ax.add_patch(rect)

        # Draw layer title and subtitle
        ax.text(
            1.5, y + h*0.16,
            lyr["name"],
            fontsize=12, fontweight="bold", color="#ffffff", va="center"
        )
        ax.text(
            1.5, y - h*0.22,
            lyr["desc"],
            fontsize=9.5, color="#cbd5e1", va="center"
        )

        # Draw connecting arrow to next layer
        if i < len(layers) - 1:
            next_y = layers[i+1]["y"]
            next_h = layers[i+1]["h"]
            arrow_start_y = y - h/2 - 0.02
            arrow_end_y = next_y + next_h/2 + 0.02
            ax.annotate(
                "",
                xy=(5.0, arrow_end_y),
                xytext=(5.0, arrow_start_y),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#38bdf8",
                    lw=2.0,
                    mutation_scale=15
                )
            )

    plt.tight_layout()
    out_path = ASSETS_DIR / "model_architecture.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[+] Saved model architecture diagram: {out_path}")


def draw_dashboard_showcase():
    """Generate a sleek dashboard preview card summarizing the 4 Streamlit pages."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=200)
    fig.patch.set_facecolor("#0b0f19")

    fig.suptitle(
        "Maharashtra Electricity Demand Forecasting - Streamlit Dashboard Showcase",
        fontsize=16, fontweight="bold", color="#f8fafc", y=0.98
    )

    pages = [
        {
            "title": "Tab 1: Project Overview (Home)",
            "subtitle": "Executive summary, data sources & key research highlights",
            "items": [
                "* Live status of NASA POWER & POSOCO grid pipelines",
                "* 12+ years of chronological time-series records",
                "* Focus on extreme heatwave spikes (IMD Tmax >= 40 deg C)",
                "* Highlights model architecture & El Nino comparison goals"
            ],
            "accent": "#38bdf8",
            "bg": "#111827"
        },
        {
            "title": "Tab 2: Demand Forecasting (Prediction)",
            "subtitle": "Interactive date filtering & next-day forecast vs actual",
            "items": [
                "* Date Range Picker (2024-07-13 to 2026-05-30 test set)",
                "* Interactive Actual vs BiLSTM Forecast Line Chart",
                "* Real-time Mean Absolute Error (MAE) computation",
                "* Detailed data table with residuals, Heatwave & El Nino flags"
            ],
            "accent": "#818cf8",
            "bg": "#111827"
        },
        {
            "title": "Tab 3: Climate Analytics (Analytics)",
            "subtitle": "El Nino vs Non-El Nino error comparison & diagnostics",
            "items": [
                "* Average demand comparison: 531.8 GWh vs 591.3 GWh",
                "* Multi-metric error bar chart: MAE, RMSE, MAPE comparison",
                "* R2 score evaluation: 0.64 (El Nino) vs 0.88 (Non-El Nino)",
                "* Integrated diagnostic plots: loss curve, actual vs pred, residuals"
            ],
            "accent": "#34d399",
            "bg": "#111827"
        },
        {
            "title": "Tab 4: Methodology & Guide (About)",
            "subtitle": "Technical documentation & design decisions",
            "items": [
                "* IMD Heatwave criteria & Magnus Relative Humidity derivation",
                "* Strict temporal splitting (70% train / 15% val / 15% test)",
                "* MinMaxScaler fitting rules (zero temporal leakage)",
                "* Post-hoc El Nino analysis rationale and grid operator insights"
            ],
            "accent": "#f59e0b",
            "bg": "#111827"
        }
    ]

    for ax, page in zip(axes.flat, pages):
        ax.set_facecolor(page["bg"])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # Top accent bar
        rect = patches.Rectangle((0, 9.6), 10, 0.4, facecolor=page["accent"])
        ax.add_patch(rect)

        # Title & Subtitle
        ax.text(0.5, 8.8, page["title"], fontsize=12.5, fontweight="bold", color="#ffffff")
        ax.text(0.5, 8.1, page["subtitle"], fontsize=10, fontstyle="italic", color="#94a3b8")

        # Bullet points
        y_pos = 6.8
        for item in page["items"]:
            ax.text(0.6, y_pos, item, fontsize=10.5, color="#e2e8f0")
            y_pos -= 1.3

        # Border
        border = patches.FancyBboxPatch(
            (0.1, 0.1), 9.8, 9.8,
            boxstyle="round,pad=0.1,rounding_size=0.1",
            linewidth=1.5, edgecolor="#334155", facecolor="none"
        )
        ax.add_patch(border)

    plt.subplots_adjust(top=0.91, bottom=0.04, left=0.04, right=0.96, hspace=0.25, wspace=0.18)
    out_path = ASSETS_DIR / "dashboard_showcase.png"
    plt.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close()
    print(f"[+] Saved dashboard showcase: {out_path}")


def copy_output_figures():
    """Copy key diagnostic and EDA figures into assets directory for README tracking."""
    # From outputs/
    for fname in ["prediction_vs_actual.png", "loss_curve.png", "residuals.png"]:
        src = OUTPUTS_DIR / fname
        if src.is_file():
            dest = ASSETS_DIR / fname
            shutil.copy2(src, dest)
            print(f"[+] Copied {fname} -> {dest}")

    # From outputs/graphs/
    for fname in [
        "heatwave_analysis.png",
        "demand_trend.png",
        "correlation_heatmap.png",
        "monthly_demand_boxplot.png",
        "demand_vs_temperature.png",
    ]:
        src = GRAPHS_DIR / fname
        if src.is_file():
            dest = ASSETS_DIR / fname
            shutil.copy2(src, dest)
            print(f"[+] Copied {fname} -> {dest}")


if __name__ == "__main__":
    print("=" * 60)
    print("GENERATING PRESENTATION ASSETS")
    print("=" * 60)
    draw_model_architecture()
    draw_dashboard_showcase()
    copy_output_figures()
    print("=" * 60)
    print("ALL ASSETS SUCCESSFULLY GENERATED IN assets/")
    print("=" * 60)
