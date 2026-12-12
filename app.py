"""
Presentation-grade Streamlit dashboard for Maharashtra power-demand forecasting.
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    EL_NINO_COMPARISON_PATH,
    ENGINEERED_DATASET_PATH,
    IMD_HEATWAVE_THRESHOLD_C,
    LOOKBACK_DAYS,
    MODEL_PATH,
    PROJECT_ROOT,
    TEST_PREDICTIONS_PATH,
    TRAINING_HISTORY_PATH,
)

PROJECT_TITLE = "Maharashtra Electricity Demand Forecasting"
PROJECT_SUBTITLE = "Bidirectional LSTM deep learning dashboard for daily grid dispatch & heatwave resilience"

COLOR_ACTUAL = "#2563EB"
COLOR_PREDICTED = "#F97316"
COLOR_HEATWAVE = "#DC2626"
COLOR_EL_NINO = "#7C3AED"
COLOR_NON_EL_NINO = "#059669"
COLOR_SLATE = "#475569"


def inject_custom_styles(dark_mode: bool = False) -> None:
    """Apply cohesive Light/Dark editorial styling, spacing, and card polish."""
    if dark_mode:
        bg_app = "#0B1120"
        bg_surface = "#111827"
        bg_subtle = "#1E293B"
        border_color = "#334155"
        text_primary = "#F8FAFC"
        text_secondary = "#CBD5E1"
        text_muted = "#94A3B8"
        header_bg = "rgba(11, 17, 32, 0.92)"
        hero_bg = "linear-gradient(135deg, #020617 0%, #1E293B 52%, #1D4ED8 100%)"
        card_shadow = "0 4px 12px rgba(2, 6, 23, 0.45)"
        img_bg = "#FFFFFF"
        img_pad = "0.5rem"
    else:
        bg_app = "#F8FAFC"
        bg_surface = "#FFFFFF"
        bg_subtle = "#F8FAFC"
        border_color = "#E2E8F0"
        text_primary = "#0F172A"
        text_secondary = "#475569"
        text_muted = "#64748B"
        header_bg = "rgba(248, 250, 252, 0.9)"
        hero_bg = "linear-gradient(135deg, #0F172A 0%, #1E3A8A 62%, #2563EB 100%)"
        card_shadow = "0 1px 2px rgba(15, 23, 42, 0.04)"
        img_bg = "transparent"
        img_pad = "0"

    segmented_control_styles = ""
    if dark_mode:
        segmented_control_styles = """
        .st-key-forecast_window button,
        .st-key-ui_theme button {
            background-color: #1E293B !important;
            border-color: #475569 !important;
            color: #F8FAFC !important;
        }
        .st-key-forecast_window button *,
        .st-key-ui_theme button * {
            color: #F8FAFC !important;
        }
        .st-key-forecast_window button[aria-pressed="true"],
        .st-key-forecast_window button[aria-checked="true"],
        .st-key-forecast_window button[aria-selected="true"],
        .st-key-ui_theme button[aria-pressed="true"],
        .st-key-ui_theme button[aria-checked="true"],
        .st-key-ui_theme button[aria-selected="true"] {
            background-color: #2563EB !important;
            border-color: #2563EB !important;
            color: #FFFFFF !important;
        }
        .st-key-forecast_window button[aria-pressed="true"] *,
        .st-key-forecast_window button[aria-checked="true"] *,
        .st-key-forecast_window button[aria-selected="true"] *,
        .st-key-ui_theme button[aria-pressed="true"] *,
        .st-key-ui_theme button[aria-checked="true"] *,
        .st-key-ui_theme button[aria-selected="true"] * {
            color: #FFFFFF !important;
        }
        """

    st.markdown(
        f"""
        <style>
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {{
            background-color: {bg_app};
            color: {text_primary};
        }}
        .stMainBlockContainer,
        .block-container {{
            padding-top: 4.5rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }}
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        header[data-testid="stHeader"] {{
            background: {header_bg};
            backdrop-filter: blur(8px);
            color: {text_primary};
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] span {{
            color: {text_primary};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {bg_surface};
            border-right: 1px solid {border_color};
            color: {text_primary};
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] li {{
            color: {text_primary};
        }}
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3,
        [data-testid="stMain"] h4,
        [data-testid="stMain"] label,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] li {{
            color: {text_primary};
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {bg_surface};
            border-color: {border_color};
        }}
        div[data-testid="stMetric"] {{
            background-color: {bg_surface};
            border: 1px solid {border_color};
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            box-shadow: {card_shadow};
        }}
        div[data-testid="stMetricLabel"] p {{
            font-size: 0.82rem;
            font-weight: 600;
            color: {text_secondary} !important;
            letter-spacing: 0.01em;
        }}
        div[data-testid="stMetricValue"] {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {text_primary} !important;
        }}
        div[data-testid="stMetricDelta"] {{
            color: {text_secondary};
        }}
        .hero-card {{
            background: {hero_bg};
            color: #FFFFFF;
            padding: 1.55rem 1.85rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            border: 1px solid rgba(148, 163, 184, 0.22);
            box-shadow: 0 10px 24px -12px rgba(30, 58, 138, 0.45);
        }}
        .hero-kicker {{
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: #93C5FD;
            margin-bottom: 0.35rem;
        }}
        .hero-title {{
            font-size: 1.85rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 0.45rem 0;
            color: #FFFFFF !important;
        }}
        .hero-subtitle {{
            font-size: 0.98rem;
            color: #E2E8F0 !important;
            margin: 0 0 0.9rem 0;
            line-height: 1.45;
        }}
        .badge-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }}
        .badge-pill {{
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #F8FAFC !important;
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
        }}
        .insight-card {{
            background: {bg_surface};
            border: 1px solid {border_color};
            border-left: 4px solid #2563EB;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.8rem;
            box-shadow: {card_shadow};
        }}
        .insight-card.amber {{ border-left-color: #D97706; }}
        .insight-card.violet {{ border-left-color: #7C3AED; }}
        .insight-card.emerald {{ border-left-color: #059669; }}
        .insight-title {{
            font-size: 0.92rem;
            font-weight: 700;
            color: {text_primary} !important;
            margin-bottom: 0.25rem;
        }}
        .insight-body {{
            font-size: 0.86rem;
            color: {text_secondary} !important;
            line-height: 1.45;
            margin: 0;
        }}
        .sidebar-brand {{
            background: {bg_subtle};
            border: 1px solid {border_color};
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 1rem;
        }}
        .sidebar-brand-title {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {text_primary} !important;
            margin: 0 0 0.2rem 0;
        }}
        .sidebar-brand-sub {{
            font-size: 0.78rem;
            color: {text_muted} !important;
            margin: 0;
        }}
        .section-caption {{
            font-size: 0.88rem;
            color: {text_muted} !important;
            margin-top: -0.35rem;
            margin-bottom: 0.75rem;
        }}
        div[data-testid="stImage"] {{
            background: {img_bg};
            padding: {img_pad};
            border-radius: 10px;
        }}
        button[data-baseweb="tab"] {{
            color: {text_secondary};
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: #3B82F6;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {{
            background-color: {bg_subtle};
            color: {text_primary};
            border-color: {border_color};
        }}
        div[data-testid="stDownloadButton"] button {{
            background-color: {bg_surface};
            color: {text_primary};
            border-color: {border_color};
        }}
        {segmented_control_styles}
        code {{
            background-color: {bg_subtle};
            color: {text_primary};
            padding: 0.1rem 0.35rem;
            border-radius: 4px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_altair(chart: alt.Chart, dark_mode: bool = False) -> None:
    """Render an Altair chart with theme-matched axis, grid, and legend colors."""
    label_color = "#CBD5E1" if dark_mode else "#334155"
    title_color = "#F1F5F9" if dark_mode else "#0F172A"
    grid_color = "#1E293B" if dark_mode else "#E2E8F0"
    axis_line = "#334155" if dark_mode else "#CBD5E1"

    themed = (
        chart.configure(background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=label_color,
            titleColor=title_color,
            gridColor=grid_color,
            domainColor=axis_line,
            tickColor=axis_line,
        )
        .configure_legend(
            labelColor=label_color,
            titleColor=title_color,
        )
    )
    st.altair_chart(themed, theme=None, width="stretch")


def render_hero(kicker: str, title: str, subtitle: str, badges: list[str]) -> None:
    """Render a consistent top hero banner."""
    badge_html = "".join(f'<span class="badge-pill">{b}</span>' for b in badges)
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-kicker">{kicker}</div>
            <div class="hero-title">{title}</div>
            <p class="hero-subtitle">{subtitle}</p>
            <div class="badge-row">{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _file_revision(path: Path) -> int:
    """Return a file version for cache keys, or zero when it does not exist."""
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


@st.cache_data(show_spinner=False)
def load_predictions(file_revision: int) -> pd.DataFrame | None:
    """Load saved test predictions, keyed by their file modification time."""
    if not TEST_PREDICTIONS_PATH.is_file():
        return None
    df = pd.read_csv(TEST_PREDICTIONS_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["abs_error"] = (df["actual_demand"] - df["predicted_demand"]).abs()
    df["pct_error"] = (df["abs_error"] / df["actual_demand"].clip(lower=1e-6)) * 100.0
    df["Regime"] = np.where(df["Heatwave"] == 1, "Heatwave (≥40°C)", "Normal (<40°C)")
    df["Climate"] = np.where(df["el_nino_flag"] == 1, "El Niño", "Non-El Niño")
    return df


@st.cache_data(show_spinner=False)
def load_el_nino_comparison(file_revision: int) -> dict | None:
    """Load El Niño metrics, keyed by the file modification time."""
    if not EL_NINO_COMPARISON_PATH.is_file():
        return None
    with EL_NINO_COMPARISON_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def load_engineered_dataset(file_revision: int) -> pd.DataFrame | None:
    """Load the historical dataset, keyed by the file modification time."""
    if not ENGINEERED_DATASET_PATH.is_file():
        return None
    df = pd.read_csv(ENGINEERED_DATASET_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["rolling_30"] = df["Energy_Demand"].rolling(30, min_periods=1).mean()
    df["Regime"] = np.where(df["Heatwave"] == 1, "Heatwave (≥40°C)", "Normal (<40°C)")
    return df


@st.cache_data(show_spinner=False)
def load_training_history(file_revision: int) -> pd.DataFrame | None:
    """Load training history, keyed by the file modification time."""
    if not TRAINING_HISTORY_PATH.is_file():
        return None
    df = pd.read_csv(TRAINING_HISTORY_PATH)
    df["epoch"] = np.arange(1, len(df) + 1)
    return df


def compute_slice_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE, R2, and summary stats for a prediction slice."""
    actual = df["actual_demand"].to_numpy(dtype=float)
    predicted = df["predicted_demand"].to_numpy(dtype=float)

    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mape = float(np.mean(np.abs((actual - predicted) / np.clip(actual, 1e-6, None))) * 100.0)
    ss_res = float(np.sum((actual - predicted) ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 and len(actual) > 1 else float("nan")

    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
        "avg_actual": float(np.mean(actual)),
        "avg_predicted": float(np.mean(predicted)),
        "peak_actual": float(np.max(actual)),
    }


def build_forecast_chart(
    df: pd.DataFrame,
    show_heatwaves: bool = True,
    show_rolling: bool = False,
    height: int = 380,
) -> alt.Chart:
    """Build an interactive Altair forecast vs actual chart with optional overlays."""
    plot_cols = ["date", "actual_demand", "predicted_demand"]
    rename_map = {
        "actual_demand": "Actual Demand",
        "predicted_demand": "Predicted Demand",
    }
    if show_rolling and "rolling_mean_7" in df.columns:
        plot_cols.append("rolling_mean_7")
        rename_map["rolling_mean_7"] = "7-Day Rolling Mean"

    long_df = (
        df[plot_cols]
        .rename(columns=rename_map)
        .melt("date", var_name="Series", value_name="Demand (GWh)")
    )

    domain = ["Actual Demand", "Predicted Demand"]
    palette = [COLOR_ACTUAL, COLOR_PREDICTED]
    if show_rolling and "7-Day Rolling Mean" in rename_map.values():
        domain.append("7-Day Rolling Mean")
        palette.append("#94A3B8")

    base = alt.Chart(long_df).encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("Demand (GWh):Q", title="Electricity Demand (GWh)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "Series:N",
            scale=alt.Scale(domain=domain, range=palette),
            legend=alt.Legend(orient="top", title=None),
        ),
        strokeDash=alt.condition(
            alt.datum.Series == "Predicted Demand",
            alt.value([5, 3]),
            alt.value([1, 0]),
        ),
    )

    lines = base.mark_line(strokeWidth=2.1)

    hover = alt.selection_point(
        fields=["date"],
        nearest=True,
        on="pointerover",
        empty=False,
    )

    tooltip_cols = [
        alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
        alt.Tooltip("actual_demand:Q", title="Actual (GWh)", format=".2f"),
        alt.Tooltip("predicted_demand:Q", title="Predicted (GWh)", format=".2f"),
        alt.Tooltip("residual:Q", title="Residual (GWh)", format="+.2f"),
        alt.Tooltip("Max_Temperature:Q", title="Max Temp (°C)", format=".1f"),
        alt.Tooltip("Regime:N", title="Heatwave Status"),
        alt.Tooltip("Climate:N", title="Climate Period"),
    ]

    selectors = (
        alt.Chart(df)
        .mark_rule(color="#94A3B8", strokeDash=[3, 3])
        .encode(
            x="date:T",
            opacity=alt.condition(hover, alt.value(0.8), alt.value(0)),
            tooltip=tooltip_cols,
        )
        .add_params(hover)
    )

    layers: list[alt.Chart] = [lines, selectors]

    if show_heatwaves and (df["Heatwave"] == 1).any():
        hw_df = df[df["Heatwave"] == 1]
        hw_points = (
            alt.Chart(hw_df)
            .mark_point(
                shape="diamond",
                size=75,
                filled=True,
                color=COLOR_HEATWAVE,
                opacity=0.88,
            )
            .encode(
                x="date:T",
                y="actual_demand:Q",
                tooltip=tooltip_cols,
            )
        )
        layers.append(hw_points)

    return alt.layer(*layers).properties(height=height).interactive()


def render_overview(
    predictions: pd.DataFrame | None,
    engineered: pd.DataFrame | None,
    comparison: dict | None,
    dark_mode: bool = False,
) -> None:
    """Render the executive overview page."""
    render_hero(
        kicker="Maharashtra State Grid · Dispatch Intelligence",
        title=PROJECT_TITLE,
        subtitle=(
            "End-to-end Bidirectional LSTM pipeline integrating NASA POWER meteorology with "
            "POSOCO grid demand records to anticipate next-day load and extreme heatwave surges."
        ),
        badges=[
            "Stacked BiLSTM",
            f"{LOOKBACK_DAYS}-Day Lookback",
            "21 Engineered Features",
            "Zero Future-Leakage Split",
        ],
    )

    if predictions is not None:
        metrics = compute_slice_metrics(predictions)
        start_str = predictions["date"].min().strftime("%Y-%m-%d")
        end_str = predictions["date"].max().strftime("%Y-%m-%d")
        test_days = len(predictions)
    else:
        metrics = None
        start_str, end_str, test_days = "N/A", "N/A", 0

    if engineered is not None:
        normal_avg = float(engineered.loc[engineered["Heatwave"] == 0, "Energy_Demand"].mean())
        hw_avg = float(engineered.loc[engineered["Heatwave"] == 1, "Energy_Demand"].mean())
        hw_delta = hw_avg - normal_avg
        hw_pct = (hw_delta / normal_avg) * 100.0
        total_obs = len(engineered)
        hist_span = f"{engineered['date'].min().year}–{engineered['date'].max().year}"
    else:
        hw_delta, hw_pct, total_obs, hist_span = 0.0, 0.0, 0, "N/A"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "Test MAPE",
            f"{metrics['mape']:.2f}%" if metrics else "N/A",
            delta=f"MAE {metrics['mae']:.2f} GWh" if metrics else None,
            delta_color="off",
            border=True,
        )
    with c2:
        st.metric(
            "Test R² Score",
            f"{metrics['r2']:.4f}" if metrics else "N/A",
            delta=f"RMSE {metrics['rmse']:.2f} GWh" if metrics else None,
            delta_color="off",
            border=True,
        )
    with c3:
        st.metric(
            "Heatwave Demand Surge",
            f"+{hw_delta:.2f} GWh" if engineered is not None else "N/A",
            delta=f"+{hw_pct:.1f}% when Tmax ≥ {IMD_HEATWAVE_THRESHOLD_C:.0f}°C"
            if engineered is not None
            else None,
            delta_color="inverse",
            border=True,
        )
    with c4:
        st.metric(
            "Historical Observations",
            f"{total_obs:,}" if engineered is not None else "N/A",
            delta=f"{hist_span} · {test_days} test days" if metrics else hist_span,
            delta_color="off",
            border=True,
        )

    left_col, right_col = st.columns([1.55, 1.0], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("Held-Out Test Forecast vs Actual")
            st.markdown(
                f'<p class="section-caption">Chronological test period ({start_str} to {end_str}) · '
                f'Red diamonds denote IMD heatwave days (Tmax ≥ {IMD_HEATWAVE_THRESHOLD_C:.0f}°C)</p>',
                unsafe_allow_html=True,
            )
            if predictions is not None:
                render_altair(
                    build_forecast_chart(predictions, show_heatwaves=True, height=340),
                    dark_mode,
                )
            else:
                st.warning("No saved predictions found. Run `python predict.py` first.")

    with right_col:
        st.subheader("Key Operational Findings")
        if engineered is not None:
            st.markdown(
                f"""
                <div class="insight-card amber">
                    <div class="insight-title">Heatwave Cooling Surge (+{hw_pct:.1f}%)</div>
                    <p class="insight-body">
                        Average demand rises from <b>{normal_avg:.2f} GWh</b> on normal days to
                        <b>{hw_avg:.2f} GWh</b> when daily maximum temperature reaches
                        ≥{IMD_HEATWAVE_THRESHOLD_C:.0f}°C.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if comparison is not None:
            el_n = comparison["El Nino years"]
            non_el = comparison["Non-El Nino years"]
            st.markdown(
                f"""
                <div class="insight-card violet">
                    <div class="insight-title">El Niño vs Non-El Niño Resilience</div>
                    <p class="insight-body">
                        MAPE stays low across both regimes (<b>{el_n['MAPE']:.2f}%</b> in 2024 El Niño vs
                        <b>{non_el['MAPE']:.2f}%</b> in 2025–2026 Non-El Niño), while R² reflects higher
                        climate volatility during El Niño (<b>{el_n['R2']:.2f}</b> vs <b>{non_el['R2']:.2f}</b>).
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(
            """
            <div class="insight-card emerald">
                <div class="insight-title">Strict Zero-Leakage Evaluation</div>
                <p class="insight-body">
                    70% / 11.6% / 18.4% chronological splits, train-isolated MinMaxScaler fitting, and
                    exclusion of post-hoc <code>el_nino_flag</code> labels from model input sequences.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if engineered is not None:
        with st.container(border=True):
            st.subheader("12+ Year Maharashtra Demand Trajectory")
            st.markdown(
                '<p class="section-caption">Daily consumption (light blue) with 30-day rolling mean '
                '(deep blue) and IMD heatwave events (red)</p>',
                unsafe_allow_html=True,
            )
            daily_line = (
                alt.Chart(engineered)
                .mark_line(color="#93C5FD", strokeWidth=1.0, opacity=0.75)
                .encode(
                    x=alt.X("date:T", title="Date"),
                    y=alt.Y("Energy_Demand:Q", title="Energy Demand (GWh)"),
                    tooltip=[
                        alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                        alt.Tooltip("Energy_Demand:Q", title="Demand (GWh)", format=".1f"),
                        alt.Tooltip("Max_Temperature:Q", title="Max Temp (°C)", format=".1f"),
                    ],
                )
            )
            trend_line = (
                alt.Chart(engineered)
                .mark_line(color="#60A5FA" if dark_mode else "#1E3A8A", strokeWidth=2.2)
                .encode(x="date:T", y="rolling_30:Q")
            )
            hw_dots = (
                alt.Chart(engineered[engineered["Heatwave"] == 1])
                .mark_circle(color=COLOR_HEATWAVE, size=24, opacity=0.65)
                .encode(
                    x="date:T",
                    y="Energy_Demand:Q",
                    tooltip=[
                        alt.Tooltip("date:T", title="Heatwave Date", format="%Y-%m-%d"),
                        alt.Tooltip("Energy_Demand:Q", title="Demand (GWh)", format=".1f"),
                        alt.Tooltip("Max_Temperature:Q", title="Max Temp (°C)", format=".1f"),
                    ],
                )
            )
            render_altair(
                alt.layer(daily_line, trend_line, hw_dots).properties(height=280).interactive(),
                dark_mode,
            )


def render_forecast_explorer(predictions: pd.DataFrame | None, dark_mode: bool = False) -> None:
    """Render the interactive Forecast Explorer page."""
    render_hero(
        kicker="Interactive Dispatch Inspection",
        title="Forecast Explorer",
        subtitle="Slice held-out test forecasts by date window, heatwave threshold, and climate regime.",
        badges=[f"Test Split: {len(predictions):,} Days", "Dynamic Error Metrics", "CSV Export"],
    )

    if predictions is None:
        st.warning("No saved predictions found. Run `python predict.py` first.")
        return

    min_date = predictions["date"].min().date()
    max_date = predictions["date"].max().date()

    with st.container(border=True):
        ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.1, 1.0])
        with ctrl1:
            preset = st.segmented_control(
                "Quick Window",
                ["Full Test", "El Niño (2024)", "Non-El Niño (2025–26)", "Last 90 Days", "Custom"],
                default="Full Test",
                key="forecast_window",
            )
        with ctrl2:
            regime_filter = st.selectbox(
                "Day Regime Filter",
                ["All Days", "Heatwave Days (≥40°C)", "Normal Days (<40°C)"],
            )
        with ctrl3:
            overlays = st.multiselect(
                "Chart Overlays",
                ["Heatwave Markers", "7-Day Rolling Mean"],
                default=["Heatwave Markers"],
            )

        if preset == "El Niño (2024)":
            el_dates = predictions.loc[predictions["el_nino_flag"] == 1, "date"]
            start_date = el_dates.min().date()
            end_date = el_dates.max().date()
        elif preset == "Non-El Niño (2025–26)":
            non_dates = predictions.loc[predictions["el_nino_flag"] == 0, "date"]
            start_date = non_dates.min().date()
            end_date = non_dates.max().date()
        elif preset == "Last 90 Days":
            end_date = max_date
            start_date = max(min_date, (pd.Timestamp(max_date) - pd.Timedelta(days=89)).date())
        elif preset == "Custom":
            dcol1, dcol2 = st.columns(2)
            with dcol1:
                start_date = st.date_input(
                    "Start date", value=min_date, min_value=min_date, max_value=max_date
                )
            with dcol2:
                end_date = st.date_input(
                    "End date", value=max_date, min_value=min_date, max_value=max_date
                )
        else:
            start_date, end_date = min_date, max_date

    if start_date > end_date:
        st.error("Start date must be on or before end date.")
        return

    filtered = predictions[
        (predictions["date"].dt.date >= start_date) & (predictions["date"].dt.date <= end_date)
    ].copy()

    if regime_filter == "Heatwave Days (≥40°C)":
        filtered = filtered[filtered["Heatwave"] == 1]
    elif regime_filter == "Normal Days (<40°C)":
        filtered = filtered[filtered["Heatwave"] == 0]

    if filtered.empty:
        st.info("No records match the selected date window and regime filter.")
        return

    m = compute_slice_metrics(filtered)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Selected Days", f"{len(filtered):,}", border=True)
    k2.metric("MAE", f"{m['mae']:.2f} GWh", border=True)
    k3.metric("RMSE", f"{m['rmse']:.2f} GWh", border=True)
    k4.metric("MAPE", f"{m['mape']:.2f}%", border=True)
    k5.metric("Avg Actual", f"{m['avg_actual']:.1f} GWh", delta=f"Pred {m['avg_predicted']:.1f} GWh", delta_color="off", border=True)

    with st.container(border=True):
        st.subheader("Daily Forecast vs Actual Trajectory")
        render_altair(
            build_forecast_chart(
                filtered,
                show_heatwaves="Heatwave Markers" in overlays,
                show_rolling="7-Day Rolling Mean" in overlays,
                height=390,
            ),
            dark_mode,
        )

    tab_res, tab_temp, tab_table = st.tabs(
        ["Daily Residuals", "Temperature Sensitivity", "Data Table & Export"]
    )

    with tab_res:
        res_df = filtered.copy()
        res_df["Direction"] = np.where(res_df["residual"] >= 0, "Under-predicted (+)", "Over-predicted (-)")
        res_chart = (
            alt.Chart(res_df)
            .mark_bar(opacity=0.85)
            .encode(
                x=alt.X("date:T", title="Date"),
                y=alt.Y("residual:Q", title="Residual: Actual - Predicted (GWh)"),
                color=alt.Color(
                    "Direction:N",
                    scale=alt.Scale(
                        domain=["Under-predicted (+)", "Over-predicted (-)"],
                        range=[COLOR_ACTUAL, COLOR_PREDICTED],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[
                    alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                    alt.Tooltip("residual:Q", title="Residual (GWh)", format="+.2f"),
                    alt.Tooltip("pct_error:Q", title="Abs Error (%)", format=".2f"),
                ],
            )
            .properties(height=280)
            .interactive()
        )
        zero_rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
            color="#E2E8F0" if dark_mode else "#0F172A", strokeDash=[4, 4]
        ).encode(y="y:Q")
        render_altair(alt.layer(res_chart, zero_rule), dark_mode)

    with tab_temp:
        scatter = (
            alt.Chart(filtered)
            .mark_circle(size=55, opacity=0.75)
            .encode(
                x=alt.X("Max_Temperature:Q", title="Max Daily Temperature (°C)"),
                y=alt.Y("actual_demand:Q", title="Actual Demand (GWh)", scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "Regime:N",
                    scale=alt.Scale(
                        domain=["Normal (<40°C)", "Heatwave (≥40°C)"],
                        range=[COLOR_ACTUAL, COLOR_HEATWAVE],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[
                    alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                    alt.Tooltip("Max_Temperature:Q", title="Max Temp (°C)", format=".1f"),
                    alt.Tooltip("actual_demand:Q", title="Actual (GWh)", format=".1f"),
                    alt.Tooltip("predicted_demand:Q", title="Predicted (GWh)", format=".1f"),
                ],
            )
            .properties(height=300)
            .interactive()
        )
        thresh_rule = (
            alt.Chart(pd.DataFrame({"x": [IMD_HEATWAVE_THRESHOLD_C]}))
            .mark_rule(color=COLOR_HEATWAVE, strokeDash=[5, 4], strokeWidth=1.8)
            .encode(x="x:Q")
        )
        render_altair(alt.layer(scatter, thresh_rule), dark_mode)

    with tab_table:
        display_df = filtered[
            [
                "date",
                "actual_demand",
                "predicted_demand",
                "residual",
                "pct_error",
                "Max_Temperature",
                "Regime",
                "Climate",
            ]
        ].rename(
            columns={
                "date": "Date",
                "actual_demand": "Actual (GWh)",
                "predicted_demand": "Predicted (GWh)",
                "residual": "Residual (GWh)",
                "pct_error": "Abs Error (%)",
                "Max_Temperature": "Max Temp (°C)",
                "Regime": "Heatwave Status",
                "Climate": "Climate Period",
            }
        )
        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Date": st.column_config.DateColumn(format="YYYY-MM-DD"),
                "Actual (GWh)": st.column_config.NumberColumn(format="%.2f"),
                "Predicted (GWh)": st.column_config.NumberColumn(format="%.2f"),
                "Residual (GWh)": st.column_config.NumberColumn(format="%+.2f"),
                "Abs Error (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Max Temp (°C)": st.column_config.NumberColumn(format="%.1f °C"),
            },
        )
        csv_bytes = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Predictions (CSV)",
            data=csv_bytes,
            file_name=f"maharashtra_forecasts_{start_date}_{end_date}.csv",
            mime="text/csv",
        )


def render_climate_analytics(
    comparison: dict | None,
    predictions: pd.DataFrame | None,
    engineered: pd.DataFrame | None,
    dark_mode: bool = False,
) -> None:
    """Render El Niño regime benchmarking and IMD heatwave sensitivity."""
    render_hero(
        kicker="Climate Regime & Extreme Weather Benchmarking",
        title="Climate & Heatwave Analytics",
        subtitle=(
            "Evaluating forecast robustness across El Niño anomalies (2024) and "
            "IMD heatwave conditions (Tmax ≥ 40°C)."
        ),
        badges=["El Niño vs Non-El Niño", "IMD 40°C Threshold", "Monthly Seasonality"],
    )

    if comparison is None:
        st.warning("Comparison file not found. Run `python predict.py` first.")
    else:
        el_nino = comparison["El Nino years"]
        non_el_nino = comparison["Non-El Nino years"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "El Niño Avg Demand",
            f"{el_nino['avg_demand']:.2f} GWh",
            delta=f"MAPE {el_nino['MAPE']:.2f}% · R² {el_nino['R2']:.3f}",
            delta_color="off",
            border=True,
        )
        c2.metric(
            "Non-El Niño Avg Demand",
            f"{non_el_nino['avg_demand']:.2f} GWh",
            delta=f"MAPE {non_el_nino['MAPE']:.2f}% · R² {non_el_nino['R2']:.3f}",
            delta_color="off",
            border=True,
        )
        c3.metric(
            "MAE Difference",
            f"{el_nino['MAE'] - non_el_nino['MAE']:+.2f} GWh",
            delta=f"{el_nino['MAE']:.2f} vs {non_el_nino['MAE']:.2f} GWh",
            delta_color="off",
            border=True,
        )
        c4.metric(
            "MAPE Difference",
            f"{el_nino['MAPE'] - non_el_nino['MAPE']:+.2f}%",
            delta=f"{el_nino['MAPE']:.2f}% vs {non_el_nino['MAPE']:.2f}%",
            delta_color="off",
            border=True,
        )

        ch1, ch2 = st.columns(2, gap="large")
        with ch1:
            with st.container(border=True):
                st.subheader("Absolute Error in GWh")
                err_df = pd.DataFrame(
                    [
                        {"Metric": "MAE", "Period": "El Niño (2024)", "Value": el_nino["MAE"]},
                        {"Metric": "MAE", "Period": "Non-El Niño (2025–26)", "Value": non_el_nino["MAE"]},
                        {"Metric": "RMSE", "Period": "El Niño (2024)", "Value": el_nino["RMSE"]},
                        {"Metric": "RMSE", "Period": "Non-El Niño (2025–26)", "Value": non_el_nino["RMSE"]},
                    ]
                )
                bar_gwh = (
                    alt.Chart(err_df)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                    .encode(
                        x=alt.X("Metric:N", title=None),
                        xOffset="Period:N",
                        y=alt.Y("Value:Q", title="Error (GWh)"),
                        color=alt.Color(
                            "Period:N",
                            scale=alt.Scale(
                                domain=["El Niño (2024)", "Non-El Niño (2025–26)"],
                                range=[COLOR_EL_NINO, COLOR_NON_EL_NINO],
                            ),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=["Metric", "Period", alt.Tooltip("Value:Q", format=".2f")],
                    )
                    .properties(height=270)
                )
                render_altair(bar_gwh, dark_mode)

        with ch2:
            with st.container(border=True):
                st.subheader("Percentage Error & Explained Variance")
                rel_df = pd.DataFrame(
                    [
                        {"Metric": "MAPE (%)", "Period": "El Niño (2024)", "Value": el_nino["MAPE"]},
                        {"Metric": "MAPE (%)", "Period": "Non-El Niño (2025–26)", "Value": non_el_nino["MAPE"]},
                        {"Metric": "R² × 100 (%)", "Period": "El Niño (2024)", "Value": el_nino["R2"] * 100.0},
                        {"Metric": "R² × 100 (%)", "Period": "Non-El Niño (2025–26)", "Value": non_el_nino["R2"] * 100.0},
                    ]
                )
                bar_rel = (
                    alt.Chart(rel_df)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                    .encode(
                        x=alt.X("Metric:N", title=None),
                        xOffset="Period:N",
                        y=alt.Y("Value:Q", title="Score / Percentage (%)"),
                        color=alt.Color(
                            "Period:N",
                            scale=alt.Scale(
                                domain=["El Niño (2024)", "Non-El Niño (2025–26)"],
                                range=[COLOR_EL_NINO, COLOR_NON_EL_NINO],
                            ),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=["Metric", "Period", alt.Tooltip("Value:Q", format=".2f")],
                    )
                    .properties(height=270)
                )
                render_altair(bar_rel, dark_mode)

    if engineered is not None:
        st.subheader("Heatwave Load Surge & Monthly Seasonality (2013–2026)")
        hw_col1, hw_col2 = st.columns(2, gap="large")

        with hw_col1:
            with st.container(border=True):
                st.markdown("**Temperature vs Electricity Demand**")
                sample_df = engineered if len(engineered) <= 2000 else engineered.sample(2000, random_state=42)
                temp_scatter = (
                    alt.Chart(sample_df)
                    .mark_circle(size=32, opacity=0.55)
                    .encode(
                        x=alt.X("Max_Temperature:Q", title="Max Temperature (°C)"),
                        y=alt.Y("Energy_Demand:Q", title="Daily Demand (GWh)"),
                        color=alt.Color(
                            "Regime:N",
                            scale=alt.Scale(
                                domain=["Normal (<40°C)", "Heatwave (≥40°C)"],
                                range=[COLOR_ACTUAL, COLOR_HEATWAVE],
                            ),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                            alt.Tooltip("Max_Temperature:Q", title="Max Temp (°C)", format=".1f"),
                            alt.Tooltip("Energy_Demand:Q", title="Demand (GWh)", format=".1f"),
                        ],
                    )
                    .properties(height=300)
                )
                rule = (
                    alt.Chart(pd.DataFrame({"x": [IMD_HEATWAVE_THRESHOLD_C]}))
                    .mark_rule(color=COLOR_HEATWAVE, strokeDash=[5, 4], strokeWidth=2)
                    .encode(x="x:Q")
                )
                render_altair(alt.layer(temp_scatter, rule), dark_mode)

        with hw_col2:
            with st.container(border=True):
                st.markdown("**Monthly Average & Peak Demand Profile**")
                month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                monthly = (
                    engineered.groupby("Month", as_index=False)
                    .agg(
                        avg_demand=("Energy_Demand", "mean"),
                        max_demand=("Energy_Demand", "max"),
                        heatwave_days=("Heatwave", "sum"),
                    )
                )
                monthly["MonthName"] = monthly["Month"].apply(lambda m: month_names[int(m) - 1])
                monthly_bar = (
                    alt.Chart(monthly)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=COLOR_ACTUAL)
                    .encode(
                        x=alt.X("MonthName:N", sort=month_names, title="Month"),
                        y=alt.Y("avg_demand:Q", title="Average Demand (GWh)"),
                        color=alt.condition(
                            alt.datum.heatwave_days > 0,
                            alt.value("#EA580C"),
                            alt.value(COLOR_ACTUAL),
                        ),
                        tooltip=[
                            alt.Tooltip("MonthName:N", title="Month"),
                            alt.Tooltip("avg_demand:Q", title="Avg Demand (GWh)", format=".1f"),
                            alt.Tooltip("max_demand:Q", title="Peak Demand (GWh)", format=".1f"),
                            alt.Tooltip("heatwave_days:Q", title="Total Heatwave Days"),
                        ],
                    )
                    .properties(height=300)
                )
                render_altair(monthly_bar, dark_mode)

    if predictions is not None and (predictions["Heatwave"] == 1).any():
        with st.container(border=True):
            st.markdown("**Test-Set Accuracy Breakdown: Heatwave vs Normal Days**")
            hw_m = compute_slice_metrics(predictions[predictions["Heatwave"] == 1])
            norm_m = compute_slice_metrics(predictions[predictions["Heatwave"] == 0])
            breakdown = pd.DataFrame(
                [
                    {
                        "Regime": f"Heatwave Days (Tmax ≥ {IMD_HEATWAVE_THRESHOLD_C:.0f}°C)",
                        "Days": int((predictions["Heatwave"] == 1).sum()),
                        "Avg Actual (GWh)": round(hw_m["avg_actual"], 2),
                        "MAE (GWh)": round(hw_m["mae"], 2),
                        "RMSE (GWh)": round(hw_m["rmse"], 2),
                        "MAPE (%)": round(hw_m["mape"], 2),
                    },
                    {
                        "Regime": f"Normal Days (Tmax < {IMD_HEATWAVE_THRESHOLD_C:.0f}°C)",
                        "Days": int((predictions["Heatwave"] == 0).sum()),
                        "Avg Actual (GWh)": round(norm_m["avg_actual"], 2),
                        "MAE (GWh)": round(norm_m["mae"], 2),
                        "RMSE (GWh)": round(norm_m["rmse"], 2),
                        "MAPE (%)": round(norm_m["mape"], 2),
                    },
                ]
            )
            st.dataframe(breakdown, width="stretch", hide_index=True)


def render_model_architecture(
    predictions: pd.DataFrame | None,
    history: pd.DataFrame | None,
    dark_mode: bool = False,
) -> None:
    """Render Model Architecture, Training Diagnostics, Features, and EDA Gallery."""
    render_hero(
        kicker="Deep Learning Architecture & Diagnostics",
        title="Model & Technical Specifications",
        subtitle="Stacked Bidirectional LSTM topology, training convergence, feature taxonomy, and EDA visuals.",
        badges=["TensorFlow / Keras", "BiLSTM(128) → BiLSTM(64)", "Adam · MSE Loss"],
    )

    tab_arch, tab_train, tab_feat, tab_gallery = st.tabs(
        ["Architecture & Hyperparameters", "Training & Residuals", "Feature Taxonomy", "EDA Visual Gallery"]
    )

    with tab_arch:
        col_img, col_spec = st.columns([1.25, 1.0], gap="large")
        with col_img:
            with st.container(border=True):
                arch_img = PROJECT_ROOT / "assets" / "model_architecture.png"
                if arch_img.is_file():
                    st.image(str(arch_img), caption="Stacked BiLSTM Network Architecture", width="stretch")
                else:
                    st.info("Architecture diagram not found at `assets/model_architecture.png`.")

        with col_spec:
            with st.container(border=True):
                st.subheader("Layer Topology")
                layers_df = pd.DataFrame(
                    [
                        {"Layer": "Input Sequence", "Output Shape": "(Batch, 30, 21)", "Notes": "30-day sliding window"},
                        {"Layer": "Bidirectional LSTM (128)", "Output Shape": "(Batch, 30, 256)", "Notes": "return_sequences=True"},
                        {"Layer": "Dropout", "Output Shape": "(Batch, 30, 256)", "Notes": "rate = 0.30"},
                        {"Layer": "Bidirectional LSTM (64)", "Output Shape": "(Batch, 128)", "Notes": "Temporal summary"},
                        {"Layer": "Dropout", "Output Shape": "(Batch, 128)", "Notes": "rate = 0.30"},
                        {"Layer": "Dense (32, ReLU)", "Output Shape": "(Batch, 32)", "Notes": "Non-linear projection"},
                        {"Layer": "Dense Output (1)", "Output Shape": "(Batch, 1)", "Notes": "Next-day demand (scaled)"},
                    ]
                )
                st.dataframe(layers_df, width="stretch", hide_index=True)

                st.subheader("Training Configuration")
                st.markdown(
                    """
                    - **Split Strategy:** `70%` Train / `11.6%` Validation / `18.4%` Test (strict chronological order)
                    - **Optimization:** `Adam` (`lr = 0.001`) with `ReduceLROnPlateau` and `MSE` loss
                    - **Regularization:** `Dropout(0.30)` + `EarlyStopping(patience=15, restore_best_weights=True)`
                    - **Scaling:** Separate `MinMaxScaler` for features & target fitted on train split only
                    """
                )

    with tab_train:
        if history is not None:
            with st.container(border=True):
                st.subheader("Training & Validation Loss Curve (MSE)")
                loss_long = history[["epoch", "loss", "val_loss"]].rename(
                    columns={"loss": "Training Loss", "val_loss": "Validation Loss"}
                ).melt("epoch", var_name="Split", value_name="MSE Loss")
                loss_chart = (
                    alt.Chart(loss_long)
                    .mark_line(strokeWidth=2.2)
                    .encode(
                        x=alt.X("epoch:Q", title="Epoch"),
                        y=alt.Y("MSE Loss:Q", title="Mean Squared Error (Scaled)"),
                        color=alt.Color(
                            "Split:N",
                            scale=alt.Scale(
                                domain=["Training Loss", "Validation Loss"],
                                range=[COLOR_ACTUAL, COLOR_PREDICTED],
                            ),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=["epoch:Q", "Split:N", alt.Tooltip("MSE Loss:Q", format=".5f")],
                    )
                    .properties(height=280)
                    .interactive()
                )
                render_altair(loss_chart, dark_mode)

        if predictions is not None:
            p1, p2 = st.columns(2, gap="large")
            with p1:
                with st.container(border=True):
                    st.subheader("Residual Error Distribution")
                    hist_chart = (
                        alt.Chart(predictions)
                        .mark_bar(color=COLOR_ACTUAL, opacity=0.85)
                        .encode(
                            x=alt.X("residual:Q", bin=alt.Bin(maxbins=32), title="Residual: Actual - Predicted (GWh)"),
                            y=alt.Y("count():Q", title="Number of Days"),
                            tooltip=[alt.Tooltip("count():Q", title="Days")],
                        )
                        .properties(height=280)
                    )
                    render_altair(hist_chart, dark_mode)
            with p2:
                with st.container(border=True):
                    st.subheader("Predicted vs Actual Parity")
                    min_v = float(min(predictions["actual_demand"].min(), predictions["predicted_demand"].min()))
                    max_v = float(max(predictions["actual_demand"].max(), predictions["predicted_demand"].max()))
                    parity_line = alt.Chart(
                        pd.DataFrame({"x": [min_v, max_v], "y": [min_v, max_v]})
                    ).mark_line(color="#E2E8F0" if dark_mode else "#0F172A", strokeDash=[5, 4]).encode(x="x:Q", y="y:Q")
                    parity_pts = (
                        alt.Chart(predictions)
                        .mark_circle(size=36, opacity=0.65)
                        .encode(
                            x=alt.X("actual_demand:Q", title="Actual Demand (GWh)", scale=alt.Scale(zero=False)),
                            y=alt.Y("predicted_demand:Q", title="Predicted Demand (GWh)", scale=alt.Scale(zero=False)),
                            color=alt.Color(
                                "Regime:N",
                                scale=alt.Scale(
                                    domain=["Normal (<40°C)", "Heatwave (≥40°C)"],
                                    range=[COLOR_ACTUAL, COLOR_HEATWAVE],
                                ),
                                legend=alt.Legend(orient="top", title=None),
                            ),
                            tooltip=[
                                alt.Tooltip("date:T", format="%Y-%m-%d"),
                                alt.Tooltip("actual_demand:Q", title="Actual", format=".1f"),
                                alt.Tooltip("predicted_demand:Q", title="Predicted", format=".1f"),
                            ],
                        )
                        .properties(height=280)
                    )
                    render_altair(alt.layer(parity_pts, parity_line), dark_mode)

    with tab_feat:
        with st.container(border=True):
            st.subheader("21 Engineered Model Features")
            feat_df = pd.DataFrame(
                [
                    {"Category": "Calendar (6)", "Features": "Year, Month, Day, Weekday, Quarter, Weekend", "Rationale": "Captures annual grid growth and weekend commercial load dip"},
                    {"Category": "Meteorological (7)", "Features": "Avg_Temperature, Max_Temperature, Min_Temperature, Dew_Point, Wind_Speed, Solar_Radiation, Cloud_Cover", "Rationale": "NASA POWER thermodynamic drivers at Maharashtra centroid (19.75°N, 75.71°E)"},
                    {"Category": "Heat Stress (3)", "Features": "Temperature_Range, Heat_Index, Heatwave (Tmax ≥ 40°C)", "Rationale": "Models non-linear AC & cooling saturation during extreme heat (Heat_Index uses Magnus humidity)"},
                    {"Category": "Demand History (5)", "Features": "lag_1, lag_3, lag_7, rolling_mean_7, rolling_std_7", "Rationale": "Strong autoregressive anchors (r = +0.984 for lag_1) and weekly seasonality"},
                    {"Category": "Post-Hoc Only (Excluded)", "Features": "el_nino_flag", "Rationale": "Excluded from model inputs to prevent retrospective climate leakage"},
                ]
            )
            st.dataframe(feat_df, width="stretch", hide_index=True)

    with tab_gallery:
        graphs_dir = PROJECT_ROOT / "outputs" / "graphs"
        gallery_items = [
            ("demand_trend.png", "12-Year Demand Growth Trajectory"),
            ("correlation_heatmap.png", "Feature Correlation Matrix"),
            ("heatwave_analysis.png", "Heatwave vs Normal Day Demand"),
            ("monthly_demand_boxplot.png", "Monthly Demand Distribution"),
        ]
        cols = st.columns(2, gap="large")
        for idx, (filename, caption) in enumerate(gallery_items):
            img_path = graphs_dir / filename
            if img_path.is_file():
                with cols[idx % 2]:
                    with st.container(border=True):
                        st.image(str(img_path), caption=caption, width="stretch")


def render_sidebar(predictions: pd.DataFrame | None, engineered: pd.DataFrame | None) -> str:
    """Render sleek sidebar navigation and pipeline status."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">⚡ Maharashtra Grid AI</div>
                <p class="sidebar-brand-sub">BiLSTM Demand Forecasting</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            [
                "🏠 Overview",
                "📈 Forecast Explorer",
                "🌡️ Climate & Heatwaves",
                "🧠 Model & Architecture",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("Pipeline Status")
        model_ok = MODEL_PATH.is_file()
        preds_ok = predictions is not None
        data_ok = engineered is not None

        st.markdown(
            f"""
            - **Model Checkpoint:** `{'Ready' if model_ok else 'Missing'}`
            - **Test Predictions:** `{f'{len(predictions)} days' if preds_ok else 'Missing'}`
            - **History Dataset:** `{f'{len(engineered):,} days' if data_ok else 'Missing'}`
            - **Heatwave Rule:** `Tmax ≥ {IMD_HEATWAVE_THRESHOLD_C:.0f}°C`
            """
        )

    return page


def main() -> None:
    st.set_page_config(
        page_title=PROJECT_TITLE,
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    if "ui_theme" not in st.session_state:
        st.session_state["ui_theme"] = "☀️ Light"

    _, theme_col = st.columns([6.3, 1.7])
    with theme_col:
        selected_theme = st.segmented_control(
            "Theme",
            ["☀️ Light", "🌙 Dark"],
            key="ui_theme",
            required=True,
            label_visibility="collapsed",
        )
    dark_mode = (selected_theme or "☀️ Light") == "🌙 Dark"
    inject_custom_styles(dark_mode)

    predictions = load_predictions(_file_revision(TEST_PREDICTIONS_PATH))
    comparison = load_el_nino_comparison(_file_revision(EL_NINO_COMPARISON_PATH))
    engineered = load_engineered_dataset(_file_revision(ENGINEERED_DATASET_PATH))
    history = load_training_history(_file_revision(TRAINING_HISTORY_PATH))

    page = render_sidebar(predictions, engineered)

    if page == "🏠 Overview":
        render_overview(predictions, engineered, comparison, dark_mode)
    elif page == "📈 Forecast Explorer":
        render_forecast_explorer(predictions, dark_mode)
    elif page == "🌡️ Climate & Heatwaves":
        render_climate_analytics(comparison, predictions, engineered, dark_mode)
    else:
        render_model_architecture(predictions, history, dark_mode)


if __name__ == "__main__":
    main()
