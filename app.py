"""
Streamlit dashboard for Maharashtra power-demand forecasting during heatwaves.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import EL_NINO_COMPARISON_PATH, TEST_PREDICTIONS_PATH

PROJECT_TITLE = "Maharashtra Electricity Demand Forecasting"
PROJECT_SUBTITLE = "BiLSTM model for daily demand during extreme heatwaves"


def load_predictions() -> pd.DataFrame | None:
    """Load saved test predictions if available."""
    if not TEST_PREDICTIONS_PATH.is_file():
        return None
    df = pd.read_csv(TEST_PREDICTIONS_PATH, parse_dates=["date"])
    return df.sort_values("date")


def load_el_nino_comparison() -> dict | None:
    """Load El Niño comparison metrics JSON."""
    if not EL_NINO_COMPARISON_PATH.is_file():
        return None
    with EL_NINO_COMPARISON_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def render_home() -> None:
    st.title(PROJECT_TITLE)
    st.subheader(PROJECT_SUBTITLE)
    st.markdown(
        """
        This dashboard presents a **Bidirectional LSTM (BiLSTM)** deep learning model
        trained to forecast daily electricity demand in **Maharashtra** under normal
        and extreme heatwave conditions.

        **Key highlights**
        - NASA POWER weather features merged with POSOCO grid demand data
        - 30-day lookback sequences with lag, rolling, and heat-stress indicators
        - Separate evaluation for **El Niño** vs **Non-El Niño** years
        - Interactive forecast inspection on the held-out test period

        Use the sidebar to explore predictions and analytics.
        """
    )


def render_prediction() -> None:
    st.header("Forecast vs Actual Demand")
    predictions = load_predictions()

    if predictions is None:
        st.warning("No saved predictions found. Run `python src/predict.py` first.")
        return

    min_date = predictions["date"].min().date()
    max_date = predictions["date"].max().date()

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start date", value=min_date, min_value=min_date, max_value=max_date)
    with col2:
        end_date = st.date_input("End date", value=max_date, min_value=min_date, max_value=max_date)

    if start_date > end_date:
        st.error("Start date must be on or before end date.")
        return

    filtered = predictions[
        (predictions["date"].dt.date >= start_date) & (predictions["date"].dt.date <= end_date)
    ]

    if filtered.empty:
        st.info("No records in the selected date range.")
        return

    chart_df = filtered.set_index("date")[["actual_demand", "predicted_demand"]]
    st.line_chart(chart_df, height=400)

    mae = (filtered["actual_demand"] - filtered["predicted_demand"]).abs().mean()
    st.metric("Mean Absolute Error (selected range)", f"{mae:.2f} GWh")
    st.dataframe(
        filtered[
            ["date", "actual_demand", "predicted_demand", "residual", "el_nino_flag", "Heatwave"]
        ].rename(
            columns={
                "actual_demand": "Actual (GWh)",
                "predicted_demand": "Predicted (GWh)",
                "residual": "Residual (GWh)",
                "el_nino_flag": "El Niño Flag",
                "Heatwave": "Heatwave",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def render_analytics() -> None:
    st.header("El Niño vs Non-El Niño Analytics")
    comparison = load_el_nino_comparison()

    if comparison is None:
        st.warning("Comparison file not found. Run `python src/predict.py` first.")
        return

    el_nino = comparison["El Nino years"]
    non_el_nino = comparison["Non-El Nino years"]

    metric_col1, metric_col2 = st.columns(2)
    with metric_col1:
        st.metric("Avg Demand — El Niño Years", f"{el_nino['avg_demand']:.2f} GWh")
    with metric_col2:
        st.metric("Avg Demand — Non-El Niño Years", f"{non_el_nino['avg_demand']:.2f} GWh")

    chart_data = pd.DataFrame(
        {
            "El Niño Years": [el_nino["MAE"], el_nino["RMSE"], el_nino["MAPE"]],
            "Non-El Niño Years": [non_el_nino["MAE"], non_el_nino["RMSE"], non_el_nino["MAPE"]],
        },
        index=["MAE", "RMSE", "MAPE"],
    )
    st.subheader("Error Metrics Comparison")
    st.bar_chart(chart_data)

    table_df = pd.DataFrame(comparison).T
    st.subheader("Full Comparison Table")
    st.dataframe(
        table_df.style.format(
            {
                "MAE": "{:.4f}",
                "RMSE": "{:.4f}",
                "MAPE": "{:.4f}",
                "R2": "{:.4f}",
                "avg_demand": "{:.4f}",
            }
        ),
        use_container_width=True,
    )

    graphs_dir = Path("outputs")
    for plot_name in ["prediction_vs_actual.png", "loss_curve.png", "residuals.png"]:
        plot_path = graphs_dir / plot_name
        if plot_path.is_file():
            st.image(str(plot_path), caption=plot_name.replace("_", " ").replace(".png", "").title())


def render_about() -> None:
    st.header("About This Project")
    st.markdown(
        """
        **Final-year project:** Deep Learning Model for Forecasting Daily Electricity
        Demand during Extreme Heatwaves in Maharashtra using Bidirectional LSTM (BiLSTM).

        The pipeline integrates historical weather observations (NASA POWER) with
        Maharashtra daily energy demand (POSOCO/Grid-India), engineers heatwave-aware
        features, and trains a BiLSTM to predict next-day demand from a 30-day window.

        El Niño years ({2014, 2015, 2016, 2018, 2019, 2023, 2024}) are flagged for
        post-hoc evaluation so we can compare model accuracy and average demand between
        El Niño and Non-El Niño periods without leaking that flag into model inputs.

        **Author:** Final-year engineering project  
        **Model:** Bidirectional LSTM (TensorFlow/Keras)  
        **Region:** Maharashtra, India
        """
    )


def main() -> None:
    st.set_page_config(
        page_title=PROJECT_TITLE,
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Home", "Prediction", "Analytics", "About"],
        label_visibility="collapsed",
    )

    if page == "Home":
        render_home()
    elif page == "Prediction":
        render_prediction()
    elif page == "Analytics":
        render_analytics()
    else:
        render_about()


if __name__ == "__main__":
    main()
