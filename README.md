# ⚡ Maharashtra Power Demand Forecasting

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Deep Learning](https://img.shields.io/badge/Model-Bidirectional_LSTM-8A2BE2)](https://github.com/dheeraaj26/powerdemandforecasting)
[![Evaluation](https://img.shields.io/badge/Test_MAPE-2.88%25-success)](https://github.com/dheeraaj26/powerdemandforecasting)
[![License](https://img.shields.io/badge/License-MIT_Educational-green)](LICENSE)

**Bidirectional LSTM deep learning model for daily electricity demand forecasting in Maharashtra, India — with special focus on extreme heatwave conditions and El Niño climate years.**

[Explore Dashboard](#-streamlit-dashboard) • [Model Architecture](#-model-architecture) • [Results & Diagnostics](#-results) • [Presentation Deck](presentables/project_presentation.md) • [EDA Notebook](notebooks/01_Data_Analysis.ipynb)

</div>

---

## 📌 Overview

This project implements an end-to-end **Bidirectional Long Short-Term Memory (BiLSTM)** deep learning pipeline to predict next-day state-level electricity demand (in GWh) for **Maharashtra, India**. The pipeline integrates **12+ years of daily historical data (2013–2026; 4,777 observations)** combining satellite meteorological observations from NASA POWER with official grid dispatch records from POSOCO (Grid-India).

### Key Highlights
- **30-Day Lookback Horizon:** Formulates sliding temporal sequences encoding forward and backward temporal dependencies across 21 engineered features.
- **Extreme Heatwave Surge Analysis:** Quantifies an empirical **`+56.67 GWh/day` (+12.5%)** demand surge when maximum daily temperatures breach the IMD heatwave threshold ($T_{\max} \ge 40.0^\circ\text{C}$).
- **Climate Anomaly Benchmarking:** Segregates test-set evaluation into **El Niño vs Non-El Niño** regimes without leaking post-hoc climate classifications into model inputs.
- **Interactive Decision Dashboard:** A 4-page Streamlit application for real-time dispatch planning, historical filtering, and model diagnostics.

---

## 🏗️ Project Structure

```
PowerDemandForecasting/
│
├── app.py                            # Streamlit dashboard (Home, Prediction, Analytics, About)
├── train.py                          # Root CLI entry point for model training
├── predict.py                        # Root CLI entry point for evaluation
├── check_columns.py                  # Dataset columns & health inspection script
├── requirements.txt                  # Python dependencies
│
├── assets/                           # Presentation-grade diagrams & figures
│   ├── model_architecture.png        # Stacked BiLSTM neural network diagram
│   ├── dashboard_showcase.png        # Streamlit 4-page preview card
│   ├── prediction_vs_actual.png      # Test-set forecast vs ground truth
│   ├── loss_curve.png                # Training & validation loss per epoch
│   ├── residuals.png                 # Model residual distribution
│   ├── heatwave_analysis.png         # Heatwave vs normal demand bar chart
│   ├── correlation_heatmap.png       # Feature correlation matrix
│   └── demand_trend.png              # 12-year consumption growth curve
│
├── presentables/                     # Project presentation materials & deliverables
│   ├── README.md                     # Index of deliverables
│   ├── project_presentation.md       # Complete 12-slide presentation & viva guide
│   └── executive_summary.md          # 2-page executive brief for grid stakeholders
│
├── notebooks/
│   └── 01_Data_Analysis.ipynb        # Fully executed EDA & feature engineering notebook
│
├── src/
│   ├── __init__.py
│   ├── config.py                     # Central configuration: paths, hyperparameters, constants
│   ├── download_data.py              # NASA POWER API fetcher & data status checker
│   ├── utils.py                      # NASA POWER + POSOCO data loaders & header parsers
│   ├── preprocessing.py              # Missing value interpolation & Magnus humidity derivation
│   ├── feature_engineering.py        # Calendar, weather, and lag/rolling feature builder
│   ├── eda.py                        # Exploratory data analysis & figure generator
│   ├── scaler.py                     # MinMaxScaler fit/transform bundle (train-isolated)
│   ├── sequence.py                   # 30-day sliding window sequence builder
│   ├── model.py                      # Stacked BiLSTM Keras architecture definition
│   ├── train.py                      # Training loop with EarlyStopping & ModelCheckpoint
│   └── predict.py                    # Test evaluation & El Niño comparative metrics
│
├── data/
│   ├── raw/                          # Raw CSV files (weather.csv, power.csv)
│   └── processed/
│       ├── final_dataset.csv         # Merged & cleaned historical dataset (4,846 rows)
│       └── engineered_dataset.csv    # Feature-engineered model input (4,777 rows)
│
└── outputs/                          # Generated training artifacts & weights
    ├── best_model.keras              # Saved Keras model (best validation loss checkpoint)
    ├── scaler.pkl                    # Fitted MinMaxScaler bundle (features & target)
    ├── feature_columns.pkl           # Ordered feature column names list
    ├── training_history.csv          # Loss values recorded per epoch
    ├── test_predictions.csv          # Date-aligned actual vs predicted test records
    └── el_nino_comparison.json       # Comparative evaluation metrics
```

---

## 🧠 Model Architecture

The neural network utilizes a stacked **Bidirectional Long Short-Term Memory** architecture capable of capturing long-term temporal dependencies and cyclic weekly oscillations.

<div align="center">

![Model Architecture](assets/model_architecture.png)

</div>

```mermaid
graph TD
    A["Input Sequences: (Batch, 30 Days, 21 Features)"] --> B["Bidirectional LSTM (128 Units, return_sequences=True)"]
    B --> C["Dropout Regularization (0.30)"]
    C --> D["Bidirectional LSTM (64 Units)"]
    D --> E["Dropout Regularization (0.30)"]
    E --> F["Dense Layer (32 Units, ReLU)"]
    F --> G["Dense Output Layer (1 Unit, Linear)"]
    G --> H["Inverse Target Scaler -> Next-Day Electricity Demand (GWh)"]
```

### Hyperparameter Specifications

| Hyperparameter | Value | Description |
|---|---|---|
| **Lookback Window** | `30 days` | Input memory sequence feeding the first recurrent layer |
| **Train / Val / Test Split** | `70% / 11.6% / 18.4%` | Chronological split; test includes the full 2024 heatwave season |
| **Batch Size** | `32` | Mini-batch stochastic gradient descent |
| **Max Epochs** | `100` | Early stopped at **Epoch 44** via validation monitoring |
| **Initial Learning Rate** | `0.001` | Scaled to `6.25e-5` via `ReduceLROnPlateau` |
| **Loss Function** | `MSE` | Mean Squared Error |
| **Optimizer** | `Adam` | Adaptive Moment Estimation |
| **EarlyStopping Patience** | `15` | Restores best weights from Epoch 29 |

---

## 📊 Data Sources & Features

| Dataset | Source | Description |
|---|---|---|
| `weather.csv` | [NASA POWER](https://power.larc.nasa.gov/) | Daily satellite reanalysis at Maharashtra centroid (`19.75°N, 75.71°E`): Avg/Max/Min Temperature, Dew Point, Wind Speed, Solar Radiation, Cloud Cover |
| `power.csv` | [POSOCO / Grid-India](https://www.grid-india.in/) | Daily state-wise energy consumption (GWh); Maharashtra extracted from National Load Despatch Centre reports |

### Feature Engineering Taxonomy

| Category | Engineered Features | Operational Rationale |
|---|---|---|
| **Calendar** | `Year`, `Month`, `Day`, `Weekday`, `Quarter`, `Weekend` | Captures annual demand growth and commercial weekend load drop |
| **Meteorological** | `Avg_Temperature`, `Max_Temperature`, `Min_Temperature`, `Dew_Point`, `Wind_Speed`, `Solar_Radiation`, `Cloud_Cover` | Primary thermodynamic variables governing thermal discomfort |
| **Heat Stress** | `Humidity` (Magnus formula), `Temperature_Range`, `Heat_Index`, `Heatwave` ($\mathbb{I}[T_{\max} \ge 40^\circ\text{C}]$) | Directly models exponential cooling appliance uptake during heatwaves |
| **Demand History** | `lag_1`, `lag_3`, `lag_7`, `rolling_mean_7`, `rolling_std_7` | High-correlation autoregressive anchors ($r = +0.984$ for lag-1) |
| **Post-Hoc Flag** | `el_nino_flag` | **Excluded from model inputs**; strictly used for retrospective climate analysis |

<div align="center">

| Heatwave Demand Impact | 12-Year Demand Trajectory |
|:---:|:---:|
| ![Heatwave Analysis](assets/heatwave_analysis.png) | ![Demand Trend](assets/demand_trend.png) |

</div>

---

## 📈 Results & Diagnostics

The held-out forecast rows cover **2024-02-02 to 2026-05-30 (849 days)**. The first 30 test rows provide the sequence lookback context:

| Metric | Overall Test Set | El Niño Test (2024) | Non-El Niño Test (2025–2026) |
|---|:---:|:---:|:---:|
| **Mean Absolute Error (MAE)** | **15.60 GWh** | **15.53 GWh** | **15.65 GWh** |
| **Root Mean Squared Error (RMSE)**| **20.29 GWh** | **19.78 GWh** | **20.62 GWh** |
| **Mean Absolute Percentage Error (MAPE)** | **2.70%** | **2.77%** | **2.65%** |
| **Coefficient of Determination ($R^2$)** | **0.8762** | **0.8171** | **0.8856** |
| **Average Demand Observed** | 579.08 GWh | 560.29 GWh | 591.26 GWh |

<div align="center">

### Test Set Forecast vs Actual Demand
![Prediction vs Actual](assets/prediction_vs_actual.png)

| Training & Validation Loss Curve | Residual Error Distribution |
|:---:|:---:|
| ![Loss Curve](assets/loss_curve.png) | ![Residuals](assets/residuals.png) |

</div>

> **Climate Regime Insight:** The model achieves low absolute percentage error ($<3.2\%$) across both periods. However, the drop in $R^2$ during the 2024 El Niño period reflects anomalous weather variations not well-represented in baseline historical distributions.

---

## 🖥️ Streamlit Dashboard

An interactive dashboard is provided for dispatch operators and researchers to inspect daily forecasts, error distributions, and climate anomalies.

<div align="center">

![Streamlit Dashboard Showcase](assets/dashboard_showcase.png)

</div>

| Page | Functionality |
|---|---|
| **🏠 Home** | Executive briefing, pipeline status, and project objectives |
| **📈 Prediction** | Interactive date-range slider, live Actual vs Forecast line charts, dynamic MAE calculation, and exportable data table |
| **📊 Analytics** | El Niño vs Non-El Niño error bar charts, full metrics table, and diagnostic plots |
| **ℹ️ About** | Technical documentation, IMD standards, and architectural specifications |

To launch the dashboard locally:
```bash
streamlit run app.py
```
Open your browser at **`http://localhost:8502`**.

---

## 🚀 Setup & Execution Guide

### 1. Clone & Environment Setup

```bash
git clone https://github.com/dheeraaj26/powerdemandforecasting.git
cd powerdemandforecasting

# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell / CMD
# source .venv/bin/activate     # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Verify Datasets & Columns

The repository includes pre-processed datasets (`data/processed/final_dataset.csv` and `data/processed/engineered_dataset.csv`). Inspect columns using:

```bash
python check_columns.py
```

*(Optional) To check or re-download raw satellite weather from NASA POWER API:*
```bash
python -m src.download_data --fetch-weather
```

### 3. Run Pipeline via CLI

```bash
# Step 1: Preprocess raw data (if starting from raw)
python -m src.preprocessing

# Step 2: Engineer heatwave and temporal features
python -m src.feature_engineering

# Step 3: Run Exploratory Data Analysis & generate report
python -m src.eda

# Step 4: Train BiLSTM model (or use pre-trained outputs/best_model.keras)
python train.py --epochs 100 --batch-size 32

# Step 5: Evaluate on held-out test set
python predict.py
```

### 4. Interactive Jupyter Notebook

Explore the full end-to-end data analysis narrative:
```bash
jupyter notebook notebooks/01_Data_Analysis.ipynb
```

---

## 🔑 Key Design Decisions

| Decision | Engineering & Scientific Rationale |
|---|---|
| **Strict Chronological Splitting** | Time-series data must preserve temporal ordering. Shuffling or random K-fold splits would cause lookahead leakage. |
| **Train-Only MinMaxScaler** | Normalisation parameters ($\min, \max$) are fitted exclusively on the 70% training split to prevent future value leakage. |
| **Dual Scaler Bundling** | Feature array and target demand are fitted with separate scalers, enabling clean inverse-transformation back to real-world GWh. |
| **IMD Heatwave Threshold ($40^\circ\text{C}$)** | Aligned with Indian Meteorological Department standards for Indian plains; captures non-linear AC load saturation. |
| **Exclusion of `el_nino_flag` from Inputs** | El Niño classifications are determined retrospectively by climatologists and cannot be known in real-time operations. |
| **EarlyStopping + ReduceLROnPlateau** | Halves learning rate upon plateau and halts training if validation loss fails to improve for 15 epochs, preventing overfitting. |

---

## ⚠️ Limitations & Future Work

- **Temporal Confounder in Test Period:** The test set covers 2024 (El Niño) and 2025–2026 (Non-El Niño). Secular annual demand growth means climate impacts are intertwined with macroeconomic load growth.
- **Single-Region Model:** Trained specifically for the state of Maharashtra; transferability to other state grids requires regional fine-tuning.
- **Point Forecasts:** Currently generates deterministic point forecasts; future iterations will incorporate probabilistic quantile bounds via Monte Carlo Dropout.

---

## 📜 Deliverables & Presentables

- [Presentation Deck & Viva Guide](presentables/project_presentation.md)
- [Executive Stakeholder Brief](presentables/executive_summary.md)
- [Exploratory Analysis Notebook](notebooks/01_Data_Analysis.ipynb)
- [Visual Assets Library](assets/)

---

## 📄 License

This repository is licensed under the MIT License for educational, academic, and research purposes.