# ⚡ Executive Summary: Maharashtra Power Demand Forecasting
## Deep Learning Bidirectional LSTM for State-Level Electricity Grid Dispatch

---

### 1. Overview
This project presents an operational-grade deep learning solution for next-day electricity demand forecasting in Maharashtra, India. By merging 12+ years (2013–2026; 4,777 observations) of satellite meteorological data from the **NASA POWER API** with official state consumption logs from **POSOCO / Grid-India**, the model achieves a Mean Absolute Percentage Error (**MAPE**) of **`2.88%`** and an $R^2$ score of **`0.8799`** on the held-out test split.

---

### 2. Core Operational Metrics

| Metric | Overall Test Set (687 Days) | El Niño Test Period (2024) | Non-El Niño Period (2025–2026) |
|---|:---:|:---:|:---:|
| **Mean Absolute Error (MAE)** | **16.51 GWh** | 16.83 GWh | 16.41 GWh |
| **Root Mean Squared Error (RMSE)**| **21.25 GWh** | 21.12 GWh | 21.29 GWh |
| **Mean Absolute Percentage Error (MAPE)** | **2.88%** | 3.13% | 2.79% |
| **Coefficient of Determination ($R^2$)** | **0.8799** | **0.6405** | **0.8781** |

---

### 3. Key Findings

1. **Extreme Heatwave Surge:**
   - On normal days ($T_{\max} < 40^\circ\text{C}$), state average demand is **`454.51 GWh`**.
   - On IMD heatwave days ($T_{\max} \ge 40^\circ\text{C}$), average demand climbs to **`511.18 GWh`**.
   - The $+56.67\text{ GWh}$ daily cooling surge is accurately captured through non-linear feature engineering (Heat Index, temperature ranges, and lag-7 weekly memory).

2. **Climate Anomaly Sensitivity:**
   - During the 2024 El Niño test year, the model maintained low absolute errors ($\text{MAE} = 16.83\text{ GWh}$), but experienced reduced explanatory power ($R^2 = 0.6405$), highlighting anomalous climate volatility.

3. **Data Integrity & Zero Leakage:**
   - Chronological $70\% / 15\% / 15\%$ train/val/test splitting ensures zero lookahead leakage.
   - `MinMaxScaler` is strictly fitted on the training split only.

---

### 4. System Artifacts & Deliverables

- **Model Weights:** `outputs/best_model.keras` (Stacked BiLSTM with EarlyStopping at Epoch 38).
- **Inference Bundle:** `outputs/scaler.pkl` & `outputs/feature_columns.pkl`.
- **Interactive UI:** 4-tab Streamlit application (`app.py`).
- **Jupyter Notebook:** `notebooks/01_Data_Analysis.ipynb` (Fully executed analysis).
- **CLI Commands:**
  - Training: `python train.py`
  - Evaluation: `python predict.py`
  - Dashboard: `streamlit run app.py`
