# ⚡ Maharashtra Electricity Demand Forecasting
## Bidirectional LSTM Deep Learning Model — Comprehensive Project Presentation Deck

> **Presentation Deck / Slide-by-Slide Viva Guide**  
> *Prepared for Project Defense, Technical Reviews, and Stakeholder Presentations.*

---

## 📋 Slide Index
1. [Slide 1: Title & Executive Summary](#slide-1-title--executive-summary)
2. [Slide 2: Problem Statement & Motivation](#slide-2-problem-statement--motivation)
3. [Slide 3: Data Sources & Integration Pipeline](#slide-3-data-sources--integration-pipeline)
4. [Slide 4: Meteorological & Autoregressive Feature Engineering](#slide-4-meteorological--autoregressive-feature-engineering)
5. [Slide 5: Heatwave Impact on Grid Demand (IMD Criterion)](#slide-5-heatwave-impact-on-grid-demand-imd-criterion)
6. [Slide 6: Deep Learning Architecture (Stacked BiLSTM)](#slide-6-deep-learning-architecture-stacked-bilstm)
7. [Slide 7: Training Strategy & Overfitting Mitigation](#slide-7-training-strategy--overfitting-mitigation)
8. [Slide 8: Experimental Results & Accuracy Metrics](#slide-8-experimental-results--accuracy-metrics)
9. [Slide 9: Climate Anomaly Analysis — El Niño vs Non-El Niño](#slide-9-climate-anomaly-analysis--el-niño-vs-non-el-niño)
10. [Slide 10: Streamlit Interactive Dashboard Demo](#slide-10-streamlit-interactive-dashboard-demo)
11. [Slide 11: Real-World Grid Operator Implications & Future Work](#slide-11-real-world-grid-operator-implications--future-work)
12. [Slide 12: Frequently Asked Viva & Technical Q&A](#slide-12-frequently-asked-viva--technical-qa)

---

### Slide 1: Title & Executive Summary
- **Project Title:** Maharashtra Daily Electricity Demand Forecasting under Extreme Heatwaves & Climate Anomalies
- **Methodology:** Bidirectional Long Short-Term Memory (BiLSTM) Deep Neural Network
- **Temporal Scope:** 12+ Years of Daily Historical Data (April 2013 → May 2026; 4,777 Observations)
- **Key Achievements:**
  - **Overall Test Set MAPE:** `2.88%` (MAE: `16.51 GWh`, $R^2$: `0.8799`)
  - **Heatwave Surge Capturing:** Identified a $+56.67\text{ GWh}$ average daily demand spike during IMD heatwaves ($T_{\max} \ge 40^\circ\text{C}$).
  - **Climate Sensitivity:** Uncovered model sensitivity in El Niño years ($R^2 = 0.6405$ vs $0.8781$ in normal years).
  - **Interactive Delivery:** 4-tab Streamlit web dashboard for live grid dispatch inspection.

---

### Slide 2: Problem Statement & Motivation
- **The Core Challenge:** Electricity cannot be stored economically at grid scale; supply must balance demand in real time.
- **The Heatwave Factor:** Maharashtra is India's largest industrial and electricity-consuming state. During extreme heatwaves, residential and commercial cooling loads spike rapidly, straining transmission corridors and risking load-shedding.
- **The Operational Need:** State Load Despatch Centres (SLDCs) require accurate 24-hour ahead forecasts ($t+1$) to optimize thermal generator ramp-up, hydro scheduling, and day-ahead spot market procurement.
- **Why Deep Learning?** Linear models fail to capture non-linear weather-load interactions and long-term seasonal oscillations. BiLSTMs learn both historical trends and reverse-flow temporal context across multi-week horizons.

---

### Slide 3: Data Sources & Integration Pipeline
1. **Satellite Meteorology (NASA POWER API):**
   - Centroid coordinates for Maharashtra: Lat `19.7515°N`, Lon `75.7139°E`.
   - Variables: Mean Temperature, Max Temperature, Min Temperature, Dew Point, Solar Radiation, Cloud Cover, Wind Speed.
   - Cleaned satellite missing sentinel values (`-999`) using time-aware linear interpolation.
2. **Grid Energy Demand (POSOCO / Grid-India):**
   - Official daily state energy consumption (`EnergyMet`) in Gigawatt-hours (GWh).
3. **Data Merging:**
   - Inner join on calendar `date` ensuring zero synthetic temporal discontinuities.
   - Total merged records: 4,846 daily rows.

---

### Slide 4: Meteorological & Autoregressive Feature Engineering
- **Derived Humidity (Magnus Formula):**
  $$RH = 100 \times \frac{\exp\left(\frac{17.625 \cdot T_{\text{dew}}}{243.04 + T_{\text{dew}}}\right)}{\exp\left(\frac{17.625 \cdot T}{243.04 + T}\right)}$$
- **Heat Stress Metrics:**
  - *Diurnal Temperature Range:* $T_{\text{range}} = T_{\max} - T_{\min}$.
  - *Heat Index (HI):* Non-linear apparent temperature combining humidity and heat.
  - *IMD Heatwave Binary Flag:* $\mathbb{I}(T_{\max} \ge 40.0^\circ\text{C})$.
- **Calendar & Periodicity Features:** Year, Month, Day, Weekday, Quarter, Weekend indicator.
- **Autoregressive Demand History:**
  - Lags: $\text{lag}_1$ (yesterday), $\text{lag}_3$, $\text{lag}_7$ (same weekday last week).
  - Rolling Window: 7-day rolling mean ($\mu_7$) and rolling standard deviation ($\sigma_7$).

---

### Slide 5: Heatwave Impact on Grid Demand (IMD Criterion)
- **Normal Days ($T_{\max} < 40^\circ\text{C}$):**
  - Average Energy Demand: **`454.51 GWh`**
- **Heatwave Days ($T_{\max} \ge 40^\circ\text{C}$):**
  - Average Energy Demand: **`511.18 GWh`**
- **Observed Surge:**
  - An average increase of **`+56.67 GWh/day` (+12.5%)**!
  - Equivalent to the continuous output of nearly four 600 MW thermal units running at full capacity solely for cooling load.

---

### Slide 6: Deep Learning Architecture (Stacked BiLSTM)
```
Input Sequence: (Batch Size, 30 Days Lookback, 21 Features)
                      │
                      ▼
Bidirectional LSTM Layer 1 (128 Units: 64 Forward + 64 Backward, return_sequences=True)
                      │
                      ▼
Spatial Dropout Regularization (Rate = 0.30)
                      │
                      ▼
Bidirectional LSTM Layer 2 (64 Units: 32 Forward + 32 Backward)
                      │
                      ▼
Dropout Regularization (Rate = 0.30)
                      │
                      ▼
Dense Layer (32 Units, ReLU Activation)
                      │
                      ▼
Dense Output Layer (1 Unit, Linear Activation)
                      │
                      ▼
Inverse MinMaxScaler -> Next-Day Electricity Demand (GWh)
```
- **Total Parameters:** ~230,000 trainable weights.
- **Why Bidirectional?** Allows the network to contextualize each day within a 30-day sequence from both past-to-future and future-to-past reference frames within the sliding window.

---

### Slide 7: Training Strategy & Overfitting Mitigation
- **Strict Chronological Splitting:**
  - **70% Training:** 2013-04-07 → 2022-06-25 (3,343 days)
  - **15% Validation:** 2022-06-26 → 2024-07-12 (717 days)
  - **15% Test (Held-Out):** 2024-07-13 → 2026-05-30 (687 days)
- **Zero Data Leakage:**
  - `MinMaxScaler` is fitted strictly on the 70% training split only.
- **Optimization Callbacks:**
  - `EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)`: Stopped at Epoch 38.
  - `ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)`: Gracefully scaled learning rate from $10^{-3}$ down to $3.1 \times 10^{-5}$.
  - `ModelCheckpoint`: Preserves best validation checkpoint (`outputs/best_model.keras`).

---

### Slide 8: Experimental Results & Accuracy Metrics

| Metric | Overall Test Set | El Niño Test (2024) | Non-El Niño Test (2025–2026) |
|---|:---:|:---:|:---:|
| **Mean Absolute Error (MAE)** | **16.51 GWh** | 16.83 GWh | 16.41 GWh |
| **Root Mean Squared Error (RMSE)**| **21.25 GWh** | 21.12 GWh | 21.29 GWh |
| **Mean Absolute Percentage Error (MAPE)** | **2.88%** | 3.13% | 2.79% |
| **Coefficient of Determination ($R^2$)** | **0.8799** | **0.6405** | **0.8781** |
| **Average Demand Observed** | 575.46 GWh | 531.85 GWh | 591.26 GWh |

- **Residual Diagnostic:** Residuals are normally distributed around $0\text{ GWh}$ with no systematic variance skewing.

---

### Slide 9: Climate Anomaly Analysis — El Niño vs Non-El Niño
- **The Observation:** While MAE remained consistent (~16.5 GWh), the coefficient of determination dropped significantly to $R^2 = 0.6405$ during El Niño months compared to $R^2 = 0.8781$ in normal years.
- **Physical Interpretation:**
  1. El Niño induces atypical monsoon breaks and unprecedented heat spikes not well-represented in the baseline historical training distribution.
  2. The model exhibits higher variance when predicting anomalous regime shifts.
- **Methodological Soundness:**
  - The `el_nino_flag` was deliberately **excluded from input features** to reflect true real-time operational conditions where future climate categorizations are unknown.

---

### Slide 10: Streamlit Interactive Dashboard Demo
- **Tab 1: Home:** Executive summary, live system status, and project documentation.
- **Tab 2: Prediction:** Date range picker across the 687-day test period, interactive Actual vs Predicted forecast chart, dynamic MAE calculation, and exportable data table.
- **Tab 3: Analytics:** El Niño vs Non-El Niño comparison bar charts, multi-metric performance table, and diagnostic plots (loss curves, residuals).
- **Tab 4: About:** Scientific methodology, IMD standards, and architectural specifications.

---

### Slide 11: Real-World Grid Operator Implications & Future Work
- **Practical Grid Utility:**
  - An error rate under $3\%$ allows state utilities (MSEDCL / MahaTransco) to save millions of rupees by preventing emergency unscheduled inter-state power purchases.
  - Advance warning of heatwave spikes enables targeted scheduling of gas turbine and pumped-storage peaker plants.
- **Future Enhancements:**
  1. *Sub-Regional Granularity:* Separate load forecasts for Western Maharashtra, Vidarbha, and Mumbai metropolis.
  2. *Probabilistic Forecasting:* Quantile regression or Monte Carlo Dropout for confidence bounds.
  3. *Renewable Integration:* Jointly forecasting behind-the-meter rooftop solar generation and gross load.

---

### Slide 12: Frequently Asked Viva & Technical Q&A
1. **Q: Why Bidirectional LSTM instead of unidirectional LSTM?**  
   *A:* In time-series forecasting using fixed sliding windows, the 30-day sequence is already observed history at inference time. Processing this window in both chronological and anti-chronological directions allows the model to capture cyclic boundaries and rate-of-change transitions more robustly.
2. **Q: Did you scale before or after splitting?**  
   *A:* Strictly *after* splitting, fitting `MinMaxScaler` only on the training set to prevent future minimum and maximum values from leaking into the training phase.
3. **Q: Why is lag-7 such an important feature?**  
   *A:* Electricity consumption follows a strong 7-day societal rhythm (industry closures on Sundays, commercial peaks mid-week). The demand exactly 7 days prior serves as a powerful anchor.
