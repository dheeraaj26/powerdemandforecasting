# ⚡ Maharashtra Power Demand Forecasting

> **Bidirectional LSTM deep learning model for daily electricity demand forecasting in Maharashtra, India — with special focus on extreme heatwave conditions and El Niño climate years.**

---

## 📌 Overview

This project builds a **BiLSTM (Bidirectional Long Short-Term Memory)** neural network that predicts next-day electricity demand (in GWh) for Maharashtra using 12+ years of daily weather and grid data. The model uses a 30-day lookback window of weather observations and demand history to produce a single-step-ahead forecast.

A key analysis component compares model accuracy across **El Niño vs Non-El Niño** years to understand how anomalous climate patterns affect forecastability.

---

## 🏗️ Project Structure

```
PowerDemandForecasting/
│
├── app.py                        # Streamlit dashboard (4 pages)
├── train.py                      # CLI entry point for training
├── predict.py                    # CLI entry point for evaluation
├── check_columns.py              # Utility to inspect dataset columns
├── requirements.txt              # Python dependencies
│
├── src/
│   ├── config.py                 # Central config: paths, hyperparameters, constants
│   ├── utils.py                  # NASA POWER + POSOCO data loaders
│   ├── preprocessing.py          # Data cleaning, merging, humidity derivation
│   ├── feature_engineering.py    # Calendar, weather, and demand history features
│   ├── eda.py                    # Exploratory data analysis + plots
│   ├── scaler.py                 # MinMaxScaler fit/transform/inverse-transform
│   ├── sequence.py               # 30-day sliding window sequence builder
│   ├── model.py                  # BiLSTM architecture definition
│   ├── train.py                  # Training loop with callbacks
│   └── predict.py                # Test-set evaluation + El Niño comparison
│
├── data/
│   ├── raw/
│   │   ├── weather.csv           # NASA POWER daily weather export
│   │   └── power.csv             # POSOCO Maharashtra daily demand
│   └── processed/
│       ├── final_dataset.csv     # Merged + cleaned dataset
│       └── engineered_dataset.csv# Feature-engineered dataset (model input)
│
├── outputs/
│   ├── best_model.keras          # Saved best model weights
│   ├── scaler.pkl                # Fitted MinMaxScaler bundle
│   ├── feature_columns.pkl       # Ordered feature column list
│   ├── training_history.csv      # Loss per epoch
│   ├── test_predictions.csv      # Actual vs predicted on test set
│   ├── el_nino_comparison.json   # El Niño vs Non-El Niño metrics
│   ├── prediction_vs_actual.png
│   ├── residuals.png
│   └── loss_curve.png
│
└── notebooks/
    └── 01_Data_Analysis.ipynb    # Exploratory analysis notebook
```

---

## 🧠 Model Architecture

```
Input: (batch, 30 days, N features)
       ↓
Bidirectional LSTM (128 units, return_sequences=True)
       ↓
Dropout (0.3)
       ↓
Bidirectional LSTM (64 units)
       ↓
Dropout (0.3)
       ↓
Dense (32, ReLU)
       ↓
Dense (1)  →  next-day demand (scaled)
       ↓
Inverse MinMaxScaler  →  GWh
```

| Hyperparameter | Value |
|---|---|
| Lookback window | 30 days |
| Train / Val / Test | 70% / 15% / 15% |
| Batch size | 32 |
| Max epochs | 100 (early stopped at 38) |
| Learning rate | 0.001 → 0.000031 (ReduceLROnPlateau) |
| Loss | MSE |
| Optimizer | Adam |
| EarlyStopping patience | 15 |

---

## 📊 Data Sources

| Dataset | Source | Description |
|---|---|---|
| `weather.csv` | [NASA POWER](https://power.larc.nasa.gov/) | Daily weather at Maharashtra centroid: avg/max/min temperature, dew point, wind speed, solar radiation, cloud cover |
| `power.csv` | [POSOCO / Grid-India](https://www.grid-india.in/) | Daily state-wise energy consumed (GWh); Maharashtra column extracted |

### Features engineered from raw data

| Category | Features |
|---|---|
| **Calendar** | Year, Month, Day, Weekday, Quarter, Weekend |
| **Weather** | Avg/Max/Min Temperature, Dew Point, Wind Speed, Solar Radiation, Cloud Cover, Humidity, Temperature Range, Heat Index, Heatwave flag |
| **Demand history** | lag_1, lag_3, lag_7, rolling_mean_7, rolling_std_7 |
| **Post-hoc only** | el_nino_flag (NOT a model input) |

> **Heatwave flag** uses IMD criterion: daily maximum temperature ≥ 40°C.  
> **El Niño years** flagged: {2014, 2015, 2016, 2018, 2019, 2023, 2024} — used for evaluation only, never as model input.

---

## 📈 Results

| Period | MAE (GWh) | RMSE (GWh) | MAPE (%) | R² |
|---|---|---|---|---|
| **El Niño years** | 16.83 | 21.12 | 3.13 | 0.64 |
| **Non-El Niño years** | 16.41 | 21.29 | 2.79 | 0.88 |

Test set covers: **2024-07-13 → 2026-05-30** (687 days)

> The lower R² in El Niño years reflects the model's reduced ability to capture anomalous climate patterns — expected behaviour given that El Niño introduces weather regimes not well-represented in training data.

---

## 🚀 Setup & Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Or using the project virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Add raw data

Place the following files in `data/raw/`:
- `weather.csv` — NASA POWER daily CSV export for Maharashtra
- `power.csv`   — POSOCO compiled daily state demand CSV

### 3. Run the pipeline (in order)

```bash
# Step 1 — Preprocess and merge datasets
python -m src.preprocessing

# Step 2 — Feature engineering
python -m src.feature_engineering

# Step 3 — (Optional) Exploratory data analysis
python -m src.eda

# Step 4 — Train the BiLSTM model
python src/train.py

# Step 5 — Evaluate on test set
python src/predict.py
```

### 4. Launch the dashboard

```bash
streamlit run app.py
```

Open: [http://localhost:8502](http://localhost:8502)

---

## 🖥️ Streamlit Dashboard

The interactive dashboard has four pages:

| Page | Content |
|---|---|
| **Home** | Project overview and key highlights |
| **Prediction** | Interactive date-range filter, Actual vs Forecast line chart, MAE metric, raw data table |
| **Analytics** | El Niño vs Non-El Niño error comparison charts, full metrics table, saved output plots |
| **About** | Methodology description |

---

## 📦 Requirements

```
pandas>=2.0.0,<3.0.0
numpy>=1.24.0,<3.0.0
tensorflow>=2.15.0,<3.0.0
scikit-learn>=1.3.0,<2.0.0
joblib>=1.3.0,<2.0.0
matplotlib>=3.7.0,<4.0.0
seaborn>=0.13.0,<1.0.0
streamlit>=1.28.0,<2.0.0
```

---

## ⚙️ Configuration

All paths, hyperparameters, and constants live in [`src/config.py`](src/config.py). Change them once there — every module picks them up automatically.

Key constants:

```python
LOOKBACK_DAYS          = 30
TRAIN_RATIO            = 0.70
VAL_RATIO              = 0.15
BATCH_SIZE             = 32
EPOCHS                 = 100
LEARNING_RATE          = 1e-3
PATIENCE               = 15
IMD_HEATWAVE_THRESHOLD_C = 40.0
EL_NINO_YEARS          = {2014, 2015, 2016, 2018, 2019, 2023, 2024}
```

---

## 🔑 Key Design Decisions

| Decision | Rationale |
|---|---|
| **Chronological train/val/test split** | Time-series data must be split in order; random shuffling would cause temporal leakage |
| **MinMaxScaler fitted on train only** | Fitting on all data would leak future value ranges into training — data leakage |
| **Separate feature and target scalers** | Target scaler enables clean inverse-transform of predictions back to GWh |
| **lag_7 feature** | Electricity demand has a 7-day weekly cycle; same weekday last week is a strong anchor |
| **El Niño flag excluded from inputs** | El Niño classification is retroactive — cannot be known at prediction time |
| **EarlyStopping + ReduceLROnPlateau** | Prevents overfitting; reduces LR before stopping to give the model additional refinement passes |

---

## ⚠️ Limitations

- **Temporal confound in El Niño comparison**: Only 2024 is the El Niño test year vs 2025–2026 for Non-El Niño. Year-on-year demand growth means the comparison is not purely climate-driven.
- **No ablation study**: BiLSTM was not compared against LSTM or classical baselines (ARIMA, XGBoost).
- **No uncertainty quantification**: Model produces point predictions only, not confidence intervals.
- **Single-region**: Trained only on Maharashtra; not generalisable to other Indian states without retraining.
- **Static pipeline**: No live data ingestion — relies on pre-saved CSV files.

---

## 📁 Output Files

| File | Description |
|---|---|
| `outputs/best_model.keras` | Saved Keras model (best validation loss) |
| `outputs/scaler.pkl` | Fitted MinMaxScaler bundle (feature + target) |
| `outputs/feature_columns.pkl` | Ordered list of model input features |
| `outputs/test_predictions.csv` | Date, actual demand, predicted demand, residual, flags |
| `outputs/el_nino_comparison.json` | MAE/RMSE/MAPE/R² for El Niño vs Non-El Niño groups |
| `outputs/prediction_vs_actual.png` | Line chart: actual vs predicted demand over test period |
| `outputs/residuals.png` | Scatter plot: residuals vs predicted demand |
| `outputs/loss_curve.png` | Training and validation MSE loss per epoch |

---

## 📜 License

This project is for educational and research purposes.