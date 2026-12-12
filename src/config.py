"""
Central configuration for paths, hyperparameters, and column names.

A single config module prevents magic strings scattered across training,
prediction, and the Streamlit app — if a path or feature name changes,
we update it once here.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
REPORTS_DIR = OUTPUTS_DIR / "reports"

WEATHER_RAW_PATH = DATA_RAW_DIR / "weather.csv"
POWER_RAW_PATH = DATA_RAW_DIR / "power.csv"
FINAL_DATASET_PATH = DATA_PROCESSED_DIR / "final_dataset.csv"
ENGINEERED_DATASET_PATH = DATA_PROCESSED_DIR / "engineered_dataset.csv"

MODEL_PATH = OUTPUTS_DIR / "best_model.keras"
SCALER_PATH = OUTPUTS_DIR / "scaler.pkl"
FEATURE_COLUMNS_PATH = OUTPUTS_DIR / "feature_columns.pkl"
DATABASE_PATH = MODELS_DIR / "predictions.db"
TRAINING_HISTORY_PATH = OUTPUTS_DIR / "training_history.csv"
METRICS_PATH = REPORTS_DIR / "evaluation_metrics.json"
EL_NINO_COMPARISON_PATH = OUTPUTS_DIR / "el_nino_comparison.json"
TEST_PREDICTIONS_PATH = OUTPUTS_DIR / "test_predictions.csv"

# ---------------------------------------------------------------------------
# Target & column mappings
# ---------------------------------------------------------------------------
TARGET_COLUMN = "Energy_Demand"

WEATHER_RENAME_MAP = {
    "T2M": "Avg_Temperature",
    "T2M_MAX": "Max_Temperature",
    "T2M_MIN": "Min_Temperature",
    "T2MDEW": "Dew_Point",
    "WS10M": "Wind_Speed",
    "ALLSKY_SFC_SW_DWN": "Solar_Radiation",
    "CLOUD_AMT": "Cloud_Cover",
}

# Wind components are redundant once WS10M (scalar speed) is kept.
DROP_WEATHER_COLUMNS = ["U10M", "V10M"]

# ---------------------------------------------------------------------------
# Feature engineering constants
# ---------------------------------------------------------------------------
# IMD heatwave criterion for plains (Maharashtra): daily max temp >= 40 C.
IMD_HEATWAVE_THRESHOLD_C = 40.0

LAG_PERIODS = [1, 3, 7]
ROLLING_WINDOW = 7
MIN_ROWS_AFTER_FEATURES = 1000

# Known El Niño years used for comparative evaluation (not model inputs).
EL_NINO_YEARS = {2014, 2015, 2016, 2018, 2019, 2023, 2024}

# Columns kept alongside sequences for grouping / dashboard metadata only.
METADATA_COLUMNS = {"date", "year", "el_nino_flag"}

# ---------------------------------------------------------------------------
# Model & training hyperparameters
# ---------------------------------------------------------------------------
LOOKBACK_DAYS = 30
TRAIN_RATIO = 0.70
VAL_RATIO = 0.116
TEST_RATIO = 0.184

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-3
PATIENCE = 15

RANDOM_SEED = 42
