"""
Phase 9 — Evaluate the trained BiLSTM on the held-out test set.

Computes overall metrics and El Niño vs Non-El Niño comparisons, saves plots
and JSON results to outputs/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import load_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    EL_NINO_COMPARISON_PATH,
    ENGINEERED_DATASET_PATH,
    LOOKBACK_DAYS,
    MODEL_PATH,
    OUTPUTS_DIR,
    TARGET_COLUMN,
    TEST_PREDICTIONS_PATH,
    TRAIN_RATIO,
    TRAINING_HISTORY_PATH,
    VAL_RATIO,
)
from src.scaler import inverse_transform_target, load_scaler_bundle, transform_features, transform_target
from src.sequence import create_sequences, time_series_split


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Return MAE, RMSE, MAPE, R2, and average demand for a prediction group."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / np.clip(actual, 1e-6, None))) * 100.0)
    r2 = float(r2_score(actual, predicted))
    avg_demand = float(np.mean(actual))

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 4),
        "R2": round(r2, 4),
        "avg_demand": round(avg_demand, 4),
    }


def build_test_prediction_frame(
    test_df: pd.DataFrame,
    feature_columns: list[str],
    scaler_bundle: dict,
    model,
) -> pd.DataFrame:
    """Run inference on the chronological test split with aligned metadata."""
    features_scaled = transform_features(scaler_bundle, test_df[feature_columns])
    target_scaled = transform_target(scaler_bundle, test_df[TARGET_COLUMN]).ravel()
    x_test, y_test_scaled = create_sequences(features_scaled, target_scaled, lookback=LOOKBACK_DAYS)

    y_pred_scaled = model.predict(x_test, verbose=0).ravel()
    y_actual = inverse_transform_target(scaler_bundle, y_test_scaled)
    y_pred = inverse_transform_target(scaler_bundle, y_pred_scaled)

    target_start = LOOKBACK_DAYS
    aligned = test_df.iloc[target_start : target_start + len(y_actual)].copy()
    aligned["actual_demand"] = y_actual
    aligned["predicted_demand"] = y_pred
    aligned["residual"] = aligned["actual_demand"] - aligned["predicted_demand"]
    return aligned.reset_index(drop=True)


def save_prediction_plots(predictions: pd.DataFrame) -> None:
    """Save overall prediction, loss, and residual plots to outputs/."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.plot(predictions["date"], predictions["actual_demand"], label="Actual", linewidth=1.5)
    plt.plot(predictions["date"], predictions["predicted_demand"], label="Predicted", linewidth=1.5)
    plt.title("Prediction vs Actual — Test Set")
    plt.xlabel("Date")
    plt.ylabel("Energy Demand (GWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "prediction_vs_actual.png", dpi=150)
    plt.close()

    plt.figure(figsize=(12, 5))
    plt.scatter(predictions["predicted_demand"], predictions["residual"], alpha=0.6, s=18)
    plt.axhline(0, color="red", linestyle="--", linewidth=1)
    plt.title("Residual Plot — Test Set")
    plt.xlabel("Predicted Demand (GWh)")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "residuals.png", dpi=150)
    plt.close()

    if TRAINING_HISTORY_PATH.is_file():
        history = pd.read_csv(TRAINING_HISTORY_PATH)
        plt.figure(figsize=(10, 5))
        plt.plot(history["loss"], label="Training Loss")
        plt.plot(history["val_loss"], label="Validation Loss")
        plt.title("Training and Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUTS_DIR / "loss_curve.png", dpi=150)
        plt.close()


def main() -> None:
    """CLI entry point for test-set evaluation."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH.resolve()}. Run train.py first.")
    if not ENGINEERED_DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Engineered dataset not found: {ENGINEERED_DATASET_PATH.resolve()}."
        )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    scaler_bundle, feature_columns = load_scaler_bundle()
    model = load_model(MODEL_PATH)

    df = pd.read_csv(ENGINEERED_DATASET_PATH, parse_dates=["date"])
    _, _, test_df = time_series_split(df, TRAIN_RATIO, VAL_RATIO)
    predictions = build_test_prediction_frame(test_df, feature_columns, scaler_bundle, model)

    predictions.to_csv(TEST_PREDICTIONS_PATH, index=False)
    save_prediction_plots(predictions)

    if "el_nino_flag" not in predictions.columns:
        raise ValueError("el_nino_flag column missing — re-run feature engineering.")

    el_nino_mask = predictions["el_nino_flag"] == 1
    comparison = {
        "El Nino years": compute_metrics(
            predictions.loc[el_nino_mask, "actual_demand"],
            predictions.loc[el_nino_mask, "predicted_demand"],
        ),
        "Non-El Nino years": compute_metrics(
            predictions.loc[~el_nino_mask, "actual_demand"],
            predictions.loc[~el_nino_mask, "predicted_demand"],
        ),
    }

    with EL_NINO_COMPARISON_PATH.open("w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2)

    overall = compute_metrics(predictions["actual_demand"], predictions["predicted_demand"])

    print("=" * 72)
    print("PHASE 9 — TEST SET EVALUATION")
    print("=" * 72)
    print(f"Test predictions : {len(predictions):,}")
    print(f"Overall MAE        : {overall['MAE']:.4f} GWh")
    print(f"Overall RMSE       : {overall['RMSE']:.4f} GWh")
    print(f"Overall MAPE       : {overall['MAPE']:.4f}%")
    print(f"Overall R2         : {overall['R2']:.4f}")
    print("-" * 72)
    print("El Nino vs Non-El Nino comparison saved to:")
    print(f"  {EL_NINO_COMPARISON_PATH.resolve()}")
    print("=" * 72)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPREDICTION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
