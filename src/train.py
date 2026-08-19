"""
Phase 8 — Train the BiLSTM on engineered features.

Loads engineered_dataset.csv, scales features (fit on train only), builds
30-day sequences, trains the model, and saves artifacts to outputs/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BATCH_SIZE,
    ENGINEERED_DATASET_PATH,
    EPOCHS,
    FEATURE_COLUMNS_PATH,
    LOOKBACK_DAYS,
    MODEL_PATH,
    OUTPUTS_DIR,
    PATIENCE,
    RANDOM_SEED,
    SCALER_PATH,
    TARGET_COLUMN,
    TRAIN_RATIO,
    TRAINING_HISTORY_PATH,
    VAL_RATIO,
)
from src.model import build_bilstm_model
from src.scaler import (
    fit_scalers,
    get_feature_columns,
    save_scaler_bundle,
    transform_features,
    transform_target,
)
from src.sequence import create_sequences, time_series_split


def prepare_split_sequences(
    df: pd.DataFrame,
    feature_columns: list[str],
    scaler_bundle: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale a chronological split and convert it to (X, y) tensors."""
    features_scaled = transform_features(scaler_bundle, df[feature_columns])
    target_scaled = transform_target(scaler_bundle, df[TARGET_COLUMN]).ravel()
    return create_sequences(features_scaled, target_scaled, lookback=LOOKBACK_DAYS)


def main() -> None:
    """CLI entry point for model training."""
    np.random.seed(RANDOM_SEED)

    if not ENGINEERED_DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Engineered dataset not found: {ENGINEERED_DATASET_PATH.resolve()}. "
            "Run feature engineering first."
        )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ENGINEERED_DATASET_PATH, parse_dates=["date"])
    train_df, val_df, test_df = time_series_split(df, TRAIN_RATIO, VAL_RATIO)

    feature_columns = get_feature_columns(df)
    scaler_bundle = fit_scalers(train_df[feature_columns], train_df[TARGET_COLUMN])

    x_train, y_train = prepare_split_sequences(train_df, feature_columns, scaler_bundle)
    x_val, y_val = prepare_split_sequences(val_df, feature_columns, scaler_bundle)

    print("=" * 72)
    print("PHASE 8 — BiLSTM TRAINING")
    print("=" * 72)
    print(f"Train sequences : {len(x_train):,}")
    print(f"Val sequences   : {len(x_val):,}")
    print(f"Test rows held  : {len(test_df):,} (for predict.py)")
    print(f"Features        : {len(feature_columns)}")
    print(f"Lookback days   : {LOOKBACK_DAYS}")
    print("=" * 72)

    model = build_bilstm_model(input_shape=(LOOKBACK_DAYS, len(feature_columns)))

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    save_scaler_bundle(
        scaler_bundle,
        feature_columns,
        scaler_path=SCALER_PATH,
        feature_columns_path=FEATURE_COLUMNS_PATH,
    )

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(TRAINING_HISTORY_PATH, index=False)

    final_train_loss = history_df["loss"].iloc[-1]
    final_val_loss = history_df["val_loss"].iloc[-1]
    best_val_loss = history_df["val_loss"].min()

    print("\n" + "=" * 72)
    print("TRAINING COMPLETE")
    print("=" * 72)
    print(f"Final training loss   : {final_train_loss:.6f}")
    print(f"Final validation loss : {final_val_loss:.6f}")
    print(f"Best validation loss  : {best_val_loss:.6f}")
    print(f"Model saved           : {MODEL_PATH.resolve()}")
    print(f"Scaler saved          : {SCALER_PATH.resolve()}")
    print(f"History saved         : {TRAINING_HISTORY_PATH.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nTRAINING FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
