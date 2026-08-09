"""
Phase 7 — BiLSTM model architecture.

Bidirectional LSTM reads each 30-day window in both forward and backward
direction, helping the model weigh recent demand trends against same-day
weather spikes — useful when lag/rolling features already encode history.
"""

from __future__ import annotations

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, LSTM
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from src.config import LEARNING_RATE


def build_bilstm_model(input_shape: tuple[int, int]) -> Model:
    """
    Build the project BiLSTM regression model.

    Architecture:
        Input (lookback, n_features)
          -> Bidirectional LSTM(128)
          -> Dropout(0.3)
          -> Bidirectional LSTM(64)
          -> Dense(32, relu)
          -> Dense(1)   # next-day demand

    Parameters
    ----------
    input_shape : tuple[int, int]
        (LOOKBACK_DAYS, n_features)
    """
    timesteps, n_features = input_shape
    if timesteps < 1 or n_features < 1:
        raise ValueError(f"Invalid input_shape {input_shape}. Expected (timesteps, features).")

    model = Sequential(
        [
            Bidirectional(LSTM(128, return_sequences=True), input_shape=(timesteps, n_features)),
            Dropout(0.3),
            Bidirectional(LSTM(64)),
            Dropout(0.3),
            Dense(32, activation="relu"),
            Dense(1),
        ],
        name="maharashtra_demand_bilstm",
    )

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=["mae"],
    )
    return model
