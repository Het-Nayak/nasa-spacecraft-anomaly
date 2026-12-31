"""A simple non-ML baseline: 'predict' each value as the rolling mean of the last window.

If the LSTM can't beat this, it isn't earning its complexity. Uses the same
threshold and scoring as the LSTM, so the comparison is fair.
"""
import numpy as np
import pandas as pd


def rolling_mean_forecast(test: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(test[:, 0])
    # value at t forecast from t-window .. t-1
    return s.shift(1).rolling(window, min_periods=1).mean().to_numpy()[window:]
