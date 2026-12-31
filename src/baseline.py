"""Two forecasts that need no training. They get the same threshold and scoring as the LSTM.

If the LSTM can't beat these, it isn't earning its complexity.
"""
import numpy as np
import pandas as pd


def rolling_mean_forecast(test: np.ndarray, window: int) -> np.ndarray:
    """Value at t = mean of the values from t-window to t-1."""
    return pd.Series(test[:, 0]).shift(1).rolling(window, min_periods=1).mean().to_numpy()[window:]


def last_value_forecast(test: np.ndarray, window: int) -> np.ndarray:
    """Value at t = value at t-1."""
    return test[window - 1:-1, 0]
