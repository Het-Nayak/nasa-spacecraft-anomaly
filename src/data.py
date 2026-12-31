"""Loading the SMAP / MSL telemetry and turning it into LSTM windows.

Data layout (same as the Telemanom release):
    data/train/<chan>.npy   shape (T, D) - column 0 is the sensor value, the rest are one-hot command flags
    data/test/<chan>.npy    shape (T, D)
    data/labeled_anomalies.csv  - expert-labelled anomaly ranges, as indices into the TEST array
"""
import ast
import os

import numpy as np
import pandas as pd


def load_labels(data_dir: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(data_dir, "labeled_anomalies.csv"))
    df["anomaly_sequences"] = df["anomaly_sequences"].apply(ast.literal_eval)
    return df


def load_channel(data_dir: str, chan_id: str):
    train = np.load(os.path.join(data_dir, "train", f"{chan_id}.npy")).astype("float32")
    test = np.load(os.path.join(data_dir, "test", f"{chan_id}.npy")).astype("float32")
    return train, test


def _input_windows(arr: np.ndarray, window: int, n: int) -> np.ndarray:
    idx = np.arange(window)[None, :] + np.arange(n)[:, None]
    return arr[idx]


def make_train_windows(arr: np.ndarray, window: int, n_pred: int):
    """X[i] = arr[i : i+window] (all columns); Y[i] = sensor values at i+window ... i+window+n_pred-1."""
    n = len(arr) - window - n_pred + 1
    if n <= 0:
        raise ValueError(f"series of length {len(arr)} too short for window {window} + {n_pred} predictions")
    X = _input_windows(arr, window, n)
    Y = np.stack([arr[window + k: window + k + n, 0] for k in range(n_pred)], axis=1)
    return X, Y


def make_test_windows(arr: np.ndarray, window: int):
    """One input window per test timestep from `window` on. y_true[j] is the value at timestep j + window."""
    n = len(arr) - window
    if n <= 0:
        raise ValueError(f"series of length {len(arr)} is shorter than window {window}")
    return _input_windows(arr, window, n), arr[window:, 0]


def aggregate_predictions(P: np.ndarray, how: str = "first") -> np.ndarray:
    """P[i, k] predicts timestep i + k. Reduce to one prediction per timestep.

    "first": the most recent one, made 1 step ahead (Telemanom's default).
    "mean":  the average of all predictions made for that timestep, 1 to n_pred steps ahead.
    """
    if how == "first":
        return P[:, 0]
    n, n_pred = P.shape
    total, count = np.zeros(n), np.zeros(n)
    for k in range(n_pred):
        total[k:] += P[: n - k, k]
        count[k:] += 1
    return total / count
