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


def make_windows(arr: np.ndarray, window: int):
    """X[i] = arr[i : i+window] (all columns), y[i] = arr[i+window, 0] (the sensor value).

    Prediction i therefore belongs to timestep i + window of the original series.
    """
    n = len(arr) - window
    if n <= 0:
        raise ValueError(f"series of length {len(arr)} is shorter than window {window}")
    idx = np.arange(window)[None, :] + np.arange(n)[:, None]
    X = arr[idx]
    y = arr[window:, 0]
    return X, y


def labels_to_mask(sequences, length: int) -> np.ndarray:
    mask = np.zeros(length, dtype=bool)
    for start, end in sequences:
        mask[start:end + 1] = True
    return mask
