"""From prediction errors to flagged anomaly ranges.

Implements a simplified version of the non-parametric dynamic threshold from
Hundman et al. (2018), "Detecting Spacecraft Anomalies Using LSTMs and
Nonparametric Dynamic Thresholding" (KDD). Simplification: the threshold is
chosen once over the whole test series instead of over sliding batches.
"""
import numpy as np
import pandas as pd

from .config import Config


def smooth_errors(y_true: np.ndarray, y_pred: np.ndarray, cfg: Config) -> np.ndarray:
    raw = np.abs(y_true - y_pred)
    span = max(2, int(len(raw) * cfg.smoothing_frac))
    return pd.Series(raw).ewm(span=span).mean().to_numpy()


def _groups(flags: np.ndarray, min_gap: int = 1):
    # points less than min_gap apart end up in the same group
    """Turn a boolean array into [start, end] index pairs (inclusive)."""
    idx = np.flatnonzero(flags)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > min_gap)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return [[int(s), int(e)] for s, e in zip(starts, ends)]


def find_threshold(e: np.ndarray, cfg: Config) -> float:
    """Pick eps = mean + z*std that best separates 'normal' from 'anomalous' errors.

    Score = (relative drop in mean + relative drop in std when points above eps are removed)
            / (number of flagged sequences + number of flagged points squared)
    """
    mu, sd = e.mean(), e.std()
    if sd == 0:
        return float(e.max()) + 1.0
    best_eps, best_score = mu + cfg.z_range[1] * sd, -np.inf
    for z in np.arange(*cfg.z_range):
        eps = mu + z * sd
        below = e[e < eps]
        above = e >= eps
        n_above = int(above.sum())
        if n_above == 0 or below.size == 0:
            continue
        d_mean = (mu - below.mean()) / mu
        d_std = (sd - below.std()) / sd
        n_seq = len(_groups(above, cfg.error_buffer))
        score = (d_mean + d_std) / (n_seq + n_above ** 2)
        if score > best_score:
            best_score, best_eps = score, eps
    return float(best_eps)


def prune(sequences, e: np.ndarray, cfg: Config):
    """Drop flagged sequences whose peak error is not clearly above the next one (cuts false alarms).

    Peaks are sorted high to low and compared with each other and, last, with the largest
    error in the normal stretches (outside every flagged sequence plus its buffer).
    A sequence survives only if a drop of more than prune_p comes at or after it.
    """
    if not sequences:
        return []
    peaks = np.array([e[s:t + 1].max() for s, t in sequences])
    normal = np.ones(len(e), dtype=bool)
    for s, t in sequences:
        normal[max(0, s - cfg.error_buffer): t + cfg.error_buffer + 1] = False
    normal_max = e[normal].max() if normal.any() else 0.0
    order = np.argsort(-peaks)
    sorted_peaks = np.r_[peaks[order], normal_max]
    keep_until = -1
    for i in range(len(order)):
        drop = (sorted_peaks[i] - sorted_peaks[i + 1]) / sorted_peaks[i]
        if drop > cfg.prune_p:
            keep_until = i          # everything up to the last big drop survives
    kept = sorted(order[: keep_until + 1])
    return [sequences[i] for i in kept]


def detect(y_true: np.ndarray, y_pred: np.ndarray, cfg: Config, offset: int = 0):
    """Returns (flagged ranges in original test indices, smoothed errors, threshold)."""
    e = smooth_errors(y_true, y_pred, cfg)
    eps = find_threshold(e, cfg)
    seqs = prune(_groups(e >= eps, cfg.error_buffer), e, cfg)
    # EWMA smoothing lags the raw error, so pad each flag by the buffer (as Telemanom does)
    padded = np.zeros(len(e), dtype=bool)
    for s, t in seqs:
        padded[max(0, s - cfg.error_buffer): t + cfg.error_buffer + 1] = True
    seqs = _groups(padded)
    return [[s + offset, t + offset] for s, t in seqs], e, eps
