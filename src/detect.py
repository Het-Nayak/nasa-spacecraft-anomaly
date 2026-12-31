"""From prediction errors to flagged anomaly ranges.

A re-implementation of the non-parametric dynamic threshold from Hundman et al. (2018),
"Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding" (KDD).
tests/compare_with_telemanom.py checks that it flags the same points as NASA's own errors.py.

One deliberate difference: Telemanom turns off the warm-up rule for channel C-2 because an
anomaly is known to sit there. That uses the test labels, so this version doesn't do it.
"""
import numpy as np
import pandas as pd

from .config import Config

DETECTOR_VERSION = 2


def _groups(mask: np.ndarray):
    """Turn a boolean array into [start, end] index pairs (inclusive)."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return [[int(s), int(e) - 1] for s, e in zip(edges[::2], edges[1::2])]


def _widen(mask: np.ndarray, r: int) -> np.ndarray:
    """True wherever a True lies within r steps."""
    n, c = len(mask), np.r_[0, np.cumsum(mask)]
    i = np.arange(n)
    return c[np.minimum(i + r + 1, n)] - c[np.maximum(i - r, 0)] > 0


def _warm_up(n: int, cfg: Config) -> int:
    """How many initial errors can't be flagged, because there is too little history to judge them."""
    if n < 1800:
        return 0
    return cfg.window if n < 2500 else 2 * cfg.window


def smooth_errors(y_true: np.ndarray, y_pred: np.ndarray, cfg: Config) -> np.ndarray:
    raw = np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))
    span = int(cfg.error_batch * cfg.error_batches * cfg.smoothing_perc)
    e = pd.Series(raw).ewm(span=span).mean().to_numpy().copy()
    # the average has no history at the start and jumps around, so use a flat value there
    e[: cfg.window] = e[: 2 * cfg.window].mean()
    return e


def find_threshold(e: np.ndarray, mu: float, sd: float, cfg: Config) -> float:
    """Pick eps = mu + z*sd that best separates 'normal' from 'anomalous' errors.

    score = (relative drop in mean + relative drop in std once errors above eps are removed)
            / (number of flagged sequences SQUARED + number of flagged points)
    """
    best_eps, best_score = mu + cfg.z_max * sd, -np.inf
    for z in np.arange(cfg.z_min, cfg.z_max, cfg.z_step):
        eps = mu + z * sd
        above = e >= eps
        if not above.any():
            continue
        flagged = _widen(above, cfg.error_buffer - 1)
        n_seq, n_points = sum(s != t for s, t in _groups(flagged)), int(flagged.sum())
        below = e[e < eps]
        score = ((mu - below.mean()) / mu + (sd - below.std()) / sd) / (n_seq ** 2 + n_points)
        if score >= best_score and n_seq <= 5 and n_points < 0.5 * len(e):
            best_score, best_eps = score, eps
    return float(best_eps)


def prune(sequences, e: np.ndarray, normal_max: float, cfg: Config):
    """Drop flagged sequences whose peak doesn't stand out (cuts false alarms).

    Peaks are sorted high to low, with the largest normal error last. Everything up to the
    last drop of at least prune_p is kept, the rest is treated as noise.
    """
    peaks = np.array([e[s:t + 1].max() for s, t in sequences])
    order = np.argsort(-peaks)
    ladder = np.r_[peaks[order], normal_max]
    keep = 0
    for i in range(len(order)):
        if (ladder[i] - ladder[i + 1]) / ladder[i] >= cfg.prune_p:
            keep = i + 1
    return [sequences[i] for i in sorted(order[:keep])]


def _flag_window(e, judged_on, y, new, known, cfg: Config):
    """Flags for one window. `e` = errors (or errors mirrored around their mean), `new` = points to decide on now."""
    mu, sd = judged_on.mean(), judged_on.std()
    out = np.zeros(len(e), dtype=bool)
    if sd == 0:
        return out, np.nan
    eps = find_threshold(e, mu, sd, cfg)
    hi, lo = np.percentile(y, [95, 5])
    peak = judged_on.max()
    big_enough = (sd > cfg.min_error * y.std() or peak > cfg.min_error * (hi - lo)) and peak > cfg.min_error
    if not big_enough:
        return out, eps
    flagged = _widen((e >= eps) & (e > cfg.min_error * (hi - lo)), cfg.error_buffer) & new
    if not flagged.any():
        return out, eps
    normal = ~(flagged | known)
    sequences = [g for g in _groups(flagged) if g[0] != g[1]]       # single points are not a sequence
    if not sequences:
        return out, eps
    for s, t in prune(sequences, e, e[normal].max() if normal.any() else 0.0, cfg):
        out[s:t + 1] = True
    return out, eps


def detect(y_true: np.ndarray, y_pred: np.ndarray, cfg: Config, offset: int = 0):
    """Returns (flagged ranges in original test indices, smoothed errors, threshold used at each point)."""
    y = np.asarray(y_true, float)
    e = smooth_errors(y, y_pred, cfg)
    n, step = len(e), cfg.error_batch
    batches = cfg.error_batches
    while int((n - step * batches) / step) < 0:         # short series: use less history
        batches -= 1
    last = int((n - step * batches) / step)

    flagged, eps_series = np.zeros(n, dtype=bool), np.full(n, np.nan)
    for i in range(last + 1):
        a, b = i * step, n if i == last else (i + batches) * step
        w = e[a:b]
        new = np.zeros(b - a, dtype=bool)               # the first window judges everything after the warm-up,
        new[_warm_up(n, cfg) if i == 0 else len(w) - step:] = True   # later ones only their newest batch
        known = flagged[a:b].copy()
        high, eps = _flag_window(w, w, y[a:b], new, known, cfg)
        # unusually LOW errors can also be an anomaly (e.g. a signal that goes flat), so mirror and repeat
        low, _ = _flag_window(2 * w.mean() - w, w, y[a:b], new, known, cfg)
        flagged[a:b] |= high | low
        eps_series[a:b][new] = eps
    return [[s + offset, t + offset] for s, t in _groups(flagged)], e, eps_series
