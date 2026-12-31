"""Sequence-level scoring, as in the Telemanom paper.

- A labelled anomaly counts as a true positive if ANY flagged range overlaps it.
- A labelled anomaly with no overlapping flag is a false negative.
- A flagged range that overlaps no labelled anomaly is a false positive.
Point-wise accuracy would be meaningless here: most timesteps are normal.
"""
import json
import os

import numpy as np
import pandas as pd

from .baseline import last_value_forecast, rolling_mean_forecast
from .config import Config
from .data import aggregate_predictions, load_channel
from .detect import detect

METHODS = {"lstm": "LSTM", "mean": "Rolling-mean baseline", "last": "Last-value baseline"}


def _overlaps(a, b) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def score_channel(predicted, labelled):
    tp = sum(any(_overlaps(l, p) for p in predicted) for l in labelled)
    fp = sum(not any(_overlaps(p, l) for l in labelled) for p in predicted)
    return {"tp": tp, "fp": fp, "fn": len(labelled) - tp}


def summarise(tp: int, fp: int, fn: int) -> dict:
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
            "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
            "f1": round(2 * tp / (2 * tp + fp + fn), 3) if tp + fp + fn else 0.0}


def lstm_forecast(saved, cfg: Config) -> np.ndarray:
    """v2 files hold all 10 predictions per step; v1 files hold one."""
    if "y_pred_all" in saved:
        return aggregate_predictions(saved["y_pred_all"], cfg.aggregate)
    return saved["y_pred"]


def score_all(labels: pd.DataFrame, pred_dir: str, cfg: Config) -> pd.DataFrame:
    """Threshold and score saved predictions for every label row. The baselines get the same treatment."""
    rows, cache = [], {}
    for row in labels.itertuples():                      # P-2 has two label rows, so cache per channel
        if row.chan_id not in cache:
            saved = np.load(os.path.join(pred_dir, "channels", f"{row.chan_id}.npz"))
            _, test = load_channel(cfg.data_dir, row.chan_id)
            y, w = saved["y_true"], int(saved["window"])
            forecasts = {"lstm": lstm_forecast(saved, cfg), "mean": rolling_mean_forecast(test, w),
                         "last": last_value_forecast(test, w)}
            cache[row.chan_id] = {m: (detect(y, f, cfg, offset=w)[0], float(np.abs(y - f).mean()))
                                  for m, f in forecasts.items()}
        out = {"chan_id": row.chan_id, "spacecraft": row.spacecraft, "labelled": json.dumps(row.anomaly_sequences)}
        for m, (flags, mae) in cache[row.chan_id].items():
            out[f"{m}_flags"], out[f"{m}_mae"] = json.dumps(flags), mae
            out.update({f"{m}_{k}": v for k, v in score_channel(flags, row.anomaly_sequences).items()})
        rows.append(out)
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, part in [("SMAP", df[df.spacecraft == "SMAP"]), ("MSL", df[df.spacecraft == "MSL"]), ("Total", df)]:
        if part.empty:
            continue
        for m, label in METHODS.items():
            rows.append({"spacecraft": name, "method": label,
                         **summarise(*(int(part[f"{m}_{k}"].sum()) for k in ("tp", "fp", "fn")))})
    return pd.DataFrame(rows)


def f1_difference(df: pd.DataFrame, other: str, n_boot: int = 5000, seed: int = 0):
    """LSTM F1 minus another method's F1, with a 95% interval from resampling channels.

    If the interval contains 0, this data can't tell the two methods apart.
    """
    channels = df.groupby("chan_id")[[f"{m}_{k}" for m in ("lstm", other) for k in ("tp", "fp", "fn")]].sum().to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(channels), (n_boot, len(channels)))

    def diff(c):
        f = [2 * c[..., i] / np.maximum(2 * c[..., i] + c[..., i + 1] + c[..., i + 2], 1) for i in (0, 3)]
        return f[0] - f[1]

    lo, hi = np.percentile(diff(channels[pick].sum(axis=1)), [2.5, 97.5])
    return float(diff(channels.sum(axis=0))), float(lo), float(hi)


def save_and_print(df: pd.DataFrame, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "per_channel.csv"), index=False)
    summary = report(df)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False), "\n")
    for m in ("mean", "last"):
        d, lo, hi = f1_difference(df, m)
        verdict = "no clear difference" if lo <= 0 <= hi else ("LSTM better" if d > 0 else "LSTM worse")
        print(f"F1, LSTM minus {METHODS[m]}: {d:+.3f}  (95% interval {lo:+.3f} to {hi:+.3f}) -> {verdict}")
