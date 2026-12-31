"""Re-run only the threshold + scoring step on saved predictions (no retraining).

Use it to try other threshold settings in seconds:
    python rescore.py --prune-p 0.10 --error-buffer 50
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from run import report
from src.baseline import rolling_mean_forecast
from src.config import Config
from src.data import load_channel
from src.detect import detect
from src.evaluate import score_channel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--prune-p", type=float)
    ap.add_argument("--error-buffer", type=int)
    ap.add_argument("--smoothing-frac", type=float)
    args = ap.parse_args()

    cfg = Config(data_dir=args.data_dir)
    for name in ("prune_p", "error_buffer", "smoothing_frac"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))

    df = pd.read_csv(os.path.join(args.out_dir, "per_channel.csv"))
    for i, row in df.iterrows():
        d = np.load(os.path.join(args.out_dir, "channels", f"{row.chan_id}.npz"))
        labelled = json.loads(row.labelled)
        flags = detect(d["y_true"], d["y_pred"], cfg, offset=int(d["window"]))[0]
        _, test = load_channel(cfg.data_dir, row.chan_id)
        base = detect(d["y_true"], rolling_mean_forecast(test, int(d["window"])), cfg,
                      offset=int(d["window"]))[0]
        df.loc[i, "lstm_flags"], df.loc[i, "base_flags"] = json.dumps(flags), json.dumps(base)
        for prefix, f in (("lstm", flags), ("base", base)):
            for k, v in score_channel(f, labelled).items():
                df.loc[i, f"{prefix}_{k}"] = v
    df.to_csv(os.path.join(args.out_dir, "per_channel.csv"), index=False)
    summary = report(df)
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
