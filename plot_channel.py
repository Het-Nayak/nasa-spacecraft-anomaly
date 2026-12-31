"""Plot one channel: telemetry vs LSTM prediction, smoothed error vs threshold,
expert-labelled anomalies (green) and the detector's flags (red).

    python plot_channel.py P-1            # saves results/plots/P-1.png
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chan_id")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    d = np.load(os.path.join(args.out_dir, "channels", f"{args.chan_id}.npz"))
    row = pd.read_csv(os.path.join(args.out_dir, "per_channel.csv")).set_index("chan_id").loc[args.chan_id]
    offset = int(d["window"])
    t = np.arange(len(d["y_true"])) + offset

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(t, d["y_true"], lw=0.8, color="#333333", label="telemetry")
    ax1.plot(t, d["y_pred"], lw=0.8, color="#1f77b4", alpha=0.8, label="LSTM prediction")
    ax2.plot(t, d["errors"], lw=0.8, color="#555555", label="smoothed error")
    ax2.axhline(float(d["eps"]), color="#d62728", ls="--", lw=1, label="threshold")

    for ax in (ax1, ax2):
        for i, (s, e) in enumerate(json.loads(row["labelled"])):
            ax.axvspan(s, e, color="#2ca02c", alpha=0.25, label="labelled anomaly" if i == 0 and ax is ax1 else None)
        for i, (s, e) in enumerate(json.loads(row["lstm_flags"])):
            ax.axvspan(s, e, ymin=0, ymax=0.06, color="#d62728",
                       label="flagged by LSTM" if i == 0 and ax is ax1 else None)

    ax1.set_title(f"{args.chan_id} ({row['spacecraft']}): TP={row['lstm_tp']} FP={row['lstm_fp']} FN={row['lstm_fn']}")
    ax1.set_ylabel("scaled value")
    ax2.set_ylabel("error")
    ax2.set_xlabel("test timestep")
    ax1.legend(loc="upper left", fontsize=8, ncol=4)
    ax2.legend(loc="upper left", fontsize=8)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.join(args.out_dir, "plots"), exist_ok=True)
    path = os.path.join(args.out_dir, "plots", f"{args.chan_id}.png")
    fig.savefig(path, dpi=130)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
