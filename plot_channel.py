"""Plot one channel: telemetry vs LSTM prediction, smoothed error vs threshold,
expert-labelled anomalies (green) and the detector's flags (red).

    python plot_channel.py P-1 --out-dir results     # saves results/plots/P-1.png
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
    df = pd.read_csv(os.path.join(args.out_dir, "per_channel.csv"))
    rows = df[df.chan_id == args.chan_id]                # P-2 has two label rows
    labelled = [r for cell in rows.labelled for r in json.loads(cell)]
    flags = json.loads(rows.lstm_flags.iloc[0])
    t = np.arange(len(d["y_true"])) + int(d["window"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(t, d["y_true"], lw=0.8, color="#333333", label="telemetry")
    ax1.plot(t, d["y_pred"], lw=0.8, color="#1f77b4", alpha=0.8, label="LSTM prediction")
    ax2.plot(t, d["errors"], lw=0.8, color="#555555", label="smoothed error")
    ax2.plot(t, np.broadcast_to(d["eps"], t.shape), color="#d62728", ls="--", lw=1, label="threshold")
    for ax in (ax1, ax2):
        for i, (s, e) in enumerate(labelled):
            ax.axvspan(s, e, color="#2ca02c", alpha=0.25, lw=0, label="labelled anomaly" if i == 0 else None)
        for i, (s, e) in enumerate(flags):
            ax.axvspan(s, e, ymin=0, ymax=0.05, color="#d62728", lw=0, label="flagged by LSTM" if i == 0 else None)
        ax.spines[["top", "right"]].set_visible(False)

    tp, fp, fn = (int(rows[f"lstm_{k}"].sum()) for k in ("tp", "fp", "fn"))
    ax1.set_title(f"{args.chan_id} ({rows.spacecraft.iloc[0]}): {tp} caught, {fn} missed, {fp} false alarms",
                  loc="left", pad=26)
    ax1.set_ylabel("scaled value")
    ax2.set_ylabel("error")
    ax2.set_xlabel("test timestep")
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1), fontsize=8, ncol=4, frameon=False)
    handles, names = ax2.get_legend_handles_labels()
    ax2.legend(handles[:2], names[:2], loc="lower left", bbox_to_anchor=(0, 1), fontsize=8, ncol=2, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.join(args.out_dir, "plots"), exist_ok=True)
    path = os.path.join(args.out_dir, "plots", f"{args.chan_id}.png")
    fig.savefig(path, dpi=130)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
