"""Builds a tiny fake dataset in the real layout, so the pipeline can be tested without downloading NASA data.

    python tests/make_synthetic.py --out data_synthetic
    python run.py --data-dir data_synthetic --epochs 3
"""
import argparse
import os

import numpy as np
import pandas as pd


def channel(rng, n, n_cmds=4):
    t = np.arange(n)
    signal = np.sin(2 * np.pi * t / 100) + 0.3 * np.sin(2 * np.pi * t / 23) + rng.normal(0, 0.05, n)
    cmds = np.zeros((n, n_cmds), dtype="float32")
    cmds[rng.integers(0, n, n // 50), rng.integers(0, n_cmds, n // 50)] = 1
    return np.column_stack([signal, cmds]).astype("float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synthetic")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    for sub in ("train", "test"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    rows = []
    for chan, craft, kind in [("A-1", "SMAP", "spike"), ("B-1", "MSL", "shift"), ("C-1", "SMAP", "long")]:
        train, test = channel(rng, 2000), channel(rng, 6000 if kind == "long" else 2500)
        if kind == "spike":
            seqs = [[1200, 1215]]
            test[1200:1216, 0] += 3.0                     # point anomaly
        elif kind == "long":
            seqs = [[3000, 5000]]
            test[3000:5001, 0] = 0.5 + 0.4 * test[3000:5001, 0]  # long level shift + damping, a third of the series
        else:
            seqs = [[1800, 1950]]
            test[1800:1951, 0] = 0.2 * test[1800:1951, 0]  # contextual: oscillation collapses
        np.save(os.path.join(args.out, "train", f"{chan}.npy"), train)
        np.save(os.path.join(args.out, "test", f"{chan}.npy"), test)
        rows.append({"chan_id": chan, "spacecraft": craft, "anomaly_sequences": str(seqs),
                     "class": "[synthetic]", "num_values": len(test)})
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "labeled_anomalies.csv"), index=False)
    print(f"wrote synthetic data to {args.out}/")


if __name__ == "__main__":
    main()
