"""Compare finished runs that differ only in their random seed: precision, recall and F1 per seed, mean and spread.

    python run.py --seed 1 --out-dir results_seeds/seed_1    # and so on for each seed
    python seeds.py results_seeds
"""
import argparse
import glob
import json
import os
import re

import pandas as pd

from src.evaluate import _overlaps

METRICS = ["precision", "recall", "f1"]


def finished_seeds(root: str) -> dict:
    """{seed: folder}. summary.csv is only written once every channel of a run is scored."""
    found = {}
    for path in glob.glob(os.path.join(root, "seed_*", "summary.csv")):
        folder = os.path.dirname(path)
        found[int(re.search(r"seed_(\d+)$", folder).group(1))] = folder
    return dict(sorted(found.items()))


def caught(folder: str) -> pd.Series:
    """True / False for each labelled anomaly: did the LSTM flag it?"""
    out = {}
    for i, row in enumerate(pd.read_csv(os.path.join(folder, "per_channel.csv")).itertuples()):
        flags = json.loads(row.lstm_flags)
        for a in json.loads(row.labelled):
            out[(i, row.chan_id, *a)] = any(_overlaps(a, f) for f in flags)
    return pd.Series(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder that holds seed_1/, seed_2/, ...")
    args = ap.parse_args()
    runs = finished_seeds(args.root)
    if not runs:
        raise SystemExit(f"No finished seeds in {args.root} yet")

    totals = {s: pd.read_csv(os.path.join(d, "summary.csv")).query("spacecraft == 'Total'").set_index("method")
              for s, d in runs.items()}
    lstm = pd.DataFrame({s: t.loc["LSTM"] for s, t in totals.items()}).T.drop(columns="spacecraft")
    lstm = lstm.astype({"tp": int, "fp": int, "fn": int, **{m: float for m in METRICS}})
    lstm.index.name = "seed"
    lstm.to_csv(os.path.join(args.root, "seeds.csv"))

    print(f"LSTM, {len(runs)} finished seed(s): {list(runs)}\n")
    print(lstm.to_string(), "\n")
    spread = lstm[METRICS].agg(["mean", "std", "min", "max"]).round(3)      # std is the sample std (n - 1)
    print(spread.to_string(), "\n")

    print("Baselines (no training, so the same for every seed):")
    base = next(iter(totals.values())).drop(index="LSTM")
    print(base[["tp", "fp", "fn", *METRICS]].to_string(), "\n")
    for name, f1 in base.f1.items():
        print(f"Seeds where the LSTM's F1 is above the {name.lower()}: {(lstm.f1 > f1).sum()} of {len(lstm)}")

    hits = pd.DataFrame({s: caught(d) for s, d in runs.items()}).sum(axis=1)
    n = len(runs)
    print(f"\nLabelled anomalies caught by every seed: {(hits == n).sum()}, by some: {((hits > 0) & (hits < n)).sum()}, "
          f"by none: {(hits == 0).sum()} (of {len(hits)})")


if __name__ == "__main__":
    main()
