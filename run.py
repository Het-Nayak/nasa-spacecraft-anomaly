"""Train and evaluate the LSTM anomaly detector on every (or selected) SMAP / MSL channel.

Examples:
    python run.py                         # all 82 channels
    python run.py --spacecraft SMAP       # one spacecraft
    python run.py --channels P-1 S-1 E-1  # quick test
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src.baseline import rolling_mean_forecast
from src.config import Config
from src.data import load_channel, load_labels, make_windows
from src.detect import detect
from src.evaluate import score_channel, summarise
from src.model import predict, train_model


def run_channel(row, cfg: Config, out_dir: str):
    chan = row.chan_id
    train, test = load_channel(cfg.data_dir, chan)
    X_tr, y_tr = make_windows(train, cfg.window)
    X_te, y_te = make_windows(test, cfg.window)

    model = train_model(X_tr, y_tr, cfg)
    y_hat = predict(model, X_te)
    lstm_flags, errors, eps = detect(y_te, y_hat, cfg, offset=cfg.window)

    base_hat = rolling_mean_forecast(test, cfg.window)
    base_flags, _, _ = detect(y_te, base_hat, cfg, offset=cfg.window)

    labelled = row.anomaly_sequences
    np.savez_compressed(os.path.join(out_dir, "channels", f"{chan}.npz"),
                        y_true=y_te, y_pred=y_hat, errors=errors, eps=eps, window=cfg.window)
    return {
        "chan_id": chan, "spacecraft": row.spacecraft,
        "labelled": json.dumps(labelled),
        "lstm_flags": json.dumps(lstm_flags),
        "base_flags": json.dumps(base_flags),
        **{f"lstm_{k}": v for k, v in score_channel(lstm_flags, labelled).items()},
        **{f"base_{k}": v for k, v in score_channel(base_flags, labelled).items()},
    }


def report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, part in [("SMAP", df[df.spacecraft == "SMAP"]),
                       ("MSL", df[df.spacecraft == "MSL"]), ("Total", df)]:
        if part.empty:
            continue
        for method in ("lstm", "base"):
            counts = {k: int(part[f"{method}_{k}"].sum()) for k in ("tp", "fp", "fn")}
            rows.append({"spacecraft": name, "method": "LSTM" if method == "lstm" else "Rolling-mean baseline",
                         **summarise(counts)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--spacecraft", choices=["SMAP", "MSL"])
    ap.add_argument("--channels", nargs="*")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--resume", action="store_true", help="skip channels already in per_channel.csv")
    args = ap.parse_args()

    cfg = Config(data_dir=args.data_dir)
    if args.epochs:
        cfg.epochs = args.epochs
    os.makedirs(os.path.join(args.out_dir, "channels"), exist_ok=True)

    labels = load_labels(cfg.data_dir)
    if args.spacecraft:
        labels = labels[labels.spacecraft == args.spacecraft]
    if args.channels:
        labels = labels[labels.chan_id.isin(args.channels)]

    results, start = [], time.time()
    done_path = os.path.join(args.out_dir, "per_channel.csv")
    if args.resume and os.path.exists(done_path):
        results = pd.read_csv(done_path).to_dict("records")
        done = {r["chan_id"] for r in results}
        labels = labels[~labels.chan_id.isin(done)]
        print(f"resuming: {len(done)} channels already done, {len(labels)} to go")
    for i, row in enumerate(labels.itertuples(), 1):
        t0 = time.time()
        res = run_channel(row, cfg, args.out_dir)
        results.append(res)
        print(f"[{i}/{len(labels)}] {row.chan_id:6s} {row.spacecraft:4s} "
              f"LSTM tp={res['lstm_tp']} fp={res['lstm_fp']} fn={res['lstm_fn']} | "
              f"base tp={res['base_tp']} fp={res['base_fp']} fn={res['base_fn']} "
              f"({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(results).to_csv(done_path, index=False)

    summary = report(pd.DataFrame(results))
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)
    print(f"\nDone in {(time.time() - start) / 60:.1f} min\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
