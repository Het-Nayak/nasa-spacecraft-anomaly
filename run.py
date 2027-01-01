"""Train one LSTM per SMAP / MSL channel, save its predictions, then threshold and score them.

Examples:
    python run.py                         # all channels
    python run.py --channels P-1 S-1 E-1  # quick test
    python run.py --resume                # skip channels that already have saved predictions
"""
import argparse
import os
import time

import numpy as np

from src.config import Config
from src.data import load_channel, load_labels, make_test_windows, make_train_windows
from src.detect import detect
from src.evaluate import lstm_forecast, save_and_print, score_all


def train_channel(chan: str, cfg: Config, path: str) -> int:
    from src.model import predict, train_model           # TensorFlow is slow to import, so only when training
    train, test = load_channel(cfg.data_dir, chan)
    model, epochs = train_model(*make_train_windows(train, cfg.window, cfg.n_predictions), cfg)
    X, y = make_test_windows(test, cfg.window)
    saved = {"y_true": y, "y_pred_all": predict(model, X).astype("float32"), "window": cfg.window}
    saved["y_pred"] = lstm_forecast(saved, cfg)
    _, saved["errors"], saved["eps"] = detect(y, saved["y_pred"], cfg)
    # write to a temporary name first, so a disconnect can't leave a half-written file behind
    np.savez_compressed(path + ".tmp.npz", **saved)
    os.replace(path + ".tmp.npz", path)
    return epochs


def is_done(path: str) -> bool:
    if not os.path.exists(path):
        return False
    with np.load(path) as f:
        return "y_pred_all" in f                         # v1 files don't have this


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--spacecraft", choices=["SMAP", "MSL"])
    ap.add_argument("--channels", nargs="*")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seed", type=int, help="random seed for training (use one --out-dir per seed)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = Config(data_dir=args.data_dir)
    if args.epochs:
        cfg.epochs = args.epochs
    if args.seed is not None:
        cfg.seed = args.seed
    os.makedirs(os.path.join(args.out_dir, "channels"), exist_ok=True)

    labels = load_labels(cfg.data_dir)
    if args.spacecraft:
        labels = labels[labels.spacecraft == args.spacecraft]
    if args.channels:
        labels = labels[labels.chan_id.isin(args.channels)]

    channels, start = list(labels.chan_id.unique()), time.time()
    for i, chan in enumerate(channels, 1):
        path, t0 = os.path.join(args.out_dir, "channels", f"{chan}.npz"), time.time()
        if args.resume and is_done(path):
            print(f"[{i}/{len(channels)}] {chan:5s} already done", flush=True)
            continue
        epochs = train_channel(chan, cfg, path)
        print(f"[{i}/{len(channels)}] {chan:5s} trained, {epochs} epochs, {time.time() - t0:.0f}s", flush=True)

    print(f"\nTraining done in {(time.time() - start) / 60:.1f} min\n")
    save_and_print(score_all(labels, args.out_dir, cfg), args.out_dir)


if __name__ == "__main__":
    main()
