"""Threshold and score saved predictions again, without retraining. Results go to a separate folder.

    python rescore.py --pred-dir results --out-dir results_mean --aggregate mean
"""
import argparse
import os

from src.config import Config
from src.data import load_labels
from src.evaluate import save_and_print, score_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--pred-dir", required=True, help="folder that holds channels/*.npz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--aggregate", choices=["first", "mean"], default="first")
    args = ap.parse_args()
    if os.path.abspath(args.pred_dir) == os.path.abspath(args.out_dir):
        ap.error("--out-dir must differ from --pred-dir, so the original results are not overwritten")

    cfg = Config(data_dir=args.data_dir, aggregate=args.aggregate)
    save_and_print(score_all(load_labels(cfg.data_dir), args.pred_dir, cfg), args.out_dir)


if __name__ == "__main__":
    main()
