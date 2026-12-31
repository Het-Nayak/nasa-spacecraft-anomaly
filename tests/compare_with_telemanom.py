"""Check src/detect.py against NASA's own threshold code on many random series.

    curl -o /tmp/tele_errors.py https://raw.githubusercontent.com/khundman/telemanom/master/telemanom/errors.py
    pip install more-itertools
    python tests/compare_with_telemanom.py /tmp/tele_errors.py
"""
import os
import sys
import tempfile
import types
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.config import Config  # noqa: E402
from src.detect import detect  # noqa: E402


def random_case(rng):
    n = int(rng.integers(900, 9000))
    t = np.arange(n)
    y = np.sin(2 * np.pi * t / rng.integers(40, 400)) * rng.uniform(0.2, 1)
    pred = y + rng.normal(0, rng.uniform(0.01, 0.15), n)
    for _ in range(rng.integers(0, 5)):
        s, length = int(rng.integers(0, n)), int(rng.integers(5, n // 3))
        kind = rng.integers(3)
        if kind == 0:
            y[s:s + length] += rng.uniform(-1.5, 1.5)       # level shift
        elif kind == 1:
            y[s:s + min(length, 30)] += rng.uniform(1, 3)   # spike
        else:
            pred[s:s + length] = y[s:s + length]            # error suddenly vanishes
    return y, pred


def main():
    # their code predates a NumPy rule (indices must be integers), so patch that single call
    source = open(sys.argv[1]).read().replace("np.delete(E_seq, i_to_remove, axis=0)",
                                              "np.delete(E_seq, i_to_remove.astype(int), axis=0)")
    tele = types.ModuleType("tele_errors")
    exec(compile(source, "tele_errors.py", "exec"), tele.__dict__)
    cfg = Config()
    tcfg = SimpleNamespace(batch_size=cfg.error_batch, window_size=cfg.error_batches, l_s=cfg.window,
                           smoothing_perc=cfg.smoothing_perc, error_buffer=cfg.error_buffer, p=cfg.prune_p)
    rng, n_cases, same, with_flags, bad = np.random.default_rng(1), 200, 0, 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        os.makedirs("data/x/smoothed_errors")
        for i in range(n_cases):
            y, pred = random_case(rng)
            ch = SimpleNamespace(id="T", y_test=y[:, None], y_hat=pred)
            err = tele.Errors(ch, tcfg, "x")
            err.process_batches(ch)
            theirs = [list(r) for r in err.E_seq]
            ours = detect(y, pred, cfg, offset=cfg.window)[0]
            same += ours == theirs
            with_flags += bool(theirs)
            if ours != theirs:
                # NASA's code can leave one stray point that lengthens a range by 1 step, so allow that
                bad += len(ours) != len(theirs) or np.abs(np.subtract(ours, theirs)).max() > 1
                print(f"case {i}: n={len(y)} ours {ours} theirs {theirs}")
    print(f"identical flagged ranges in {same}/{n_cases} cases ({with_flags} of them contain flags)")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
