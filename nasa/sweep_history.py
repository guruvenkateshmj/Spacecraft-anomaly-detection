"""How much history should the streaming start begin with?

The streaming start (src/threshold.py, window_plan) found the masked early
anomalies but added ~14 false alarms per seed, because its first growing
windows only have 500 values of history and their mean/SD are shaky. This
script tries several amounts of starting history and scores each one.

Two settings double as checks:
    500    must match my earlier streaming-start run (P 70.2 / R 77.1 mean)
    2100   is the full first window, so the plan falls back to the original -
           it must match the faithful run (F0.5 0.787 mean)

Nothing is retrained. It only re-runs detection on the saved predictions,
the same way run_all.py does: one detection per channel, scored per CSV row.

Usage:
    python -m nasa.sweep_history
    python -m nasa.sweep_history --histories 500 1000 --seeds 0
"""

import argparse

import numpy as np
import pandas as pd

import src.threshold as threshold
from src.data import label_rows
from src.scoring import precision_recall_f, score
from nasa.train import PREDICTION_DIR


def score_setting(seed, rows):
    """Run detection on every channel for one seed. Returns per-row counts."""
    detected = {}
    counts = []
    for number, channel, craft, true_sequences, classes in rows:
        if channel not in detected:
            data = np.load(PREDICTION_DIR / f"{channel}_none_seed{seed}.npz")
            detected[channel], _ = threshold.detect_anomalies(
                data["y_test"], data["predicted"], channel, streaming_start=True)
        tp, fp, fn = score(detected[channel], true_sequences)
        counts.append({"spacecraft": craft, "tp": tp, "fp": fp, "fn": fn})
    return pd.DataFrame(counts)


def rates(df):
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    return precision_recall_f(tp, fp, fn) + (fp,)


def main(histories, seeds):
    rows = label_rows()
    results = []

    for history in histories:
        # window_plan reads this module-level number every time it runs, so
        # changing it here changes the plan without touching threshold.py.
        threshold.MIN_HISTORY = history
        for seed in seeds:
            df = score_setting(seed, rows)
            p, r, f, fp = rates(df)
            mp, mr, mf, _ = rates(df[df.spacecraft == "MSL"])
            results.append({"history": history, "seed": seed, "P": p, "R": r,
                            "F0.5": f, "fp": fp, "MSL_P": mp, "MSL_R": mr})
            print(f"history {history:5d}  seed {seed}   P {p:6.1%}  R {r:6.1%}  "
                  f"F0.5 {f:.3f}  fp {fp:3d}   MSL R {mr:6.1%}")

    out = pd.DataFrame(results)
    out.to_csv("results/history_sweep.csv", index=False)

    print("\nMEAN OVER SEEDS")
    mean = out.groupby("history")[["P", "R", "F0.5", "fp", "MSL_P", "MSL_R"]].mean()
    print(f"{'history':>8s} {'P':>7s} {'R':>7s} {'F0.5':>7s} {'fp':>6s} {'MSL P':>7s} {'MSL R':>7s}")
    for history, m in mean.iterrows():
        print(f"{history:8d} {m.P:7.1%} {m.R:7.1%} {m['F0.5']:7.3f} {m.fp:6.1f} "
              f"{m.MSL_P:7.1%} {m.MSL_R:7.1%}")

    print("\nfaithful (no streaming), for comparison:")
    print("         79.6%   75.6%   0.787   20.3   86.3%   63.9%")
    print("\nwritten: results/history_sweep.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--histories", type=int, nargs="+",
                        default=[500, 1000, 1500, 2100])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    main(args.histories, args.seeds)