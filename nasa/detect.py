"""Look at the detections for one channel in detail.

Loads train.py's saved predictions, runs my port of telemanom's errors.py
(src/threshold.py), and scores the result the way detector.py does.

The sequences that come back are already positions in the test file -
detect_anomalies adds the 250-step offset itself, like the original - so
there's nothing to shift here.

Usage:
    python -m nasa.detect --channel P-1
    python -m nasa.detect --channel F-5 --no-prune
"""

import argparse

import numpy as np

from src.scoring import precision_recall_f, score
from src.threshold import detect_anomalies
from nasa.train import PREDICTION_DIR


def main(channel, scaling, seed, use_pruning):
    data = np.load(PREDICTION_DIR / f"{channel}_{scaling}_seed{seed}.npz")
    true_sequences = [[int(s), int(e)] for s, e in data["sequences"]]

    predicted, chosen_z = detect_anomalies(
        data["y_test"], data["predicted"], channel, use_pruning)

    tp, fp, fn = score(predicted, true_sequences)
    p, r, f = precision_recall_f(tp, fp, fn)

    print(f"channel    : {channel}   pruning={'on' if use_pruning else 'off'}")
    print(f"windows    : {len(chosen_z)}   z chosen: min {min(chosen_z)}  "
          f"median {np.median(chosen_z)}  max {max(chosen_z)}")
    print(f"true       : {true_sequences}")
    print(f"flagged    : {predicted}")
    print(f"tp {tp}  fp {fp}  fn {fn}   P {p:.1%}  R {r:.1%}  F0.5 {f:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="F-5")
    parser.add_argument("--scaling", default="none", choices=["none", "robust"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-prune", action="store_true")
    args = parser.parse_args()
    main(args.channel, args.scaling, args.seed, not args.no_prune)
