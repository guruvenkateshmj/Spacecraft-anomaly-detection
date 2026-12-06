"""Draw one channel: telemetry, prediction error, and what got flagged.

Three panels, all on the same time axis (test-file steps):
    1. the real telemetry and the model's prediction
    2. the smoothed error - what the threshold actually looks at
    3. the z value each rolling window picked (2.5 ... 12)

Red bands are the labelled anomalies, orange bands are what my detector
flagged. Where they overlap it's a hit. Orange with no red is a false alarm,
red with no orange is a miss.

The error and the predictions start at step 250, because the model needs
250 steps of history before it can predict anything.

Usage:
    python -m nasa.plot_channel --channel F-1
    python -m nasa.plot_channel --channel T-9 --seed 2
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.scoring import score
from src.threshold import (BATCH_SIZE, L_S, WINDOW_SIZE, detect_anomalies,
                           smooth_errors)
from nasa.train import PREDICTION_DIR


def shade(ax, sequences, colour, label):
    """One coloured band per [start, end]. Only the first gets a legend entry."""
    for k, (start, end) in enumerate(sequences):
        ax.axvspan(start, end, color=colour, alpha=0.3, label=label if k == 0 else None)


def main(channel, seed, use_pruning):
    data = np.load(PREDICTION_DIR / f"{channel}_none_seed{seed}.npz")
    y_test, predicted = data["y_test"], data["predicted"]
    true_sequences = [[int(s), int(e)] for s, e in data["sequences"]]

    flagged, chosen_z = detect_anomalies(y_test, predicted, channel, use_pruning)
    smoothed = smooth_errors(y_test, predicted, channel)
    tp, fp, fn = score(flagged, true_sequences)

    # Error index i is test step i + 250.
    steps = np.arange(len(predicted)) + L_S

    # Window i covers smoothed[70i : 70i + 2100]; I put its z at the window's
    # last step, since that's the batch of new values it judged.
    window_ends = [min(WINDOW_SIZE * BATCH_SIZE + i * BATCH_SIZE, len(predicted)) + L_S
                   for i in range(len(chosen_z))]

    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 1]})

    axes[0].plot(steps, y_test[:, 0], lw=0.8, color="black", label="telemetry")
    axes[0].plot(steps, predicted, lw=0.8, color="tab:blue", alpha=0.8, label="LSTM prediction")
    axes[0].set_ylabel("value")

    axes[1].plot(steps, smoothed, lw=0.9, color="tab:purple")
    axes[1].set_ylabel("smoothed error")

    axes[2].step(window_ends, chosen_z, where="post", color="tab:green")
    axes[2].set_ylabel("chosen z")
    axes[2].set_xlabel("test step")
    axes[2].set_ylim(0, 13)

    for ax in axes[:2]:
        shade(ax, true_sequences, "red", "labelled anomaly")
        shade(ax, flagged, "orange", "flagged")
    axes[0].legend(loc="upper left", fontsize=8)

    fig.suptitle(f"{channel}   seed {seed}   pruning={'on' if use_pruning else 'off'}   "
                 f"tp {tp}  fp {fp}  fn {fn}")
    fig.tight_layout()

    Path("figures").mkdir(exist_ok=True)
    out = Path("figures") / f"{channel}_seed{seed}.png"
    fig.savefig(out, dpi=130)
    print(f"labelled : {true_sequences}")
    print(f"flagged  : {flagged}")
    print(f"tp {tp}  fp {fp}  fn {fn}")
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="F-1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-prune", action="store_true")
    args = parser.parse_args()
    main(args.channel, args.seed, not args.no_prune)