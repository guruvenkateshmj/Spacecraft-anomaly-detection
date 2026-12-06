"""Run both one-line baselines over every channel and score them event-level.

The question I'm answering: how much of the SMAP/MSL benchmark can be solved
with no model at all? The paper reports 87.5% precision and 80.0% recall for
an LSTM with dynamic thresholding and pruning. Whatever these baselines score
is the floor that number is sitting on top of.

I split the results three ways, because the breakdown is the interesting part:
    - by baseline (range vs z-score)
    - by spacecraft (SMAP vs MSL), since the paper reports them separately
    - by whether the channel's normal telemetry is flat

Usage:
    python -m nasa.run_baselines
"""

import numpy as np
import pandas as pd

from src.baselines import range_baseline, zscore_baseline
from src.data import channel_ids, load_channel, spacecraft_of
from src.scoring import flags_to_sequences, precision_recall_f, score

RESULTS_PATH = "results/baselines.csv"


def is_flat(test_values, sequences, tolerance=0.01):
    """True if the NORMAL part of the test file barely varies.

    I mask out the labelled anomalies first. Otherwise the anomaly's own
    movement would make every channel look like it varies, which is the
    opposite of what I'm trying to measure.
    """
    mask = np.zeros(len(test_values), dtype=bool)
    for start, end in sequences:
        mask[start:end + 1] = True

    normal = test_values[~mask]
    if len(normal) == 0:
        return False

    return (normal.max() - normal.min()) < tolerance


def run():
    """Score every channel with every baseline, return one row per pair."""
    rows = []

    # channel_ids() de-duplicates, so P-2 gets visited once with both of its
    # anomaly sequences pooled, rather than twice with one each.
    for channel_id in channel_ids():
        try:
            train, test, sequences = load_channel(channel_id)
        except FileNotFoundError:
            print(f"  skipping {channel_id}: no .npy file")
            continue

        flat = is_flat(test[:, 0], sequences)

        detectors = {
            "range": range_baseline(train, test),
            "zscore": zscore_baseline(train, test),
        }

        for name, flags in detectors.items():
            predicted = flags_to_sequences(flags)
            tp, fp, fn = score(predicted, sequences)

            rows.append({
                "channel": channel_id,
                "spacecraft": spacecraft_of(channel_id),
                "baseline": name,
                "flat": flat,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "n_anomalies": len(sequences),
                "n_flagged": len(predicted),
            })

    return pd.DataFrame(rows)


def summarise(subset, label):
    """Add the counts up across channels, THEN compute the rates.

    I sum tp/fp/fn first and divide once at the end. If I averaged each
    channel's precision instead, a channel with one anomaly would weigh as
    much as a channel with eight, and the total wouldn't mean anything.
    """
    if len(subset) == 0:
        print(f"{label:34s} (no channels)")
        return

    tp, fp, fn = int(subset.tp.sum()), int(subset.fp.sum()), int(subset.fn.sum())
    precision, recall, f = precision_recall_f(tp, fp, fn)

    print(f"{label:34s} P {precision:6.1%}   R {recall:6.1%}   F0.5 {f:.3f}"
          f"    (tp {tp:3d}  fp {fp:4d}  fn {fn:3d})")


def main():
    results = run()
    results.to_csv(RESULTS_PATH, index=False)

    for baseline in ["range", "zscore"]:
        rows = results[results.baseline == baseline]

        print(f"\n=== {baseline} baseline ===")
        summarise(rows, f"all {len(rows)} channels")
        summarise(rows[rows.spacecraft == "SMAP"], "  SMAP only")
        summarise(rows[rows.spacecraft == "MSL"], "  MSL only")
        summarise(rows[rows.flat], "  flat channels only")
        summarise(rows[~rows.flat], "  non-flat channels only")

    print("\n=== the paper, for comparison ===")
    print(f"{'LSTM + dynamic threshold + pruning':34s} P  87.5%   R  80.0%")
    print("  (the paper also prints an F0.5 column, but its values don't")
    print("   reconcile with its own precision and recall - it lists SMAP as")
    print("   85.5/85.5 with F0.5 0.71, and when P equals R every F-beta has")
    print("   to equal that same number. Checking that against the PDF before")
    print("   I quote any F score of theirs.)")

    print(f"\nper-channel results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()