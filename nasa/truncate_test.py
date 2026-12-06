"""Is it the short test file, or is it MSL?

On MSL, anomalies in short test files (one thresholding window) were found
60% of the time, against 79% elsewhere. But every short file is MSL, so I
couldn't tell whether the file length or the spacecraft was to blame.

The experiment: take the SMAP anomalies (all in long files) and pretend
their files were short. For each anomaly I cut a piece out of the saved
predictions around it and run the detector on just that piece. Nothing is
retrained - the model and its predictions are exactly the same, only the
length of what the threshold gets to see changes.

Three lengths:
    full     the whole file, as in the real run        (many windows)
    4000     cut to 4000 predictions                   (still several windows)
    2000     cut to 2000 predictions                   (ONE window, like short MSL files)

If recall falls as the piece gets shorter, file length is a real cause.
If it stays put, the MSL gap comes from something about MSL itself.

Rules for the cut, so the comparison is fair:
    - only anomalies of 1000 steps or less, so they fit with room to spare
    - the anomaly starts 1000 predictions into the piece where possible, so
      it's never in the first 250 values (those get overwritten with an
      average by the smoothing step) and there is history before it
    - other anomalies of the same channel that fall inside the piece count
      as real anomalies, not false alarms

I score recall only. Precision isn't comparable here: a shorter piece has
less room for false alarms just because it's shorter.

Usage:
    python -m nasa.truncate_test
    python -m nasa.truncate_test --seeds 0
"""

import argparse

import numpy as np
import pandas as pd

from src.data import label_rows
from src.scoring import detected_flags, overlaps
from src.threshold import L_S, detect_anomalies
from nasa.train import PREDICTION_DIR

LENGTHS = [None, 4000, 2000]     # None = the full file
MAX_ANOMALY_LENGTH = 1000
LEAD_IN = 2500                   # predictions before the anomaly starts


def cut_bounds(n_predictions, anomaly_start, length):
    """Which predictions [c0, c0 + length) to keep. Full file if length is None."""
    if length is None or length >= n_predictions:
        return 0, n_predictions
    # Prediction index for test step t is t - 250.
    c0 = anomaly_start - L_S - min(LEAD_IN, length - 1100)
    c0 = max(0, min(c0, n_predictions - length))   # keep the piece inside the file
    return c0, c0 + length


def was_found(y_test, predicted, channel, true_sequences, k, length):
    """Run the detector on one piece and say whether anomaly k was hit."""
    c0, c1 = cut_bounds(len(predicted), true_sequences[k][0], length)
    flagged, _ = detect_anomalies(y_test[c0:c1], predicted[c0:c1], channel)

    # The detector numbers its output from the start of the piece. Shift it
    # back to positions in the full test file: + c0.
    flagged = [[s + c0, e + c0] for s, e in flagged]

    # Only the anomalies that are actually inside the piece count as real.
    piece = [c0 + L_S, c1 - 1 + L_S]
    inside = [t for t in true_sequences if overlaps(t, piece)]
    return detected_flags(flagged, inside)[inside.index(true_sequences[k])]


def main(seeds):
    results = []
    for number, channel, craft, true_sequences, classes in label_rows():
        if craft != "SMAP":
            continue
        for seed in seeds:
            data = np.load(PREDICTION_DIR / f"{channel}_none_seed{seed}.npz")
            y_test, predicted = data["y_test"], data["predicted"]

            for k, (start, end) in enumerate(true_sequences):
                if end - start + 1 > MAX_ANOMALY_LENGTH:
                    continue
                row = {"row": number, "channel": channel, "seed": seed,
                       "start": start, "end": end, "class": classes[k]}
                for length in LENGTHS:
                    label = "full" if length is None else str(length)
                    row[label] = was_found(y_test, predicted, channel,
                                           true_sequences, k, length)
                results.append(row)

    df = pd.DataFrame(results)
    df.to_csv("results/truncation.csv", index=False)

    n_anomalies = len(df) // len(seeds)
    print(f"SMAP anomalies used: {n_anomalies}  (x {len(seeds)} seeds = {len(df)} runs)\n")
    print(f"{'piece length':14s} recall")
    for length in LENGTHS:
        label = "full" if length is None else str(length)
        print(f"{label:14s} {df[label].mean():6.1%}")

    print("\nfor reference, from the 3-seed run:")
    print("  MSL, short files (one window)   60%")
    print("  MSL, longer files               69%")
    print("\nwritten: results/truncation.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    main(args.seeds)
