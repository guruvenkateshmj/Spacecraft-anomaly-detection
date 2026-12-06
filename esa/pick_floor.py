"""Pick my own error floor for each ESA channel, from the validation months.

The error floor (MIN_ERROR_VALUE in src/threshold.py) is the check that made
the difference on ESA-ADB: a window can only flag something if its biggest
smoothed error is above the floor. ESA-ADB set theirs to 0.007 by looking at
their model's errors by hand. I want a rule instead of a hand-picked number.

My rule: the floor is the biggest smoothed error the model makes on NORMAL
data it never trained on. A window then needs errors higher than anything
normal behaviour produced before it can flag something.

The data for that is the 3 validation months (Oct-Dec 2006). The model never
trains on them (they only decide early stopping) and the detector never sees
them. train_esa.py saves predictions for them from seed 1 on.

"Normal" needs care. The smoothed error stays high for a while after an event
ends, for two reasons:
    - the model's next 250 inputs still contain the event
    - the EWMA (span 105) only forgets slowly
In seed 1 the biggest "normal" error on every channel sits 3-10 rows after a
one-sample event, so taken naively the floor would really come from an event.
I leave out every labelled row plus the AFTER_EVENT rows after it: 250 for the
input window, plus 315 (3 spans), after which an event's weight in the EWMA
is down to 0.25%. On seed 1, anything from 315 to 1000 rows gives the same
floors, so the exact number doesn't matter.

Writes results/esa_floors_seed<n>.csv with, per channel, my floor in z-units
and in raw units, and ESA's 0.007 converted to z-units for comparison.

Usage:
    python -m esa.pick_floor --seed 1
    python -m esa.score_esa --seed 1 --own-floor
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.esa_data import ESA_CHANNELS, NOMINAL, load_esa_channel
from src.threshold import BATCH_SIZE, L_S, SMOOTHING_PERC, WINDOW_SIZE, smooth_errors
from src.windows import test_targets

SPAN = int(BATCH_SIZE * WINDOW_SIZE * SMOOTHING_PERC)   # 105, the detector's EWMA span
AFTER_EVENT = L_S + 3 * SPAN                            # 565 rows left out after each event
ESA_FLOOR_RAW = 0.007                                   # ESA-ADB's floor, raw units


def normal_mask(labels, n_errors):
    """True for the smoothed errors I count as normal.

    Error i belongs to validation row i + 250, the first step the model
    predicts after its 250 inputs. It counts as normal if that row isn't
    labelled and no labelled row came in the AFTER_EVENT rows before it.
    """
    labels = labels[L_S:L_S + n_errors]
    keep = labels == NOMINAL
    for row in np.flatnonzero(labels != NOMINAL):
        keep[row:row + AFTER_EVENT + 1] = False
    return keep


def main(seed):
    rows = []
    for channel in ESA_CHANNELS:
        saved = np.load(Path("predictions_esa") / f"{channel}_seed{seed}.npz")
        if "validation_predicted" not in saved.files:
            raise SystemExit(f"{channel} seed {seed} has no validation predictions. "
                             "Seed 0 was trained before train_esa.py saved them.")

        # The same smoothing the detector uses on the test half.
        validation = saved["validation"].reshape(-1, 1)
        smoothed = smooth_errors(test_targets(validation),
                                 saved["validation_predicted"], channel)

        keep = normal_mask(load_esa_channel(channel)["validation_labels"], len(smoothed))
        floor = float(smoothed[keep].max())
        std = float(saved["std"])

        rows.append({"channel": channel,
                     "floor": floor,                       # z-units, what the detector uses
                     "floor_raw": floor * std,             # raw units, to compare with 0.007
                     "esa_floor": ESA_FLOOR_RAW / std,     # ESA's floor in my z-units
                     "normal_errors": int(keep.sum()),
                     "left_out": int((~keep).sum())})
        print(f"{channel}: my floor {floor:.3f} (raw {floor * std:.4f})   "
              f"ESA's {ESA_FLOOR_RAW / std:.3f} (raw 0.0070)   "
              f"from {keep.sum():,} normal errors, {(~keep).sum():,} left out")

    path = Path("results") / f"esa_floors_seed{seed}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    main(parser.parse_args().seed)
