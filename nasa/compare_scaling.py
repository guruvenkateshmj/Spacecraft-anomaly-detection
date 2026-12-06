"""Shows what the dataset's min-max scaling does to the normal variation.

The data ships already min-max scaled to [-1, 1]. Min and max are the most
extreme values in the file, and extreme values are exactly what I'm trying
to detect, so the anomalies are the ones setting the scale. Everything that
isn't an anomaly gets squeezed into whatever range is left over.

This script draws the same test file twice, once as released and once with
robust scaling (median and IQR), so I can see the difference instead of
arguing about it.

Robust scaling uses the median and the interquartile range instead of the
min and max. Both come from the middle of the data, so a few extreme values
barely move them. That's what "robust" means here.

Usage:
    python -m nasa.compare_scaling P-1
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data import load_channel  # noqa: E402

FIGURE_DIR = Path("figures")


def robust_scale(train_values, test_values):
    """Rescale using the median and IQR of the TRAINING values.

    I fit on train only and then apply the same two numbers to test. If I
    fitted on test, the test file's own anomalies would set the scale, which
    is the leakage I'm trying to avoid in the first place.

    np.percentile(values, [25, 75]) gives me the 25th and 75th percentile.
    The gap between them is the IQR: the range the middle half of the data
    sits in. A handful of wild values can't shift it much.
    """
    median = np.median(train_values)
    first_quartile, third_quartile = np.percentile(train_values, [25, 75])
    iqr = third_quartile - first_quartile

    # Some channels barely move at all, and then the IQR is zero. Dividing by
    # it would give inf or nan, so I leave those channels alone and say so.
    if iqr == 0:
        print("IQR is zero (near-constant channel) - leaving values unscaled")
        return train_values, test_values

    return (train_values - median) / iqr, (test_values - median) / iqr


def describe(name, values, sequences):
    """Print where the normal points sit and how much they spread.

    Careful here. Both scalings are linear, so anything built as a RATIO of
    two distances comes out identical under both and tells me nothing. I made
    that mistake first time round by reporting "normal variation as a share of
    total range" and getting the same number twice.

    What actually differs is absolute position and spread, so that's what I
    print: where the normal points are centred, and how wide they are.
    A neural network expects inputs roughly centred on 0 with a spread near 1.
    """
    # Build a True/False mask marking which time steps are labelled anomalous.
    is_anomalous = np.zeros(len(values), dtype=bool)
    for start, end in sequences:
        is_anomalous[start:end + 1] = True

    normal = values[~is_anomalous]      # ~ flips the mask
    anomalous = values[is_anomalous]

    print(f"\n{name}")
    print(f"  normal points   : {normal.min():8.3f} to {normal.max():8.3f}")
    print(f"  anomalous points: {anomalous.min():8.3f} to {anomalous.max():8.3f}")
    print(f"  normal centred at {normal.mean():.3f}, spread (std) {normal.std():.4f}")


def main(channel_id):
    train, test, sequences = load_channel(channel_id)

    as_released = test[:, 0]
    _, robust_test = robust_scale(train[:, 0], test[:, 0])

    describe("as released (min-max)", as_released, sequences)
    describe("robust (median / IQR)", robust_test, sequences)

    figure, axes = plt.subplots(2, 1, figsize=(14, 7))
    panels = [
        (axes[0], as_released, "as released - min-max scaled to [-1, 1]"),
        (axes[1], robust_test, "robust - median / IQR fitted on train"),
    ]

    for axis, values, title in panels:
        axis.plot(values, linewidth=0.7)
        for start, end in sequences:
            axis.axvspan(start, end, color="red", alpha=0.3)
        axis.set_title(f"{channel_id} - {title}")
        axis.set_xlabel("time step")

    figure.tight_layout()

    FIGURE_DIR.mkdir(exist_ok=True)
    output_path = FIGURE_DIR / f"{channel_id}_scaling.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"\nsaved {output_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "P-1")
