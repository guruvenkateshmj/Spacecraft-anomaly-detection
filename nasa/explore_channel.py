"""First look at one telemetry channel, before any modelling.

I run this to answer four questions about a channel:
    1. Is the data already scaled? (if it is, I must not scale it again)
    2. Does the anomaly look like a spike, or like something that's only wrong in context?
    3. What fraction of the test file is labelled anomalous?
    4. Does the "normal" training data actually look normal?

Usage:
    python -m nasa.explore_channel P-1
"""

import sys
from pathlib import Path

import matplotlib

# "Agg" draws straight to an image file with no window. That's faster, and it
# also means the script works on a machine with no screen attached.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (has to come after matplotlib.use)

from src.data import load_channel  # noqa: E402

FIGURE_DIR = Path("figures")


def summarise(channel_id, train, test, sequences):
    """Print the numbers I need before looking at the plot."""
    # Column 0 is the telemetry. I pull it out once here and reuse it.
    telemetry_train = train[:, 0]
    telemetry_test = test[:, 0]

    print(f"channel          : {channel_id}")
    print(f"train shape      : {train.shape}")
    print(f"test shape       : {test.shape}")
    print(f"n features       : {train.shape[1]}  (1 telemetry + {train.shape[1] - 1} telecommands)")
    print(f"anomalies        : {sequences}")

    # Question 1. If both ranges sit roughly between -1 and 1, the data
    # was probably normalised before release.
    print(f"train value range: {telemetry_train.min():.3f} to {telemetry_train.max():.3f}")
    print(f"test value range : {telemetry_test.min():.3f} to {telemetry_test.max():.3f}")

    # Question 3. I add 1 because both ends of [start, end] count as anomalous.
    # [800, 899] covers 100 steps, not 99.
    anomalous_steps = sum(end - start + 1 for start, end in sequences)
    share = 100 * anomalous_steps / len(telemetry_test)
    print(f"anomalous steps  : {anomalous_steps} of {len(telemetry_test)} ({share:.2f}%)")


def plot(channel_id, train, test, sequences):
    """Draw train on top, test underneath with the anomalies shaded red."""
    figure, (axis_train, axis_test) = plt.subplots(2, 1, figsize=(14, 7))

    # Thin lines, because these series are thousands of points long and a
    # thick line turns the whole thing into a solid blob.
    axis_train.plot(train[:, 0], linewidth=0.7)
    axis_train.set_title(f"{channel_id} - training telemetry (assumed nominal)")
    axis_train.set_xlabel("time step")

    axis_test.plot(test[:, 0], linewidth=0.7)
    # One red band per labelled anomaly. alpha=0.3 keeps the line visible through it.
    for start, end in sequences:
        axis_test.axvspan(start, end, color="red", alpha=0.3)
    axis_test.set_title(f"{channel_id} - test telemetry, labelled anomalies shaded")
    axis_test.set_xlabel("time step")

    figure.tight_layout()

    FIGURE_DIR.mkdir(exist_ok=True)
    output_path = FIGURE_DIR / f"{channel_id}_overview.png"
    figure.savefig(output_path, dpi=150)

    # Matplotlib keeps every figure in memory until it's closed. For one plot
    # it doesn't matter. If I loop this over 82 channels without closing,
    # memory climbs the whole time.
    plt.close(figure)
    print(f"saved {output_path}")


def main(channel_id):
    train, test, sequences = load_channel(channel_id)
    summarise(channel_id, train, test, sequences)
    plot(channel_id, train, test, sequences)


if __name__ == "__main__":
    # Default to P-1 so I can just type `python -m nasa.explore_channel`.
    main(sys.argv[1] if len(sys.argv) > 1 else "P-1")
