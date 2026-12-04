"""Turning one long telemetry series into windows, the way telemanom does it.

telemanom's channel.py cuts the series into windows of 260 steps:

    first 250 steps, every column   -> what the model sees (X)
    last 10 steps, column 0 only    -> what it has to predict (y)

So the model doesn't predict just the next value, it predicts the next 10.
Only the first of those 10 is used when hunting anomalies, but training on
all 10 changes what the network learns, so I copy it. My first version
predicted one value, which was one of the differences from the original.

A series of length n gives n - 260 windows. Same count as channel.py.

channel.py builds every window up front with np.array(...), which copies each
value 260 times. I keep the series once and cut window i out only when the
DataLoader asks for it. Same windows, a fraction of the memory.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

L_S = 250             # steps of history the model sees
N_PREDICTIONS = 10    # steps ahead it predicts
VALIDATION_SPLIT = 0.2


def count_windows(series):
    """How many windows a series can produce. 0 if it's too short."""
    return max(0, len(series) - L_S - N_PREDICTIONS)


class WindowDataset(Dataset):
    """Window i: X = series[i : i+250], y = series[i+250 : i+260, column 0].

    `order` lets me pick which windows this dataset holds and in what order.
    That's how I do the shuffled train/validation split below without copying
    anything - the two datasets share one series and just hold different
    lists of window numbers.
    """

    def __init__(self, series, order=None):
        # torch.from_numpy shares memory with the numpy array, no copy.
        self.series = torch.from_numpy(np.ascontiguousarray(series, dtype=np.float32))
        if order is None:
            order = np.arange(count_windows(series))
        self.order = order

    def __len__(self):
        return len(self.order)

    def __getitem__(self, k):
        i = int(self.order[k])
        window = self.series[i:i + L_S]                            # (250, n_features)
        target = self.series[i + L_S:i + L_S + N_PREDICTIONS, 0]   # (10,)
        return window, target


def test_targets(series):
    """All test targets as one (n_windows, 10) array - telemanom's y_test.

    The thresholding code needs these all at once: column 0 for the error,
    and all 10 columns for the size checks (it takes the std and the 5th/95th
    percentiles over the whole thing). sliding_window_view builds this as a
    view, so it doesn't copy the series 10 times either.
    """
    n = count_windows(series)
    column = np.asarray(series[:, 0], dtype=np.float32)
    views = np.lib.stride_tricks.sliding_window_view(column[L_S:], N_PREDICTIONS)
    return np.array(views[:n])


def shuffled_split(series, seed):
    """Split the training windows the way channel.py + Keras do.

    channel.py shuffles all the windows (np.random.shuffle), then Keras's
    validation_split=0.2 takes the LAST 20% of that shuffled list as
    validation. Net effect: a random 20% of windows, not the last 20% of time.

    I had used a chronological split before (validation = end of the file).
    That's what I'd defend on paper, since shuffled windows overlap and
    neighbouring windows land on both sides of the split. But the goal here
    is to match the original, so I match it and note it as a limitation.

    Keras computes the cut as int(n * (1 - 0.2)), so I do too.
    """
    n = count_windows(series)
    order = np.random.default_rng(seed).permutation(n)
    split_at = int(n * (1 - VALIDATION_SPLIT))
    return WindowDataset(series, order[:split_at]), WindowDataset(series, order[split_at:])
