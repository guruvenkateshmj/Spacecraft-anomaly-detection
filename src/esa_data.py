"""Loading the ESA-ADB lightweight subset: Mission 1, channels 41-46.

This is the ESA version of src/data.py. It hands back the same kind of thing
(train series, test series, labelled anomaly sequences as row numbers into
the test series), so train.py, threshold.py and scoring.py don't need to know
which dataset they're looking at.

What makes ESA harder than NASA:

    - every sample has a real timestamp, and the spacing isn't regular
      (mostly every 30 s, but with extra samples in between and some gaps)
    - labels are start/end TIMES, not row numbers
    - each channel is 14 years long: ~15 million raw samples

I follow ESA's own preprocessing script so my numbers line up with theirs
(kplabs-pl/ESA-ADB, notebooks/data-prep/Mission1_semisupervised_prep_from_raw.py):

    1. label every raw sample that falls inside a label's [start, end]
       (both ends included)
    2. put the channel on a regular 30 s grid with zero-order hold: each grid
       point takes the last raw sample at or before it. Nothing from the
       future is used, which matters for a detector meant to run live.
    3. rescue short events the grid would lose (see _restore_short_events)
    4. train = everything up to 2007-01-01, test = everything after.
       The paper takes the last 3 months of training as validation.

Then two things of my own, both standard and both stated here:

    - scaling: z-score with the mean and SD of the training part (before the
      validation months). Channel 41 sits at 0.81 +- 0.016, so its whole
      variance (0.00025) is smaller than early stopping's min_delta (0.0003).
      Unscaled, training would stop after the first epoch every time.
    - a cache: building the grid from 15 million raw samples takes a while,
      so the result is saved once in data/esa/cache/ and reused.

Usage:
    from src.esa_data import load_esa_channel, ESA_CHANNELS
    data = load_esa_channel("channel_41")
    data["train"], data["validation"], data["test"], data["sequences"]
"""

from pathlib import Path

import numpy as np
import pandas as pd

ESA_DIR = Path("data/esa/ESA-Mission1")
CACHE_DIR = Path("data/esa/cache")

ESA_CHANNELS = [f"channel_{n}" for n in range(41, 47)]

STEP = pd.Timedelta(seconds=30)                    # ESA-ADB's grid for Mission 1
TEST_START = pd.Timestamp("2007-01-01")            # train: <= this, test: > this
VALIDATION_START = pd.Timestamp("2006-10-01")      # last 3 months of training

# My own label codes (ESA's script has its own enum; only the meaning matters).
NOMINAL, ANOMALY, RARE_EVENT, GAP = 0, 1, 2, 3


# ---------------------------------------------------------------- raw data

def _read_labels():
    """labels.csv joined with each event's category. Times made timezone-free.

    The raw telemetry has no timezone, the labels end in "Z" (UTC). Comparing
    the two directly would fail, so I drop the timezone from the labels, the
    same as ESA's script does.
    """
    labels = pd.read_csv(ESA_DIR / "labels.csv")
    types = pd.read_csv(ESA_DIR / "anomaly_types.csv")[["ID", "Category"]]
    labels = labels.merge(types, on="ID", how="left")
    for column in ["StartTime", "EndTime"]:
        labels[column] = pd.to_datetime(labels[column]).dt.tz_localize(None)
    return labels


def _label_code(category):
    """Same mapping as ESA's script: anything not Anomaly / Rare Event is a gap."""
    if category == "Anomaly":
        return ANOMALY
    if category == "Rare Event":
        return RARE_EVENT
    return GAP


def _label_raw_samples(times, labels, channel):
    """Step 1: one label per raw sample.

    ESA's script does param_df.loc[start:end, "label"] = code for each label
    row in file order. On a sorted index that slice includes both ends, and a
    later row overwrites an earlier one. searchsorted gives exactly the same
    rows without building a boolean mask over 15 million samples per label.
    """
    raw_labels = np.zeros(len(times), dtype=np.uint8)
    for _, row in labels[labels.Channel == channel].iterrows():
        first = times.searchsorted(row.StartTime, side="left")
        after_last = times.searchsorted(row.EndTime, side="right")
        raw_labels[first:after_last] = _label_code(row.Category)
    return raw_labels


# ---------------------------------------------------------------- the grid

def _to_grid(times, values, raw_labels):
    """Step 2: zero-order hold onto a 30 s grid.

    The grid runs from the first timestamp rounded DOWN to 30 s to the last
    one rounded UP, like ESA's script. For each grid point, searchsorted finds
    the last raw sample at or before it - that's reindex(..., method="ffill").

    The very first grid point is before any raw sample (it was rounded down),
    so it has nothing to copy. ESA's script fills it with the first raw
    sample, and so do I.
    """
    start = times[0].floor(STEP)
    end = times[-1].ceil(STEP)
    n_points = int((end - start) / STEP) + 1
    grid = start + STEP * np.arange(n_points)

    source = times.searchsorted(grid, side="right") - 1
    source[source < 0] = 0                      # the first point: copy sample 0
    return start, values[source].copy(), raw_labels[source].copy()


def _restore_short_events(times, values, raw_labels, start, grid_values, grid_labels):
    """Step 3: keep events that are shorter than one grid step.

    The problem: zero-order hold only looks at the LAST raw sample before each
    grid point. Say a 30 s bucket holds three raw samples - nominal, ANOMALY,
    nominal. The grid point after the bucket copies the last one (nominal),
    and the anomaly disappears from the data altogether.

    ESA's script fixes exactly this case. For each 30 s bucket it:
        - skips buckets with 0 or 1 samples (the hold already keeps those)
        - skips buckets whose LAST sample is labelled (the hold keeps it too)
        - otherwise, if the bucket has any anomaly or rare-event sample, it
          copies the last such sample (value and label) onto the next grid
          point, bucket start + 30 s.
    Communication gaps are deliberately never rescued.

    ESA loops over every bucket in Python. With ~15 million samples that's
    slow, so I find the same buckets with array operations instead.
    """
    # Which bucket each raw sample falls in: bucket b covers [grid[b], grid[b+1]).
    bucket = ((times - start) // STEP).to_numpy()

    # Where each bucket ends in the (sorted) raw arrays.
    is_last_in_bucket = np.append(bucket[1:] != bucket[:-1], True)
    last_rows = np.flatnonzero(is_last_in_bucket)
    first_rows = np.append(0, last_rows[:-1] + 1)
    counts = last_rows - first_rows + 1

    # The last anomaly / rare-event sample in each bucket (if there is one).
    annotated = np.isin(raw_labels, [ANOMALY, RARE_EVENT])
    annotated_rows = np.flatnonzero(annotated)
    # Walking the annotated rows backwards, np.unique keeps the first one it
    # sees per bucket - i.e. the LAST annotated row of that bucket.
    reversed_rows = annotated_rows[::-1]
    buckets_with_event, keep = np.unique(bucket[reversed_rows], return_index=True)
    last_event_row = dict(zip(buckets_with_event, reversed_rows[keep]))

    restored = 0
    for b, last_row, count in zip(bucket[last_rows], last_rows, counts):
        if count <= 1:
            continue                              # the hold already keeps it
        if raw_labels[last_row] != NOMINAL:
            continue                              # the hold already keeps it
        if b not in last_event_row:
            continue                              # nothing to rescue
        target = b + 1                            # the grid point after the bucket
        if target >= len(grid_values):
            continue                              # past the end of the grid
        source = last_event_row[b]
        grid_values[target] = values[source]
        grid_labels[target] = raw_labels[source]
        restored += 1
    return restored


def _build_channel(channel):
    """Steps 1-3 for one channel. Returns (start time, values, labels, stats)."""
    raw = pd.read_pickle(ESA_DIR / "channels" / f"{channel}.zip")
    times = raw.index
    values = raw[channel].to_numpy(dtype=np.float32)

    # The steps above rely on sorted, unique, timezone-free timestamps with no
    # missing values. I checked channel 41 by hand; this checks every channel.
    assert times.is_monotonic_increasing and times.is_unique, f"{channel}: bad index"
    assert times.tz is None and not np.isnan(values).any(), f"{channel}: tz or NaN"

    raw_labels = _label_raw_samples(times, _read_labels(), channel)
    start, grid_values, grid_labels = _to_grid(times, values, raw_labels)
    restored = _restore_short_events(times, values, raw_labels, start,
                                     grid_values, grid_labels)
    stats = {"raw_samples": len(times), "restored": restored}
    return start, grid_values, grid_labels, stats


# ---------------------------------------------------------------- cache

def _cached_grid(channel):
    """The 30 s grid for one channel, built once and then read from disk.

    The grid is regular, so I don't store 7 million timestamps: the start
    time plus "one point every 30 s" is enough to rebuild any of them.
    """
    path = CACHE_DIR / f"{channel}.npz"
    if path.exists():
        saved = np.load(path)
        start = pd.Timestamp(int(saved["start_ns"]))
        stats = {"raw_samples": int(saved["raw_samples"]),
                 "restored": int(saved["restored"])}
        return start, saved["values"], saved["labels"], stats

    start, values, labels, stats = _build_channel(channel)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, start_ns=start.value, values=values, labels=labels, **stats)
    return start, values, labels, stats


# ---------------------------------------------------------------- splitting

def _runs(mask):
    """[start, end] (both included) of every run of True values.

    [F, T, T, F, T] -> [[1, 2], [4, 4]]. Same idea as consecutive_groups in
    threshold.py, but on a mask, and without a Python loop over 7 million
    points: a run starts where the mask flips on and ends where it flips off.
    """
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    flips = np.diff(padded)
    starts = np.flatnonzero(flips == 1)
    ends = np.flatnonzero(flips == -1) - 1
    return [[int(s), int(e)] for s, e in zip(starts, ends)]


def load_esa_channel(channel, scale=True):
    """One channel, split the ESA-ADB way. Returns a dict:

        train, validation, test   float32 arrays of shape (n, 1)
                                  (the column dimension matches the NASA loader)
        sequences                 [start, end] row numbers into test of every
                                  labelled event (anomalies AND rare events -
                                  ESA-ADB scores both)
        anomaly_sequences         the subset that is ANOMALY
        gaps                      [start, end] of communication gaps in test.
                                  ESA-ADB leaves these out of scoring.
        test_start_time           timestamp of test row 0
        mean, std                 the scaling used (NaN if scale=False)
        raw_samples, restored     bookkeeping from building the grid

    Training here means "before VALIDATION_START". The paper calls everything
    before 2007-01-01 the training set and uses its last 3 months as
    validation, which is what these two pieces add up to.
    """
    start, values, labels, stats = _cached_grid(channel)

    # Grid point i sits at start + i * 30 s, so each date turns into a row
    # number with one division. Rows <= TEST_START are training (ESA keeps
    # index <= split for training and > split for testing).
    def last_row_at_or_before(when):
        return int((when - start) // STEP)

    validation_from = last_row_at_or_before(VALIDATION_START) + 1
    test_from = last_row_at_or_before(TEST_START) + 1

    mean = std = float("nan")
    if scale:
        mean = float(values[:validation_from].mean())
        std = float(values[:validation_from].std())
        values = (values - mean) / std

    values = values.astype(np.float32).reshape(-1, 1)
    test_labels = labels[test_from:]

    return {
        "train": values[:validation_from],
        "validation": values[validation_from:test_from],
        "test": values[test_from:],
        "sequences": _runs(np.isin(test_labels, [ANOMALY, RARE_EVENT])),
        "anomaly_sequences": _runs(test_labels == ANOMALY),
        "gaps": _runs(test_labels == GAP),
        # One label code per validation row. Only pick_floor.py uses these,
        # to keep labelled events out of what counts as normal error.
        "validation_labels": labels[validation_from:test_from],
        "test_start_time": start + STEP * test_from,
        "mean": mean,
        "std": std,
        **stats,
    }
