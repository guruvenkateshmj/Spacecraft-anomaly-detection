"""Loading one telemetry channel from the NASA SMAP/MSL dataset.

Every loader in this project hands back the same three things:

    train      shape (n_timesteps, n_features), float32. I treat this as normal data.
    test       shape (n_timesteps, n_features), float32. The anomalies live in here.
    sequences  a list of [start, end] pairs. They are row indices into `test`.

I fixed that return shape on purpose. Later I'm adding ESA-ADB as a second
dataset, and I only want to write one new loader that returns the same three
things. If the shape stays the same, the model code never has to know which
dataset it's looking at.

Column layout, because I will forget it:
    column 0    the telemetry value. This is what the LSTM tries to predict.
    column 1+   one-hot encoded telecommands (what operators told the spacecraft to do).

One quirk of this CSV: P-2 is listed TWICE, with two different anomaly
sequences that partly overlap. So the file has 82 rows but only 81 unique
channels, which is why published papers disagree about whether this dataset
has 81 or 82 channels. I gather every row belonging to a channel rather than
assuming one row each.
"""

import ast
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# Everything gets read relative to this folder. If I move the data, I change one line.
DATA_DIR = Path("data")

# The telemanom docs spell the channel column three different ways depending on
# which part of the page you read. I'd rather check the real file than guess.
_CHANNEL_COLUMN_NAMES = ["chan_id", "channel_id", "channel id"]


def _find_column(df, candidates):
    """Give back the first name in `candidates` that `df` actually has.

    If none of them exist, I want a loud error that prints the real column
    names, so I can see what the file calls it instead of debugging blind.
    """
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(f"none of {candidates} found in {list(df.columns)}")


@lru_cache(maxsize=1)
def load_labels():
    """Read labeled_anomalies.csv once and keep it in memory.

    The lru_cache line means the CSV only gets read from disk the first time
    I call this. Every call after that returns the copy already in memory.
    With one channel that changes nothing. When I loop over all the channels,
    it saves reading the same file 82 times.

    I rename whatever the ID column is called to "chan_id" so the rest of the
    code only has to know one name. I deliberately do NOT set it as the index,
    because the index would not be unique (see P-2 in the module docstring)
    and lookups like .at would then return several rows instead of one value.
    """
    labels = pd.read_csv(DATA_DIR / "labeled_anomalies.csv")
    id_column = _find_column(labels, _CHANNEL_COLUMN_NAMES)
    return labels.rename(columns={id_column: "chan_id"})


def channel_ids():
    """Every channel name, each appearing once, in the order the file lists them.

    dict.fromkeys keeps the first occurrence of each name and drops later
    duplicates, while preserving order. Using set() would lose the order and
    make my results tables shuffle between runs.
    """
    return list(dict.fromkeys(load_labels().chan_id))


def spacecraft_of(channel_id):
    """Which spacecraft a channel belongs to, SMAP or MSL."""
    labels = load_labels()
    return labels.loc[labels.chan_id == channel_id, "spacecraft"].iloc[0]


def _parse_classes(text):
    """"[contextual, contextual]" -> ["contextual", "contextual"].

    The class column has bare words with no quotes, which is NOT valid
    Python, so literal_eval chokes on it. I strip the brackets and split.
    """
    inner = str(text).strip().strip("[]")
    return [part.strip().strip("'\"") for part in inner.split(",")]


def anomaly_classes(channel_id):
    """Every anomaly class for a channel, pooled across its CSV rows."""
    labels = load_labels()
    classes = []
    for text in labels.loc[labels.chan_id == channel_id, "class"]:
        classes.extend(_parse_classes(text))
    return classes


def label_rows():
    """One entry per ROW of the CSV, which is how telemanom scores.

    detector.py loops over the CSV rows, not over unique channels, so P-2
    (listed twice) gets scored twice - once against each of its rows. To get
    numbers comparable with the paper I do the same: 82 rows, 105 anomalies.

    Each entry: (row number, channel, spacecraft, sequences, classes).
    """
    rows = []
    # iterrows, not itertuples: "class" is a Python keyword, so itertuples
    # renames that column to something like "_4". iterrows keeps the name.
    for number, (_, row) in enumerate(load_labels().iterrows()):
        rows.append((
            number,
            row["chan_id"],
            row["spacecraft"],
            ast.literal_eval(row["anomaly_sequences"]),
            _parse_classes(row["class"]),
        ))
    return rows


def _load_array(path):
    """Load one .npy file as float32.

    float32 uses half the memory of numpy's default float64. Right now that
    doesn't matter. In session 3 I build 250-step windows over every timestep,
    and the memory cost gets multiplied by 250, so I'm starting in float32
    to avoid a rewrite later.

    np.asarray only makes a copy if the type actually has to change. If the
    file is already float32, it hands back the same array without copying.
    """
    return np.asarray(np.load(path), dtype=np.float32)


def load_channel(channel_id):
    """Load one channel and return (train, test, sequences)."""
    labels = load_labels()
    rows = labels[labels.chan_id == channel_id]

    # Fail early with a clear message if I typo a channel name like "P1".
    if len(rows) == 0:
        raise ValueError(f"{channel_id} is not listed in labeled_anomalies.csv")

    train = _load_array(DATA_DIR / "train" / f"{channel_id}.npy")
    test = _load_array(DATA_DIR / "test" / f"{channel_id}.npy")

    # The CSV stores anomaly positions as text, e.g. "[[1200, 1500]]". I parse
    # each row and pool them, so a channel listed twice contributes both of its
    # sequences instead of crashing or silently losing one.
    #
    # I use literal_eval and not eval: literal_eval only understands plain
    # values like lists and numbers, while eval would run any code that
    # happened to be sitting in a file I downloaded off the internet.
    sequences = []
    for text in rows["anomaly_sequences"]:
        sequences.extend(ast.literal_eval(text))

    return train, test, sequences
