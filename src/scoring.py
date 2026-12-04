"""Event-level scoring, done the way the telemanom paper does it.

The rule: a labelled anomaly counts as found if ANY flagged sequence overlaps
it, however briefly. I'm deliberately not scoring point by point. If I did, a
300-step anomaly would be worth six times a 50-step one, and my numbers would
stop being comparable with the paper's.

Three counts:
    true positive   a labelled anomaly that at least one flagged sequence hits
    false negative  a labelled anomaly that nothing hit
    false positive  a flagged sequence that hit no labelled anomaly

One rule from the original code (detector.py) that the paper doesn't spell
out: a flagged sequence only ever credits the FIRST labelled anomaly it
overlaps. See match_sequences.

Watch the asymmetry. True positives are counted per LABELLED anomaly, false
positives per FLAGGED sequence. So they don't add up to the number of
sequences I flagged, and that's on purpose: firing three times inside one real
anomaly is one hit, not three.
"""

import numpy as np


def flags_to_sequences(flags, offset=0):
    """Turn a True/False array into a list of [start, end] index pairs.

    `offset` shifts every index by a fixed amount. I don't need it yet, but
    the LSTM can't predict the first 250 steps of the test file, so its flags
    will be 250 short at the front and every position has to be shifted back
    before comparing against the labels. Building it in now means I can't
    forget it later, which the guide lists as one of the classic ways to get
    silently wrong answers on this dataset.
    """
    indices = np.flatnonzero(flags)
    if len(indices) == 0:
        return []

    # np.diff gives the gap between neighbouring flagged positions. A gap
    # bigger than 1 means the run was interrupted, so that's a split point.
    breaks = np.flatnonzero(np.diff(indices) > 1) + 1
    runs = np.split(indices, breaks)

    return [[int(run[0]) + offset, int(run[-1]) + offset] for run in runs]


def overlaps(a, b):
    """True if two [start, end] ranges touch at all, even by one step."""
    return a[0] <= b[1] and b[0] <= a[1]


def match_sequences(predicted, true):
    """Copy of detector.py's evaluate_sequences. Returns (found, fp).

    found[k] is True if labelled anomaly k was matched.

    One detail I didn't have before: when a flagged sequence overlaps the
    labels, the original credits ONLY THE FIRST labelled anomaly it touches.
    So one long flag spanning two anomalies counts as 1 hit, not 2. My old
    score() gave it 2. A flag that touches nothing is one false positive.
    """
    found = [False] * len(true)
    false_positives = 0
    for p in predicted:
        touched = [k for k, t in enumerate(true) if overlaps(p, t)]
        if touched:
            found[touched[0]] = True
        else:
            false_positives += 1
    return found, false_positives


def score(predicted, true):
    """True positives, false positives, false negatives - detector.py rules."""
    found, false_positives = match_sequences(predicted, true)
    true_positives = sum(found)
    return true_positives, false_positives, len(true) - true_positives


def detected_flags(predicted, true):
    """Which labelled anomalies were found, one True/False each.

    I need this per anomaly so I can split recall by class (point vs
    contextual).
    """
    return match_sequences(predicted, true)[0]


def precision_recall_f(tp, fp, fn, beta=0.5):
    """Precision, recall, and F-beta.

    The paper reports F0.5, not F1. A beta below 1 weights precision above
    recall, which matches the job: an operator buried in false alarms stops
    reading the alarms, and then the detector may as well not exist.
    """
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    if precision == 0 and recall == 0:
        return 0.0, 0.0, 0.0

    beta_squared = beta ** 2
    f = (1 + beta_squared) * precision * recall / (beta_squared * precision + recall)

    return precision, recall, f
