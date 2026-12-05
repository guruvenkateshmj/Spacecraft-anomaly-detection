"""ESA-ADB's corrected event-wise precision, recall and F0.5.

A port of the event-wise part of ESAScores in ESA's official code
(kplabs-pl/ESA-ADB, timeeval/metrics/ESA_ADB_metrics.py), checked against the
original in verify_against_original/esa_score_compare.py.

How ESA scores a detector, in plain words:

    1. All six channels are judged TOGETHER. A moment counts as "flagged" if
       ANY channel is flagged then (ESA takes the max of the binary scores
       across target channels). An event counts as one event, whichever
       channels it shows up on.
    2. Flagged moments are joined into detection intervals. A flag on test row
       i covers [time_i, time_i+1): from that grid point up to (not including)
       the next one. A run that reaches the very end of the test period is
       closed at the last grid point.
    3. Per labelled event (one ID, possibly several rows across channels):
           - true positive  if any detection interval touches any of its rows
           - false negative otherwise
       Extra detections on an already-found event are "redundant": they don't
       count against precision, but they lower ALARMING precision.
    4. A detection is a false positive only if it touches NO labelled event at
       all - including events not being scored (e.g. communication gaps, or
       rare events when scoring anomalies only).
    5. The correction (Sehili & Zhang, 2023): event-wise precision is
       multiplied by the true negative rate IN TIME,
           TNR = 1 - (flagged seconds that are nominal) / (nominal seconds)
       Without this, flagging everything would score perfect precision,
       because one huge detection overlapping every event isn't a false
       positive under rule 4.
    6. F0.5 = 1.25 * P * R / (0.25 * P + R), with the corrected P.

ESA's own Telemanom-ESA-Pruned on channels 41-46 scores corrected event-wise
F0.5 = 0.786 (precision 0.999, recall 0.424) with anomalies AND rare events.

I use the `portion` library for the interval logic, like ESA does, so open
and closed interval ends behave exactly as in the original.
"""

import numpy as np
import pandas as pd
import portion as P

from src.esa_data import ESA_DIR, STEP

DEFAULT_CATEGORIES = ("Anomaly", "Rare Event")   # ESA-ADB's main setting


def test_labels(channels, test_start, test_end):
    """labels.csv rows for these channels that lie fully inside the test period.

    Same filtering as ESA's TimeEval fork (core/experiments.py): keep rows
    with StartTime >= first test timestamp and EndTime <= last test timestamp,
    restricted to the target channels, then drop the Channel column. The
    Category comes from anomaly_types.csv.
    """
    labels = pd.read_csv(ESA_DIR / "labels.csv", parse_dates=["StartTime", "EndTime"])
    for column in ["StartTime", "EndTime"]:
        labels[column] = labels[column].dt.tz_localize(None)
    labels = labels[(labels.StartTime >= test_start) & (labels.EndTime <= test_end)]
    labels = labels[labels.Channel.isin(channels)].drop(columns=["Channel"])
    types = pd.read_csv(ESA_DIR / "anomaly_types.csv")[["ID", "Category"]]
    return labels.merge(types, on="ID", how="left").reset_index(drop=True)


def detection_intervals(flags, test_start):
    """Turn per-row flags into detection intervals with real timestamps.

    flags      boolean array, one entry per test row (True = flagged)
    test_start timestamp of test row 0

    Mirrors convert_time_series_to_events in ESA's utils.py: a run of flags
    from row a to row b becomes [time_a, time_{b+1}), or [time_a, time_b] if
    the run reaches the last row.
    """
    flags = np.asarray(flags, dtype=bool)
    n = len(flags)
    padded = np.concatenate(([False], flags, [False])).astype(np.int8)
    starts = np.flatnonzero(np.diff(padded) == 1)        # first flagged row of each run
    stops = np.flatnonzero(np.diff(padded) == -1)        # row just after each run

    def time_of(row):
        return test_start + STEP * int(row)

    intervals = []
    for a, b in zip(starts, stops):
        if b == n:
            intervals.append(P.closed(time_of(a), time_of(n - 1)))
        else:
            intervals.append(P.closedopen(time_of(a), time_of(b)))
    return P.Interval(*intervals)


def _seconds(interval):
    """Total length of a (possibly multi-part) interval, in seconds."""
    return sum((part.upper - part.lower).total_seconds() for part in interval)


def esa_event_scores(labels, detections, full_range, categories=DEFAULT_CATEGORIES, beta=0.5):
    """Corrected event-wise scores. Same logic, same order as ESA's ESAScores.

    labels      output of test_labels (rows of all categories)
    detections  output of detection_intervals
    full_range  (first test timestamp, last test timestamp)
    categories  which event categories are scored (the rest only matter for
                rule 4: touching them is not a false positive)
    """
    scored = labels[labels.Category.isin(categories)]
    events = list(detections)                    # the separate detection intervals
    matched = [False] * len(events)

    true_positives = false_negatives = redundant = 0
    for event_id in scored.ID.unique():
        rows = scored[scored.ID == event_id]
        event = P.Interval(*[P.closed(s, e) for s, e in zip(rows.StartTime, rows.EndTime)])

        hits_per_part = [0] * len(event)
        found = False
        for k, detection in enumerate(events):
            if detection.upper < event.lower or detection.lower > event.upper:
                continue                         # nowhere near this event
            touches = [not (detection & part).empty for part in event]
            if not any(touches):
                continue
            matched[k] = True
            if not found:
                true_positives += 1              # one hit per event, however many detections
                found = True
            for i, touched in enumerate(touches):
                hits_per_part[i] += touched
        redundant += sum(h - 1 for h in hits_per_part if h > 1)
        if not found:
            false_negatives += 1

    # Rule 4: unmatched detections that also miss every labelled row.
    every_event = P.Interval(*[P.closed(s, e) for s, e in zip(labels.StartTime, labels.EndTime)])
    false_positives = sum(1 for detection, hit in zip(events, matched)
                          if not hit and (detection & every_event).empty)

    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    alarming_precision = true_positives / (true_positives + redundant) if true_positives + redundant else 0.0

    # Rule 5: multiply by the true negative rate in time.
    tnr = float("nan")
    if precision > 0:
        nominal = P.closed(*full_range) - every_event
        tnr = 1 - _seconds(nominal & detections) / _seconds(nominal)
        precision *= tnr

    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    denominator = beta ** 2 * precision + recall
    f_beta = (1 + beta ** 2) * precision * recall / denominator if denominator else 0.0

    return {"precision": precision, "recall": recall, f"F{beta}": f_beta,
            "alarming_precision": alarming_precision, "tnr": tnr,
            "tp": true_positives, "fp": false_positives, "fn": false_negatives,
            "redundant": redundant, "n_detections": len(events)}
