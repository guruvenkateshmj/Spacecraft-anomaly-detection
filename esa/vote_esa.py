"""Channel voting on ESA-ADB: flag a moment only when K of the 6 channels agree.

So far a moment counts as flagged if ANY of the six channels flags it, so
every channel's false alarms add up. With my rolling floor each channel
scores 0.72-0.89 on its own, but only 0.73 together.

Voting asks for agreement instead. A test row is flagged only if at least K
channels flagged it (each channel's own detections, buffers included, as
score_esa.py saved them). K = 1 is the old "any channel" rule, so it must
reproduce score_esa.py's numbers exactly, and the script checks that.

K = 2 is the setting I fixed before looking: the smallest step away from
"any channel". I run K = 1 to 6 as well, to show how much the result depends
on K, but K = 2 is the one I report.

Nothing is detected again. This only recombines the saved detections of all
five floors and three seeds, so it takes a few minutes.

Writes results/esa_voting.csv, one row per floor, seed and K.

Usage:
    python -m esa.vote_esa
"""

import numpy as np
import pandas as pd

from src.esa_data import ESA_CHANNELS, STEP, load_esa_channel
from src.esa_scoring import detection_intervals, esa_event_scores, test_labels

# File suffix written by score_esa.py, and the name I use for each floor.
FLOORS = [
    ("", "telemanom's 0.05"),
    ("_esapruned", "ESA's 0.007"),
    ("_ownfloor", "static (Milestone 2)"),
    ("_rolling", "rolling (Milestone 3)"),
    ("_aci", "ACI (Milestone 3)"),
]
SEEDS = [0, 1, 2]
CHOSEN_K = 2                  # fixed before looking at any voting result


def votes_per_row(detections, n_rows):
    """How many of the six channels flagged each test row."""
    votes = np.zeros(n_rows, dtype=np.int8)
    for channel in ESA_CHANNELS:
        flagged = np.zeros(n_rows, dtype=bool)
        for start, end in detections[channel]:
            flagged[start:end + 1] = True
        votes += flagged
    return votes


def main():
    data = load_esa_channel(ESA_CHANNELS[0])
    n_rows = len(data["test"])
    test_start = data["test_start_time"]
    test_end = test_start + STEP * (n_rows - 1)
    labels = test_labels(ESA_CHANNELS, test_start, test_end)

    rows = []
    for suffix, floor in FLOORS:
        for seed in SEEDS:
            votes = votes_per_row(np.load(f"results/esa_detections_seed{seed}{suffix}.npz"), n_rows)
            for k in range(1, len(ESA_CHANNELS) + 1):
                intervals = detection_intervals(votes >= k, test_start)
                both = esa_event_scores(labels, intervals, (test_start, test_end))
                anomalies = esa_event_scores(labels, intervals, (test_start, test_end),
                                             categories=("Anomaly",))
                rows.append({"floor": floor, "seed": seed, "k": k,
                             "precision": both["precision"], "recall": both["recall"],
                             "F0.5": both["F0.5"], "fp": both["fp"],
                             "anomalies_found": anomalies["tp"],
                             "rare_found": both["tp"] - anomalies["tp"],
                             "anomalies_F0.5": anomalies["F0.5"]})

            # K = 1 is "any channel": it must give exactly what score_esa.py gave.
            k1 = rows[-len(ESA_CHANNELS)]
            saved = pd.read_csv(f"results/esa_scores_seed{seed}{suffix}.csv").iloc[0]
            assert k1["fp"] == saved["fp"] and abs(k1["F0.5"] - saved["F0.5"]) < 1e-12, \
                f"K = 1 doesn't match score_esa.py for {floor}, seed {seed}"
        print(f"{floor}: done (K = 1 matches score_esa.py for all 3 seeds)")

    table = pd.DataFrame(rows)
    table.to_csv("results/esa_voting.csv", index=False)

    print(f"\nK = 1 (any channel) vs K = {CHOSEN_K} (at least 2 agree), mean ± SD over 3 seeds:")
    for floor in table.floor.unique():
        for k in (1, CHOSEN_K):
            t = table[(table.floor == floor) & (table.k == k)]
            print(f"  {floor:22s} K={k}  F0.5 {t['F0.5'].mean():.3f} ± {t['F0.5'].std():.3f}   "
                  f"P {t.precision.mean():.3f}  R {t.recall.mean():.3f}   "
                  f"FP {t.fp.mean():5.1f}   anomalies {t.anomalies_found.mean():4.1f}/29   "
                  f"rare {t.rare_found.mean():4.1f}/36")

    print("\nmean F0.5 by K (how much the result depends on K):")
    print(table.pivot_table(index="floor", columns="k", values="F0.5", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
