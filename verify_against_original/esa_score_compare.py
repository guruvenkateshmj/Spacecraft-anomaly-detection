"""Check src/esa_scoring.py against ESA's own ESAScores, on identical inputs.

Needs a copy of ESA's metric code next to the project (not committed):
    ../esa_ref/esa_official/  with ESA_ADB_metrics.py, utils.py,
    affiliation_based_metrics_repo/ (from kplabs-pl/ESA-ADB timeeval/metrics)
    and a stub metric.py:  class Metric: pass
and `pip install portion`.

Inputs: the REAL test labels of channels 41-46, plus random detection
patterns of every kind - none, everything, a few long runs, many short
spikes, spikes placed exactly on labelled events. For each one I compare
event-wise precision, recall, F0.5 and alarming precision.
"""
import contextlib, io, sys
sys.path.insert(0, ".")
sys.path.insert(0, "../esa_ref")
import numpy as np, pandas as pd

from esa_official.ESA_ADB_metrics import ESAScores
from src.esa_data import ESA_CHANNELS, STEP, TEST_START
from src.esa_scoring import detection_intervals, esa_event_scores, test_labels

n_rows = 7_364_160
test_start = TEST_START + STEP
test_end = test_start + STEP * (n_rows - 1)
labels = test_labels(ESA_CHANNELS, test_start, test_end)
times = test_start + STEP * np.arange(n_rows)

def label_rows(row_times):
    offsets = pd.DatetimeIndex(row_times) - test_start
    return np.clip((offsets // STEP).to_numpy().astype(int), 0, n_rows - 1)

rng = np.random.default_rng(0)
cases = {"nothing": np.zeros(n_rows, bool), "everything": np.ones(n_rows, bool)}
for k in range(6):                          # random long runs
    f = np.zeros(n_rows, bool)
    for s in rng.integers(0, n_rows - 50_000, rng.integers(1, 40)):
        f[s:s + rng.integers(1, 50_000)] = True
    cases[f"runs_{k}"] = f
for k in range(6):                          # many short spikes
    f = np.zeros(n_rows, bool); f[rng.integers(0, n_rows, rng.integers(10, 3000))] = True
    cases[f"spikes_{k}"] = f
for k in range(4):                          # hits on a random subset of real events, plus noise
    f = np.zeros(n_rows, bool)
    pick = labels.sample(frac=rng.uniform(0.2, 0.9), random_state=k)
    for s in label_rows(pick.StartTime.values): f[s:s + rng.integers(1, 200)] = True
    f[rng.integers(0, n_rows, 200)] = True
    cases[f"on_events_{k}"] = f
f = np.zeros(n_rows, bool); f[-5:] = True; cases["run_to_the_end"] = f

keys = [("precision", "EW_precision"), ("recall", "EW_recall"),
        ("F0.5", "EW_F_0.50"), ("alarming_precision", "alarming_precision")]
worst = 0.0
for name, flags in cases.items():
    for cats in (["Rare Event", "Anomaly"], ["Anomaly"]):
        mine = esa_event_scores(labels, detection_intervals(flags, test_start),
                                (test_start, test_end), categories=cats)
        y_pred = pd.DataFrame({"Timestamp": times, "Score": flags.astype(np.uint8)})
        official = ESAScores(betas=0.5, select_labels={"Category": cats}, full_range=None)
        with contextlib.redirect_stdout(io.StringIO()):   # ESA's code prints lists
            try:
                theirs = official.score(labels, y_pred)
            except Exception as e:                        # affiliation part can fail on edge cases
                theirs = None; err = e
        if theirs is None:
            print(f"{name:16s} {'+'.join(cats):18s} official raised {type(err).__name__}; skipped")
            continue
        diff = max(abs(mine[a] - theirs[b]) for a, b in keys)
        worst = max(worst, diff)
        print(f"{name:16s} {'+'.join(cats):18s} F0.5 mine {mine['F0.5']:.6f} "
              f"official {theirs['EW_F_0.50']:.6f}  max diff {diff:.1e}")
print(f"\nlargest difference over all cases: {worst:.1e}")
