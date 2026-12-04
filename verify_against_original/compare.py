"""Run telemanom's own errors.py and detector.py next to my port on identical inputs."""
import os, sys, types
import numpy as np, pandas as pd
sys.path.insert(0, "../ref")
sys.path.insert(0, "..")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("data/run/smoothed_errors", exist_ok=True)

from telemanom.errors import Errors
from src.threshold import detect_anomalies
from src.scoring import score

cfg = types.SimpleNamespace(batch_size=70, window_size=30, smoothing_perc=0.05,
                            error_buffer=100, p=0.13, l_s=250, n_predictions=10)

def synthetic(rng, n, kind):
    t = np.arange(n + 260)
    col = np.sin(t / rng.uniform(20, 200)) * rng.uniform(0.2, 1)
    if kind == "flat": col = np.zeros_like(col) + rng.choice([0, 0.5])
    col += rng.normal(0, rng.uniform(0.001, 0.05), len(col))
    y_test = np.lib.stride_tricks.sliding_window_view(col[250:], 10)[:n].copy()
    pred = y_test[:, 0] + rng.normal(0, rng.uniform(0.005, 0.1), n)
    for _ in range(rng.integers(0, 4)):         # inject spikes and dips in the error
        s = rng.integers(0, n - 50); L = rng.integers(5, 300)
        pred[s:s + L] += rng.choice([-1, 1]) * rng.uniform(0.05, 2)
    return y_test, pred

rng = np.random.default_rng(0)
mismatch = 0
cases = 0
for trial in range(300):
    n = int(rng.choice([700, 1500, 1790, 2200, 2600, 5000, 8000]))
    kind = rng.choice(["wave", "wave", "flat"])
    y_test, pred = synthetic(rng, n, kind)
    chan = types.SimpleNamespace(y_test=y_test, y_hat=pred, id=rng.choice(["P-1", "C-2"]))
    try:
        e = Errors(chan, cfg, "run"); e.process_batches(chan)
        theirs = [[int(a), int(b)] for a, b in e.E_seq]
    except Exception as ex:
        theirs = f"ERR {type(ex).__name__}"
    mine, _ = detect_anomalies(y_test, pred, chan.id, True)
    cases += 1
    if theirs != mine:
        mismatch += 1
        print("MISMATCH", trial, n, kind, chan.id, theirs, mine)
print(f"errors.py vs threshold.py: {cases - mismatch}/{cases} identical")
