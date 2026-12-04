"""detector.py's evaluate_sequences vs my scoring.score, on random sequences."""
import sys, types
import numpy as np, pandas as pd
sys.path.insert(0, "../ref"); sys.path.insert(0, "..")
for name in ["telemanom.helpers", "telemanom.channel", "telemanom.modeling"]:
    stub = types.ModuleType(name); stub.Config = stub.Channel = stub.Model = object
    sys.modules[name] = stub
import telemanom.helpers as h; h.setup_logging = lambda *a, **k: None
import logging, telemanom.detector as D; D.logger = logging.getLogger("x")
from telemanom.detector import Detector
from src.scoring import score

det = Detector.__new__(Detector)
det.result_tracker = {"true_positives": 0, "false_positives": 0, "false_negatives": 0}
rng = np.random.default_rng(1); bad = 0
for trial in range(2000):
    def seqs(k):
        out = []
        for _ in range(k):
            s = int(rng.integers(0, 3000)); out.append([s, s + int(rng.integers(1, 400))])
        return sorted(out)
    true, pred = seqs(rng.integers(1, 4)), seqs(rng.integers(0, 6))
    errors = types.SimpleNamespace(E_seq=[tuple(p) for p in pred], anom_scores=[])
    row = pd.Series({"anomaly_sequences": str(true)}, dtype=object)
    r = det.evaluate_sequences(errors, row)
    theirs = (r["true_positives"], r["false_positives"], r["false_negatives"])
    if theirs != score(pred, true):
        bad += 1; print(true, pred, theirs, score(pred, true))
print(f"evaluate_sequences vs score: {2000 - bad}/2000 identical")
