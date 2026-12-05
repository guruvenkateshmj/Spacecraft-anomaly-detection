"""Check src/esa_data.py against a literal pandas copy of ESA's preprocessing.

My loader builds the 30 s grid with array operations because ESA's way
(pandas .loc per label, reindex, a Python loop over every 30 s bucket) is
slow on 15 million samples. This file writes ESA's steps out the slow,
literal way and checks both give identical values and labels:

    - 13 twelve-hour slices around labelled events and the start of the file
    - every point where a short event gets rescued (the trickiest rule)

Run from the project folder:  python verify_against_original/esa_grid_compare.py
"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import esa_data as E

raw = pd.read_pickle(E.ESA_DIR / "channels" / "channel_41.zip")
labels = E._read_labels()
lab41 = labels[labels.Channel == "channel_41"]

def esa_reference(param_df, labels):
    # ESA's steps, written out literally (Mission1_semisupervised_prep_from_raw.py)
    param_df = param_df.rename(columns={"channel_41": "value"}).copy()
    param_df["label"] = np.uint8(0)
    for _, row in labels.iterrows():
        param_df.loc[row["StartTime"]:row["EndTime"], "label"] = E._label_code(row.Category)
    first = pd.Timestamp(param_df.index[0]).floor(freq=E.STEP)
    last = pd.Timestamp(param_df.index[-1]).ceil(freq=E.STEP)
    rng = pd.date_range(first, last, freq=E.STEP)
    out = param_df.reindex(rng, method="ffill")
    out.iloc[0] = param_df.iloc[0]
    for ts, group in param_df.groupby(pd.Grouper(freq=E.STEP)).indices.items():
        if len(group) <= 1: continue
        org = param_df.iloc[group]
        if org.label.values[-1] != E.NOMINAL: continue
        ann = (org.label == E.ANOMALY) | (org.label == E.RARE_EVENT)
        if ann.any():
            out.loc[ts + E.STEP] = org[ann].iloc[-1]
    out = out.loc[rng]          # drop any row .loc appended past the end
    return out.value.to_numpy(np.float32), out.label.to_numpy(np.uint8)

# slices around labelled events, plus the very start of the file
centres = list(lab41.StartTime.iloc[:12]) + [raw.index[0] + pd.Timedelta(hours=6)]
total_restored = 0
for c in centres:
    piece = raw.loc[c - pd.Timedelta(hours=6): c + pd.Timedelta(hours=6)]
    ref_v, ref_l = esa_reference(piece, lab41)
    t = piece.index; v = piece["channel_41"].to_numpy(np.float32)
    rl = E._label_raw_samples(t, labels, "channel_41")
    start, gv, gl = E._to_grid(t, v, rl)
    total_restored += E._restore_short_events(t, v, rl, start, gv, gl)
    assert len(gv) == len(ref_v), (len(gv), len(ref_v))
    assert np.array_equal(gv, ref_v) and np.array_equal(gl, ref_l), c
print(f"{len(centres)} slices identical to the ESA-style pandas reference "
      f"(restored samples in slices: {total_restored})")

# Now slices around the buckets that actually get rescued, so that path is tested too.
t = raw.index; v = raw["channel_41"].to_numpy(np.float32)
rl = E._label_raw_samples(t, labels, "channel_41")
start, gv, gl = E._to_grid(t, v, rl)
before = gl.copy()
n = E._restore_short_events(t, v, rl, start, gv, gl)
changed = np.flatnonzero((gl != before))
print("rescued in full channel:", n, " grid labels changed at", len(changed), "points")
for idx in changed:
    when = start + E.STEP * int(idx)
    piece = raw.loc[when - pd.Timedelta(hours=2): when + pd.Timedelta(hours=2)]
    ref_v, ref_l = esa_reference(piece, lab41)
    pt = piece.index; pv = piece["channel_41"].to_numpy(np.float32)
    prl = E._label_raw_samples(pt, labels, "channel_41")
    ps, pgv, pgl = E._to_grid(pt, pv, prl)
    k = E._restore_short_events(pt, pv, prl, ps, pgv, pgl)
    assert k >= 1 and np.array_equal(pgv, ref_v) and np.array_equal(pgl, ref_l), when
    print("  identical around", when, "(rescued here:", k, ")")
