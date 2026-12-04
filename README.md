# Spacecraft telemetry anomaly detection

I reimplemented NASA JPL's **telemanom** detector (Hundman et al., KDD 2018) in
PyTorch, checked it against the original code until the outputs matched, and
then used it to work out where and why it misses anomalies on the SMAP and MSL
spacecraft data.

The part I'm proudest of isn't the reproduction. It's a specific mechanism I
found in the thresholding: **anomalies that fall inside the first rolling
window mask themselves**, and I backed that up with a controlled experiment.
I also tried a fix, and it didn't win. That result is written up here too.

**Status:** Milestone 1 (NASA SMAP/MSL) done. Milestone 2 (ESA-ADB) next.

---

## Results at a glance

82 label rows, 105 labelled anomalies, 3 training seeds, pruning on.

| | Precision | Recall | F0.5 |
|---|---|---|---|
| **This port** (mean ± SD over 3 seeds) | **79.6 ± 2.4%** | **75.6 ± 4.0%** | **0.787 ± 0.026** |
| Paper | 87.5% | 80.0% | — |

| Seed | Precision | Recall | F0.5 | tp / fp / fn |
|---|---|---|---|---|
| 0 | 76.8% | 72.4% | 0.758 | 76 / 23 / 29 |
| 1 | 81.2% | 74.3% | 0.798 | 78 / 18 / 27 |
| 2 | 80.8% | 80.0% | 0.806 | 84 / 20 / 21 |

- **Recall matches the paper.** Seed 2 hits exactly 80.0%. The only thing that
  changes between seeds is the random starting weights, and that alone moves
  recall by about 8 points.
- **Precision doesn't.** Every seed sits 6–11 points below 87.5%. Noise doesn't
  explain that, so it's on the limitations list.
- **SMAP vs MSL are very different.** MSL recall is 63.9% in every seed, SMAP
  ranges from 77% to 88%. Most of this README is about why.

![First port vs faithful port vs paper](figures/versions.png)

---

## 1. Getting the port right

My first version came from reading the paper. Run on all channels it got
**87.1% precision but only 26.0% recall**. When I read the actual source code,
most of what it does was missing from my version:

| Piece | My first version | telemanom's code |
|---|---|---|
| Model output | 1 step ahead | 10 steps ahead (only the first is used for errors) |
| Dropout | between LSTM layers | also after the second LSTM |
| Early stopping | patience 5, restore best weights | patience 10, min_delta 0.0003, keep last weights |
| Validation split | last 20% in time | random 20% of windows |
| Error smoothing | EWMA span 30 | EWMA span 105 |
| Thresholding | one pass over the whole file | rolling windows of 2100, stepping by 70 |
| Flagging | above ε | above ε **and** > 5% of the value range, ±100-step buffer, inverted errors too |
| Scoring | a flag credits every anomaly it overlaps | a flag credits only the first one it overlaps |

Fixing all of that took recall from 26% to 75.6%.

### Verification against the original

I ran telemanom's own files next to mine on identical inputs
(`verify_against_original/`):

| Check | Result |
|---|---|
| `errors.py` `process_batches` vs my `src/threshold.py` | **300 / 300** synthetic channels give identical sequences |
| `detector.py` `evaluate_sequences` vs my `src/scoring.py` | **2000 / 2000** random cases give identical tp/fp/fn |
| `channel.py` `shape_data` vs my `src/windows.py` | identical windows |

The original crashes on current numpy (`np.delete` with float indices). I
cast to int in both copies, and that is the only change I made to their code.

---

## 2. Pruning: where the precision comes from

Seed 0, pruning off vs on:

| | Precision | Recall | F0.5 | False positives |
|---|---|---|---|---|
| Pruning off | 47.9% | 77.1% | 0.519 | 88 |
| Pruning on (p = 0.13) | 76.8% | 72.4% | 0.758 | 23 |

Pruning removes 65 false alarms and costs 5 true detections. Almost all the
noise is SMAP (81 → 19); the MSL models barely need it (7 → 4).

![Pruning ablation](figures/pruning.png)

---

## 3. Where it fails

Across the 3 seeds, **70** anomalies are found every time, **19** depend on the
seed, and **16** are never found.

![Detection stability across seeds](figures/stability.png)

- 12 of the 16 never-found anomalies are **contextual** (mean hit rate: point
  83%, contextual 65%, the same pattern the paper reports).
- MSL is much worse: 10 of its 36 anomalies are never found, against 6 of 69 on
  SMAP.
- Seven SMAP channels (P-1, E-1, E-10, E-11, A-2, F-1, T-1) raise a false alarm
  in every seed and account for 38% of all false positives.

Two channels show two very different ways the method breaks.

### F-1: smoothing erases a one-sample spike

The labelled anomaly is a single drop to −1.0, the most extreme value in the
whole channel. But the EWMA (span 105) gives each error a weight of about
2/106 ≈ 0.019, so a raw error of 0.8 adds roughly 0.015 to the smoothed
error. That's about a third of the smoothed error's normal wobble. The same
smoothing that keeps false alarms down makes very short anomalies invisible.

![F-1](figures/F-1_seed0.png)

### T-9: the anomaly is big enough to hide itself

T-9's test file is short, so the whole thing is one window. The anomaly fills
about 40% of it and lifts the mean and SD the threshold is built from. Even the
lowest threshold tried (mean + 2.5 SD ≈ 0.65) sits above the highest error in
the file (≈ 0.58), so nothing gets flagged. Statisticians call this masking.

![T-9](figures/T-9_seed0.png)

---

## 4. First-window masking

T-9 made me ask why MSL does so badly. The first suspect was file length:
anomalies in files short enough to fit one window were never found 35% of the
time, against 11% elsewhere (Fisher p = 0.012). But every short file is MSL, so
that comparison can't separate "short file" from "MSL".

So I ran a controlled test (`truncate_test.py`). Take the SMAP anomalies (all
in long files), cut a piece out of the **same saved predictions** around each
one, and rerun detection on that piece alone. Nothing is retrained.

| Piece | Where the anomaly sits | Recall (49 anomalies × 3 seeds) |
|---|---|---|
| Full file | where it really is | 78.9% |
| 4000 steps | **inside** the first window | **68.7%** |
| 4000 steps | **after** the first window | **79.6%** |
| 2000 steps | inside (one window) | 66.7% |

The two 4000-step rows have the same model, the same predictions and the same
length. Only the anomaly's position changes, and recall moves by 11 points.

**Why:** every window after the first judges only its newest 70 values, so an
anomaly is judged as it arrives, before it has pulled up the mean and SD. The
first window judges all ~2100 of its values at once, with the whole anomaly
already inside its statistics.

**Why MSL suffers:** 30 of MSL's 36 anomalies start inside the first window,
against 5 of SMAP's 69.

![First-window test](figures/first_window.png)

*(The 68.7% bar comes from a run whose CSV was later overwritten, so that one
number is typed into `make_figures.py` by hand. Set `LEAD_IN = 1000` in
`truncate_test.py` to regenerate it.)*

---

## 5. A fix that didn't win

If the first window is the problem, make it behave like the others. With
`--streaming-start`, the first window becomes a series of growing windows
(`[0, 500)`, `[0, 570)`, `[0, 640)` …) that each judge only their newest 70
values.

It does what it was meant to: across 3 seeds it recovered 12 detections, **every
one of them an early anomaly**, including three that the original never finds
(M-1, M-2, T-9). But with only 500 values of history the threshold is noisy, and
false positives went from 20 to 34 per seed.

I swept how much history the streaming start begins with:

| History | Precision | Recall | F0.5 | FP per seed | MSL recall |
|---|---|---|---|---|---|
| 500 | 70.2% | 77.1% | 0.715 | 34.3 | 69.4% |
| 1000 | 74.5% | 77.1% | 0.750 | 27.7 | 69.4% |
| 1500 | 77.7% | 74.9% | 0.771 | 22.7 | 64.8% |
| 2100 (= original) | 79.6% | 75.6% | **0.787** | 20.3 | 63.9% |

F0.5 rises steadily and peaks at the original design. The masking is real, but
under a precision-weighted metric the original's choice (accept masking, avoid
noise) is the better one. It would be worth revisiting under a recall-weighted
metric.

![History sweep](figures/history_sweep.png)

---

## Baselines

Two simple detectors on the same 81 channels, to see how much the LSTM adds:

| Baseline | Precision | Recall |
|---|---|---|
| z-score (z = 3 vs training data) | 5.4% | 55.2% |
| outside the training min/max | 5.8% | 45.7% |

One thing these turned up: **12 channels have completely flat normal
telemetry**, and they hold 15 of the 105 anomalies (14%). On those, "anything
that isn't the constant" already finds 94% of anomalies with 100% precision.

---

## Limitations

- **Precision gap.** 79.6% vs the paper's 87.5%, consistent across seeds.
  Likely contributors: Keras of that era used `hard_sigmoid` gates where
  PyTorch uses a real sigmoid, and PyTorch's LSTM has one extra bias vector
  (86,890 parameters vs 86,250 for the 25-feature SMAP model). The published
  numbers may also come from an earlier version of the code than the one
  released.
- **The paper's F0.5 column** doesn't reconcile with its own precision and
  recall, so I compare against precision and recall only.
- **Three seeds** is enough to show the spread, not to pin it down.
- **P-2 is listed twice** in `labeled_anomalies.csv`. I score it twice, like
  telemanom does, so it's 82 rows and 105 anomalies.
- **Shuffled validation split.** telemanom takes a random 20% of overlapping
  windows as validation, so neighbouring windows sit on both sides of the split.
  I kept it to match the original, but I wouldn't choose it myself.
- **Overlap scoring is generous.** One long flag touching the label counts as a
  hit, whatever else it covers. This is the scoring the paper uses, and it is
  part of a wider critique of these benchmarks (Wu & Keogh, 2021).
- **The truncation test uses SMAP only** (anomalies ≤ 1000 steps), because
  that's where the files are long enough to move an anomaly around.

---

## Repository layout

```
src/
  data.py          load a channel, labels per CSV row
  windows.py       250-step windows, 10-step targets, shuffled split
  model.py         2-layer LSTM (80 units), Keras-style init
  threshold.py     port of telemanom's errors.py (+ my --streaming-start option)
  scoring.py       port of detector.py's scoring
  baselines.py     z-score and min/max baselines
train.py           train one channel, save predictions
run_all.py         train all 81 channels, detect, score all 82 rows
run_baselines.py   the two baselines
plot_channel.py    telemetry / error / threshold plot for one channel
truncate_test.py   the first-window experiment
sweep_history.py   the streaming-start sweep
make_figures.py    every figure in this README, from results/
results/           every result CSV the figures and tables come from
verify_against_original/   the checks against telemanom's code
```

## Running it

```
pip install -r requirements.txt

# data: download data.zip and labeled_anomalies.csv (links in the telemanom
# repo's README) and put them so that data/train, data/test and
# data/labeled_anomalies.csv exist

python run_all.py --seed 0                    # ~75 min on my MacBook
python run_all.py --seed 0 --no-prune         # reuses the trained models
python run_all.py --seed 0 --streaming-start  # my first-window variant
python plot_channel.py --channel T-9
python truncate_test.py
python sweep_history.py
python make_figures.py
```

Detection only needs the saved predictions, so everything after the first
`run_all.py` takes about a minute per seed.

## References

- K. Hundman, V. Constantinou, C. Laporte, I. Colwell, T. Soderstrom.
  *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic
  Thresholding.* KDD 2018. Code: github.com/khundman/telemanom
- R. Wu, E. Keogh. *Current Time Series Anomaly Detection Benchmarks are
  Flawed and are Creating the Illusion of Progress.* IEEE TKDE, 2021.

## What's next

Milestone 2: run the same pipeline on the ESA Anomaly Detection Benchmark
(Mission 1, channels 41–46), and test whether first-window masking shows up on
ESA's data too.
