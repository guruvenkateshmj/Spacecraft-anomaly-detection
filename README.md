# Spacecraft telemetry anomaly detection

I reimplemented NASA JPL's **telemanom** detector (Hundman et al., KDD 2018) in
PyTorch, checked it against the original code until the outputs matched, and
then used it to work out where and why it misses anomalies on the SMAP and MSL
spacecraft data.

The part I'm proudest of isn't the reproduction. It's a specific mechanism I
found in the thresholding: **anomalies that fall inside the first rolling
window mask themselves**, and I backed that up with a controlled experiment.
I also tried a fix, and it didn't win. That result is written up here too.

In Milestone 2 I moved the same pipeline to ESA's anomaly detection benchmark
(ESA-ADB). The main finding there is about **units**: ESA's best telemanom
result comes from a single fixed error floor. Once I converted that floor into
my scaled units, my F0.5 went from 0.20 to 0.73 (mean of 3 seeds) without
retraining anything.

**Status:** Milestone 1 (NASA SMAP/MSL) done. Milestone 2 (ESA-ADB Mission 1):
pipeline checked against ESA's code, 3 seeds done. Next: my own error floor.

---

## Milestone 1 results at a glance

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

## Limitations (Milestone 1)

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

## Milestone 2: ESA-ADB Mission 1

ESA's Anomaly Detection Benchmark (ESA-ADB, Kotowski et al., 2024) is real
telemetry from an ESA mission, with events labelled by spacecraft operations
engineers. I used the lightweight subset of Mission 1 that the benchmark uses
in its own experiments: channels 41 to 46.

Two questions: does my port still work on telemetry this different, and can I
reproduce ESA's own telemanom numbers?

### The data

| | |
|---|---|
| Channels | 41–46, one model per channel |
| Sampling | resampled to a 30 s grid, the way ESA-ADB does it |
| Training | 2000 to 2006-10, 7.1 million rows per channel |
| Validation | 2006-10 to 2007-01, 265,000 rows |
| Test | 2007 to 2013, 7.36 million rows |
| Labelled test events | 65: 29 anomalies and 36 rare events |

Rare events are unusual but not anomalies. ESA's headline score counts both.

**Scoring** is ESA's corrected event-wise F0.5. The six channels are combined
first (a moment is flagged if any channel flags it). Recall is the share of
events that a detection touches. Event-level precision counts a detection that
touches no labelled event as a false positive, and is then multiplied by the
time-based true negative rate, so flagging long stretches of normal data costs
precision too.

### Checking it against ESA's code

| Check | Result |
|---|---|
| My loader (`src/esa_data.py`) vs a line-by-line pandas copy of ESA-ADB's preprocessing | **13 / 13** data slices identical, all 6 rescued short events identical |
| My scorer (`src/esa_scoring.py`) vs ESA-ADB's official `ESAScores` | **34 / 34** cases identical (largest difference 2.8e-17) |

### Training

Model and training rules are the same as in Milestone 1. The difference is
size: one pass over 7.1 million windows would take hours per epoch. So every
epoch trains on 50,000 windows drawn at random from the whole training period,
and validation uses the same 10,000 windows every epoch so early stopping
compares like with like. Prediction is not sampled: all 7.36 million test
windows get one. Each seed takes about 4.5 hours for all six channels on my
MacBook's CPU.

### First result: far too many false alarms

Anomalies and rare events, mean ± SD over 3 seeds:

| | Corrected precision | Recall | F0.5 |
|---|---|---|---|
| My port | 0.165 ± 0.040 | 0.836 ± 0.024 | 0.196 ± 0.045 |
| ESA: Telemanom-ESA | 0.148 | 0.894 | 0.178 |
| ESA: Telemanom-ESA-Pruned | 0.999 | 0.424 | 0.786 |

Recall was fine, but most detections touched no labelled event: 220 to 396
false positives depending on the seed. I was close to ESA's first variant and
nowhere near the second.

### What "Pruned" means: one number, and its units

According to the ESA-ADB paper, Telemanom-ESA-Pruned changes one setting. In
the thresholding there is a check that skips any window whose largest smoothed
error is below a fixed floor. telemanom hard-codes that floor at 0.05. ESA found
it far too high for their data and used 0.007, and their unpruned variant drops
the check altogether. (Despite the name, this has nothing to do with the
p = 0.13 pruning step, which runs in every version.)

The detail that matters is in ESA's code. Their model works on standardised
data, but they convert the predictions back to raw telemetry units before
taking the error (`modeling.py`, "Revert standardization"). So their 0.007 is
in **raw units**. My errors stay in z-units, where raw error = z error × std.
My training stds are 0.011 to 0.025, so my 0.05 floor was only 0.0006 to
0.0012 in raw units, about 6 to 13 times lower than ESA's.

My floor never blocked anything. With it removed, all six channels give
byte-identical detections (checked on seed 0), so my first run was in effect
ESA's unpruned variant.

The same floor in my units is 0.007 / std, worked out per channel (0.28 to
0.63). `score_esa.py --esa-pruned` does the conversion and reuses the saved
predictions:

| 3 seeds, mean ± SD | Corrected precision | Recall | F0.5 | False positives |
|---|---|---|---|---|
| My port, telemanom's floor | 0.165 ± 0.040 | 0.836 ± 0.024 | 0.196 ± 0.045 | 289 ± 94 |
| **My port, ESA's floor** | **0.948 ± 0.023** | **0.385 ± 0.015** | **0.733 ± 0.021** | **1.3 ± 0.6** |
| ESA: Telemanom-ESA-Pruned | 0.999 | 0.424 | 0.786 | — |

| Seed | F0.5, telemanom's floor | F0.5, ESA's floor | Flagged share of the test period |
|---|---|---|---|
| 0 | 0.144 | 0.739 | 0.75% → 0.12% |
| 1 | 0.228 | 0.710 | 0.55% → 0.14% |
| 2 | 0.215 | 0.751 | 0.60% → 0.14% |

The floor also makes the results much more stable: false positives range from
220 to 396 across seeds without it, and from 1 to 2 with it.

### The floor separates anomalies from rare events

The recall drop isn't spread evenly:

| Seed | Anomalies found (of 29), telemanom's floor → ESA's | Rare events found (of 36), telemanom's floor → ESA's |
|---|---|---|
| 0 | 26 → 24 | 28 → **1** |
| 1 | 25 → 24 | 28 → **0** |
| 2 | 26 → 24 | 30 → **2** |

Rare events leave small prediction errors and the floor removes them. Real
anomalies leave big ones and mostly survive. Scored on anomalies alone, ESA's
floor gives corrected precision 0.947 ± 0.021, recall 0.828 (24 of 29 in every
seed) and F0.5 0.920 ± 0.016. On this subset, most of what "Pruned" does is
filter out rare events.

### Where the false alarms came from

Each channel scored on its own, mean over 3 seeds:

| Channel | Sequences, telemanom's floor | False positives | Sequences, ESA's floor | False positives |
|---|---|---|---|---|
| 41 | 149 | 75.0 | 20 | 1.0 |
| 42 | 92 | 43.7 | 28 | 2.0 |
| 43 | 87 | 22.0 | 22 | 0.3 |
| 44 | 60 | 11.0 | 21 | 1.0 |
| 45 | 191 | 126.7 | 17 | 0.3 |
| 46 | 80 | 31.0 | 33 | 1.0 |

Channels 45 and 41 cause about two thirds of the false alarms, and channel 44
is the cleanest in every seed. With ESA's floor, the few false alarms left come
mostly from channel 42 (2 in every seed when it's scored alone).

### Limitations (Milestone 2)

- **The gap to ESA is real.** 0.786 − 0.733 = 0.053, about 2.5 SD of my
  3-seed spread, so it isn't seed noise. Most of it is precision: ESA has
  essentially no false positives, and each of my 1 or 2 costs about 4 points
  of event precision.
- **ESA's own numbers need some care.** Their recall of 0.424 × 65 events =
  27.6, which isn't a whole number of events. Their table may average several
  runs, so I compare at the second decimal, not the third.
- **0.007 is ESA's number, not mine.** ESA picked it by looking at their own
  model's training errors. I apply it unchanged, converted to my units, and
  never tuned it on the test set. Seeds 1 and 2 also saved predictions on the
  validation months (seed 0 predates that), so I can choose a floor from my
  own model's errors.
- **Not the same model as ESA's.** ESA trains one model on all six channels
  together, removes labelled anomalies from the training data and allows up
  to 1000 epochs. I train one model per channel on sampled epochs, with the
  anomalies left in.
- **One metric.** I compute ESA's headline corrected event-wise F0.5 only.
  ESA reports that the higher floor hurts their channel-aware scores, which I
  don't compute.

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
  esa_data.py      ESA-ADB loader: 30 s grid, labels, split, scaling
  esa_scoring.py   ESA-ADB's corrected event-wise metric
train.py           train one channel, save predictions
run_all.py         train all 81 channels, detect, score all 82 rows
run_baselines.py   the two baselines
plot_channel.py    telemetry / error / threshold plot for one channel
truncate_test.py   the first-window experiment
sweep_history.py   the streaming-start sweep
make_figures.py    every Milestone 1 figure in this README, from results/
esa_check.py       summary of the loaded ESA data
train_esa.py       train channels 41-46 with sampled epochs
score_esa.py       detect, combine channels, score (--esa-pruned for ESA's floor)
seeds_esa.sh       ESA seeds 1 and 2, trained and scored
results/           every result CSV the figures and tables come from
verify_against_original/   the checks against telemanom's and ESA-ADB's code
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

For Milestone 2, download the ESA Anomalies Dataset from Zenodo
(doi.org/10.5281/zenodo.12528696, linked from the ESA-ADB repo) and unzip
`ESA-Mission1` so that `data/esa/ESA-Mission1/` exists.

```
python esa_check.py                         # what got loaded
python train_esa.py --seed 0                # ~4.5 h on my MacBook
python score_esa.py --seed 0                # telemanom's error floor
python score_esa.py --seed 0 --esa-pruned   # ESA's floor, ~11 min, no retraining
```

## References

- K. Hundman, V. Constantinou, C. Laporte, I. Colwell, T. Soderstrom.
  *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic
  Thresholding.* KDD 2018. Code: github.com/khundman/telemanom
- R. Wu, E. Keogh. *Current Time Series Anomaly Detection Benchmarks are
  Flawed and are Creating the Illusion of Progress.* IEEE TKDE, 2021.
- K. Kotowski, C. Haskamp, et al. *European Space Agency Benchmark for
  Anomaly Detection in Satellite Telemetry.* arXiv:2406.17826, 2024.
  Code: github.com/kplabs-pl/ESA-ADB

## What's next

- Choose my own error floor from validation errors instead of borrowing 0.007.
- Check which 5 anomalies are missed in every seed, like Milestone 1's
  stability analysis.
- Test whether first-window masking shows up on ESA's data too.
- Figures for Milestone 2.
