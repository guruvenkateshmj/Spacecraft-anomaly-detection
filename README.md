# Spacecraft telemetry anomaly detection

I reimplemented NASA JPL's **telemanom** detector (Hundman et al., KDD 2018) in
PyTorch, checked it against the original code until the outputs matched, and
used it on two sets of real spacecraft telemetry: NASA's SMAP and MSL
(Milestone 1), then ESA's Anomaly Detection Benchmark (Milestone 2). On ESA's
data I then tried thresholds that adapt to slow drift, and a vote across
channels (Milestone 3).

What I found:

- **First-window masking.** Anomalies that fall inside the first rolling
  window mask themselves. Same anomalies, same predictions: 68.7% recall when
  the anomaly sits inside the first window, 79.6% when it sits after it. My
  fix for it didn't win, and that's written up too.
- **A units mismatch on ESA-ADB.** ESA's best telemanom result depends on one
  fixed error floor, set in raw units. Converted into my scaled units, it
  takes my F0.5 from 0.20 to 0.73 over 3 seeds (ESA: 0.786), with no
  retraining.
- **What that floor really does.** It throws away almost every rare event (1
  of 36 kept). A floor set from normal validation errors keeps two thirds of
  them, but it can't keep up with drift and ends up worse on average (0.59 ±
  0.20).
- **A floor that follows the drift, and channels that must agree.** Scaling
  the floor with the median error of the last 90 days ties ESA's F0.5
  (0.733) while finding almost twice as many events. Flagging a moment only
  when at least 2 of the 6 channels agree then takes it to **0.885 ± 0.006**,
  above ESA's published 0.786, with one false alarm per seed. Adaptive
  conformal inference keeps its alarm-rate guarantee but does worse.

**Status:** all three milestones done. Open items are at the end.

## Results at a glance

Mean over 3 training seeds. The two milestones use different metrics, each
the one its benchmark defines.

| | Data | This port | Published |
|---|---|---|---|
| Milestone 1 | NASA SMAP + MSL, 82 label rows | precision 79.6%, recall 75.6% | precision 87.5%, recall 80.0% |
| Milestone 2 | ESA-ADB Mission 1, channels 41–46 | corrected event-wise F0.5 0.733 ± 0.021, recall 0.39 | 0.786, recall 0.42 |
| Milestone 3 | same, rolling floor + 2-of-6 channel vote | corrected event-wise F0.5 0.885 ± 0.006, recall 0.65 | 0.786, recall 0.42 |

---

## Milestone 1: NASA SMAP and MSL

### Results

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
  ranges from 77% to 88%. Sections 3 and 4 are about why.

![First port vs faithful port vs paper](figures/versions.png)

### 1. Getting the port right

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

#### Verification against the original

I ran telemanom's own files next to mine on identical inputs
(`verify_against_original/`):

| Check | Result |
|---|---|
| `errors.py` `process_batches` vs my `src/threshold.py` | **300 / 300** synthetic channels give identical sequences |
| `detector.py` `evaluate_sequences` vs my `src/scoring.py` | **2000 / 2000** random cases give identical tp/fp/fn |
| `channel.py` `shape_data` vs my `src/windows.py` | identical windows |

The original crashes on current numpy (`np.delete` with float indices). I
cast to int in both copies, and that is the only change I made to their code.

### 2. Pruning: where the precision comes from

Seed 0, pruning off vs on:

| | Precision | Recall | F0.5 | False positives |
|---|---|---|---|---|
| Pruning off | 47.9% | 77.1% | 0.519 | 88 |
| Pruning on (p = 0.13) | 76.8% | 72.4% | 0.758 | 23 |

Pruning removes 65 false alarms and costs 5 true detections. Almost all the
noise is SMAP (81 → 19); the MSL models barely need it (7 → 4).

![Pruning ablation](figures/pruning.png)

### 3. Where it fails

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

#### F-1: smoothing erases a one-sample spike

The labelled anomaly is a single drop to −1.0, the most extreme value in the
whole channel. But the EWMA (span 105) gives each error a weight of about
2/106 ≈ 0.019, so a raw error of 0.8 adds roughly 0.015 to the smoothed
error. That's about a third of the smoothed error's normal wobble. The same
smoothing that keeps false alarms down makes very short anomalies invisible.

![F-1](figures/F-1_seed0.png)

#### T-9: the anomaly is big enough to hide itself

T-9's test file is short, so the whole thing is one window. The anomaly fills
about 40% of it and lifts the mean and SD the threshold is built from. Even the
lowest threshold tried (mean + 2.5 SD ≈ 0.65) sits above the highest error in
the file (≈ 0.58), so nothing gets flagged. Statisticians call this masking.

![T-9](figures/T-9_seed0.png)

### 4. First-window masking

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

### 5. A fix that didn't win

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

### Baselines

Two simple detectors on the same 81 channels, to see how much the LSTM adds:

| Baseline | Precision | Recall |
|---|---|---|
| z-score (z = 3 vs training data) | 5.4% | 55.2% |
| outside the training min/max | 5.8% | 45.7% |

One thing these turned up: **12 channels have completely flat normal
telemetry**, and they hold 15 of the 105 anomalies (14%). On those, "anything
that isn't the constant" already finds 94% of anomalies with 100% precision.

### Limitations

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
in its own experiments: channels 41 to 46. Two questions: does my port hold up
on telemetry this different, and can I reproduce ESA's own telemanom numbers?

### Setup

| | |
|---|---|
| Channels | 41–46, one model per channel |
| Sampling | 30 s grid, built the way ESA-ADB builds it |
| Training | 2000 to 2006-10, 7.1 million rows per channel |
| Validation | 2006-10 to 2007-01, 265,000 rows |
| Test | 2007 to 2013, 7.36 million rows |
| Labelled test events | 65: 29 anomalies and 36 rare events (unusual, but not anomalies) |

**Training.** Same model and rules as Milestone 1. One pass over 7.1 million
windows would take hours, so every epoch trains on 50,000 windows drawn at
random from the whole training period, and validation uses the same 10,000
windows every epoch so early stopping compares like with like. Every one of
the 7.36 million test windows gets a prediction. One seed takes about 4.5
hours on my MacBook's CPU.

**Scoring** is ESA's corrected event-wise F0.5 on anomalies and rare events
together, which is ESA's headline setting. The six channels are combined
first: a moment is flagged if any channel flags it. Recall is the share of
events a detection touches. A detection that touches no event is a false
positive, and event precision is multiplied by the time-based true negative
rate, so flagging long stretches of normal data costs precision too.

### Checking it against ESA's code

| Check | Result |
|---|---|
| My loader (`src/esa_data.py`) vs a line-by-line pandas copy of ESA-ADB's preprocessing | **13 / 13** data slices identical, all 6 rescued short events identical |
| My scorer (`src/esa_scoring.py`) vs ESA-ADB's official `ESAScores` | **34 / 34** cases identical (largest difference 2.8e-17) |
| Seed 0 trained a second time from scratch (`compare_seed0.py`) | **byte-identical** predictions on all 6 channels: training is fully reproducible |

### 1. First result: far too many false alarms

Mean ± SD over 3 seeds:

| | Corrected precision | Recall | F0.5 |
|---|---|---|---|
| My port | 0.165 ± 0.040 | 0.836 ± 0.024 | 0.196 ± 0.045 |
| ESA: Telemanom-ESA | 0.148 | 0.894 | 0.178 |
| ESA: Telemanom-ESA-Pruned | 0.999 | 0.424 | 0.786 |

Recall was fine, but most detections touched no labelled event: 220 to 396
false positives depending on the seed. Scored one at a time, channels 45 and
41 cause about two thirds of them and channel 44 is the cleanest in every seed
(`results/esa_channels_*.csv`). I was close to ESA's first variant and nowhere
near the second.

### 2. What "Pruned" means: one number, and its units

According to the ESA-ADB paper, Telemanom-ESA-Pruned changes one setting. The
thresholding skips any window whose largest smoothed error is below a fixed
floor. telemanom hard-codes that floor at 0.05. ESA found it far too high for
their data and used 0.007, and their unpruned variant drops the check. (Despite
the name, this has nothing to do with the p = 0.13 pruning step, which runs in
every version.)

The detail that matters is in ESA's code. Their model works on standardised
data, but they convert the predictions back to raw units before taking the
error (`modeling.py`, "Revert standardization"). So their 0.007 is in **raw
units**. My errors stay in z-units, where raw error = z error × std. My
training stds are 0.011 to 0.025, so my 0.05 floor was only 0.0006 to 0.0012
in raw units, 6 to 13 times lower than ESA's. It never blocked anything: with
the floor removed, all six channels give byte-identical detections (checked on
seed 0). My first run was, in effect, ESA's unpruned variant.

ESA's floor in my units is 0.007 / std, per channel (0.28 to 0.63).
`score_esa.py --esa-pruned` does the conversion and reuses the saved
predictions, so nothing is retrained:

| Mean ± SD, 3 seeds | Corrected precision | Recall | F0.5 | False positives |
|---|---|---|---|---|
| My port, telemanom's floor | 0.165 ± 0.040 | 0.836 ± 0.024 | 0.196 ± 0.045 | 289 ± 94 |
| **My port, ESA's floor** | **0.948 ± 0.023** | **0.385 ± 0.015** | **0.733 ± 0.021** | **1.3 ± 0.6** |
| ESA: Telemanom-ESA-Pruned | 0.999 | 0.424 | 0.786 | — |

| Seed | 0 | 1 | 2 |
|---|---|---|---|
| F0.5, telemanom's floor | 0.144 | 0.228 | 0.215 |
| F0.5, ESA's floor | 0.739 | 0.710 | 0.751 |
| Flagged share of the test period | 0.75% → 0.12% | 0.55% → 0.14% | 0.60% → 0.14% |

The floor also makes the results far more stable across seeds. The gap that's
left to ESA (0.053, about 2.5 SD) is real, and it's mostly precision: ESA has
essentially no false positives, and each of my 1 or 2 costs about 4 points.

### 3. The floor separates anomalies from rare events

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

### 4. My own floor: a negative result

ESA picked 0.007 by looking at their model's errors by hand. I wanted a rule
instead: **the floor is the largest smoothed error the model makes on normal
data it never trained on** (`pick_floor.py`). That data is the 3 validation
months, which only decide early stopping.

There was one trap. Taken naively, the largest "normal" error on every channel
sat 3 to 10 rows after a one-sample event: the smoothed error lags behind an
event, so rows labelled normal can still carry its error. I leave out each
event plus the 565 rows after it (250 input steps plus 3 smoothing spans).
Anything from 315 to 1000 rows gives the same floors.

The floors are stable, within 7% across seeds, and come out at 0.0016 to
0.0036 in raw units: **2 to 4 times below ESA's 0.007**.

| Mean ± SD, 3 seeds | Corrected precision | Recall | F0.5 | False positives | Rare events found (of 36) |
|---|---|---|---|---|---|
| ESA's floor | **0.948 ± 0.023** | 0.385 ± 0.015 | **0.733 ± 0.021** | **1.3** | 1.0 |
| My floor | 0.567 ± 0.225 | **0.754 ± 0.046** | 0.590 ± 0.203 | 46 | **23.7** |

| Seed | 0 | 1 | 2 |
|---|---|---|---|
| F0.5, my floor | 0.551 | 0.410 | **0.809** |
| F0.5, ESA's floor | 0.739 | 0.710 | 0.751 |

On average my floor loses, and its spread is ten times wider. One seed beats
ESA's published 0.786 at almost double its recall; another collapses.

![F0.5 per seed for the three floors](figures/esa_floors.png)

What I take from it:

- **ESA's 0.007 isn't at the noise level.** It sits 2 to 4 times above the
  largest normal error, high enough to throw away rare events as well. That's
  why it does so well on precision.
- **A floor at the noise level catches two thirds of the rare events**, but
  its precision depends on how each model's normal error drifts over 7 years
  of test data. In seed 1, 30 of channel 42's 38 false alarms fall in
  2011–2012, where the normal error has crept up to just under the floor.
- **Drift is the unstable part.** The floors barely change between seeds;
  what changes is how far each model's errors creep up later.

![Anomalies and rare events kept by each floor](figures/esa_rare_events.png)

So drift is the open problem, and that's what Milestone 3 is for.

### Limitations

- **Not the same model as ESA's.** ESA trains one model on all six channels
  together, removes labelled anomalies from the training data and allows up
  to 1000 epochs. I train one model per channel on sampled epochs, with the
  anomalies left in.
- **ESA's own numbers need some care.** Their recall of 0.424 × 65 events =
  27.6, which isn't a whole number of events. Their table may average several
  runs, so I compare at the second decimal, not the third.
- **One metric.** I compute ESA's headline corrected event-wise F0.5 only.
  ESA reports that the higher floor hurts their channel-aware scores, which I
  don't compute.
- **My floor uses validation labels** to keep events out of the "normal"
  errors. That's the same kind of information ESA used to pick 0.007 by hand,
  and nothing is tuned on the test set.
- **Three seeds** show the spread, not more.
- **No first-window masking here.** ESA's test half is one 7-year file. Its
  first window covers the first 17.5 hours, and the first labelled event
  starts about 100 days in, so the Milestone 1 mechanism can't affect these
  results.

---

## Milestone 3: moving error floors and channel voting

Milestone 2 ended on drift. A floor set from the validation months has no
margin: it sits exactly at the largest normal error, and over the test years
the normal error doesn't stay put. Two questions here: can a floor that
moves with the drift fix that, with no labels and no retraining? And how
much is lost by flagging a moment whenever any one of the six channels
flags it?

### The drift, measured

I compared the normal test error (events and the 565 rows after each left
out) with each seed's static floor, year by year:

| Normal error ÷ static floor, mean of 3 seeds | 2007 | 2008 | 2010 | 2011 | 2012 | 2013 |
|---|---|---|---|---|---|---|
| Median, channel 44 | 0.73 | 0.72 | 0.84 | 0.84 | 0.82 | 0.72 |
| Largest, channel 43 | 0.98 | 1.03 | 1.18 | 1.17 | 1.22 | 0.98 |

Every channel follows the same slow wave: up 10–30% in 2010–2012, back down
in 2013. Depending on the seed, the largest normal error goes over the static
floor in 20 to 29 of the 42 channel-years. (2009 is left out of the table: a
large unlabelled excursion pushes the error to 8–15 times the floor there.)

### Two floors that move

Both start from the Milestone 2 floor and are updated once a day, using only
errors from before that day (`src/drift_floor.py`, `score_esa.py
--drift-floor`):

| | How the floor is set each day | Settings, fixed before scoring |
|---|---|---|
| **A: rolling** | the validation ratio of floor to median error, times the median error of the last 90 days | 90 days |
| **B: adaptive conformal (ACI)** | a quantile of the daily largest errors of the last 90 days, with the quantile level nudged every day so the floor gets crossed on a fixed share of days (Gibbs & Candès, 2021) | 90 days, γ = 0.005, target = share of validation days above the floor (2–4%) |

The median ignores rare events but follows a slow rise of all normal errors.
ACI's daily update is α ← α + γ(target − crossed): a crossed day pushes the
floor up, a quiet day lets it down a little. Gibbs & Candès prove that the
long-run share of crossed days stays close to the target whatever the data
does, drift included.

### Results

Mean ± SD over 3 seeds, anomalies and rare events:

| Floor | Seed 0 | Seed 1 | Seed 2 | F0.5 | Recall | False positives | Rare events found (of 36) |
|---|---|---|---|---|---|---|---|
| ESA's 0.007 | 0.739 | 0.710 | 0.751 | **0.733 ± 0.021** | 0.385 ± 0.015 | **1.3** | 1.0 |
| Static (Milestone 2) | 0.551 | 0.410 | 0.809 | 0.590 ± 0.203 | 0.754 ± 0.046 | 46 | 23.7 |
| **A: rolling** | 0.676 | 0.693 | **0.830** | **0.733 ± 0.084** | **0.708 ± 0.053** | 16 | **21.0** |
| B: ACI | 0.468 | 0.512 | 0.519 | 0.500 ± 0.027 | 0.682 ± 0.009 | 50 | 19.0 |

![Channel 42, seed 1: daily largest error with the three floors, and false alarms per year](figures/esa_drift_floor.png)

### What it means

- **The drift explanation holds.** Letting the floor follow the drift cuts
  false positives from 46 to 16 and the seed spread from 0.20 to 0.08. Every
  seed improves, seed 1 the most (0.41 → 0.69). On channel 42 of seed 1, in
  the figure, 30 of the static floor's 38 false alarms fall in 2011–2012; the
  rolling floor gives 5 there.
- **Rolling ties ESA on F0.5, as a different detector.** ESA's floor raises
  about 1 false alarm but finds 39% of the events and almost no rare events.
  The rolling floor finds 71%, including 21 of the 36 rare events, for about
  16 false alarms. On anomalies alone ESA's floor is far ahead (0.920 vs
  0.651). Which one is better depends on whether operators want the rare
  events reported.
- **ACI keeps its promise and still loses.** On every channel the floor is
  crossed within 0.2 percentage points of its target. But the guarantee is
  about how often the floor is crossed, not why. In quiet stretches ACI
  lowers the floor until normal data uses up the budget, and after a big
  error it jumps up and stays high (the orange spikes in the figure). A
  guaranteed alarm rate isn't the same thing as few false alarms.
- **Combining the channels costs precision.** Scored on its own, each channel
  lands at 0.72–0.89 with the rolling floor, mostly above the combined score:
  flagging when any of the 6 channels flags adds up their false alarms. The
  next section fixes that.

### Channel voting

`vote_esa.py` flags a moment only when at least K of the 6 channels flag it.
It only recombines the saved detections (no new detection, about 10
seconds), and K = 1, the old "any channel" rule, reproduces every earlier
score exactly. K = 2, the smallest step away from "any channel", was fixed
before looking.

| Mean ± SD, 3 seeds, K = 2 | Corrected precision | Recall | F0.5 | False positives | Anomalies found (of 29) | Rare events found (of 36) |
|---|---|---|---|---|---|---|
| telemanom's 0.05 | 0.791 | 0.744 | 0.781 ± 0.069 | 13.0 | 25.0 | 23.3 |
| ESA's 0.007 | 0.920 | 0.359 | 0.701 ± 0.008 | 2.0 | 23.0 | 0.3 |
| Static (Milestone 2) | 0.942 | 0.677 | 0.874 ± 0.011 | 2.7 | 25.0 | 19.0 |
| **Rolling (Milestone 3)** | **0.976** | 0.646 | **0.885 ± 0.006** | **1.0** | **25.0** | 17.0 |
| ACI (Milestone 3) | 0.950 | 0.585 | 0.844 ± 0.015 | 2.0 | 25.0 | 13.0 |
| *ESA paper, Telemanom-ESA-Pruned* | *0.999* | *0.424* | *0.786* | | | |

![F0.5 of every floor, any channel vs 2 of 6 agree](figures/esa_voting.png)

- **The rolling floor with a 2-of-6 vote is the best detector in this
  project.** F0.5 0.885 ± 0.006 (seeds: 0.879, 0.891, 0.885), one false alarm
  per seed, 25 of 29 anomalies and 17 of 36 rare events. On anomalies alone it
  scores 0.939, above ESA's floor (0.920).
- **Why it works:** real events on this subset tend to show up on several
  related channels at once, while a false alarm is usually one channel's
  noise. Asking for agreement keeps the first and drops the second.
- **ESA's floor is the exception.** Its detections are so sparse that two
  channels rarely fire together, so the vote only removes hits (0.733 →
  0.701).
- **The vote matters more than the floor.** With K = 2 the static, rolling
  and ACI floors all land between 0.84 and 0.89, and even telemanom's
  original 0.05 floor jumps from 0.196 to 0.781. K = 2 is the best K for the
  three floors from this project; telemanom's 0.05 does best at K = 3
  (0.879). Beyond that the scores fall off slowly (all K from 1 to 6 are in
  `results/esa_voting.csv`).

### Limitations

- **Settings were fixed in advance, not tuned.** The 90 days, the median,
  γ = 0.005 and ACI's target were all set before scoring. I haven't tried
  others, so neither floor is necessarily at its best, and tuning them on the
  test set would defeat the point.
- **ACI sits on a knife edge.** Its target counts validation days strictly
  above the floor, and the day holding the floor's own maximum sits exactly
  on it. Recomputing the errors with a different pandas version moved that
  day a hair above the floor on 4 channels, raised the target by one day in
  91 and changed seed 1's F0.5 from 0.512 to 0.434. Every number here comes
  from one machine.
- **2009.** The large unlabelled excursion drags the moving floors up for
  months afterwards (the bump in the blue line in mid-2009).
- **The vote changes what the output is:** one alarm for the six channels
  together, not one per channel. ESA's channel-aware scores, which ask which
  channel is anomalous, would judge it differently, and I don't compute them.
- **Three seeds, one metric,** as in Milestone 2.

---

## Repository layout

```
src/                     code shared by everything
  data.py                NASA loader: a channel, labels per CSV row
  windows.py             250-step windows, 10-step targets, shuffled split
  model.py               2-layer LSTM (80 units), Keras-style init
  threshold.py           port of telemanom's errors.py (+ my options)
  scoring.py             port of detector.py's scoring
  baselines.py           z-score and min/max baselines
  esa_data.py            ESA-ADB loader: 30 s grid, labels, split, scaling
  esa_scoring.py         ESA-ADB's corrected event-wise metric
  drift_floor.py         Milestone 3: the rolling and ACI floors

nasa/                    Milestone 1: NASA SMAP and MSL
  train.py               train one channel, save predictions
  run_all.py             train all 81 channels, detect, score all 82 rows
  run_baselines.py       the two baselines
  detect.py              detections for one channel in detail
  plot_channel.py        telemetry / error / threshold plot for one channel
  truncate_test.py       the first-window experiment
  sweep_history.py       the streaming-start sweep
  make_figures.py        every Milestone 1 figure
  explore_channel.py     my first look at the data
  compare_scaling.py       (figures/P-1_overview.png, P-1_scaling.png)

esa/                     Milestones 2 and 3: ESA-ADB Mission 1
  esa_check.py           summary of the loaded ESA data
  train_esa.py           train channels 41-46 with sampled epochs
  score_esa.py           detect, combine channels, score
                         (--esa-pruned, --own-floor, --drift-floor rolling|aci)
  pick_floor.py          my error floor, from the validation months
  compare_seed0.py       checks that retraining seed 0 reproduces it exactly
  vote_esa.py            channel voting: flag only when K of the 6 channels agree
  make_figures_esa.py    the Milestone 2 and 3 figures
  seeds_esa.sh           seeds 1 and 2, trained and scored
  own_floor.sh           my floor for all 3 seeds (retrains seed 0 first)
  drift_floor.sh         both moving floors for all 3 seeds

verify_against_original/ the checks against telemanom's and ESA-ADB's code
figures/                 every figure in this README
results/                 every result file the figures and tables come from
```

Every script runs from the project folder as a module, for example
`python -m esa.score_esa --seed 0`, so it can find `src/`.

## Running it

```
pip install -r requirements.txt

# data: download data.zip and labeled_anomalies.csv (links in the telemanom
# repo's README) and put them so that data/train, data/test and
# data/labeled_anomalies.csv exist

python -m nasa.run_all --seed 0                    # ~75 min on my MacBook
python -m nasa.run_all --seed 0 --no-prune         # reuses the trained models
python -m nasa.run_all --seed 0 --streaming-start  # my first-window variant
python -m nasa.plot_channel --channel T-9
python -m nasa.truncate_test
python -m nasa.sweep_history
python -m nasa.make_figures
```

Detection only needs the saved predictions, so everything after the first
`run_all.py` takes about a minute per seed.

For Milestone 2, download the ESA Anomalies Dataset from Zenodo
(doi.org/10.5281/zenodo.12528696, linked from the ESA-ADB repo) and unzip
`ESA-Mission1` so that `data/esa/ESA-Mission1/` exists.

```
python -m esa.esa_check                         # what got loaded
python -m esa.train_esa --seed 0                # ~4.5 h on my MacBook
python -m esa.score_esa --seed 0                # telemanom's error floor
python -m esa.score_esa --seed 0 --esa-pruned   # ESA's floor, ~11 min, no retraining
python -m esa.pick_floor --seed 0               # my floor, from the validation months
python -m esa.score_esa --seed 0 --own-floor    # scored with my floor
python -m esa.score_esa --seed 0 --drift-floor rolling   # Milestone 3
python -m esa.score_esa --seed 0 --drift-floor aci
python -m esa.vote_esa                          # channel voting, ~10 s, once every floor is scored
python -m esa.make_figures_esa                  # the figures, once all 3 seeds are scored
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
- I. Gibbs, E. Candès. *Adaptive Conformal Inference Under Distribution
  Shift.* NeurIPS 2021.

## What's next

- ESA's channel-aware scores, to see what the vote costs when the question is
  which channel is anomalous.
- What the large 2009 excursion is, and whether it should count as an event.
- Which 4 anomalies the best detector misses, and whether they're the same 4
  in every seed.
