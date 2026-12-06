"""Detect anomalies on ESA channels 41-46 and score them the ESA-ADB way.

Steps, for one seed:
    1. for each channel: rebuild the (n, 10) targets from the saved test
       series, run my telemanom detector (src/threshold.py, identical to
       telemanom's errors.py), and mark the flagged test rows
    2. combine the six channels: a row is flagged if ANY channel flags it
       (ESA scores the max over target channels)
    3. score with ESA's corrected event-wise metric (src/esa_scoring.py),
       twice: anomalies + rare events (ESA's headline), and anomalies only
    4. score every channel on its own too, to see which ones bring the
       false alarms

Writes:
    results/esa_detections_seed<n><suffix>.npz   flagged [start, end] rows per channel
    results/esa_scores_seed<n><suffix>.csv       the scores
    results/esa_channels_seed<n><suffix>.csv     each channel scored on its own
    results/esa_dailyfloors_seed<n><suffix>.npz  with --drift-floor: the floor per day

Usage:
    python -m esa.score_esa                     # seed 0, pruning on
    python -m esa.score_esa --no-prune
    python -m esa.score_esa --streaming-start   # my first-window variant from Milestone 1
    python -m esa.score_esa --esa-pruned        # ESA-ADB's error floor of 0.007 (see below)
    python -m esa.score_esa --seed 1 --own-floor   # my floor from the validation months
                                               # (run pick_floor.py --seed 1 first)
    python -m esa.score_esa --seed 1 --drift-floor rolling   # Milestone 3: floors that
    python -m esa.score_esa --seed 1 --drift-floor aci       # move with the drift
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.drift_floor import aci_floor, per_step, rolling_floor
from src.esa_data import ESA_CHANNELS, STEP, load_esa_channel
from src.esa_scoring import detection_intervals, esa_event_scores, test_labels
from src.threshold import MIN_ERROR_VALUE, detect_anomalies, smooth_errors
from src.windows import test_targets

PREDICTION_DIR = Path("predictions_esa")

# ESA-ADB paper, Table 2, Mission 1 lightweight subset, anomalies + rare events.
ESA_REFERENCE = {
    "Telemanom-ESA": (0.148, 0.894, 0.178),
    "Telemanom-ESA-Pruned": (0.999, 0.424, 0.786),
}

# ESA-ADB's "Telemanom-ESA-Pruned" is telemanom with the error floor
# (MIN_ERROR_VALUE in src/threshold.py) raised from 0.05 to 0.007. The name has
# nothing to do with the p = 0.13 pruning step - that runs in both versions.
#
# ESA's errors are in raw telemetry units: their model works on scaled data,
# but they un-scale the predictions before taking the error (telemanom_esa,
# modeling.py, "Revert standardization"). My errors are in z-units, and
# raw error = z error x std. So ESA's floor in my units is 0.007 / std, using
# each channel's std from training (saved in its predictions file).
ESA_PRUNED_FLOOR = 0.007


def moving_floor(saved, channel, kind, start_floor):
    """My Milestone 3 floors (src/drift_floor.py), one per smoothed test error.

    Both start from my Milestone 2 floor and are updated once a day, from
    earlier errors only. Returns the floor per error and the floor per day.
    """
    test_errors = smooth_errors(test_targets(saved["test"].reshape(-1, 1)),
                                saved["predicted"], channel)
    validation_errors = smooth_errors(test_targets(saved["validation"].reshape(-1, 1)),
                                      saved["validation_predicted"], channel)
    if kind == "rolling":
        daily = rolling_floor(validation_errors, test_errors, start_floor)
    else:
        daily, target, _, crossed = aci_floor(validation_errors, test_errors, start_floor)
        # The ACI guarantee, checked: how often the floor was crossed vs the target.
        print(f"   ACI: floor crossed on {crossed.mean():.1%} of days, target {target:.1%}")
    return per_step(daily, len(test_errors)), daily


def detect_channel(channel, seed, use_pruning, streaming_start, esa_pruned, own_floor,
                   drift_floor):
    """Flagged [start, end] test rows for one channel, its test length, the
    error floor I used (in my z-units) and, for a moving floor, its value per day."""
    saved = np.load(PREDICTION_DIR / f"{channel}_seed{seed}.npz")
    test = saved["test"].reshape(-1, 1)
    y_test = test_targets(test)                  # (n - 260, 10), same as Milestone 1
    daily = None
    if drift_floor is not None:
        floor, daily = moving_floor(saved, channel, drift_floor, own_floor)
    elif own_floor is not None:
        floor = own_floor                        # from pick_floor.py, already in z-units
    elif esa_pruned:
        floor = ESA_PRUNED_FLOOR / float(saved["std"])
    else:
        floor = MIN_ERROR_VALUE                  # telemanom's 0.05
    flagged, _ = detect_anomalies(y_test, saved["predicted"], channel,
                                  use_pruning, streaming_start, floor)
    return flagged, len(test), floor, daily


def to_flags(sequence_lists, n_rows):
    """One True/False per test row: True if any of the sequences covers it."""
    flags = np.zeros(n_rows, dtype=bool)
    for sequences in sequence_lists:
        for start, end in sequences:
            flags[start:end + 1] = True
    return flags


def main(seed, use_pruning, streaming_start, esa_pruned, own_floor, drift_floor):
    suffix = (("_stream" if streaming_start else "")
              + ("" if use_pruning else "_noprune")
              + ("_esapruned" if esa_pruned else "")
              + ("_ownfloor" if own_floor else "")
              + (f"_{drift_floor}" if drift_floor else ""))

    # My own floors, one per channel, written by pick_floor.py. The moving
    # floors start from them too.
    own_floors = {}
    if own_floor or drift_floor:
        floors = pd.read_csv(f"results/esa_floors_seed{seed}.csv")
        own_floors = dict(zip(floors.channel, floors.floor))
    started = time.time()

    detections, daily_floors, n_rows = {}, {}, None
    for channel in ESA_CHANNELS:
        t = time.time()
        detections[channel], n, floor, daily = detect_channel(
            channel, seed, use_pruning, streaming_start, esa_pruned,
            own_floors.get(channel), drift_floor)
        assert n_rows in (None, n), "channels must share the same test grid"
        n_rows = n
        if daily is None:
            floor_text = f"error floor {floor:.3f}"
        else:
            daily_floors[channel] = daily
            finite = daily[np.isfinite(daily)]    # ACI can close the gate (inf) for a while
            floor_text = f"error floor {finite.min():.3f} to {finite.max():.3f}, daily"
        print(f"{channel}: {len(detections[channel]):4d} flagged sequences   "
              f"{floor_text}   {time.time() - t:4.0f}s")

    # Step 2: a test row is flagged if any channel flags it.
    flags = to_flags(detections.values(), n_rows)

    # The test grid's timestamps (identical for all six channels).
    test_start = load_esa_channel(ESA_CHANNELS[0])["test_start_time"]
    test_end = test_start + STEP * (n_rows - 1)
    labels = test_labels(ESA_CHANNELS, test_start, test_end)
    intervals = detection_intervals(flags, test_start)

    rows = []
    for name, categories in [("anomalies + rare events", ("Anomaly", "Rare Event")),
                             ("anomalies only", ("Anomaly",))]:
        s = esa_event_scores(labels, intervals, (test_start, test_end), categories)
        rows.append({"scored": name, **s})

    # Step 4: each channel on its own, same labels and metric, just that
    # channel's flags instead of the OR of all six.
    channel_rows = []
    for channel, sequences in detections.items():
        own = detection_intervals(to_flags([sequences], n_rows), test_start)
        s = esa_event_scores(labels, own, (test_start, test_end))
        channel_rows.append({"channel": channel, "sequences": len(sequences), **s})

    Path("results").mkdir(exist_ok=True)
    np.savez(f"results/esa_detections_seed{seed}{suffix}.npz",
             **{c: np.array(d, dtype=np.int64).reshape(-1, 2) for c, d in detections.items()})
    table = pd.DataFrame(rows)
    table.to_csv(f"results/esa_scores_seed{seed}{suffix}.csv", index=False)
    pd.DataFrame(channel_rows).to_csv(f"results/esa_channels_seed{seed}{suffix}.csv", index=False)
    if drift_floor:
        np.savez(f"results/esa_dailyfloors_seed{seed}{suffix}.npz", **daily_floors)

    print(f"\n{'=' * 78}\nESA-ADB SCORES   seed {seed}   pruning={'on' if use_pruning else 'off'}"
          f"{'   streaming start' if streaming_start else ''}"
          f"{'   ESA error floor 0.007' if esa_pruned else ''}"
          f"{'   my own error floor' if own_floor else ''}"
          f"{f'   {drift_floor} floor (moves daily)' if drift_floor else ''}   "
          f"{(time.time() - started) / 60:.0f} min\n{'=' * 78}")
    print(f"flagged {flags.mean():.2%} of the test period, "
          f"in {table.n_detections[0]} separate detections")
    for r in rows:
        print(f"\n{r['scored']}:")
        print(f"  corrected precision {r['precision']:.3f}   (event-wise "
              f"{r['tp']}/{r['tp'] + r['fp']}, x TNR {r['tnr']:.4f})")
        print(f"  recall              {r['recall']:.3f}   ({r['tp']} of {r['tp'] + r['fn']} events)")
        print(f"  F0.5                {r['F0.5']:.3f}")
        print(f"  alarming precision  {r['alarming_precision']:.3f}   ({r['redundant']} redundant)")

    # Every event is either an anomaly or a rare event, so the difference
    # between the two scorings is the rare events.
    rare_found = rows[0]["tp"] - rows[1]["tp"]
    rare_total = (rows[0]["tp"] + rows[0]["fn"]) - (rows[1]["tp"] + rows[1]["fn"])
    print(f"\nrare events found: {rare_found} of {rare_total}")

    print("\neach channel on its own (anomalies + rare events):")
    print(f"  {'channel':11s} {'seqs':>5s} {'FP':>4s} {'P':>6s} {'R':>6s} {'F0.5':>6s}")
    for r in channel_rows:
        print(f"  {r['channel']:11s} {r['sequences']:5d} {r['fp']:4d} "
              f"{r['precision']:6.3f} {r['recall']:6.3f} {r['F0.5']:6.3f}")
    print("\nESA-ADB paper, same subset, anomalies + rare events:")
    for name, (p, r, f) in ESA_REFERENCE.items():
        print(f"  {name:22s} P {p:.3f}  R {r:.3f}  F0.5 {f:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--streaming-start", action="store_true")
    parser.add_argument("--esa-pruned", action="store_true",
                        help="use ESA-ADB's error floor of 0.007 (raw units)")
    parser.add_argument("--own-floor", action="store_true",
                        help="use my floors from pick_floor.py")
    parser.add_argument("--drift-floor", choices=["rolling", "aci"],
                        help="Milestone 3: a floor that moves with the drift")
    args = parser.parse_args()
    if sum([args.esa_pruned, args.own_floor, args.drift_floor is not None]) > 1:
        parser.error("pick one floor: --esa-pruned, --own-floor or --drift-floor")
    main(args.seed, not args.no_prune, args.streaming_start, args.esa_pruned,
         args.own_floor, args.drift_floor)
