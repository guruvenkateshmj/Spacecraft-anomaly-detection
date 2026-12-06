"""Train and evaluate the faithful telemanom pipeline on every channel.

Two loops, matching how the original works:

    1. train   - one model per UNIQUE channel (81). Resumable: a channel whose
                 prediction file already exists is skipped.
    2. score   - one evaluation per CSV ROW (82 rows, 105 anomalies), like
                 detector.py. P-2 is listed twice, so it's scored twice,
                 against each row's own anomalies.

Detection is src/threshold.detect_anomalies, my port of errors.py.

Writes:
    results/faithful_rows_seed<n>.csv        one row per CSV row: tp, fp, fn
    results/faithful_anomalies_seed<n>.csv   one row per anomaly: class, found or not
    (plus _noprune at the end for the pruning ablation)

Usage:
    python -m nasa.run_all --limit 3     # quick timing check
    python -m nasa.run_all               # the real run
    python -m nasa.run_all --no-prune    # ablation, reuses the trained models
    python -m nasa.run_all --seed 1 --streaming-start   # my first-window fix
"""

import argparse
import time

import numpy as np
import pandas as pd

from src.data import channel_ids, label_rows
from src.scoring import detected_flags, precision_recall_f, score
from src.threshold import detect_anomalies
from nasa.train import PREDICTION_DIR, TooShort, main as train_channel


def prediction_path(channel, scaling, seed):
    return PREDICTION_DIR / f"{channel}_{scaling}_seed{seed}.npz"


def train_all(channels, scaling, seed, max_epochs, patience, retrain):
    """Loop 1. Returns {channel: reason} for anything that couldn't train."""
    skipped = {}
    for position, channel in enumerate(channels, start=1):
        path = prediction_path(channel, scaling, seed)
        if path.exists() and not retrain:
            continue
        print(f"\n{'=' * 60}\n[{position}/{len(channels)}] training {channel}\n{'=' * 60}")
        try:
            train_channel(channel, scaling, seed, max_epochs, patience)
        except (TooShort, FileNotFoundError) as problem:
            print(f"  SKIPPED {channel}: {problem}")
            skipped[channel] = str(problem)
    return skipped


def main(scaling, seed, max_epochs, patience, use_pruning, retrain, limit,
         streaming_start=False):
    channels = channel_ids()
    if limit:
        channels = channels[:limit]

    started = time.time()
    skipped = train_all(channels, scaling, seed, max_epochs, patience, retrain)

    # Detection only depends on the channel, not the row, so I cache it.
    # Without this P-2 would be thresholded twice for the same answer.
    detected = {}
    row_results, anomaly_results = [], []

    for number, channel, craft, true_sequences, classes in label_rows():
        if channel not in channels or channel in skipped:
            continue

        if channel not in detected:
            data = np.load(prediction_path(channel, scaling, seed))
            detected[channel] = detect_anomalies(
                data["y_test"], data["predicted"], channel, use_pruning,
                streaming_start)
        predicted_sequences, chosen_z = detected[channel]

        tp, fp, fn = score(predicted_sequences, true_sequences)
        row_results.append({
            "row": number, "channel": channel, "spacecraft": craft,
            "tp": tp, "fp": fp, "fn": fn,
            "n_anomalies": len(true_sequences),
            "n_flagged": len(predicted_sequences),
            "median_z": float(np.median(chosen_z)),
        })

        found = detected_flags(predicted_sequences, true_sequences)
        for k, (sequence, was_found) in enumerate(zip(true_sequences, found)):
            anomaly_results.append({
                "row": number, "channel": channel, "spacecraft": craft,
                "anomaly_class": classes[k] if k < len(classes) else "unknown",
                "start": sequence[0], "end": sequence[1], "detected": was_found,
            })
        print(f"  row {number:2d} {channel:5s} tp {tp} fp {fp} fn {fn}")

    rows_df = pd.DataFrame(row_results)
    anomalies_df = pd.DataFrame(anomaly_results)
    # The seed goes in the filename. The first time I ran 3 seeds, each run
    # overwrote the last one's CSVs and only seed 2 survived.
    suffix = (f"_seed{seed}"
              + ("_stream" if streaming_start else "")
              + ("" if use_pruning else "_noprune"))
    rows_df.to_csv(f"results/faithful_rows{suffix}.csv", index=False)
    anomalies_df.to_csv(f"results/faithful_anomalies{suffix}.csv", index=False)

    report(rows_df, anomalies_df, skipped, use_pruning, time.time() - started,
           streaming_start)


def summarise(subset, label):
    """Add up the counts first, then compute the rates once - like the paper."""
    if len(subset) == 0:
        print(f"{label:16s} (none)")
        return
    tp, fp, fn = int(subset.tp.sum()), int(subset.fp.sum()), int(subset.fn.sum())
    p, r, f = precision_recall_f(tp, fp, fn)
    print(f"{label:16s} P {p:6.1%}   R {r:6.1%}   F0.5 {f:.3f}"
          f"   (tp {tp:3d}  fp {fp:4d}  fn {fn:3d})")


def report(rows_df, anomalies_df, skipped, use_pruning, elapsed, streaming_start=False):
    print(f"\n\n{'=' * 70}")
    title = "STREAMING-START RESULTS" if streaming_start else "FAITHFUL RESULTS"
    print(f"{title}   pruning={'on' if use_pruning else 'off'}   "
          f"{len(rows_df)} label rows   {elapsed / 60:.0f} min")
    if skipped:
        print(f"skipped: {', '.join(skipped)}")
    print("=" * 70)
    summarise(rows_df, "all")
    summarise(rows_df[rows_df.spacecraft == "SMAP"], "  SMAP")
    summarise(rows_df[rows_df.spacecraft == "MSL"], "  MSL")

    print("\nrecall by anomaly type:")
    for anomaly_class in ["point", "contextual"]:
        rows = anomalies_df[anomalies_df.anomaly_class == anomaly_class]
        if len(rows):
            print(f"  {anomaly_class:12s} {rows.detected.mean():6.1%}"
                  f"  ({int(rows.detected.sum())} of {len(rows)})")

    print("\nmy earlier simplified pipeline (pruned): P 87.1%  R 26.0%")
    print("the paper:                               P 87.5%  R 80.0%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scaling", default="none", choices=["none", "robust"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--streaming-start", action="store_true",
                        help="my fix: stream the first window too (see src/threshold.py)")
    args = parser.parse_args()
    main(args.scaling, args.seed, args.max_epochs, args.patience,
         use_pruning=not args.no_prune, retrain=args.retrain, limit=args.limit,
         streaming_start=args.streaming_start)
