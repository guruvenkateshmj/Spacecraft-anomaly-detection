"""Check the ESA loader before anything gets trained on it.

For each of channels 41-46 this builds (or reads from the cache) the 30 s
grid and prints what came out: sizes, the split dates, the scaling, and how
many labelled events landed in the test part. The first run builds the cache
(several seconds per channel); after that it's quick.

Things I want to see:
    - about 7.1 M training rows (2000-01 to 2006-10 at one row per 30 s),
      ~0.26 M validation (3 months), ~7.4 M test (2007-2013)
    - the split dates exactly where the paper puts them
    - training mean ~0, SD ~1 after scaling
    - a sensible number of test events per channel

Usage:
    python -m esa.esa_check
"""

import time

import numpy as np

from src.esa_data import ESA_CHANNELS, STEP, load_esa_channel


def main():
    print(f"{'channel':11s} {'raw':>10s} {'grid':>9s} {'train':>9s} {'val':>8s} "
          f"{'test':>9s} {'rescued':>7s} {'events':>6s} {'anom':>5s} {'gaps':>4s} "
          f"{'train mean/sd':>14s} {'secs':>5s}")

    for channel in ESA_CHANNELS:
        started = time.time()
        d = load_esa_channel(channel)
        rows = len(d["train"]) + len(d["validation"]) + len(d["test"])
        mean_sd = f"{d['train'].mean():+.2f}/{d['train'].std():.2f}"
        print(f"{channel:11s} {d['raw_samples']:10,d} {rows:9,d} {len(d['train']):9,d} "
              f"{len(d['validation']):8,d} {len(d['test']):9,d} {d['restored']:7d} "
              f"{len(d['sequences']):6d} {len(d['anomaly_sequences']):5d} "
              f"{len(d['gaps']):4d} {mean_sd:>14s} {time.time() - started:5.0f}")

    # Split dates, from the last channel (all six share the same rule).
    train_days = len(d["train"]) * STEP / np.timedelta64(1, "D")
    print(f"\ntest starts at   {d['test_start_time']}   (should be 2007-01-01 00:00:30)")
    print(f"training covers  {train_days:,.0f} days   (2000-01-01 to 2006-10-01: ~2,465)")
    print(f"scaling used     mean {d['mean']:.4f}, sd {d['std']:.4f} (raw units)")
    longest = max(e - s + 1 for s, e in d["sequences"])
    print(f"longest event    {longest:,d} rows = {longest * 30 / 86400:.1f} days")


if __name__ == "__main__":
    main()
