"""Train the telemanom LSTM on ESA-ADB Mission 1, channels 41-46.

Same model and training rules as Milestone 1 (train.py): one LSTM per channel,
250 steps in, the next 10 out, MSE, Adam, up to 35 epochs, early stopping with
patience 10 and min_delta 0.0003, final weights kept. What changes is the data.

The problem: at one point every 30 s, ESA's training half is 7.1 million
steps per channel. One epoch over every window would be 7.1 million windows -
hours per epoch, days per channel.

What I do instead: SAMPLED EPOCHS.
    - each epoch trains on 50,000 windows drawn at random from the whole
      training period (2000-01 to 2006-10), and draws a fresh 50,000 next epoch
    - validation is 10,000 windows from the last 3 months (2006-10 to 2007-01),
      drawn ONCE, so every epoch is measured on the same windows and the
      losses can be compared for early stopping

50,000 is my middle ground: about 10-20x a NASA epoch, so each epoch sees
plenty of variety, but well under 1% of what's available, so an epoch takes
seconds-to-a-minute rather than hours. Over 35 epochs the model still sees
up to 1.75 million different windows spread over all 7 years.

Prediction is NOT sampled: every one of the 7.36 million test windows gets a
prediction, because the detector needs the error at every step.

Output: predictions_esa/<channel>_seed<n>.npz with
    test               (n,)   the scaled test series, column 0
    predicted          (n - 260,)  prediction for the first of the next 10 steps
    sequences          labelled events in test (anomalies + rare events)
    anomaly_sequences  just the anomalies
    gaps               communication gaps (none on these channels, kept anyway)
    validation         the scaled validation series (the 3 held-out months)
    validation_predicted   predictions for it, from the same final model
    plus mean/std of the scaling and the training history

and the final weights as predictions_esa/<channel>_seed<n>.pt.

Seed 0 saved neither the validation predictions nor the weights. I added both
for seeds 1 and 2 so I can choose my own error floor from errors the model
makes on data it didn't train on, instead of borrowing ESA-ADB's 0.007
(README, Milestone 2).

I store the test series instead of the (n, 10) target table that train.py
saves: at 7.36 million rows that table would be ~300 MB per file. It's
rebuilt in a second with src.windows.test_targets when detection needs it.

Usage:
    python -m esa.train_esa --quick          # 2-minute end-to-end check, channel 41
    python -m esa.train_esa                  # all six channels, seed 0 (overnight)
    python -m esa.train_esa --seed 1
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.esa_data import ESA_CHANNELS, load_esa_channel
from src.model import TelemetryLSTM, count_parameters
from src.windows import L_S, N_PREDICTIONS

WINDOW = L_S + N_PREDICTIONS        # 260: 250 steps in, 10 steps to predict

WINDOWS_PER_EPOCH = 50_000          # the middle ground (see top of file)
VALIDATION_WINDOWS = 10_000
BATCH_SIZE = 64                     # same as Milestone 1
PREDICT_BATCH = 4096                # no gradients when predicting, so bigger batches are fine
MAX_EPOCHS = 35
PATIENCE = 10
MIN_DELTA = 0.0003


# ---------------------------------------------------------------- windows

def window_table(series):
    """Every 260-step window of a series as rows of one table - without copying.

    unfold(0, 260, 1) returns a VIEW of the same memory: row i is
    series[i : i + 260]. So 7 million windows cost no extra memory; rows are
    only copied when I pick a batch of them.

    telemanom builds len - 260 windows (it never uses the very last possible
    one), so I cut the table to that length to keep the counts identical to
    Milestone 1.
    """
    column = torch.from_numpy(np.ascontiguousarray(series[:, 0], dtype=np.float32))
    table = column.unfold(0, WINDOW, 1)              # shape (n - 259, 260)
    return table[: len(series) - WINDOW]             # shape (n - 260, 260)


def batch(table, starts):
    """Inputs and targets for the windows starting at `starts`.

    x: first 250 steps, shaped (batch, 250, 1) for the LSTM
    y: the next 10 steps, shaped (batch, 10)
    """
    rows = table[starts]
    return rows[:, :L_S].unsqueeze(-1), rows[:, L_S:]


# ---------------------------------------------------------------- training

def train_one_epoch(model, table, starts, loss_fn, optimiser):
    """One pass over this epoch's sampled windows. Returns the mean loss."""
    model.train()
    total = 0.0
    for i in range(0, len(starts), BATCH_SIZE):
        x, y = batch(table, starts[i:i + BATCH_SIZE])
        loss = loss_fn(model(x), y)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        total += loss.item() * len(y)
    return total / len(starts)


@torch.no_grad()
def mean_loss(model, table, starts, loss_fn):
    """Loss on fixed windows, dropout off, no training."""
    model.eval()
    total = 0.0
    for i in range(0, len(starts), PREDICT_BATCH):
        x, y = batch(table, starts[i:i + PREDICT_BATCH])
        total += loss_fn(model(x), y).item() * len(y)
    return total / len(starts)


@torch.no_grad()
def predict_all(model, series):
    """First-step prediction for EVERY window of the series, in order.

    Same as predict_first in train.py: column 0 of each prediction, which is
    what telemanom's aggregate_predictions(method='first') ends up using.
    """
    model.eval()
    table = window_table(series)
    predictions = np.empty(len(table), dtype=np.float32)
    started, next_report = time.time(), 0.1        # print progress every 10%
    for i in range(0, len(table), PREDICT_BATCH):
        x, _ = batch(table, torch.arange(i, min(i + PREDICT_BATCH, len(table))))
        predictions[i:i + len(x)] = model(x)[:, 0].numpy()
        done = (i + len(x)) / len(table)
        if done >= next_report and done < 1:
            minutes_left = (time.time() - started) / done * (1 - done) / 60
            print(f"    predicting {done:4.0%}   ~{minutes_left:.0f} min left")
            next_report += 0.1
    return predictions


def train_channel(channel, seed, max_epochs, windows_per_epoch, patience,
                  out_dir, test_rows=None):
    """Train one channel and save its predictions."""
    # Seeds for torch (weights, dropout) and numpy (which windows get drawn).
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    data = load_esa_channel(channel)
    train_table = window_table(data["train"])
    validation_table = window_table(data["validation"])
    test = data["test"] if test_rows is None else data["test"][:test_rows]

    # Validation windows: drawn once, same for every epoch.
    validation_starts = torch.from_numpy(np.sort(
        rng.choice(len(validation_table), size=min(VALIDATION_WINDOWS, len(validation_table)),
                   replace=False)))

    model = TelemetryLSTM(n_features=1)
    loss_fn = nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters())      # lr 0.001, as in Keras

    print(f"\n{channel}  seed {seed}")
    print(f"  train windows available {len(train_table):,}   per epoch {windows_per_epoch:,}")
    print(f"  validation windows      {len(validation_starts):,} (fixed)")
    print(f"  test rows               {len(test):,}")
    print(f"  labelled test events    {len(data['sequences'])}  "
          f"(anomalies {len(data['anomaly_sequences'])})")
    print(f"  parameters              {count_parameters(model):,}")

    # Early stopping exactly as in train.py / Keras: an epoch only counts as
    # better if it beats the best by more than MIN_DELTA, and the weights are
    # NOT rolled back to the best epoch.
    best = float("inf")
    without_improvement = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        started = time.time()
        # A fresh random draw every epoch (no window twice within an epoch).
        starts = torch.from_numpy(rng.choice(len(train_table), size=windows_per_epoch,
                                             replace=False))
        train_loss = train_one_epoch(model, train_table, starts, loss_fn, optimiser)
        validation_loss = mean_loss(model, validation_table, validation_starts, loss_fn)
        history.append((train_loss, validation_loss))

        improved = validation_loss < best - MIN_DELTA
        print(f"  epoch {epoch:2d}  train {train_loss:.5f}  val {validation_loss:.5f}"
              f"{'  *' if improved else ''}   {time.time() - started:4.0f}s")
        if improved:
            best, without_improvement = validation_loss, 0
        else:
            without_improvement += 1
            if without_improvement >= patience:
                print(f"  stopping: no improvement > {MIN_DELTA} for {patience} epochs")
                break

    print("  predicting the whole test half...")
    started = time.time()
    predicted = predict_all(model, test)
    print(f"  done in {(time.time() - started) / 60:.1f} min")

    # The validation months too, with the same final weights. Detection never
    # uses these. They're about 265,000 rows, under 4% of the test half, so
    # this adds very little time.
    print("  predicting the validation months...")
    validation_predicted = predict_all(model, data["validation"])

    # In this file, events are [start, end] row numbers into `test`.
    def as_array(pairs):
        return np.array(pairs, dtype=np.int64).reshape(-1, 2)

    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{channel}_seed{seed}.npz"
    np.savez(path,
             test=test[:, 0], predicted=predicted,
             sequences=as_array(data["sequences"]),
             anomaly_sequences=as_array(data["anomaly_sequences"]),
             gaps=as_array(data["gaps"]),
             validation=data["validation"][:, 0],
             validation_predicted=validation_predicted,
             mean=data["mean"], std=data["std"],
             history=np.array(history), windows_per_epoch=windows_per_epoch)
    error = np.abs(test[L_S:L_S + len(predicted), 0] - predicted).mean()
    print(f"  test MAE (step 1, scaled units) {error:.4f}")
    print(f"  saved {path}")

    # The weights, so I never have to retrain just to predict something new.
    weights_path = out_dir / f"{channel}_seed{seed}.pt"
    torch.save(model.state_dict(), weights_path)
    print(f"  saved {weights_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", nargs="+", default=ESA_CHANNELS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--windows-per-epoch", type=int, default=WINDOWS_PER_EPOCH)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--retrain", action="store_true",
                        help="train again even if the prediction file exists")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: channel 41, 2 small epochs, 200k test rows")
    args = parser.parse_args()

    out_dir = Path("predictions_esa")
    test_rows = None
    if args.quick:
        # Everything runs end to end, just small, and into its own folder so a
        # quick run can never be mistaken for a real one.
        args.channels, args.max_epochs, args.windows_per_epoch = ["channel_41"], 2, 2_000
        out_dir, test_rows, args.retrain = Path("predictions_esa_quick"), 200_000, True

    started = time.time()
    for channel in args.channels:
        path = out_dir / f"{channel}_seed{args.seed}.npz"
        if path.exists() and not args.retrain:
            print(f"{channel}: already done ({path}), skipping")
            continue
        train_channel(channel, args.seed, args.max_epochs, args.windows_per_epoch,
                      args.patience, out_dir, test_rows)
    print(f"\nall done in {(time.time() - started) / 60:.0f} min")


if __name__ == "__main__":
    main()
