"""Train one LSTM on one channel and predict its test file - telemanom style.

Settings from telemanom's config.yaml and modeling.py:
    windows of 250 steps, predicting the next 10
    batch size 64, Adam, MSE loss
    up to 35 epochs
    early stopping: patience 10, min_delta 0.0003
    validation = a random 20% of the training windows

Things my first version did differently, now fixed:
    patience 5 -> 10, and I now use min_delta, so a tiny improvement
      (less than 0.0003) doesn't count as improving
    I restored the best weights at the end. Keras's EarlyStopping (as
      telemanom uses it) does NOT, so the model kept is the one from the
      last epoch. I keep the last one too.
    chronological validation split -> shuffled split (see src/windows.py)

Output: predictions_faithful/<channel>_<scaling>_seed<n>.npz with
    y_test     (n, 10)  the true next-10 values for every test window
    predicted  (n,)     the model's prediction for the FIRST of those 10
    sequences           the labelled anomalies (pooled across CSV rows)

I write to a new folder so my earlier results stay untouched for comparison.

Why only the first prediction: modeling.py's aggregate_predictions with
method='first' takes, for each time step, the newest prediction made for it,
and that's always column 0 of that row. So predicted = output[:, 0].

Usage:
    python -m nasa.train --channel F-5
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import load_channel
from src.model import TelemetryLSTM, count_parameters
from src.windows import (WindowDataset, count_windows, shuffled_split,
                         test_targets)

PREDICTION_DIR = Path("predictions_faithful")
BATCH_SIZE = 64
MIN_DELTA = 0.0003


class TooShort(Exception):
    """A channel too short to make even one 260-step window."""


def robust_scale(train, test):
    """Median/IQR scaling of column 0, fitted on train. Optional, off by default.

    telemanom doesn't rescale anything - the files come pre-scaled. I keep
    this for my own experiment, but the faithful run uses --scaling none.
    """
    values = train[:, 0]
    median = np.median(values)
    first, third = np.percentile(values, [25, 75])
    iqr = third - first
    if iqr == 0:
        print("  IQR is zero (near-constant channel) - leaving values unscaled")
        return train, test
    train, test = train.copy(), test.copy()
    train[:, 0] = (train[:, 0] - median) / iqr
    test[:, 0] = (test[:, 0] - median) / iqr
    return train, test


def run_epoch(model, loader, loss_fn, optimiser=None):
    """One pass over a loader. Trains if given an optimiser, else just measures.

    model.train()/eval() switch dropout on and off.
    """
    training = optimiser is not None
    model.train() if training else model.eval()
    total_loss, total_items = 0.0, 0

    with torch.set_grad_enabled(training):
        for windows, targets in loader:
            loss = loss_fn(model(windows), targets)   # MSE over all 10 outputs
            if training:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            total_loss += loss.item() * len(targets)
            total_items += len(targets)

    return total_loss / total_items


def predict_first(model, series, batch_size=256):
    """Predict every test window and keep column 0 of each prediction."""
    loader = DataLoader(WindowDataset(series), batch_size=batch_size, shuffle=False)
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(w)[:, 0].numpy() for w, _ in loader])


def main(channel, scaling, seed, max_epochs, patience):
    # Fixed seeds so a rerun gives the same numbers.
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_series, test_series, sequences = load_channel(channel)
    if scaling == "robust":
        train_series, test_series = robust_scale(train_series, test_series)

    n_windows = count_windows(train_series)
    print(f"channel          : {channel}  (scaling={scaling}, seed={seed})")
    print(f"train windows    : {n_windows}  (80% train / 20% val, shuffled)")
    print(f"test windows     : {count_windows(test_series)}")
    print(f"anomalies        : {sequences}")

    # telemanom has no minimum here - D-12 trains on 52 windows. I only stop
    # if there isn't a single window, because then there's nothing to train on.
    if n_windows == 0 or count_windows(test_series) == 0:
        raise TooShort(f"{channel}: shorter than one 260-step window")

    train_set, validation_set = shuffled_split(train_series, seed)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(validation_set, batch_size=BATCH_SIZE)

    model = TelemetryLSTM(n_features=train_series.shape[1])
    print(f"parameters       : {count_parameters(model):,}")

    loss_fn = nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters())   # lr 0.001, same as Keras

    # Keras EarlyStopping logic: an epoch counts as better only if it beats
    # the best so far by more than min_delta. After `patience` epochs without
    # that, stop. The weights are NOT rolled back.
    best_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, optimiser)
        validation_loss = run_epoch(model, validation_loader, loss_fn)

        improved = validation_loss < best_loss - MIN_DELTA
        marker = "  *" if improved else ""
        print(f"  epoch {epoch:2d}  train {train_loss:.6f}  val {validation_loss:.6f}{marker}")

        if improved:
            best_loss = validation_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"  stopping early: no improvement > {MIN_DELTA} for {patience} epochs")
                break

    y_test = test_targets(test_series)
    predicted = predict_first(model, test_series)

    PREDICTION_DIR.mkdir(exist_ok=True)
    output_path = PREDICTION_DIR / f"{channel}_{scaling}_seed{seed}.npz"
    np.savez(output_path, y_test=y_test, predicted=predicted,
             sequences=np.array(sequences), final_validation_loss=validation_loss)

    print(f"\nfinal val loss   : {validation_loss:.6f}")
    print(f"test MAE (step 1): {np.abs(y_test[:, 0] - predicted).mean():.6f}")
    print(f"saved {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="F-5")
    parser.add_argument("--scaling", default="none", choices=["none", "robust"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()
    main(args.channel, args.scaling, args.seed, args.max_epochs, args.patience)
