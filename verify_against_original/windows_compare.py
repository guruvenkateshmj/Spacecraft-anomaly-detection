"""channel.py's shape_data (test mode) vs my WindowDataset + test_targets."""
import sys; sys.path.insert(0, "..")
import numpy as np, torch
from src.windows import WindowDataset, test_targets, shuffled_split

def shape_data(arr, l_s=250, n_predictions=10):     # channel.py, train=False branch
    data = np.array([arr[i:i + l_s + n_predictions] for i in range(len(arr) - l_s - n_predictions)])
    return data[:, :-n_predictions, :], data[:, -n_predictions:, 0]

rng = np.random.default_rng(0)
for n in [312, 900, 4000]:
    arr = rng.normal(size=(n, 25)).astype(np.float32)
    X, y = shape_data(arr)
    ds = WindowDataset(arr)
    Xm = torch.stack([ds[i][0] for i in range(len(ds))]).numpy()
    ym = torch.stack([ds[i][1] for i in range(len(ds))]).numpy()
    tr, va = shuffled_split(arr, 0)
    covered = sorted(list(tr.order) + list(va.order))
    print(n, X.shape == Xm.shape, np.array_equal(X, Xm), np.array_equal(y, ym),
          np.array_equal(y, test_targets(arr)), covered == list(range(len(X))),
          len(tr), len(va))
