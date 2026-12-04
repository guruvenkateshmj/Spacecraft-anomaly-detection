"""Two detectors with no model and almost no parameters.

These exist to answer one question: how much of this benchmark falls over
without any machine learning at all? Whatever they score is the floor my LSTM
has to clear before it has earned its existence.

Both of them fit only on the training file. If I fitted anything on the test
file, the anomalies I'm hunting would be helping to set the threshold meant
to catch them.
"""

import numpy as np


def range_baseline(train, test):
    """Flag any test value outside the range the training data ever covered.

    Zero parameters. Nothing learned beyond one min and one max.

    On the 15 channels where the training telemetry is a flat constant, this
    collapses into "flag anything that isn't that constant" - which is about
    as simple as a detector can get, and it still scores.
    """
    train_values = train[:, 0]
    test_values = test[:, 0]

    below = test_values < train_values.min()
    above = test_values > train_values.max()

    return below | above          # | is elementwise OR on numpy arrays


def zscore_baseline(train, test, z=3.0):
    """Flag any test value more than z standard deviations from the train mean.

    One parameter, z, and I am NOT tuning it against the labels. 3 is the
    textbook default and it stays at 3. Tuning it on the anomalies I then
    report results against is the exact mistake the guide warns about.
    """
    train_values = train[:, 0]
    test_values = test[:, 0]

    mean = train_values.mean()
    std = train_values.std()

    # A flat channel has std 0 and dividing by it gives inf or nan. On such a
    # channel any departure from the constant is a deviation, so I fall back
    # to a plain inequality instead of letting numpy produce garbage.
    if std == 0:
        return test_values != mean

    return np.abs(test_values - mean) / std > z
