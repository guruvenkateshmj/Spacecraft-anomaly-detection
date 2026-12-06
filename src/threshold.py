"""Finding anomalies in prediction errors - a port of telemanom's errors.py.

My first version of this came from reading the paper. Run on every channel it
gave 87.1% precision but only 26.0% recall. When I read the actual source
(khundman/telemanom, telemanom/errors.py) most of what the code does turned
out to be missing from my version: the smoothing span was wrong, the errors
are thresholded in rolling windows rather than in one pass, flagged points get
a 100-step buffer, there is a minimum size check, and everything is run a
second time on inverted errors.

So this file now follows errors.py step by step. Each part says which piece of
the original it copies. Where I had to change something to make it run on a
current numpy, the comment says so.

Settings are telemanom's config.yaml values.
"""

import numpy as np
import pandas as pd

L_S = 250               # how many past steps the model sees
BATCH_SIZE = 70         # new values evaluated per step of the rolling window
WINDOW_SIZE = 30        # how many batches of history each window holds: 30 x 70 = 2100
SMOOTHING_PERC = 0.05   # EWMA span as a share of the window: 0.05 x 2100 = 105
ERROR_BUFFER = 100      # steps pulled in on each side of a flagged point
P = 0.13                # minimum percent drop between sequences when pruning
SD_LIM = 12.0           # z values are searched from 2.5 up to (not including) this

# The error floor: a window can only flag something if its biggest smoothed
# error is above this. telemanom hard-codes 0.05. Unlike the other size checks
# it's an absolute number, so it depends on the units of the errors. On my
# z-scaled ESA data 0.05 never blocks anything. ESA-ADB's "Pruned" variant sets
# it to 0.007 in raw units (score_esa.py converts that for me).
MIN_ERROR_VALUE = 0.05


def consecutive_groups(indices):
    """Split sorted integer indices into runs of consecutive numbers.

    [3, 4, 5, 9, 10] -> [[3, 4, 5], [9, 10]]

    Telemanom uses more_itertools.consecutive_groups for this. I wrote it out
    so the project doesn't need another package. A run breaks wherever the
    gap to the next number isn't exactly 1.
    """
    indices = np.sort(np.unique(np.asarray(indices))).astype(int)
    if len(indices) == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    return [list(run) for run in np.split(indices, breaks)]


def add_buffer(i_anom, buffer, length):
    """Flag `buffer` extra steps either side of every flagged point.

    The source writes this as
        np.array([i + buffer for i in i_anom]).flatten()
    which builds one small array per flagged point. i_anom[:, None] + buffer
    does the same thing in one go: it turns i_anom into a column, and numpy
    adds every buffer offset to every index, giving a table I then flatten.
    """
    i_anom = np.asarray(i_anom, dtype=int)
    after = (i_anom[:, None] + buffer).ravel()
    before = (i_anom[:, None] - buffer).ravel()
    expanded = np.sort(np.concatenate((i_anom, after, before)))
    return expanded[(expanded < length) & (expanded >= 0)]


def smooth_errors(y_test, predicted, channel_id):
    """Absolute one-step error, smoothed with an EWMA. errors.py lines 48-64.

    y_test has one row per prediction and 10 columns (the 10 future steps the
    model was trained on). The error only uses column 0, the very next step.

    The span is int(70 x 30 x 0.05) = 105. I had used 30 before, which keeps
    far more of the short spikes, so more noise reached the threshold.

    The first 250 smoothed values get replaced by the average of the first
    500, because the EWMA hasn't settled yet that early. The source skips this
    for channel C-2 only, since its anomaly starts very early in the file.
    """
    error = np.abs(predicted - y_test[:, 0])
    span = int(BATCH_SIZE * WINDOW_SIZE * SMOOTHING_PERC)
    # to_numpy(copy=True): newer pandas hands back a read-only view from
    # .values, and I need to overwrite the first 250 values below.
    smoothed = pd.Series(error).ewm(span=span).mean().to_numpy(copy=True)

    if channel_id != "C-2":
        smoothed[:L_S] = np.mean(smoothed[:L_S * 2])

    return smoothed


class ErrorWindow:
    """One window of smoothed errors. Mirrors errors.py's ErrorWindow class."""

    def __init__(self, smoothed_all, y_test_all, start_idx, end_idx,
                 window_num, n_test_values, judge_newest=None,
                 min_error_value=MIN_ERROR_VALUE):
        self.i_anom = np.array([])
        self.E_seq = []
        self.non_anom_max = -1000000
        self.i_anom_inv = np.array([])
        self.E_seq_inv = []
        self.non_anom_max_inv = -1000000

        self.window_num = window_num
        self.start_idx = start_idx

        # Which values this window is allowed to flag. In the original, the
        # first window judges everything it holds and every later window only
        # its newest 70. My streaming-start option (see detect_anomalies)
        # needs to set this directly, so it's a flag rather than a rule on
        # window_num. Left as None it follows the original rule exactly.
        if judge_newest is None:
            judge_newest = window_num != 0
        self.judge_newest = judge_newest

        # The error floor checked in compare_to_epsilon. See MIN_ERROR_VALUE.
        self.min_error_value = min_error_value
        self.sd_threshold = SD_LIM
        self.sd_threshold_inv = SD_LIM

        self.e_s = smoothed_all[start_idx:end_idx]
        self.mean_e_s = np.mean(self.e_s)
        self.sd_e_s = np.std(self.e_s)

        # Inverted errors: flip every value around the mean. A value far
        # BELOW the mean becomes far above it, so the same threshold search
        # can catch unusually small errors too.
        self.e_s_inv = self.mean_e_s + (self.mean_e_s - self.e_s)

        # Default if no candidate threshold wins: mean + 12 sd.
        self.epsilon = self.mean_e_s + SD_LIM * self.sd_e_s
        self.epsilon_inv = self.mean_e_s + SD_LIM * self.sd_e_s

        # Size of the actual telemetry in this window, used by the minimum
        # size checks in compare_to_epsilon. y_test here is 2-D (rows x 10),
        # and the source takes std and percentiles over all of it.
        self.y_test = y_test_all[start_idx:end_idx]
        self.sd_values = np.std(self.y_test)
        self.perc_high, self.perc_low = np.percentile(self.y_test, [95, 5])
        self.inter_range = self.perc_high - self.perc_low

        # Ignore the start of the file until there's some history. Shorter
        # files ignore less.
        self.num_to_ignore = L_S * 2
        if n_test_values < 2500:
            self.num_to_ignore = L_S
        if n_test_values < 1800:
            self.num_to_ignore = 0

    def find_epsilon(self, inverse=False):
        """Pick the threshold with no labels. errors.py lines 269-322.

        Same scoring formula I verified earlier. Two details I didn't have:
        the flagged points get a buffer of 1..99 steps before the sequences
        are counted, and single-point runs don't count as sequences.
        """
        e_s = self.e_s if not inverse else self.e_s_inv
        max_score = -10000000

        for z in np.arange(2.5, SD_LIM, 0.5):
            epsilon = self.mean_e_s + (self.sd_e_s * z)
            pruned_e_s = e_s[e_s < epsilon]

            i_anom = np.argwhere(e_s >= epsilon).reshape(-1,)
            # Note: 1..99 here, but 1..100 in compare_to_epsilon. That's how
            # the source has it, so I've kept the difference.
            i_anom = add_buffer(i_anom, np.arange(1, ERROR_BUFFER), len(e_s))
            i_anom = np.sort(np.unique(i_anom))

            if len(i_anom) == 0:
                continue

            groups = consecutive_groups(i_anom)
            E_seq = [(g[0], g[-1]) for g in groups if not g[0] == g[-1]]

            # numpy warns when it divides by zero on a constant window; the
            # result is nan, nan >= max_score is False, so the candidate is
            # simply skipped - same as in the source.
            with np.errstate(divide="ignore", invalid="ignore"):
                mean_perc_decrease = (self.mean_e_s - np.mean(pruned_e_s)) / self.mean_e_s
                sd_perc_decrease = (self.sd_e_s - np.std(pruned_e_s)) / self.sd_e_s
                score = (mean_perc_decrease + sd_perc_decrease) / (len(E_seq) ** 2 + len(i_anom))

            if score >= max_score and len(E_seq) <= 5 and len(i_anom) < (len(e_s) * 0.5):
                max_score = score
                if not inverse:
                    self.sd_threshold = z
                    self.epsilon = self.mean_e_s + z * self.sd_e_s
                else:
                    self.sd_threshold_inv = z
                    self.epsilon_inv = self.mean_e_s + z * self.sd_e_s

    def compare_to_epsilon(self, all_anomalies, inverse=False):
        """Flag errors above the threshold. errors.py lines 324-384.

        This is where most of my missing pieces were.
        """
        e_s = self.e_s if not inverse else self.e_s_inv
        epsilon = self.epsilon if not inverse else self.epsilon_inv

        # Scale check: if the errors are tiny compared with how much the
        # telemetry itself moves, don't flag anything in this window. Note
        # the source checks the non-inverted e_s here even on the inverse
        # pass, so I do the same.
        #
        # The last line is the error floor. The source has 0.05 written in
        # here; I made it a setting so I can run ESA-ADB's 0.007 as well.
        if not (self.sd_e_s > (.05 * self.sd_values)
                or max(self.e_s) > (.05 * self.inter_range)) \
                or not max(self.e_s) > self.min_error_value:
            return

        # Two conditions, not one: above the threshold AND bigger than 5% of
        # the telemetry's 5th-95th percentile range. My old version only had
        # the first, so on quiet channels it flagged pure noise.
        i_anom = np.argwhere((e_s >= epsilon)
                             & (e_s > 0.05 * self.inter_range)).reshape(-1,)
        if len(i_anom) == 0:
            return

        i_anom = add_buffer(i_anom, np.arange(1, ERROR_BUFFER + 1), len(e_s))

        # In the first window, skip the start of the file. In every later
        # window only the newest 70 values are new, so only those can be
        # flagged - the rest were already judged by earlier windows.
        if not self.judge_newest:
            i_anom = i_anom[i_anom >= self.num_to_ignore]
        else:
            i_anom = i_anom[i_anom >= len(e_s) - BATCH_SIZE]

        i_anom = np.sort(np.unique(i_anom))

        # Largest error in this window that isn't flagged - now or in any
        # earlier window. Pruning compares the weakest detection against it.
        # Where this window starts in the full file. The source writes
        # window_num * 70, which is the same number for its windows; mine
        # can also start at 0 with a different window_num, so I use the
        # real start.
        batch_position = self.start_idx
        window_indices = np.arange(0, len(e_s)) + batch_position
        adj_i_anom = i_anom + batch_position
        window_indices = np.setdiff1d(window_indices,
                                      np.append(all_anomalies, adj_i_anom))
        candidate_indices = np.unique(window_indices - batch_position)

        # The source would crash here if every value in the window were
        # flagged. That can't really happen (the threshold search refuses to
        # flag half the window) but I'd rather keep the default than crash an
        # 80-channel run on it.
        if len(candidate_indices) > 0:
            non_anom_max = np.max(np.take(e_s, candidate_indices))
        else:
            non_anom_max = -1000000

        groups = consecutive_groups(i_anom)
        E_seq = [(g[0], g[-1]) for g in groups if not g[0] == g[-1]]

        if inverse:
            self.i_anom_inv = i_anom
            self.E_seq_inv = E_seq
            self.non_anom_max_inv = non_anom_max
        else:
            self.i_anom = i_anom
            self.E_seq = E_seq
            self.non_anom_max = non_anom_max

    def prune_anoms(self, inverse=False):
        """Drop weak detections. errors.py lines 386-435.

        My earlier prune() was already this algorithm. What changes the result
        is that it now runs inside each window, on a handful of candidates,
        instead of once across the whole file.
        """
        E_seq = self.E_seq if not inverse else self.E_seq_inv
        e_s = self.e_s if not inverse else self.e_s_inv
        non_anom_max = self.non_anom_max if not inverse else self.non_anom_max_inv

        if len(E_seq) == 0:
            return

        E_seq_max = np.array([max(e_s[e[0]:e[1] + 1]) for e in E_seq])
        E_seq_max_sorted = np.sort(E_seq_max)[::-1]
        E_seq_max_sorted = np.append(E_seq_max_sorted, [non_anom_max])

        i_to_remove = np.array([])
        for i in range(0, len(E_seq_max_sorted) - 1):
            with np.errstate(divide="ignore", invalid="ignore"):
                drop = (E_seq_max_sorted[i] - E_seq_max_sorted[i + 1]) / E_seq_max_sorted[i]
            if drop < P:
                i_to_remove = np.append(
                    i_to_remove, np.argwhere(E_seq_max == E_seq_max_sorted[i]))
            else:
                i_to_remove = np.array([])

        if len(i_to_remove) > 0:
            # astype(int): the source passes floats here, which current numpy
            # refuses as indices. The values are whole numbers either way.
            E_seq = np.delete(np.array(E_seq), i_to_remove.astype(int), axis=0)

        if len(E_seq) == 0:
            if inverse:
                self.i_anom_inv = np.array([])
            else:
                self.i_anom = np.array([])
            return

        indices_to_keep = np.concatenate([range(e[0], e[-1] + 1) for e in E_seq])

        if not inverse:
            self.i_anom = self.i_anom[np.isin(self.i_anom, indices_to_keep)]
        else:
            self.i_anom_inv = self.i_anom_inv[np.isin(self.i_anom_inv, indices_to_keep)]


MIN_HISTORY = 500   # values the streaming start judges in one go before it begins to stream


def window_plan(n_values, n_windows, streaming_start):
    """List of (start, end, judge_newest) windows, in processing order.

    The original: window 0 is [0, 2100) and judges all of it; window i after
    that is [70i, 2100 + 70i) and judges only its newest 70 values.

    Why I added streaming_start: I found that anomalies inside that first
    window are found about 11 points less often (truncate_test.py: 68.7% vs
    79.6% for the same anomalies, same predictions). The first window judges
    everything at once, so an anomaly is already inside the mean and SD it is
    compared against - it masks itself. Every later window avoids this by only
    judging values as they arrive.

    With streaming_start=True I replace the first window with growing windows
    that all start at 0: [0, 500), then [0, 570), [0, 640) ... up to where the
    original first window ended. After the first, each judges only its newest
    70 values, just like the later windows. So values in the first 2100 get
    judged as they arrive, against history only. The first 500 are still
    judged in one go, because a threshold needs some history to mean anything
    (and for long files the original ignores those 500 anyway).

    Everything after the first window is unchanged.
    """
    plan = []
    for i in range(0, n_windows + 1):
        start = i * BATCH_SIZE
        end = (WINDOW_SIZE * BATCH_SIZE) + (i * BATCH_SIZE)
        if i == n_windows:
            end = n_values
        plan.append((start, end, i != 0))

    if not streaming_start:
        return plan

    first_end = plan[0][1]
    if first_end <= MIN_HISTORY:
        return plan        # too short to stream; keep the original

    growing = [(0, MIN_HISTORY, False)]
    ends = list(range(MIN_HISTORY + BATCH_SIZE, first_end, BATCH_SIZE)) + [first_end]
    growing += [(0, end, True) for end in ends]
    return growing + plan[1:]


def detect_anomalies(y_test, predicted, channel_id, use_pruning=True,
                     streaming_start=False, min_error_value=MIN_ERROR_VALUE):
    """The whole of errors.py's process_batches, lines 111-168.

    streaming_start=False is the faithful port. True is my change to the first
    window - see window_plan.

    min_error_value is the error floor (see MIN_ERROR_VALUE). The default is
    telemanom's 0.05. It must be in the same units as the errors, so for
    ESA-ADB's 0.007 on my z-scaled data I pass 0.007 / std.

    It can also be an array with one floor per smoothed error, for my
    Milestone 3 floors that move over time (src/drift_floor.py). Then each
    window uses the floor as it stood when its newest values arrived.

    Returns the flagged sequences as [start, end] positions in the original
    test file (the +250 at the end shifts them past the steps the model needed
    as history), and the z value each window settled on.
    """
    smoothed = smooth_errors(y_test, predicted, channel_id)
    n_values = len(y_test)

    # Shrink the window if the file is too short for 30 batches. int() cuts
    # towards zero, exactly like the source, so -0.7 becomes 0, not -1.
    window_size = WINDOW_SIZE
    n_windows = int((n_values - BATCH_SIZE * window_size) / BATCH_SIZE)
    while n_windows < 0:
        window_size -= 1
        n_windows = int((n_values - BATCH_SIZE * window_size) / BATCH_SIZE)
        if window_size == 1 and n_windows < 0:
            raise ValueError(f"{channel_id}: batch size larger than the test set")

    all_anomalies = np.array([])
    chosen_z = []

    # window_plan uses the config's window size, not the shrunk one, the same
    # as the source does.
    plan = window_plan(n_values, n_windows, streaming_start)
    floor_moves = np.ndim(min_error_value) > 0      # an array: one floor per error
    for i, (prior_idx, idx, judge_newest) in enumerate(plan):
        floor = min_error_value
        if floor_moves:
            # The first value this window judges: the newest 70, or (first
            # window) everything from the start. Its floor was worked out
            # from errors before it only.
            first_judged = idx - BATCH_SIZE if judge_newest else prior_idx
            floor = min_error_value[first_judged]
        window = ErrorWindow(smoothed, y_test, prior_idx, idx, i, n_values,
                             judge_newest, floor)

        window.find_epsilon()
        window.find_epsilon(inverse=True)
        chosen_z.append(window.sd_threshold)

        window.compare_to_epsilon(all_anomalies)
        window.compare_to_epsilon(all_anomalies, inverse=True)

        if len(window.i_anom) == 0 and len(window.i_anom_inv) == 0:
            continue

        if use_pruning:
            window.prune_anoms()
            window.prune_anoms(inverse=True)

        if len(window.i_anom) == 0 and len(window.i_anom_inv) == 0:
            continue

        window.i_anom = np.sort(np.unique(
            np.append(window.i_anom, window.i_anom_inv))).astype("int")

        all_anomalies = np.append(all_anomalies, window.i_anom + prior_idx)

    sequences = []
    if len(all_anomalies) > 0:
        groups = consecutive_groups(all_anomalies)
        sequences = [[int(g[0]) + L_S, int(g[-1]) + L_S]
                     for g in groups if not g[0] == g[-1]]

    return sequences, chosen_z
