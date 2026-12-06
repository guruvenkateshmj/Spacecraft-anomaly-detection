"""Error floors that move with the drift - Milestone 3.

Milestone 2 ended on drift. The model's normal error rises 10-30% in
2010-2012 and falls back in 2013, but the floor I set from the validation
months stays where it is. It had no margin to begin with, so every rise
turns into false alarms.

Both floors here start from that validation floor and are then updated once
every 24 hours, each time using only errors from before that day. Nothing
comes from the future and no test labels are used.

    rolling_floor   approach A. The floor follows the median error of the
                    last 90 days. The median ignores rare events but moves
                    with the slow rise and fall of normal error.

    aci_floor       approach B, adaptive conformal inference (Gibbs &
                    Candes, 2021). The floor is a quantile of the daily
                    largest errors of the last 90 days, and the quantile is
                    nudged every day so that the floor gets crossed on a
                    fixed share of days: the same share as in the
                    validation months.

Both return one floor per day. per_step() spreads that out to one floor per
smoothed error, ready for detect_anomalies(min_error_value=...).

All three settings below were fixed before I scored anything with them.
"""

import numpy as np

DAY = 2880            # 24 hours of 30 s steps
HISTORY_DAYS = 90     # how far back each daily update looks: the length of
                      # the validation months my Milestone 2 floor came from
GAMMA = 0.005         # how far one day moves the ACI quantile, see aci_floor


def whole_days(errors):
    """The series cut into 24-hour rows, as a (days, 2880) array.

    If the length isn't a whole number of days, I drop the leftover at the
    START, so the last row ends exactly where the series ends. For the
    validation errors that means the last row ends right before the test half.
    """
    n_days = len(errors) // DAY
    return errors[len(errors) - n_days * DAY:].reshape(n_days, DAY)


def daily_max(errors):
    """Largest error of each 24 hours. The last day may be shorter."""
    n_days = -(-len(errors) // DAY)               # divide and round up
    return np.array([errors[d * DAY:(d + 1) * DAY].max() for d in range(n_days)])


def per_step(daily_floors, n_errors):
    """One floor per error: every error of day d gets day d's floor."""
    return np.repeat(daily_floors, DAY)[:n_errors]


def rolling_floor(validation_errors, test_errors, validation_floor):
    """Approach A: the floor follows the median error of the last 90 days.

    In the validation months my floor sits at some multiple of the median
    error (about 1.8x on channel 41). I keep that multiple fixed and let the
    median move. On test day 0 the last 90 days are the validation months,
    so the floor starts exactly where Milestone 2 left it.

    Why the median: rare events take up about 1% of the time, so they barely
    move it, but a slow rise of all normal errors moves it straight away.
    """
    ratio = validation_floor / np.median(validation_errors)
    history = np.concatenate([validation_errors, test_errors])
    test_start = len(validation_errors)           # where the test errors begin in `history`
    n_days = -(-len(test_errors) // DAY)

    floors = np.empty(n_days)
    for day in range(n_days):
        day_start = test_start + day * DAY        # this day's own errors are not used
        window = history[max(0, day_start - HISTORY_DAYS * DAY):day_start]
        floors[day] = ratio * np.median(window)
    return floors


def aci_floor(validation_errors, test_errors, validation_floor, gamma=GAMMA):
    """Approach B: adaptive conformal inference on each day's largest error.

    The floor for day d is a quantile of the daily maxima of the 90 days
    before it. Which quantile depends on alpha, which is nudged after every
    day:

        alpha  =  alpha + gamma * (target - crossed)

    crossed is 1 if the day's largest error went over that day's floor. A
    crossing lowers alpha, so the floor goes up. A quiet day raises alpha a
    little, so the floor comes down. The two balance when the floor is
    crossed on `target` of the days. Gibbs & Candes prove that over T days
    the share of crossed days stays within
        (max(alpha_1, 1 - alpha_1) + gamma) / (gamma * T)
    of the target, whatever the data does.

    target: the share of validation days whose largest error went over my
    validation floor. That's how often the floor was crossed in the months I
    trust, so it becomes the alarm budget.

    gamma = 0.005: one crossed day moves alpha by about 0.005, roughly half a
    rank among 90 daily maxima. One anomaly can't send the floor through the
    roof, but a change that lasts months still moves it.

    Returns the floor per day, the target, and alpha and crossed per day, so
    the guarantee can be checked afterwards.
    """
    validation_days = whole_days(validation_errors).max(axis=1)
    target = np.mean(validation_days > validation_floor)

    recent = list(validation_days)                # daily maxima seen so far
    alpha = target
    floors, alphas, crossed = [], [], []
    for day_max in daily_max(test_errors):
        last_90 = np.array(recent[-HISTORY_DAYS:])
        if alpha <= 0:
            floor = np.inf            # quantile above 100%: nothing may be flagged today
        elif alpha >= 1:
            floor = 0.0               # quantile below 0%: anything may be flagged
        else:
            floor = np.quantile(last_90, 1 - alpha, method="higher")

        went_over = day_max > floor
        floors.append(floor)
        alphas.append(alpha)
        crossed.append(went_over)

        alpha = alpha + gamma * (target - went_over)   # the ACI update
        recent.append(day_max)

    return np.array(floors), target, np.array(alphas), np.array(crossed)
