"""The two Milestone 2 figures, built from my saved ESA-ADB scores.

Run it from the project folder after the ESA runs:
    python -m esa.make_figures_esa

It reads results/esa_scores_seed<n><floor>.csv for seeds 0, 1, 2 and the
three error floors (score_esa.py writes them), and writes two PNGs:
    figures/esa_floors.png        F0.5 per seed for each floor
    figures/esa_rare_events.png   anomalies vs rare events kept by each floor

plus the Milestone 3 figure, for channel 42 seed 1 (where my static floor
broke down):
    figures/esa_drift_floor.png   the daily largest error over 7 years with the
                                  static, rolling and ACI floors on top, and the
                                  false alarms each floor gave per year
It also needs predictions_esa/channel_42_seed1.npz and the --drift-floor
results for seed 1 (drift_floor.sh).

and the channel-voting figure, from results/esa_voting.csv (vote_esa.py):
    figures/esa_voting.png        F0.5 of every floor with "any channel" vs
                                  "at least 2 of 6 channels agree"

Same style as make_figures.py (I import its colours and settings): blue for
what I measured, grey for ESA's published numbers, orange only for a second
series.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import portion as P

from nasa.make_figures import AQUA, BLUE, GREY, INK, INK_SOFT, ORANGE, OUT, save
from src.drift_floor import daily_max
from src.esa_data import ESA_CHANNELS, STEP, load_esa_channel
from src.esa_scoring import detection_intervals, test_labels
from src.threshold import L_S, smooth_errors
from src.windows import test_targets

SEEDS = [0, 1, 2]

# The three floors: file suffix, and the label under each group.
FLOORS = [
    ("", "telemanom's floor\n0.05 in z-units"),
    ("_esapruned", "ESA's floor\n0.007 raw"),
    ("_ownfloor", "My floor\nfrom validation errors"),
]

# ESA-ADB paper, Table 2, same subset, anomalies + rare events.
ESA_PRUNED, ESA_UNPRUNED = 0.786, 0.178


def load_scores():
    """One row per (floor, seed): F0.5 and how many anomalies / rare events were found.

    Each CSV has two rows: anomalies + rare events, then anomalies only. Every
    event is one or the other, so rare events found = first tp - second tp.
    """
    rows = []
    for suffix, label in FLOORS:
        for seed in SEEDS:
            table = pd.read_csv(f"results/esa_scores_seed{seed}{suffix}.csv")
            both, anomalies = table.iloc[0], table.iloc[1]
            rows.append({"floor": label, "seed": seed, "f05": both["F0.5"],
                         "anomalies_found": anomalies["tp"],
                         "anomalies_total": anomalies["tp"] + anomalies["fn"],
                         "rare_found": both["tp"] - anomalies["tp"],
                         "rare_total": (both["tp"] + both["fn"])
                                       - (anomalies["tp"] + anomalies["fn"])})
    return pd.DataFrame(rows)


def fig_floors(scores):
    """F0.5 of each seed, for each floor, against ESA's two published results."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for x, (_, label) in enumerate(FLOORS):
        f05 = scores[scores.floor == label].f05.values
        # One dot per seed, spread a little sideways so they don't overlap.
        ax.scatter(x + np.array([-0.08, 0, 0.08]), f05, s=70, color=BLUE,
                   edgecolor="white", linewidth=2, zorder=3,
                   label="one training seed" if x == 0 else None)
        # The mean as a short black line, with its value next to it.
        ax.plot([x - 0.2, x + 0.2], [f05.mean()] * 2, color=INK, lw=2, zorder=2)
        ax.text(x + 0.24, f05.mean(), f"mean {f05.mean():.3f}", va="center",
                fontsize=9, color=INK)

    # ESA's published numbers, as reference lines. Each label sits where the
    # plot is empty: above the top line on the left, under the bottom line on
    # the right.
    ax.axhline(ESA_PRUNED, color=GREY, lw=1.5, ls="--", zorder=1)
    ax.text(-0.45, ESA_PRUNED + 0.015, f"ESA, Telemanom-ESA-Pruned: {ESA_PRUNED}",
            ha="left", va="bottom", fontsize=9, color=INK_SOFT)
    ax.axhline(ESA_UNPRUNED, color=GREY, lw=1.5, ls="--", zorder=1)
    ax.text(2.55, ESA_UNPRUNED - 0.015, f"ESA, Telemanom-ESA: {ESA_UNPRUNED}",
            ha="right", va="top", fontsize=9, color=INK_SOFT)

    ax.set_xticks(range(len(FLOORS)), [label for _, label in FLOORS])
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F0.5 (ESA's corrected event-wise)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_title("The error floor sets the score. Mine swings from 0.41 to 0.81 between seeds",
                 loc="left")
    save(fig, "esa_floors.png")


def fig_rare_events(scores):
    """Share of anomalies and of rare events each floor keeps, mean of 3 seeds."""
    means = scores.groupby("floor", sort=False).mean(numeric_only=True)
    labels = [label for _, label in FLOORS]
    y = np.arange(len(labels))[::-1]           # first floor at the top
    height = 0.36

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for offset, kind, colour, name in [(height / 2, "anomalies", BLUE, "Anomalies"),
                                       (-height / 2, "rare", ORANGE, "Rare events")]:
        found = means.loc[labels, f"{kind}_found"].values
        total = means.loc[labels, f"{kind}_total"].values
        share = found / total * 100
        ax.barh(y + offset, share, height, color=colour, edgecolor="white",
                linewidth=2, label=f"{name} (of {int(total[0])})")
        for yi, s, f, t in zip(y + offset, share, found, total):
            ax.text(s + 1.5, yi, f"{f:.1f} of {int(t)}", va="center", fontsize=9, color=INK)

    ax.set_yticks(y, [label.replace("\n", " - ") for label in labels])
    ax.set_xlim(0, 112)
    ax.set_xlabel("% of labelled test events found (mean of 3 seeds)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("ESA's floor keeps the anomalies and drops the rare events", loc="left")
    save(fig, "esa_rare_events.png")


def false_alarm_times(sequences, n_rows, test_start, every_event):
    """Start times of the detections that touch no labelled event.

    The same rule ESA's scoring uses (rule 4 in src/esa_scoring.py): the
    flagged rows become time intervals, and an interval that overlaps no
    labelled event of any kind is a false alarm.
    """
    flags = np.zeros(n_rows, dtype=bool)
    for start, end in sequences:
        flags[start:end + 1] = True
    return [d.lower for d in detection_intervals(flags, test_start) if (d & every_event).empty]


def fig_drift_floor(channel="channel_42", seed=1):
    """Milestone 3: one channel over 7 years, with the three floors on top.

    Top: the largest smoothed error of each day (what the floor is compared
    with) and the floor each method used that day. Bottom: the false alarms
    each floor gave on this channel, per year.
    """
    saved = np.load(f"predictions_esa/{channel}_seed{seed}.npz")
    errors = smooth_errors(test_targets(saved["test"].reshape(-1, 1)), saved["predicted"], channel)
    largest = daily_max(errors)

    static = pd.read_csv(f"results/esa_floors_seed{seed}.csv").set_index("channel").floor[channel]
    rolling = np.load(f"results/esa_dailyfloors_seed{seed}_rolling.npz")[channel]
    aci = np.load(f"results/esa_dailyfloors_seed{seed}_aci.npz")[channel]

    # Day d of the errors starts 250 test rows (about 2 hours) after the test start.
    n_rows = len(saved["test"])
    test_start = load_esa_channel(channel)["test_start_time"]
    days = test_start + STEP * L_S + pd.to_timedelta(np.arange(len(largest)), unit="D")

    # Every labelled event on the six channels, as time intervals.
    labels = test_labels(ESA_CHANNELS, test_start, test_start + STEP * (n_rows - 1))
    every_event = P.Interval(*[P.closed(s, e) for s, e in zip(labels.StartTime, labels.EndTime)])

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True,
                                      gridspec_kw={"height_ratios": [2.2, 1]})
    top.plot(days, largest, color="#cfcfcf", lw=0.8, zorder=1, label="daily largest error")
    top.plot(days, np.where(np.isfinite(aci), aci, np.nan), color=ORANGE, lw=1.2, zorder=2,
             label="ACI floor (jumps off the chart after big errors)")
    top.axhline(static, color=AQUA, lw=2, ls="--", zorder=3,
                label=f"static floor from Milestone 2 ({static:.3f})")
    top.plot(days, rolling, color=BLUE, lw=2.2, zorder=4, label="rolling floor")

    # The lines all meet around 0.29, so a legend works better than labels on
    # the lines. It gets a white box so the spikes behind it don't show.
    top.legend(loc="upper left", ncol=2, frameon=True, facecolor="white",
               edgecolor="none", framealpha=1)
    top.set_ylim(0.15, 0.75)       # the interesting part; the 2009 errors reach about 50
    top.set_ylabel("smoothed error (z-units)")
    top.set_title(f"Channel {channel[-2:]}, seed {seed}: the normal error creeps up in "
                  "2010-2012, and the rolling floor follows it", loc="left")

    years = np.arange(days[0].year, days[-1].year + 1)
    width = 0.27
    for k, (suffix, name, colour) in enumerate([("ownfloor", "static", AQUA),
                                                ("rolling", "rolling", BLUE),
                                                ("aci", "ACI", ORANGE)]):
        sequences = np.load(f"results/esa_detections_seed{seed}_{suffix}.npz")[channel]
        alarm_years = [t.year for t in false_alarm_times(sequences, n_rows, test_start,
                                                          every_event)]
        counts = [alarm_years.count(y) for y in years]
        x = pd.to_datetime([f"{y}-07-01" for y in years]) + pd.to_timedelta((k - 1) * width * 365, unit="D")
        bottom.bar(x, counts, width=width * 365 * 0.9, color=colour, edgecolor="white",
                   linewidth=2, label=f"{name} floor ({len(alarm_years)} in total)")
        for xi, c in zip(x, counts):
            if c > 0:
                bottom.text(xi, c + 0.4, str(c), ha="center", fontsize=8, color=INK)
    bottom.set_ylabel("false alarms")
    bottom.grid(axis="x", visible=False)
    bottom.legend(loc="upper left", ncol=3)
    bottom.set_ylim(0, max(bottom.get_ylim()[1], 1) * 1.4)   # room for the legend
    save(fig, "esa_drift_floor.png")


def fig_voting():
    """Every floor scored two ways: any channel (K = 1) vs 2 of 6 agree (K = 2)."""
    voting = pd.read_csv("results/esa_voting.csv")
    floors = list(voting.floor.unique())
    x = np.arange(len(floors))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for offset, k, colour, name in [(-width / 2, 1, ORANGE, "any channel flags (K = 1)"),
                                    (width / 2, 2, BLUE, "at least 2 of 6 agree (K = 2)")]:
        f05 = voting[voting.k == k].groupby("floor", sort=False)["F0.5"]
        mean, low, high = f05.mean()[floors], f05.min()[floors], f05.max()[floors]
        ax.bar(x + offset, mean, width - 0.03, color=colour, edgecolor="white", linewidth=2,
               label=name)
        # Spread over the 3 seeds (lowest to highest), then the mean above it.
        ax.errorbar(x + offset, mean, yerr=[mean - low, high - mean], fmt="none",
                    ecolor=INK, capsize=3, lw=1)
        for xi, m, h in zip(x + offset, mean, high):
            # White behind the number so the dashed line doesn't run through it.
            ax.text(xi, h + 0.02, f"{m:.3f}", ha="center", fontsize=8.5, color=INK,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})

    ax.axhline(ESA_PRUNED, color=GREY, lw=1.5, ls="--", zorder=0,
               label=f"ESA, Telemanom-ESA-Pruned ({ESA_PRUNED})")
    ax.set_xticks(x, [f.replace(" (", "\n(") for f in floors])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("F0.5 (mean of 3 seeds)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("Requiring 2 of 6 channels to agree lifts every floor except ESA's", loc="left")
    save(fig, "esa_voting.png")


def main():
    OUT.mkdir(exist_ok=True)
    scores = load_scores()
    fig_floors(scores)
    fig_rare_events(scores)
    fig_drift_floor()
    fig_voting()


if __name__ == "__main__":
    main()
