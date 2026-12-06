"""The two Milestone 2 figures, built from my saved ESA-ADB scores.

Run it from the project folder after the ESA runs:
    python make_figures_esa.py

It reads results/esa_scores_seed<n><floor>.csv for seeds 0, 1, 2 and the
three error floors (score_esa.py writes them), and writes two PNGs:
    figures/esa_floors.png        F0.5 per seed for each floor
    figures/esa_rare_events.png   anomalies vs rare events kept by each floor

Same style as make_figures.py (I import its colours and settings): blue for
what I measured, grey for ESA's published numbers, orange only for a second
series.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_figures import BLUE, GREY, INK, INK_SOFT, ORANGE, OUT, save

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


def main():
    OUT.mkdir(exist_ok=True)
    scores = load_scores()
    fig_floors(scores)
    fig_rare_events(scores)


if __name__ == "__main__":
    main()
