"""All the README figures, built from my saved result files.

Run it from the project folder after the experiments:
    python -m nasa.make_figures

It reads these files (all written by earlier scripts):
    results/faithful_rows_seed0/1/2.csv + _anomalies_  faithful run, 3 seeds (run_all.py)
    results/faithful_rows_seed0_noprune.csv      pruning switched off, seed 0
    results/truncation.csv                       truncate_test.py, LEAD_IN = 2500
    results/history_sweep.csv                    sweep_history.py

and writes five PNGs into figures/.

One number is typed in by hand: the truncation run with LEAD_IN = 1000
(anomaly inside the first window). Its CSV was overwritten by the
LEAD_IN = 2500 run, so I copy the recall it printed: 68.7%. To redo it, set
LEAD_IN = 1000 in truncate_test.py and run it again.

Colours: one blue for the thing being measured, grey for reference values
(the paper, the original design), orange only where a second series is
really needed. The same colour always means the same thing.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK_SOFT = "#9c9c9c", "#191919", "#666666"
OUT = Path("figures")

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK_SOFT, "axes.labelcolor": INK,
    "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def totals(df):
    """Precision, recall, F0.5 from summed counts - the same way run_all.py does it."""
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    p, r = tp / (tp + fp), tp / (tp + fn)
    return p, r, 1.25 * p * r / (0.25 * p + r)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    print(f"saved figures/{name}")


def fig_versions(rows):
    """Simplified port vs faithful port vs the paper."""
    scores = np.array([totals(r)[:2] for r in rows]) * 100   # seeds x (P, R)
    mean, low, high = scores.mean(0), scores.min(0), scores.max(0)

    names = ["My first port\n(simplified)", "Faithful port\n(3 seeds)", "Paper"]
    precision = [87.1, mean[0], 87.5]
    recall = [26.0, mean[1], 80.0]
    x, width = np.arange(3), 0.36

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width / 2, precision, width - 0.03, color=BLUE, label="Precision")
    ax.bar(x + width / 2, recall, width - 0.03, color=ORANGE, label="Recall")
    # Seed spread (min to max) on the faithful bars only - the others are single numbers.
    ax.errorbar([1 - width / 2, 1 + width / 2], mean,
                yerr=[mean - low, high - mean], fmt="none", ecolor=INK, capsize=4, lw=1)
    # Labels sit above the error bar where there is one, so they don't overlap it.
    tops = [[precision[0], high[0], precision[2]], [recall[0], high[1], recall[2]]]
    for xs, values, top in [(x - width / 2, precision, tops[0]),
                            (x + width / 2, recall, tops[1])]:
        for xi, v, t in zip(xs, values, top):
            ax.text(xi, t + 2, f"{v:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, names)
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.set_title("Porting the original code faithfully almost tripled recall", loc="left")
    ax.legend(loc="upper left", ncol=2)
    save(fig, "versions.png")


def fig_pruning(pruned, unpruned):
    """False alarms with and without pruning, split by spacecraft (seed 0)."""
    crafts = ["SMAP", "MSL"]
    off = [unpruned[unpruned.spacecraft == c].fp.sum() for c in crafts]
    on = [pruned[pruned.spacecraft == c].fp.sum() for c in crafts]
    x, width = np.arange(2), 0.36

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(x - width / 2, off, width - 0.03, color=GREY, label="Pruning off")
    ax.bar(x + width / 2, on, width - 0.03, color=BLUE, label="Pruning on (p = 0.13)")
    for xi, a, b in zip(x, off, on):
        ax.text(xi - width / 2, a + 1.5, str(a), ha="center", fontsize=9)
        ax.text(xi + width / 2, b + 1.5, str(b), ha="center", fontsize=9)
    p0, r0, _ = totals(unpruned)
    p1, r1, _ = totals(pruned)
    ax.set_xticks(x, crafts)
    ax.set_ylabel("False positives")
    ax.set_title(f"Pruning cuts false alarms {sum(off)} -> {sum(on)}, "
                 f"recall {r0:.0%} -> {r1:.0%}", loc="left")
    ax.legend()
    save(fig, "pruning.png")


def fig_stability(anomalies):
    """How many of the 3 seeds found each anomaly."""
    hits = sum(a.detected.astype(int) for a in anomalies)
    base = anomalies[0][["spacecraft"]].assign(hits=hits)
    order = [("Found in all 3", 3, BLUE), ("1 or 2 seeds", None, "#93bdf0"),
             ("Never", 0, ORANGE)]

    fig, ax = plt.subplots(figsize=(7, 2.8))
    for row, craft in enumerate(["SMAP", "MSL"]):
        h = base[base.spacecraft == craft].hits
        left = 0
        for label, value, colour in order:
            share = (h.isin([1, 2]) if value is None else h == value).mean() * 100
            count = int((h.isin([1, 2]) if value is None else h == value).sum())
            ax.barh(row, share, left=left, color=colour, edgecolor="white", linewidth=2,
                    label=label if row == 0 else None)
            if share > 6:
                ax.text(left + share / 2, row, str(count), ha="center", va="center",
                        color="white", fontsize=9, fontweight="bold")
            left += share
    ax.set_yticks([0, 1], ["SMAP (69)", "MSL (36)"])
    ax.set_xlabel("% of labelled anomalies")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_title("Which anomalies are found depends on the seed - and MSL misses most",
                 loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3)
    save(fig, "stability.png")


def fig_first_window(truncation):
    """The controlled test: same predictions, only the anomaly's position changes."""
    labels = ["Full file", "4000 steps,\nanomaly inside\nfirst window",
              "4000 steps,\nanomaly after\nfirst window", "2000 steps\n(one window)"]
    recall = [truncation["full"].mean() * 100,
              68.7,                                   # LEAD_IN = 1000 run, see top
              truncation["4000"].mean() * 100,
              truncation["2000"].mean() * 100]
    colours = [GREY, ORANGE, BLUE, ORANGE]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(range(4), recall, 0.6, color=colours)
    for b, v in zip(bars, recall):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(range(4), labels)
    ax.set_ylabel("Recall (SMAP, 49 anomalies x 3 seeds)")
    ax.set_ylim(0, 100)
    ax.set_title("Anomalies inside the first window are found ~11 points less often",
                 loc="left")
    save(fig, "first_window.png")


def fig_history(sweep):
    """Streaming-start sweep: F0.5 and MSL recall against starting history."""
    stats = sweep.groupby("history").agg(["mean", "min", "max"])
    h = stats.index.values

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, column, title in [(axes[0], "F0.5", "F0.5, all 82 rows"),
                              (axes[1], "MSL_R", "MSL recall")]:
        m = stats[column]["mean"] * (1 if column == "F0.5" else 100)
        lo = stats[column]["min"] * (1 if column == "F0.5" else 100)
        hi = stats[column]["max"] * (1 if column == "F0.5" else 100)
        ax.fill_between(h, lo, hi, color=BLUE, alpha=0.15, linewidth=0)
        ax.plot(h, m, color=BLUE, lw=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2)
        for xi, v in zip(h, m):
            ax.annotate(f"{v:.3f}" if column == "F0.5" else f"{v:.1f}%", (xi, v),
                        textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
        ax.set_xticks(h, [str(v) if v != 2100 else "2100\n(original)" for v in h])
        ax.set_xlabel("Values judged at once before streaming starts")
        ax.set_title(title, loc="left")
    axes[1].set_ylabel("%")
    fig.suptitle("Streaming start: more history, fewer false alarms - "
                 "F0.5 peaks at the original design", x=0.01, ha="left")
    save(fig, "history_sweep.png")


def main():
    OUT.mkdir(exist_ok=True)
    rows = [pd.read_csv(f"results/faithful_rows_seed{s}.csv") for s in range(3)]
    anomalies = [pd.read_csv(f"results/faithful_anomalies_seed{s}.csv") for s in range(3)]
    fig_versions(rows)
    fig_pruning(rows[0], pd.read_csv("results/faithful_rows_seed0_noprune.csv"))
    fig_stability(anomalies)
    fig_first_window(pd.read_csv("results/truncation.csv"))
    fig_history(pd.read_csv("results/history_sweep.csv"))


if __name__ == "__main__":
    main()
