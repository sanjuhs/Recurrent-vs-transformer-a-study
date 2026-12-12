"""Plot the recorded INDEX test losses without smoothing across checkpoints."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = [
    ("delta", "Shared recurrent", "#536477", "o"),
    ("bilinear", "Bilinear recurrent", "#ab5d17", "^"),
    ("tied", "Tied recurrent", "#007567", "D"),
    ("attention", "Full attention", "#4b51be", "s"),
]


def plot():
    with Path("results/curves.csv").open() as source:
        data = list(csv.DictReader(source))
    steps = sorted({int(row["steps"]) for row in data if int(row["steps"])})
    fig, ax = plt.subplots(figsize=(10, 5.8))
    fig.subplots_adjust(left=.109, bottom=.185, top=.775, right=.956)
    fig.text(.045, .916, "How much does longer training help recall?",
             color="#152d41", weight="bold", fontsize=18)
    fig.text(.046, .86, "Test log loss in bits per query   /   32 input bits, width 8   /   Lower is better",
             color="#45576b", fontsize=11)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(4.6, 3100)
    ax.set_ylim(1.2e-7, 2.2)
    ax.set_xticks([5, 10, 20, 40, 80, 150, 350, 700, 1400, 2800],
                  ["5", "10", "20", "40", "80", "150", "350", "700", "1,400", "2,800"])
    ax.set_yticks([1, .01, .0001, .000001], ["1", "0.01", "0.0001", "0.000001"])
    ax.minorticks_off()
    ax.tick_params(length=0, labelcolor="#334c60", pad=7, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4eb")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(350, color="#70859a", lw=1.2, ls=(0, (3, 3)))
    ax.text(350, 1.02, "Original budget", transform=ax.get_xaxis_transform(),
            ha="center", color="#526478", fontsize=9)
    for kind, label, color, marker in SERIES:
        values = np.array([[float(row["log_loss_bits"]) for row in data
                            if row["reader"] == kind and int(row["steps"]) == step] for step in steps])
        ax.fill_between(steps, values.min(axis=1), values.max(axis=1), color=color, alpha=.09, lw=0)
        ax.plot(steps, values.mean(axis=1), color=color, marker=marker, lw=2.0, ms=4, label=label)
    ax.legend(loc="lower left", bbox_to_anchor=(.002, .012), frameon=False, fontsize=10,
              labelcolor="#1e3648", borderaxespad=0)
    ax.set_xlabel("Optimizer steps", fontsize=11, color="#20364a", labelpad=8)
    fig.text(.046, .026, "Both axes use log scales. Lines show three-seed means. Shading spans the seeds. Step 0 is in the CSV.",
             fontsize=9, color="#546679")
    fig.savefig("results/curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
