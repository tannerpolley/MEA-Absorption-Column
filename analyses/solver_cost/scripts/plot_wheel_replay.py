"""Plot species-solve wall and CPU times from the paired wheel replay."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(pairs, destination):
    with pairs.open() as handle:
        rows = list(csv.DictReader(handle))
    if not any(row.get("parity_pass") == "True" for row in rows):
        raise SystemExit("No accepted wheel pairs to plot")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("NCCC species-film solve cost · one observation per wheel and case", fontsize=11)
    for ax, field, label in zip(axes, ("wall_s", "cpu_s"), ("Wall time (s)", "CPU time (s)"), strict=True):
        for wheel, marker, color, name in (("baseline", "s", "#D55E00", "10b6a052 · scalar"),
                                            ("candidate", "o", "#0072B2", "38fba6d4 · batched")):
            accepted = [(index, float(row[f"{wheel}_{field}"])) for index, row in enumerate(rows)
                        if row.get("parity_pass") == "True"]
            positions, times = zip(*accepted)
            ax.scatter(times, positions, label=name, marker=marker, color=color, s=35, alpha=0.92)
        ax.set(xlabel=label, xlim=(0, None), axisbelow=True)
        ax.set_yticks(range(len(rows)), [row["case"] for row in rows])
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncol=2)
    fig.savefig(destination, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(args.pairs, args.destination)
