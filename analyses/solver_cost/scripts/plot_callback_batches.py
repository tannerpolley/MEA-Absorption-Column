"""Plot matched timing spread and fresh-seed stage costs from retained rows."""
import csv
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark import read



def plot(out, output):
    rows = [row for row in csv.DictReader((out / "measurements.csv").open()) if row["replay_pass"] == "True"]
    matched = read(out / "summary.json")["matched_timing"]
    fresh = defaultdict(dict)
    for row in rows:
        if row["stage"].startswith("fresh-"):
            fresh[row["case"]][row["film"]] = row

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": "white"})
    fig = plt.figure(figsize=(7.6, 5.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.75])
    axes = [fig.add_subplot(grid[0, col]) for col in range(2)]
    ax_workflow = fig.add_subplot(grid[1, :])
    palette = {"matched-before": "#D55E00", "matched-after": "#0072B2"}
    labels = ["Baseline", "Batched"]
    timing_max = max(stats[field]["range"][1] for stats in matched.values() for field in ("wall_s", "cpu_s"))
    for ax, field, axis_label in zip(axes, ("wall_s", "cpu_s"), ("Wall time (s)", "CPU time (s)"), strict=True):
        for index, (stage, marker) in enumerate(zip(palette, ("s", "o"), strict=True)):
            center = matched[stage][field]["median"]
            lo, hi = matched[stage][field]["range"]
            ax.errorbar(center, index, xerr=[[center - lo], [hi - center]],
                        marker=marker, color=palette[stage], capsize=4)
        ax.set_yticks(range(2), labels)
        ax.set_xlabel(axis_label)
        ax.set_xlim(0, 1.08 * timing_max)
        ax.set_ylim(1.6, -0.6)
        ax.grid(axis="x", alpha=0.25)
    fig.text(0.5, 0.985, "Matched 3C at 33 nodes · median and observed range",
             ha="center", va="top", fontsize=11, weight="bold")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.94))
    cases = sorted(case for case, stages in fresh.items() if {"seed", "species"} <= stages.keys())
    seed_times = [float(fresh[case]["seed"]["wall_s"]) for case in cases]
    species_times = [float(fresh[case]["species"]["wall_s"]) for case in cases]
    ax_workflow.barh(cases, seed_times, height=0.6, color="#0072B2", label="Reduced seed from feeds")
    ax_workflow.barh(cases, species_times, left=seed_times, height=0.6, color="#D55E00", label="Species-film solve")
    ax_workflow.set_yticks(range(len(cases)), [f"{case} · {fresh[case]['species']['nodes']} nodes" for case in cases])
    ax_workflow.invert_yaxis()
    ax_workflow.set_xlabel("Two-stage wall time (s)")
    ax_workflow.grid(axis="x", alpha=0.25)
    ax_workflow.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    for ax in (*axes, ax_workflow):
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
    fig.savefig(output, dpi=180)


if __name__ == "__main__":
    plot(Path(sys.argv[1]), Path(sys.argv[2]))
