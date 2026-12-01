"""Plot the median and observed range of matched column wall times."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark import read

SERIES = (
    ("species", "Species-resolved film", "o", "#0072B2", -0.14),
    ("reduced", "Reduced film replay", "s", "#D55E00", 0.14),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = read(args.run_dir / "summary.json")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.transparent": True})
    fig, ax = plt.subplots(figsize=(6.3, 2.65), layout="constrained")
    for film, label, marker, color, offset in SERIES:
        for i, pair in enumerate(summary):
            group = pair.get(film)
            if group is None:
                continue
            wall = group["wall_s"]
            center = wall["median"]
            ax.errorbar(center, i + offset, xerr=[[center - wall["min"]], [wall["max"] - center]],
                        fmt=marker, color=color, capsize=3, label=label if i == 0 else None)
    ax.set_yticks(range(len(summary)), [f"{row['case']} · {row['nodes']} nodes" for row in summary])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Column solve wall time (s)")
    ax.grid(axis="x", alpha=0.24)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
