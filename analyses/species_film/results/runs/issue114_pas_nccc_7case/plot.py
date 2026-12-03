"""Plot the matched-mesh capture and temperature errors from summary.csv."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run import CASES, RUN, nodes_for
from summarize import csv_rows

ARMS = {
    "fit_a": ("Fit A · 0.5902×", "#0072B2", "o"),
    "pas_refit": ("Provisional PAS · 0.6430×", "#D55E00", "s"),
    "pas_fixed": ("Provisional PAS · 0.5902×", "#009E73", "^"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN)
    output = parser.parse_args().output
    rows = [r for r in csv_rows(output / "summary.csv")
            if r["arm"] in ARMS and int(r["axial_nodes"]) == nodes_for(r["case"])
            and r["numerical_acceptance"] == r["physical_acceptance"] == "accepted"]
    if not rows:
        raise SystemExit("No accepted species-film predictions to plot")

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.1, 5.9), layout="constrained")
    panels = (("capture_error_pp", "Capture error (pp)"),
              ("liquid_tap_rmse_K", "Liquid tap RMSE (K)"),
              ("gas_tap_rmse_K", "Gas tap RMSE (K)"))
    for axis, (quantity, label) in zip(axes, panels, strict=True):
        for offset, (arm, (name, color, marker)) in zip(np.linspace(-0.20, 0.20, 3), ARMS.items(), strict=True):
            points = {row["case"]: float(row[quantity]) for row in rows if row["arm"] == arm}
            axis.plot([CASES.index(case) + offset for case in points], list(points.values()),
                      linestyle="none", marker=marker, markerfacecolor="none", markeredgewidth=1.5,
                      markersize=6.5, color=color, label=name)
        axis.set_ylabel(label)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.22)
    axes[0].axhline(0, color="0.4", linewidth=0.8)
    axes[-1].set(xticks=range(len(CASES)), xticklabels=CASES, xlabel="NCCC case")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False, fontsize=9.3)
    fig.savefig(output / "comparison.png", dpi=200)


if __name__ == "__main__":
    main()
