"""Plot capture, K6 bulk CO₂ driving force, and 3A liquid temperature."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from run import CASES, OUTPUT, STUDY
from summarize import ARMS, csv_rows

STYLES = {
    "fit_a_reduced": ("Fit A reduced", "#0072B2", "s", (0, (1.5, 1.5))),
    "fit_a_species": ("Fit A species 0.5902×", "#0072B2", "o", "-"),
    "pas_reduced": ("PAS reduced", "#A04000", "v", "-."),
    "pas_fixed": ("PAS species 0.5902×", "#A04000", "^", "--"),
    "pas_refit": ("PAS species 0.6430×", "#7E3B81", "D", ":"),
}


def plot(root, output):
    summary = [row for row in csv_rows(root / "summary.csv")
               if row["checks_pass"] == "True" and row["nodes_per_bed"] == "17"]
    axial = csv_rows(root / "driving_force.csv")
    taps = [row for row in csv_rows(root / "3A_taps.csv") if row["arm"] == "fit_a_reduced"]
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    fig = plt.figure(figsize=(7.2, 6.1), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=(0.38, 2.5, 2))
    legend_ax = fig.add_subplot(gs[0, :])
    capture, force, temp = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, :])
    x = {case: i for i, case in enumerate(CASES)}
    handles = [Line2D([], [], color="black", marker="x", ls="none", label="Measured")]
    obs = {row["case"]: row for row in summary if row["arm"] == "fit_a_reduced"}
    for case, i in x.items():
        row = obs[case]
        capture.errorbar(i, float(row["measured_capture_pct"]), yerr=float(row["capture_std_pp"]) if row["capture_std_pp"] else None,
                         marker="x", color="black", ls="none", capsize=2.5, zorder=5)
    for arm, offset in zip(ARMS, (-0.27, -0.14, 0.12, 0.24, 0.36), strict=True):
        label, color, marker, ls = STYLES[arm]
        rows = [row for row in summary if row["arm"] == arm]
        if not rows:
            continue
        handles.append(Line2D([], [], color=color, marker=marker, ls=ls, label=label,
                              markerfacecolor="white", markersize=4.2, lw=1.4))
        capture.plot([x[row["case"]] + offset for row in rows], [float(row["capture_pct"]) for row in rows],
                     color=color, marker=marker, ls="none", markerfacecolor="white", markersize=5)
        for ax, case, key, scale, shift in (
            (force, "K6", "gas_minus_bulk_Pa", 0.001, 0.),
            (temp, "3A", "liquid_temperature_K", 1., -273.15),
        ):
            for bed in (1, 2, 3):
                nodes = [row for row in axial if row["arm"] == arm and row["case"] == case
                         and int(row["bed_from_bottom"]) == bed]
                ax.plot([float(row["z_m"]) for row in nodes], [scale*float(row[key])+shift for row in nodes],
                        color=color, ls=ls, lw=1.5)
    temp.scatter([float(row["z_m"]) for row in taps], [float(row["measured_K"])-273.15 for row in taps],
                 color="black", marker="x", s=21, zorder=5, linewidths=1.05)
    for ax in (force, temp):
        for z in (6, 12):
            ax.axvline(z, color="0.76", linewidth=0.8, zorder=0)
        ax.set(xlabel="Height above bottom (m)", xlim=(-0.25, 18.25), xticks=np.arange(0, 19, 3))
    force.axhline(0, color="0.45", linewidth=0.8, zorder=0)
    capture.set(title="(a) Intercooled capture", ylabel="CO₂ capture (%)",
                xticks=list(x.values()), xticklabels=["K6", "K6\ncorrected", "K9", "3A"], xlim=(-0.45, 3.57))
    force.set(title="(b) K6 driving force", ylabel="Gas − bulk-liquid CO₂ fugacity (kPa)")
    temp.set(title="(c) 3A liquid temperature and measured taps", ylabel="Temperature (°C)")
    legend_ax.set_axis_off()
    legend_ax.legend(handles=handles, loc="center", ncols=3, handlelength=2.7, columnspacing=1.5)
    fig.savefig(output / "profiles.png", dpi=350)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    source = args.input or (args.output if (args.output / "summary.csv").is_file() else STUDY)
    args.output.mkdir(parents=True, exist_ok=True)
    plot(source, args.output)
