"""Render figures from the retained ledgers."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from run import CASES, HERE as OUTPUT, MODELS, RETAINED as RUN, read_csv

MODEL_COLORS = {"Fit A": "#254c72", "PAS": "#b45520", "Zhang": "#267b64"}
MARKERS = {"Fit A": "o", "PAS": "s", "Zhang": "^"}
COMPONENTS = {
    "q_sens_gj_t": ("Rich solvent heating", "#8fa9be", ""),
    "q_des_gj_t": ("CO₂ desorption", "#264769", ""),
    "q_vap_gj_t": ("Water vaporization", "#e6a664", "///"),
}
UNIT = "GJ per tonne CO₂"


def baseline(rows):
    return [row for row in rows if row["vapor_basis"] == "rich_bubble" and
            row["hx_approach_k"] == "10.0" and row["status"] == "pressure_closed"]


def save(fig, stem, output):
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def breakdown(output):
    rows = baseline(read_csv(RUN / "summary.csv"))
    by_key = {(row["case"], row["model"], float(row["pressure_pa"])): row for row in rows}
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.4), sharey=True)
    for ax, pressure in zip(axes, (180_000., 200_000.), strict=True):
        for i, case in enumerate(CASES):
            for j, (model, label) in enumerate(zip(MODELS, ("A", "P", "Z"), strict=True)):
                row = by_key[case, model, pressure]
                pos = i + (j - 1) * .24
                bottom = 0
                for key, (_, color, pattern) in COMPONENTS.items():
                    height = float(row[key])
                    ax.bar(pos, height, .215, bottom=bottom, color=color,
                           edgecolor="#22344a" if pattern else "white", linewidth=.55, hatch=pattern)
                    bottom += height
                ax.text(pos, bottom + .04, label, color=MODEL_COLORS[model],
                        ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_title(f"{pressure / 1e5:.1f} bar", loc="left", fontweight="bold")
        ax.set_xticks(range(len(CASES)), CASES)
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.set_ylim(0, max(float(row["q_total_gj_t"]) for row in rows) + .4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.24)
    axes[0].set_ylabel(f"Specific reboiler duty ({UNIT})")
    patches = [Patch(facecolor=c, edgecolor="#22344a" if h else "white", hatch=h, label=label)
               for label, c, h in COMPONENTS.values()]
    fig.legend(handles=patches, loc="upper center", ncols=3, bbox_to_anchor=(.5, .885))
    fig.text(.5, .045, "A  Fit A     P  provisional PAS     Z  Zhang eNRTL",
             ha="center", fontsize=9)
    fig.suptitle("Minimum-steam duty across measured NCCC loading swings", x=.075, y=.986, ha="left")
    fig.text(.075, .914, "393 K reboiler, 10 K exchanger approach, rich-side equilibrium vapor",
             ha="left", fontsize=9, color="#46596a")
    fig.subplots_adjust(top=.75, bottom=.14, wspace=.12, left=.075, right=.98)
    save(fig, "reboiler_duty_breakdown", output)


def lean_and_heat(output):
    sweep = baseline(read_csv(RUN / "lean_loading_sweep.csv"))
    heats = read_csv(RUN / "differential_heats.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.3, 4.7))
    for model, color in MODEL_COLORS.items():
        for pressure, pattern in ((180_000., "-"), (200_000., "--")):
            points = sorted((float(r["loading_lean"]), float(r["q_total_gj_t"])) for r in sweep
                            if r["model"] == model and float(r["pressure_pa"]) == pressure)
            left.plot(*zip(*points, strict=True), marker=MARKERS[model], color=color, linestyle=pattern)
        for loading, pattern in ((.25, "-"), (.48, "--")):
            points = sorted((float(r["temperature_k"]), float(r["heat_gj_t"])) for r in heats
                            if r["model"] == model and r["kind"] == "differential"
                            and float(r["pressure_pa"]) == 200_000. and float(r["loading"]) == loading)
            right.plot(*zip(*points, strict=True), marker=MARKERS[model], color=color, linestyle=pattern,
                       label={"PAS": "Provisional PAS", "Zhang": "Zhang eNRTL"}.get(model, model)
                       if loading == .25 else None)
    left.set_title("Lean-loading sweep", loc="left", fontweight="bold")
    left.set_xlabel("Lean loading (mol CO₂/mol MEA)")
    left.set_ylabel(f"Specific reboiler duty ({UNIT})")
    left.set_xticks([.15, .20, .25, .30])
    right.set_title("Differential heat of absorption", loc="left", fontweight="bold")
    right.set_xlabel("Temperature (K)")
    right.set_ylabel(f"Heat released ({UNIT})")
    right.set_xticks([313, 333, 353, 373, 383, 393])
    right.set_xlim(309, 398)
    kim = next(r for r in heats if r["model"] == "Fit A" and
               r["observation_id"] == "kim2007_t120_r1_0.271")
    kim_point = (float(kim["temperature_k"]), float(kim["observed_heat_gj_t"]))
    right.plot(*kim_point, marker="D", color="#222222", markersize=5)
    right.annotate("Kim–Svendsen, 0.228–0.271 interval", kim_point,
                   textcoords="offset points", xytext=(-8, 0), ha="right",
                   va="center", fontsize=8.5, color="#333333")
    for ax, labels in ((left, ("1.8 bar", "2.0 bar")),
                        (right, ("Loading 0.25", "Loading 0.48"))):
        phase_handles = [plt.Line2D([], [], color="#424a53", linestyle=style, label=label)
                         for style, label in zip(("-", "--"), labels, strict=True)]
        ax.legend(handles=phase_handles, loc="best", borderaxespad=.5)
        ax.grid(alpha=.26)
        ax.set_axisbelow(True)
    handles, labels = right.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=3, bbox_to_anchor=(.5, .885))
    fig.suptitle("Lean-loading sensitivity and temperature-dependent calorics", x=.075, y=.986, ha="left")
    fig.text(.075, .914, "30 wt% MEA, rich loading 0.48, 393 K reboiler, 10 K exchanger approach",
             ha="left", fontsize=9, color="#46596a")
    fig.subplots_adjust(top=.75, bottom=.15, wspace=.30, left=.08, right=.975)
    save(fig, "lean_loading_optimum", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False,
        "axes.spines.right": False, "figure.titlesize": 15, "figure.titleweight": "bold",
        "legend.frameon": False, "lines.linewidth": 1.65, "lines.markersize": 4.8,
        "pdf.fonttype": 42, "hatch.linewidth": .55,
    })
    breakdown(output)
    lean_and_heat(output)
