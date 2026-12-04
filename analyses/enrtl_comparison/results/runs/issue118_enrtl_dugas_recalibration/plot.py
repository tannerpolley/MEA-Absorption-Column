"""Render the Dugas and NCCC comparisons using only retained predictions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
COLORS = {"fit_a": "#53565B", "zhang": "#086A8D", "local6": "#A3441C"}
NAMES = {"fit_a": "Fit A", "zhang": "Zhang", "local6": "Local6"}
MARKERS = {"fit_a": "s", "zhang": "o", "local6": "D"}
NOTE = "Local6 freezes selected activity derivatives (Gibbs–Duhem residual up to 0.10)."


def dugas():
    data = pd.read_csv(OUT / "dugas_predictions.csv")
    data = data[(data.evaluation != "frozen_no_gondal") & data.all_solves_accepted]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.5), layout="constrained")
    for i, ax in enumerate(axes.flat):
        group = data[data.group == i].sort_values("inlet_wet_Pa")
        observed = group[group.model == "fit_a"]
        x = observed.inlet_wet_Pa / 1000
        ax.scatter(x, observed.flux_mol_m2_s * 1000, marker="+", color="black", s=50, label="Dugas")
        for model, g in group.groupby("model", sort=False):
            ax.scatter(g.inlet_wet_Pa / 1000, g.predicted_flux_mol_m2_s * 1000, facecolors="none",
                       edgecolors=COLORS[model], marker=MARKERS[model], s=34, label=NAMES[model])
        row = observed.iloc[0]
        ax.set_title(f"{row.T_C:.0f} °C  ·  α = {row.loading:.3f}" + ("  ·  holdout" if i in (3, 7) else ""),
                     fontsize=10)
        ax.axhline(0, color=".78", lw=.8, zorder=0)
    axes[0, 0].legend(ncols=2, fontsize=8, loc="lower right")
    fig.suptitle("Dugas wetted-wall flux with model-specific rate calibration")
    fig.supxlabel("Inlet wet CO₂ partial pressure (kPa)\n" + NOTE)
    fig.supylabel("CO₂ flux (mmol m⁻² s⁻¹)")
    fig.savefig(OUT / "dugas_comparison.png", dpi=180)
    plt.close(fig)


def nccc():
    cases = pd.read_csv(OUT / "cases.csv")
    keys = ["case", "model", "arm", "nodes", "cells", "rate", "gondal"]
    taps = pd.read_csv(OUT / "taps.csv").merge(
        cases[[*keys, "accepted"]], on=keys, validate="many_to_one")
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True, layout="constrained")
    keys = [("fit_a", "reference"), ("zhang", "fixed"), ("zhang", "recalibrated"),
            ("local6", "fixed"), ("local6", "recalibrated")]
    for ax, values, title, unit in zip(
        axes, (cases, taps, taps), ("Capture", "Liquid temperature", "Vapor temperature"),
        ("Error (pp)", "Tap error (K)", "Tap error (K)"), strict=True,
    ):
        main = values[values.gondal & (values.cells == 96) & values.arm.isin(("reference", "fixed", "recalibrated"))
                      & (values.nodes == np.where(values.case.isin(["6C", "7C"]), 65, 33)) & values.accepted]
        for offset, (model, arm) in zip(np.linspace(-.30, .30, 5), keys, strict=True):
            rows = main[(main.model == model) & (main.arm == arm)]
            col = {"Capture": "error_pp", "Liquid temperature": "liquid_error_K",
                   "Vapor temperature": "vapor_error_K"}[title]
            color = COLORS[model]
            face = "none" if arm == "fixed" else color
            label = NAMES[model] if arm == "reference" else f"{NAMES[model]} · {arm}"
            ax.scatter(rows.case.str[0].astype(int) + offset, rows[col], marker=MARKERS[model],
                       edgecolors=color, facecolors=face, s=34, label=label)
        ax.axhline(0, color=".35", lw=.8)
        ax.axvline(6.5, color=".75", lw=.8, linestyle="--")
        ax.set(title=title, ylabel=unit, xlim=(.5, 7.5))
    axes[0].legend(ncols=3, loc="upper left", fontsize=8)
    axes[-1].set_xticks(range(1, 8), [f"{i}C" for i in range(1, 8)])
    fig.suptitle("NCCC predictions on the matched one-bed basis")
    fig.supxlabel("Case 7C is open in #105. Temperature panels show each measured tap.\n" + NOTE)
    fig.savefig(OUT / "nccc_capture_temperature.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    dugas()
    nccc()
