"""Render comparison figures using only retained study tables."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize import ARMS, INTERCOOLED, ONE_BED, RUN, csv_rows

COLORS = ("#0072B2", "#D55E00", "#009E73")
MARKERS = ("o", "s", "^")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(RUN / f"{name}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


def dugas():
    rows = csv_rows(RUN / "dugas_predictions.csv")
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    for index, ax in enumerate(axes.flat):
        data = [r for r in rows if int(r["group"]) == index and r["arm"] == ARMS[0]]
        holdout = index in (3, 7)
        ax.set_title(f'{float(data[0]["T_C"]):.0f} °C  ·  α {data[0]["loading"]}' + ("  (holdout)" if holdout else ""),
                     fontsize=10, fontweight="bold" if holdout else "normal")
        ax.axhline(0, color="0.82", lw=.8)
        for arm, marker, color in ((ARMS[0], "o", COLORS[0]), (ARMS[2], "^", COLORS[2])):
            predicted = [r for r in rows if int(r["group"]) == index and r["arm"] == arm]
            ax.scatter([float(r["inlet_wet_Pa"]) / 1000 for r in predicted],
                       [float(r["predicted_flux_mol_m2_s"]) * 1000 for r in predicted],
                       label=arm, s=24, color=color, marker=marker, facecolors="none")
        ax.scatter([float(r["inlet_wet_Pa"]) / 1000 for r in data],
                   [float(r["flux_mol_m2_s"]) * 1000 for r in data],
                   label="Dugas observations", color="0.15", marker="x", s=20)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Wet inlet CO₂ partial pressure (kPa)")
    fig.supylabel("CO₂ flux (mmol m⁻² s⁻¹)")
    save(fig, "dugas_comparison")


def joined_column_plot(cases):
    intercooled = cases == INTERCOOLED
    rows = csv_rows(RUN / "summary.csv")
    taps = csv_rows(RUN / "temperature_taps.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    index = np.arange(len(cases))
    data = {(r["case"], r["arm"]): r for r in rows if r["case"] in cases}
    baseline = [float(data[case, ARMS[0]]["observed_capture_pct"]) for case in cases]
    left.scatter(index, baseline, marker="x", color="0.13", label="NCCC observations", zorder=4)
    for k, (arm, color, marker) in enumerate(zip(ARMS, COLORS, MARKERS, strict=True)):
        r = [data[case, arm] for case in cases]
        eligible = np.array([v["numerical_acceptance"] == v["physical_acceptance"] == "accepted" for v in r])
        offsets = index + (k - 1) * .14
        left.scatter(offsets[eligible], [float(v["capture_pct"]) for v, ok in zip(r, eligible, strict=True) if ok],
                     color=color, marker=marker, label=arm, zorder=3)
        for x, ok in zip(offsets, eligible, strict=True):
            if not ok:
                left.scatter(x, .035, color=color, marker="x", transform=left.get_xaxis_transform())
        if intercooled:
            predictions = [tap for tap in taps if tap["case"] == "3A" and tap["arm"] == arm]
            right.scatter([100 * (1 - float(t["z_over_H"])) for t in predictions],
                          [float(t["liquid_K"]) - 273.15 for t in predictions], color=color,
                          marker=marker, facecolors="none", s=25, label=arm)
        else:
            for phase, filled in (("liquid", True), ("gas", False)):
                right.scatter(offsets[eligible], [float(v[f"{phase}_tap_rmse_K"]) for v, ok in
                              zip(r, eligible, strict=True) if ok], edgecolors=color,
                              facecolors=color if filled else "none", marker=marker, s=29)
    left.set_ylabel("Capture (%)")
    left.set_xticks(index, cases)
    left.legend(frameon=False, fontsize=8)
    if intercooled:
        measured = [t for t in taps if t["case"] == "3A" and t["arm"] == ARMS[0]]
        observed = right.scatter(
            [100 * (1 - float(t["z_over_H"])) for t in measured],
            [float(t["measured_K"]) - 273.15 for t in measured],
            color="0.13", marker="x", s=25, label="Observed packing taps (phase unspecified)",
        )
        right.set_xlabel("Case 3A tap depth below top (%)")
        right.set_ylabel("Temperature (°C)")
        right.legend(handles=[observed], loc="upper right", frameon=False, fontsize=8)
    else:
        right.set_xticks(index, cases)
        right.set_ylabel("Temperature tap RMSE (K)")
        right.plot([], [], "o", color="0.25", ms=4, label="Liquid")
        right.plot([], [], "o", markerfacecolor="none", color="0.25", ms=4, label="Gas")
        right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.grid(axis="y", color="0.9")
        ax.set_axisbelow(True)
    save(fig, "nccc_intercooled" if intercooled else "nccc_one_bed")


def stripper():
    rows = csv_rows(RUN / "stripper/summary.csv")
    cases = ("3C", "6C", "K6", "K9", "3A")
    models = ("P0 (Fit A)", "PAS′", "Zhang eNRTL")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True, layout="constrained")
    for ax, pressure in zip(axes, (150000., 180000., 200000.), strict=True):
        ax.set_title(f"{pressure / 1e5:.1f} bar")
        for j, (model, color, marker) in enumerate(zip(models, COLORS, MARKERS, strict=True)):
            data = {r["case"]: r for r in rows if r["model"] == model and float(r["pressure_pa"]) == pressure
                    and r["vapor_basis"] == "rich_bubble" and float(r["hx_approach_k"]) == 10.}
            for i, case in enumerate(cases):
                r = data[case]
                supported = r["both_ends_have_bubbles_in_bracket"] == "True"
                offset = i + (j - 1) * .18
                if r["q_total_gj_t"]:
                    ax.scatter(offset, float(r["q_total_gj_t"]), marker=marker, edgecolors=color,
                               facecolors=color if supported else "none", s=35)
                else:
                    ax.scatter(offset, .035, color=color, marker="x", transform=ax.get_xaxis_transform())
            ax.scatter([], [], marker=marker, color=color, label=model)
        ax.set_xticks(range(len(cases)), cases)
        ax.grid(axis="y", color="0.9")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Reboiler duty screen (GJ/t CO₂)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[-1].scatter([], [], marker="o", facecolors="none", edgecolors="0.25",
                     label="Lean bubble above ceiling")
    axes[-1].legend(handles=axes[-1].get_legend_handles_labels()[0][-1:], frameon=False, fontsize=8)
    save(fig, "reboiler_duty")


def heats():
    rows = csv_rows(RUN / "inputs/calorimetry_393K.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), sharey=True, layout="constrained")
    for source, ax in zip(("Vinjarapu2024", "Kim2014"), axes, strict=True):
        ax.set_title("Vinjarapu et al. (2024)" if source.startswith("Vinjarapu") else "Kim et al. (2014)")
        for arm, label, color, marker in (("P0", "P0 (Fit A)", COLORS[0], "o"), ("PAS-prime", "PAS′", COLORS[1], "s")):
            data = [r for r in rows if r["source"] == source and r["arm"] == arm]
            x = [float(r["loading"]) for r in data]
            ax.scatter(x, [float(r["predicted"]) for r in data], marker=marker, facecolors="none",
                       edgecolors=color, label=label)
            if arm == "P0":
                ax.scatter(x, [float(r["observed"]) for r in data], marker="x", color="0.15", label="Calorimetry")
        ax.set_xlabel("Upper loading of calorimetric interval (mol/mol)")
    axes[0].set_ylabel("Absorption enthalpy magnitude (kJ/mol CO₂)")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "absorption_enthalpy_393K")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-columns", action="store_true")
    args = parser.parse_args()
    dugas()
    stripper()
    heats()
    if not args.skip_columns:
        joined_column_plot(ONE_BED)
        joined_column_plot(INTERCOOLED)
