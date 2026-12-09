"""Render study figures from the retained campaign CSV files."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "analyses/stripper_flowsheet/results/runs/issue120_closed_loop"
OUTPUT = ROOT / ".pse-runs/stripper_flowsheet/issue120_closed_loop"
STYLES = {"P0": ("#0072B2", "o", "-", "P0 (Fit A)"),
          "PAS-prime": ("#D55E00", "s", "--", "PAS′")}


def read(name):
    with (RUN / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def save(fig, name, output):
    for extension in ("pdf", "png"):
        fig.savefig(output / f"{name}.{extension}", dpi=260, facecolor="white")
    plt.close(fig)


def grid(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="0.89", linewidth=.6)
    axis.set_axisbelow(True)


def sweep(output):
    optima = read("optima_summary")
    fig, axes = plt.subplots(3, 2, figsize=(9.2, 8.2), layout="constrained", sharex="col", sharey="row")
    terms = (("q_sensible_gj_t", "^", "Sensible"), ("q_desorption_gj_t", "s", "CO₂ desorption"),
             ("q_water_vaporization_gj_t", "o", "Water vaporization"))
    for column, p in enumerate((150, 175)):
        rows = read(f"closed_loop_sweep_{p}kPa")
        duty, temperature, breakdown = axes[:, column]
        duty.set_title(f"{p} kPa reboiler pressure", loc="left", fontweight="bold")
        for model, (color, marker, line, label) in STYLES.items():
            r = sorted((r for r in rows if r["model"] == model), key=lambda r: float(r["loading"]))
            alpha = [float(v["loading"]) for v in r]
            y = [float(v["q_reb_gj_per_t"]) if v["accepted"] == "True" else np.nan for v in r]
            duty.plot(alpha, y, line, color=color, marker=marker, label=label)
            margin = [float(v["plant_temperature_margin_k"]) if v["accepted"] == "True" else np.nan for v in r]
            temperature.plot(alpha, margin, line, color=color, marker=marker)
            for key, symbol, _ in terms:
                values = [float(v[key]) if v["accepted"] == "True" and v.get(key) else np.nan for v in r]
                breakdown.plot(alpha, values, line, color=color, marker=symbol, markersize=4.)
            failed = [x for x, v in zip(alpha, r, strict=True) if v["accepted"] != "True"]
            if failed:
                duty.scatter(failed, [.04] * len(failed), color=color, marker="x",
                             transform=duty.get_xaxis_transform(),
                             label="Unaccepted sweep point" if model == "P0" else None)
            for optimum in optima:
                if (optimum["model"] == model and float(optimum["pressure"]) == p * 1e3
                        and optimum["optimum_method"] == "direct EO" and optimum["accepted"] == "True"):
                    x, yopt = float(optimum["loading_lean"]), float(optimum["q_reb_gj_per_t"])
                    duty.scatter(x, yopt, marker="*", color=color, edgecolor="white", linewidth=.7, s=190, zorder=5)
                    temperature.scatter(x, float(optimum["plant_temperature_margin_k"]), marker="*",
                                        color=color, edgecolor="white", linewidth=.7, s=145, zorder=5)
        temperature.axhline(0., color=".28", linewidth=.8)
        breakdown.set_xlabel("Lean loading (mol CO₂/mol MEA)")
        for axis in (duty, temperature, breakdown):
            grid(axis)
    axes[0, 0].set_ylabel("Reboiler duty (GJ/t CO₂)")
    axes[1, 0].set_ylabel("Margin below 393.15 K (K)")
    axes[2, 0].set_ylabel("Reboiler duty terms (GJ/t CO₂)")
    axes[0, 0].plot([], [], marker="*", color="0.28", linestyle="none", label="Direct EO solution")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="best")
    for _, symbol, label in terms:
        axes[2, 0].plot([], [], marker=symbol, color="0.28", linestyle="none", label=label)
    axes[2, 0].legend(frameon=False, fontsize=8, loc="best")
    save(fig, "closed_loop_lean_loading_optimum", output)


def profiles(output):
    rows = read("stripper_profiles")
    optima = {(float(r["pressure"]), r["model"]): r["label"] for r in read("optima_summary")
              if r["optimum_method"] == "direct EO" and r["accepted"] == "True"}
    fig, axes = plt.subplots(3, 3, figsize=(12.2, 7.1), layout="constrained", sharex="col", sharey="row")
    titles = ((150e3, "150 kPa direct EO"), (175e3, "175 kPa direct EO"), ("3C_standalone", "NCCC Case 3C"))
    plotted = False
    for column, (tag, title) in enumerate(titles):
        axes[0, column].set_title(title, loc="left", fontweight="bold")
        for model, (color, _, line, label) in STYLES.items():
            selected = optima.get((tag, model)) if isinstance(tag, float) else tag
            r = [v for v in rows if v["model"] == model and v["label"] == selected]
            if not r:
                continue
            z = [float(v["z_m"]) for v in r]
            plotted = True
            axes[0, column].plot(z, [float(v["t_liquid_k"]) for v in r], line, color=color, label=label, lw=1.9)
            axes[0, column].plot(z, [float(v["t_vapor_k"]) for v in r], line, color=color, alpha=.5,
                                 marker="+", markersize=3, lw=.8)
            for i, key in enumerate(("loading", "y_co2"), start=1):
                axes[i, column].plot(z, [float(v[key]) for v in r], line, color=color, lw=1.9)
        axes[2, column].set_xlabel("Height above reboiler (m)")
        for axis in axes[:, column]:
            grid(axis)
    if not plotted:
        plt.close(fig)
        return
    axes[0, 0].set_ylabel("Temperature (K)")
    axes[1, 0].set_ylabel("Liquid loading (mol/mol)")
    axes[2, 0].set_ylabel("Vapor CO₂ mole fraction")
    a = next(axis for axis in axes[0] if axis.lines)
    a.plot([], [], color="0.4", marker="+", lw=.8, label="Vapor")
    a.legend(frameon=False, fontsize=8)
    save(fig, "stripper_profiles_p0_vs_pas_prime", output)


def parity(output):
    rows = [r for r in read("nccc_benchmark") if r["kind"] == "standalone" and r["duty_driven"] == "False"
            and r["stripper_film"] == "enhancement_reference" and r["accepted"] == "True"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4), layout="constrained")
    coordinates = (("measured_duty_kw", "duty_kw", "Reboiler duty (kW)"),
                   ("measured_outlet_k", "reboiler_temperature_k", "Temperature (K)"))
    for axis, (x, y, label) in zip(axes[:2], coordinates, strict=True):
        pooled = []
        for basis, filled in (("raw_rich_measurement", True), ("gas_reconciled", False)):
            for model, (color, marker, _, name) in STYLES.items():
                data = [r for r in rows if r["model"] == model and r["feed_basis"] == basis]
                u, v = [[float(r[key]) for r in data] for key in (x, y)]
                pooled += u + v
                axis.scatter(u, v, facecolors=color if filled else "none", edgecolors=color,
                             marker=marker, s=32 if filled else 66,
                             label=name if filled else None, zorder=3)
                if filled:
                    for a, b, row in zip(u, v, data, strict=True):
                        offset = (4, 4) if model == "P0" else (4, -9)
                        axis.annotate(row["case"], (a, b), xytext=offset, textcoords="offset points", fontsize=8)
        if pooled:
            extent = [min(pooled), max(pooled)]
            axis.plot(extent, extent, color="0.6", linewidth=.75, zorder=1)
        quantity = label[0].lower() + label[1:]
        axis.set(xlabel=f"Measured {quantity}", ylabel=f"Predicted {quantity}")
        grid(axis)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].scatter([], [], marker="o", color=".25", label="Raw rich measurements")
    axes[1].scatter([], [], marker="o", facecolors="none", edgecolors=".25", label="Gas-reconciled feed")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")

    normalization = axes[2]
    cases = ("3C", "5C")
    for basis, offset, marker, label in (("solvent_inferred", -.12, "o", "Solvent-inferred CO₂"),
                                          ("gas_side", .12, "D", "Gas-side CO₂")):
        for index, case in enumerate(cases):
            row = next(r for r in rows if r["case"] == case)
            duty = float(row[f"{basis}_normalized_reported_q_reb_gj_per_t"])
            normalization.scatter(index + offset, duty, color=".25", marker=marker,
                                  label=label if index == 0 else None)
            normalization.annotate(f"{duty:.2f}", (index + offset, duty), xytext=(0, 7),
                                   textcoords="offset points", ha="center", fontsize=8)
    normalization.set(xticks=range(len(cases)), xticklabels=cases, xlim=(-.45, 1.45),
                      title="Reported heat on two capture bases",
                      ylabel="Specific reboiler duty (GJ/t CO₂)")
    normalization.margins(y=.18)
    normalization.legend(frameon=False, fontsize=8, loc="upper left")
    grid(normalization)
    save(fig, "nccc_stripper_parity", output)


def sensitivity(output):
    rows = read("verification_spot_checks")
    points = [r for r in rows if r["kind"] == "sensitivity" and r["accepted"] == "True"]
    checks = [r for r in rows if r["kind"] == "verification" and r["accepted"] == "True"]
    if not (points or checks):
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), layout="constrained")
    optima = read("optima_summary")
    for model, (color, marker, line, name) in STYLES.items():
        base = [r for r in optima if r["model"] == model and r["optimum_method"] == "direct EO"
                and r["accepted"] == "True"]
        by_pressure = {float(r["pressure"]): r for r in base}
        r = sorted([r for r in points if r["model"] == model] + [r for r in base if float(r["pressure"]) == 150e3],
                   key=lambda r: float(r["approach"]))
        axes[0].plot([float(v["approach"]) for v in r], [float(v["q_reb_gj_per_t"]) for v in r],
                     line, marker=marker, color=color, label=name)
        for v in checks:
            if v["model"] != model or float(v["pressure"]) not in by_pressure:
                continue
            p = float(v["pressure"])
            if abs(float(v["loading_lean"]) - float(by_pressure[p]["loading_lean"])) > 1e-6:
                continue
            offset = (-.25 if "mesh" in v["label"] else .25) + (-.55 if model == "P0" else .55)
            axes[1].scatter(p / 1e3 + offset, float(v["q_reb_gj_per_t"]) - float(by_pressure[p]["q_reb_gj_per_t"]),
                            color=color, marker=marker, facecolors="none" if "mesh" in v["label"] else color)
    axes[0].set(xlabel="Hot-end approach (K)", ylabel="Reboiler duty (GJ/t CO₂)")
    axes[1].set(xlabel="Reboiler pressure (kPa)", ylabel="Duty change from reference (GJ/t CO₂)", xticks=[150, 175])
    axes[1].axhline(0, color="0.6", lw=.8)
    axes[1].scatter([], [], marker="o", facecolors="none", edgecolors="0.28", label="33-node mesh")
    axes[1].scatter([], [], marker="o", color="0.28", label="Paired alternate films")
    axes[1].legend(frameon=False, fontsize=8, loc="center right")
    for axis in axes:
        grid(axis)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "hx_and_closure_sensitivity", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    sweep(output)
    profiles(output)
    parity(output)
    sensitivity(output)
