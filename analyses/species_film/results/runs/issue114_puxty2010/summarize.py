"""Summarize and plot the retained Puxty Table 2 comparison."""

from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER

import csv
from collections import defaultdict
import gzip
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

from puxty_wwc import ARMS, FILM_TRACE_LOADINGS, RUN, csv_out, fit_sweep, gas_sweep, observations


def load_predictions():
    for model, rates in ARMS.items():
        for rate in rates:
            path = RUN / "predictions" / f"kg_{model}_{rate:g}_24_11_reactor.csv"
            with path.open(newline="") as source:
                yield from csv.DictReader(source)


def scores(rows, observed):
    groups = defaultdict(list)
    for row in rows:
        source = observed[row["row_id"]]
        arm = row["model"], float(row["multiplier"])
        for group in ("all", f'{source["temperature_K"]:g} K',
                      f'loading {source["loading_mol_mol"]:g}'):
            groups[arm + (group,)].append(row)

    for (model, multiplier, group), values in groups.items():
        ready = [r for r in values if r["status"] == "accepted"]
        error = np.array([float(r["predicted_kg_mmol_m2_s_kPa"])
                          - observed[r["row_id"]]["kg_overall_mmol_m2_s_kPa"] for r in ready])
        source_kg = np.array([observed[r["row_id"]]["kg_overall_mmol_m2_s_kPa"] for r in ready])
        terminals = sum(int(r.get("terminal_attempted") or 0) for r in values)
        accepted = sum(int(r.get("terminal_accepted") or 0) for r in values)
        result = dict(model=model, multiplier=multiplier, group=group, published_rows=len(values),
                      rows_scored=len(ready), terminal_solves=terminals, terminal_accepted=accepted)
        if ready:
            result.update(mard_pct=100 * np.mean(abs(error) / source_kg),
                          rmse_mmol_m2_s_kPa=np.sqrt(np.mean(error**2)),
                          signed_bias_mmol_m2_s_kPa=np.mean(error))
        yield result


def sensitivity(rows, observed):
    directory = RUN / "predictions"
    keys = ("model", "multiplier", "row_id")
    baseline = {tuple(r[k] for k in keys): r for r in rows}
    for check, pattern in (("48 film cells", "kg_*_48_11_reactor.csv"),
                           ("48 film cells, 110 s retry", "mesh_retry/kg_*_48_11_reactor.csv"),
                           ("standard gas flow", "kg_*_24_11_standard.csv")):
        for path in sorted(directory.glob(pattern)):
            with path.open(newline="") as source:
                for row in csv.DictReader(source):
                    primary = baseline[tuple(row[k] for k in keys)]
                    yield checked_slope(check, primary, row, observed)

    for model, rates in ARMS.items():
        for rate in rates:
            path = directory / f"film_{model}_{rate:g}_24_11_reactor.jsonl"
            source = path.open() if path.exists() else gzip.open(path.with_suffix(".jsonl.gz"), "rt")
            with source:
                curves = defaultdict(list)
                for line in source:
                    row = json.loads(line)
                    obs = observed[row["row_id"]]
                    loading = obs["loading_mol_mol"] or FILM_TRACE_LOADINGS[-1]
                    if row.get("loading_used_mol_mol") == loading:
                        curves[row["row_id"]].append(row)
                for row_id, curve in curves.items():
                    primary = baseline[model, str(rate), row_id]
                    if primary["status"] != "accepted":
                        continue
                    ordered = sorted(curve, key=lambda r: r["representative_co2_pressure_Pa"])
                    coarse = ordered[::2]
                    pressure = [r["representative_co2_pressure_Pa"] for r in coarse]
                    flux = [r["flux_mol_m2_s"] for r in coarse]
                    sweep = list(gas_sweep(PchipInterpolator(pressure, flux), float(primary["gas_total_mol_s"])))
                    kg, _ = fit_sweep(sweep)
                    variant = dict(predicted_kg_mmol_m2_s_kPa=kg * 1e6, status="accepted")
                    yield checked_slope("4 kPa pressure spacing", primary, variant, observed)


def checked_slope(check, primary, variant, observed):
    row_id = primary["row_id"]
    result = dict(check=check, row_id=row_id, model=primary["model"], multiplier=primary["multiplier"],
                  primary_status=primary["status"], check_status=variant["status"],
                  observed_kg_mmol_m2_s_kPa=observed[row_id]["kg_overall_mmol_m2_s_kPa"],
                  primary_kg_mmol_m2_s_kPa=primary.get("predicted_kg_mmol_m2_s_kPa"),
                  check_kg_mmol_m2_s_kPa=variant.get("predicted_kg_mmol_m2_s_kPa"))
    if result["primary_kg_mmol_m2_s_kPa"] and result["check_kg_mmol_m2_s_kPa"]:
        difference = float(result["check_kg_mmol_m2_s_kPa"]) - float(result["primary_kg_mmol_m2_s_kPa"])
        result.update(delta_kg_mmol_m2_s_kPa=difference,
                      delta_pct_of_observed_kg=100 * difference / result["observed_kg_mmol_m2_s_kPa"])
    return result


def plot(rows, observed):
    styles = {
        ("fit_a", 1.): ("Fit A 1×", "#0072B2", "s", -.010),
        ("fit_a", FIT_A_FILM_RATE_MULTIPLIER): ("Fit A 0.5902×", "#0072B2", "v", -.005),
        ("pas", 1.): ("PAS 1×", "#D55E00", "D", .005),
        ("pas", .643): ("PAS 0.6430×", "#D55E00", "^", .010),
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.2), sharex=True, sharey=True)
    for ax, temperature in zip(axes, (313., 333.), strict=True):
        sources = [r for r in observed.values() if r["temperature_K"] == temperature]
        ax.errorbar([r["loading_mol_mol"] for r in sources],
                    [r["kg_overall_mmol_m2_s_kPa"] for r in sources],
                    yerr=[r["kg_sd_mmol_m2_s_kPa"] for r in sources],
                    fmt="ko", markersize=4, capsize=3, label="Puxty ± 1 SD", zorder=5)
        for (model, rate), (label, color, marker, offset) in styles.items():
            arm = [r for r in rows if r["model"] == model and float(r["multiplier"]) == rate
                   and observed[r["row_id"]]["temperature_K"] == temperature and r["status"] == "accepted"]
            ax.plot([observed[r["row_id"]]["loading_mol_mol"] + offset for r in arm],
                    [float(r["predicted_kg_mmol_m2_s_kPa"]) for r in arm],
                    linestyle="none", color=color, marker=marker, markersize=5,
                    markerfacecolor="none", label=label)
        ax.set(title=f"{temperature:g} K", xticks=[0, .1, .25, .4, .5], ylim=(0, 4.1), xlim=(-.028, .528))
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"Overall $K_G$ (mmol m$^{-2}$ s$^{-1}$ kPa$^{-1}$)")
    fig.supxlabel(r"CO$_2$ loading (mol/mol MEA)", y=.14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[-1:] + handles[:-1], labels[-1:] + labels[:-1],
               loc="lower center", ncols=5, frameon=False, fontsize=9)
    fig.subplots_adjust(bottom=.24, left=.11, right=.98, top=.92, wspace=.09)
    fig.savefig(RUN / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    rows = list(load_predictions())
    observed = {r["row_id"]: r for r in observations()}
    expected = {(model, rate, row) for model, rates in ARMS.items() for rate in rates for row in observed}
    identities = {(r["model"], float(r["multiplier"]), r["row_id"]) for r in rows}
    if len(rows) != len(expected) or identities != expected:
        raise ValueError("Expected one result for each Table 2 row and arm")
    csv_out(RUN / "kg_comparison.csv", list(scores(rows, observed)))
    csv_out(RUN / "kg_checks.csv", list(sensitivity(rows, observed)))
    plot(rows, observed)
