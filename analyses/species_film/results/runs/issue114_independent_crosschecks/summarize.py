"""Score common source rows and plot the matched predictions."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from extract import RUN, csv_out

PRED = RUN / "predictions"
ARMS = [("fit_a", "0.5902", "Fit A · 0.5902×"), ("fit_a", "1", "Fit A · 1×"),
        ("pas", "0.643", "PAS · 0.6430×"), ("pas", "1", "PAS · 1×")]
COLORS = {"fit_a": "#0072B2", "pas": "#D55E00"}
VERIFY_ROWS = ("L-T1-003", "L-T2-013", "L-T2-036", "L-T2-066", "L-T2-072")


def read(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def score(rows, actual, predicted):
    y = np.array([float(row[actual]) for row in rows])
    calc = np.array([float(row[predicted]) for row in rows])
    relative = 100 * (calc / y - 1)
    return dict(n=len(rows), mard_pct=mean(abs(relative)), bias_pct=mean(relative),
                rmse=float(np.sqrt(np.mean((calc - y)**2))), rows_overpredicted=int(np.sum(calc > y)))


def solubility_summary():
    rows = [row for model in COLORS for row in read(PRED / f"solubility_{model}.csv")]
    hartono = [r for r in rows if r["source"] == "hartono"]
    wong = [r for r in rows if r["source"] == "wong"]
    assert sum(r["status"] == "computed" for r in rows) == 182
    results = []
    for mass_pct in (6.2, 30):
        for loaded in (False, True):
            for basis, actual, predicted in (
                ("concentration", "observed_hc_Pa_m3_mol", "model_hc_trace_Pa_m3_mol"),
                ("apparent_mole_fraction", "observed_hx_apparent_Pa", "model_hx_apparent_Pa"),
            ):
                for model in COLORS:
                    valid = [r for r in hartono if r["model"] == model and float(r["unloaded_mea_mass_pct"]) == mass_pct
                             and (float(r["loading_mol_mol"]) > 0) == loaded]
                    results.append(dict(source="Hartono 2014", solvent=f"{mass_pct:g} wt%",
                                        loading="loaded" if loaded else "unloaded", basis=basis, model=model,
                                        **score(valid, actual, predicted)))
    for group, selected in (("all", wong), ("alpha >= 0.75", [r for r in wong if float(r["loading_mol_mol"]) >= .75])):
        for basis, actual, predicted in (
            ("fugacity/concentration", "observed_hc_Pa_m3_mol", "model_hc_bulk_Pa_m3_mol"),
            ("pressure/concentration", "observed_pressure_over_c_Pa_m3_mol", "model_pressure_over_c_Pa_m3_mol"),
            ("gas_fugacity", "imposed_gas_fugacity_Pa", "f_co2_Pa"),
            ("molecular_CO2_concentration", "observed_c_co2_mol_m3", "c_co2_mol_m3"),
        ):
            for model in COLORS:
                valid = [r for r in selected if r["model"] == model]
                results.append(dict(source="Wong 2016", solvent="30 wt%", loading=group, basis=basis,
                                    model=model, **score(valid, actual, predicted)))
    csv_out(RUN / "solubility_comparison.csv", results)
    return hartono, wong


def flux_summary():
    rows = {label: read(PRED / f"flux_{model}_{rate}_24.csv") for model, rate, label in ARMS}
    assert all(len(data) == 127 and len({r["row_id"] for r in data}) == 127 for data in rows.values())
    matched = set.intersection(*({r["row_id"] for r in data if r["status"] == "accepted"} for data in rows.values()))
    results = []
    for label, data in rows.items():
        for name, selection in (
            ("1 M · Eq. 5 consistent", [r for r in data if r["row_id"].startswith("L-T1") and r["source_eq5_consistent"] == "True"]),
            ("5 M · all", [r for r in data if r["row_id"].startswith("L-T2")]),
            ("5 M · loaded", [r for r in data if r["row_id"].startswith("L-T2") and float(r["loading_mol_mol"] or 0) > 0]),
            ("1 M · Eq. 5 inconsistent (diagnostic)", [r for r in data if r["row_id"].startswith("L-T1") and r["source_eq5_consistent"] == "False"]),
        ):
            valid = [r for r in selection if r["row_id"] in matched]
            results.append(dict(group=name, arm=label, n_source=len(selection),
                                **score(valid, "observed_flux_mol_m2_s", "flux_mol_m2_s")))
    csv_out(RUN / "flux_comparison.csv", results)
    refinement = []
    for model, rate, arm in ARMS:
        fine_path = PRED / f"flux_{model}_{rate}_48.csv"
        if not fine_path.exists():
            continue
        coarse = {r["row_id"]: r for r in rows[arm]}
        fine = read(fine_path)
        assert {r["row_id"] for r in fine} == set(VERIFY_ROWS)
        for current in fine:
            old = coarse[current["row_id"]]
            j24, j48 = float(old["flux_mol_m2_s"]), float(current["flux_mol_m2_s"])
            observed = float(old["observed_flux_mol_m2_s"])
            refinement.append(dict(row_id=current["row_id"], arm=arm, flux_24_mol_m2_s=j24,
                                   flux_48_mol_m2_s=j48, change_mol_m2_s=j48 - j24,
                                   change_over_measured_pct=(j48 - j24) / observed * 100,
                                   status_24=old["status"], status_48=current["status"]))
    if refinement:
        assert len(refinement) == len(ARMS) * len(VERIFY_ROWS)
        csv_out(RUN / "flux_mesh_check.csv", refinement)
    return {label: [r for r in data if r["row_id"] in matched and r["source_eq5_consistent"] == "True"]
            for label, data in rows.items()}


def plots(hartono, wong, flux):
    fig, (ax_h, ax_w, ax_j) = plt.subplots(3, figsize=(7.1, 9.5), layout="constrained")
    for model, color in COLORS.items():
        marker = "o" if model == "fit_a" else "^"
        offset = -.003 if model == "fit_a" else .003
        for ax, data, key in ((ax_h, hartono, "model_hc_trace_Pa_m3_mol"),
                              (ax_w, wong, "model_hc_bulk_Pa_m3_mol")):
            rows = [r for r in data if r["model"] == model and float(r["unloaded_mea_mass_pct"]) == 30]
            x = [float(r["loading_mol_mol"]) + offset for r in rows]
            y = [100 * (float(r[key]) / float(r["observed_hc_Pa_m3_mol"]) - 1) for r in rows]
            ax.scatter(x, y, color=color, marker=marker, s=23, alpha=.78, label="Fit A" if model == "fit_a" else "PAS")
    for ax, title in ((ax_h, "Hartono · 30 wt% MEA, N₂O analogy"),
                      (ax_w, "Wong · 30 wt% MEA, direct Raman")):
        ax.axhline(0, color=".4", linewidth=.75)
        ax.set_ylim(-100, 8)
        ax.set(xlabel="CO₂ loading (mol/mol MEA)", ylabel="Error in $f/c$ (%)", title=title)
        ax.legend(loc="lower right", frameon=False, ncol=2)
    for (model, rate, label), marker in zip(ARMS, ["x", "o", "+", "^"], strict=True):
        data = [r for r in flux[label] if r["row_id"].startswith("L-T2")]
        measured = [1000 * float(r["observed_flux_mol_m2_s"]) for r in data]
        computed = [1000 * float(r["flux_mol_m2_s"]) for r in data]
        ax_j.scatter(measured, computed, color=COLORS[model], s=19, marker=marker, alpha=.55, label=label)
    maximum = max(ax_j.get_ylim()[1], ax_j.get_xlim()[1])
    ax_j.plot([0, maximum], [0, maximum], color=".4", linewidth=.75)
    ax_j.set(xlabel="Measured flux (mmol m⁻² s⁻¹)", ylabel="Predicted flux (mmol m⁻² s⁻¹)",
             title="Luo · 5 M wetted-wall replay")
    ax_j.legend(frameon=False, ncol=2, loc="upper left")
    fig.savefig(RUN / "comparison.png", dpi=180)


def main():
    hartono, wong = solubility_summary()
    flux = flux_summary()
    plots(hartono, wong, flux)


if __name__ == "__main__":
    main()
