"""Compile grouped Dugas, refinement, and reduced-film comparisons."""
import argparse
import csv
import json
from pathlib import Path
import sys
import signal
from time import monotonic

import numpy as np
from scipy.interpolate import PchipInterpolator

from calibrate_dugas import HOLDOUT, TRAIN, read_lines, rms, statistics
from film_cases import ROOT
from wetted_wall import ATM_PA, gas_balance, settings

REDUCED = ROOT / "analyses/reactive_film_evidence"
COLUMN = ROOT / "analyses/nccc_validation/results/runs/issue109_twelve_state/baseline/finite_rate/3C"


def reduced_group(i, out):
    """Use the existing reduced finite-rate equation with fit-A and wet inlet gas."""
    sys.path.insert(0, str(REDUCED / "scripts"))
    from evaluate_finite_rate_cases import frozen, wetted_wall_flux
    from mea_absorption_column.column import _prepare_conserved_column_in_process
    from mea_absorption_column.config.column import resolve_column_config
    from mea_absorption_column.Thermodynamics.casadi_reactive import build_loading_path_function

    request = json.loads((COLUMN / "n129.request.json").read_text())
    assembly = _prepare_conserved_column_in_process(resolve_column_config(request))["assembly"]
    liquid = assembly["liquid"]
    rows = settings()[6 * i:6 * (i + 1)]
    first = rows[0]
    temperature, loading = first["T_C"] + 273.15, first["loading"]
    pressure = ATM_PA + first["pressure_psig"] * 6894.757293168
    feed = np.array([loading, 1., (1 / first["mea_molal"]) / liquid.molar_masses[2]])
    path = build_loading_path_function(liquid)
    bulk = np.array(liquid(np.r_[temperature, pressure, feed])).ravel()
    density = feed.sum() * bulk[11] / bulk[:9].sum()
    at, d, _, henry = frozen(assembly, path, temperature, pressure, feed, density)
    fb, kg, kl = at(0.)[0], first["kg"], first["product_kl_m_s"]
    p = np.unique([row[k] for row in rows for k in ("inlet_wet_Pa", "outlet_wet_Pa")] + [fb])
    flux = []
    wall_limit_s = 20.

    def stop_solve(*_):
        raise TimeoutError("Reduced wetted-wall solve reached its wall limit")

    signal.signal(signal.SIGALRM, stop_solve)
    with (out / f"reduced_{i}_solves.jsonl").open("w") as log:
        for value in p:
            start = monotonic()
            signal.setitimer(signal.ITIMER_REAL, wall_limit_s)
            try:
                result = wetted_wall_flux(at, henry["epcsaft"], d, kl, kg, value - fb)
            except (ValueError, RuntimeError, TimeoutError) as error:
                log.write(json.dumps({"wet_pressure_pa": value, "failure": str(error),
                                      "wall_limit_s": wall_limit_s}) + "\n")
                raise
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.)
            log.write(json.dumps({"wet_pressure_pa": value, "solve_s": monotonic() - start,
                                  "wall_limit_s": wall_limit_s} | result) + "\n")
            log.flush()
            flux.append(result["flux"])
    transfer = PchipInterpolator(p, flux)
    predictions = [gas_balance(row, pressure, transfer) for row in rows]
    result = {"temperature_K": temperature, "loading": loading, "fit_a_equilibrium_fugacity_pa": fb,
              "all_solves_accepted": True, "reduced_henry_pa_m3_mol": henry["epcsaft"], "reduced_diffusivity_m2_s": d,
              "rows": [row | {"predicted_flux_mol_m2_s": flux, "predicted_outlet_wet_pa": outlet}
                       for row, (flux, outlet) in zip(rows, predictions, strict=True)]}
    (out / f"reduced_{i}.json").write_text(json.dumps(result, indent=2) + "\n")


def compare(grid, fast_directories, equilibrium_directory, calibration):
    original = [read_lines(grid / f"dugas_{i}.jsonl")[-1] for i in range(8)]
    fitted = {label: [read_lines(calibration / f"{label}_{i}.jsonl")[-1] for i in range(8)]
              for label in ("bounded", "unrestricted", "ions_half", "ions_double", "ions_dilute")}
    reduced = [json.loads((calibration / f"reduced_{i}.json").read_text()) for i in range(8)]
    predictions = {"unadjusted": original, **fitted, "reduced": reduced}
    results = {key: [statistics(group) for group in groups] for key, groups in predictions.items()}

    def norms(stats, indices):
        return {"normalized_rmse": float(rms([stats[i]["normalized_rmse"] for i in indices])),
                "rmse_mol_m2_s": float(rms([stats[i]["rmse_mol_m2_s"] for i in indices])),
                "bias_mol_m2_s": float(np.mean([stats[i]["bias_mol_m2_s"] for i in indices])),
                "rows": 6 * len(indices)}

    scores = {label: {"train": norms(stats, TRAIN), "holdout": norms(stats, HOLDOUT), "groups": stats}
              for label, stats in results.items()}
    reference = scores["bounded"]
    tolerances = [.1 * (reference["groups"][i]["rmse_mol_m2_s"] if i in TRAIN
                        else reference["train"]["normalized_rmse"] * reference["groups"][i]["measured_rms_mol_m2_s"])
                  for i in range(8)]

    def flux(group):
        return np.array([r["predicted_flux_mol_m2_s"] for r in group["rows"]])

    verification = []
    for i, limit in enumerate(tolerances):
        grid_records = read_lines(grid / f"dugas_{i}.jsonl")
        differences = [float(rms(flux(b) - flux(a))) for a, b in zip(grid_records, grid_records[1:])]
        fitted_grid = [fitted["bounded"][i]] + [
            read_lines(calibration / f"fitted_mesh_{cells}_{i}.jsonl")[-1] for cells in (48, 96)
        ]
        fitted_differences = [float(rms(flux(b) - flux(a))) for a, b in zip(fitted_grid, fitted_grid[1:])]
        candidates = []
        equilibrium_path = equilibrium_directory / f"equilibrium_{i}.jsonl"
        independent = read_lines(equilibrium_path) if equilibrium_path.exists() else []
        independent = independent if len(independent) == 3 else []
        for fast in fast_directories:
            path = fast / f"fast_{i}.jsonl"
            if not path.exists() or len(fast_records := read_lines(path)) != 4:
                continue
            comparisons = [(fast_records, [], path)]
            if independent:
                comparisons.append((fast_records[:3] + independent[-1:], independent, equilibrium_path))
            for records, equilibrium_mesh, reference_path in comparisons:
                deviations = [float(rms(flux(b) - flux(a))) for a, b in zip(records, records[1:])]
                equilibrium_grid = [float(rms(flux(b) - flux(a)))
                                    for a, b in zip(equilibrium_mesh, equilibrium_mesh[1:])]
                solves = [solve for record in records + equilibrium_mesh[:-1]
                          for solve in record["solves"]]
                max_scaled_residual = max(s["residual_inf"] for s in solves)
                conservation = {}
                if all("omitted_balance_scaled" in s for s in solves):
                    conservation = {
                        key: max(float(np.max(s[key])) for s in solves)
                        for key in ("omitted_balance_scaled", "charge_scaled", "current_scaled",
                                    "element_flux_defect_scaled")
                    }
                gas_defect = max(abs(s.get("gas_flux_defect_mol_m2_s", 0.)) for s in solves)
                admissible = (max_scaled_residual <= 1e-6
                              and max(conservation.values(), default=0.) <= 1e-6
                              and gas_defect <= limit)
                candidates.append((not admissible, max(deviations + equilibrium_grid), path, deviations,
                                   max_scaled_residual, conservation, records, gas_defect,
                                   equilibrium_grid, reference_path))
        rejected, max_difference, selected, (last_decade, fast_grid, equilibrium), residual, conserved, records, gas, eq_grid, eq_path = min(
            candidates, key=lambda candidate: candidate[:2],
        )
        verification.append({
            "group": i, "dimensional_flux_limit": limit, "unadjusted_24_to_48": differences[0],
            "unadjusted_48_to_96": differences[1], "fitted_mesh_and_pressure_24_to_48": fitted_differences[0],
            "fitted_48_to_96": fitted_differences[1],
            "fast_last_decade": last_decade, "fast_grid_difference": fast_grid,
            "fast_grid_cells": [records[1]["cells"], records[2]["cells"]],
            "fast_equilibrium_difference": equilibrium, "fast_multiplier": records[2]["multiplier"],
            "fast_run": selected.relative_to(ROOT).as_posix(), "fast_maximum_scaled_residual": residual,
            "equilibrium_mesh_differences": eq_grid, "equilibrium_run": eq_path.relative_to(ROOT).as_posix(),
            "fast_scaled_conservation": conserved, "fast_maximum_gas_flux_defect": gas,
            "grid_accepted": bool(max(*differences, *fitted_differences) <= limit),
            "fast_limit_accepted": bool(not rejected and max_difference <= limit),
        })
    (calibration / "comparison.json").write_text(json.dumps({"scores": scores, "verification": verification}, indent=2) + "\n")
    with (calibration / "predictions.csv").open("w", newline="") as file:
        writer = None
        for label, groups in predictions.items():
            for i, group in enumerate(groups):
                for row in group["rows"]:
                    record = {"model": label, "split": "train" if i in TRAIN else "holdout", **row}
                    if writer is None:
                        writer = csv.DictWriter(file, record, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(record)
    print(json.dumps({label: {k: v for k, v in score.items() if k != "groups"} for label, score in scores.items()}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--reduced-group", type=int)
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--fast", type=lambda path: Path(path).resolve(), nargs="+")
    parser.add_argument("--equilibrium", type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    if args.reduced_group is not None:
        reduced_group(args.reduced_group, args.output)
    else:
        compare(args.grid, args.fast, args.equilibrium, args.output)


if __name__ == "__main__":
    main()
