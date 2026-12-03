"""Summarize every retained attempt and score the matched NCCC predictions."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from run import ARCHIVE, CASES, RATES, RUN, digest, nodes_for, read, reference_record, write

OBSERVATIONS = Path("analyses/nccc_validation/results/runs/issue109_twelve_state")
PHASES = ("liquid", "gas")
BASIS_KEYS = ("case_id", "data_type", "feed_ids", "gas_flow_basis", "vapor_composition_mode",
              "parameters", "physical_input_sha256", "raw_input", "conserved_policy")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_attempt(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return read(path)


def accepted(row):
    return row["numerical_acceptance"] == row["physical_acceptance"] == "accepted"


def max_abs(values):
    return float(np.max(np.abs(values)))


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors))))


def normalized(value, root):
    return json.dumps(value, sort_keys=True).replace(root + "/", "")


def temperatures(attempt, points):
    native = attempt["native_profile"]
    grid = np.asarray(native["grid"], dtype=float)
    states = np.asarray(native["state_matrix"], dtype=float)
    values = states[[4, 5]]
    return grid, values, [np.interp(points, grid / grid[-1], phase) for phase in values]


def fit_a_parity(case, attempt, points, tap_values):
    path = reference_record(case, "species")
    reference = read(path)
    numerical = read_attempt(path.parent / reference["numerical_record"])
    archived_config = reference["resolved_config"]
    current_config = attempt["config"]
    configuration_match = (
        all(normalized(archived_config[key], reference["source_identity"]["repository_root"]) == normalized(
            current_config[key], attempt["source_identity"]["repository_root"]) for key in ("case", "dependencies"))
        and all(archived_config[key] == current_config[key] for key in ("model", "numerics"))
        and all(numerical["resolved_inputs"][key] == attempt["resolved_inputs"][key] for key in BASIS_KEYS)
        and attempt["engine"]["actual_sha256"] == reference["measurement"]["engine"]["actual_sha256"]
    )
    grid, _, archived_taps = temperatures(numerical, points)
    same_basis = configuration_match and bool(np.array_equal(grid, attempt["native_profile"]["grid"]))
    capture_delta = (attempt["physical_certification"]["capture"]["percent"] -
                     numerical["physical_certification"]["capture"]["percent"])
    tap_deltas = [max_abs(actual - before) for actual, before in zip(tap_values, archived_taps, strict=True)]
    return {
        "issue21_attempt": str(path),
        "issue21_same_basis": same_basis,
        "issue21_capture_delta_pp": capture_delta,
        "issue21_liquid_tap_delta_max_K": tap_deltas[0],
        "issue21_gas_tap_delta_max_K": tap_deltas[1],
        "issue21_parity_pass": same_basis and abs(capture_delta) <= 1e-4 and max(tap_deltas) <= 0.01,
    }


def summarize_attempt(root, request_path, measured, taps):
    case, mesh, filename = request_path.relative_to(root).parts
    label = filename.removesuffix(".request.json")
    arm = label
    request = read(request_path)
    settings = request["numerics"]["solver_settings"]
    target = request_path.parent / label
    path = target / "attempt.json"
    if not path.exists():
        path = path.with_suffix(".json.gz")
    log = target.with_suffix(".log")
    row = dict(case=case, axial_nodes=settings["nodes"], solve=label, arm=arm,
               film_cells=settings.get("film_cells"), rate_multiplier=settings.get("film_rate_multiplier"),
               observed_capture_pct=measured[case], wall_limit_s=request["execution"]["wall_limit_s"],
               request=str(request_path), log=str(log), attempt=None,
               numerical_acceptance=None, physical_acceptance=None)
    if not path.exists():
        row["failure_message"] = log.read_text().strip() or "Attempt record unavailable"
        return row, []

    attempt = read_attempt(path)
    result = attempt.get("result") or {}
    certificate = attempt.get("physical_certification") or {}
    failure = attempt.get("failure") or {}
    film = certificate.get("species_film") or {}
    row.update(attempt=str(path), attempt_id=attempt["attempt_id"],
               runtime_s=attempt["execution"].get("runtime_s"),
               execution_status=attempt["execution"]["status"],
               numerical_acceptance=attempt["numerical_acceptance"],
               physical_acceptance=attempt["physical_acceptance"],
               failure_kind=failure.get("kind"), failure_phase=failure.get("phase"),
               failure_message=failure.get("message"), solver_failure=result.get("failure"),
               iterations=result.get("iterations"), solver_status=result.get("status"),
               engine_liquid_linear_solver=result.get("engine_liquid_linear_solver"),
               column_scaled_residual_inf=result.get("scaled_residual_inf"),
               column_scaled_bound_violation_inf=result.get("scaled_bound_violation_inf"),
               jacobian_wall_s=(result.get("solver_statistics") or {}).get("t_wall_nlp_jac_g"),
               film_initialization_s=(attempt.get("initialization") or {}).get("film_initialization_s"),
               film_actions_wall_s=(attempt.get("native_calls") or {}).get("film_actions", {}).get("wall_s"))
    capture = certificate.get("capture", {}).get("percent")
    if capture is not None:
        row.update(capture_pct=capture, capture_error_pp=capture - measured[case])
        residual = certificate["original_residuals"]
        co2, water = np.asarray(residual["material"])
        row.update(column_CO2_defect_mol_s=max_abs(co2), column_water_defect_mol_s=max_abs(water),
                   column_C_defect_mol_s=max_abs(co2), column_H_defect_mol_s=max_abs(2 * water),
                   column_O_defect_mol_s=max_abs(2 * co2 + water), column_N_defect_mol_s=0.0,
                   column_energy_defect_W=max_abs(residual["energy"]))
        row.update({f"column_{key}_scaled": value for key, value in certificate["scaled_residual_inf"].items()})
        row.update({f"film_{key}": max(value) for key, value in film.items() if key.startswith("scaled_")})
        if film:
            row["film_element_flux_defect_mol_m2_s"] = max_abs(
                [item["element_flux_defects_mol_m2_s"] for item in film["nodes"]])

    if not (attempt.get("native_profile") or {}).get("available"):
        return row, []
    points, observed = np.asarray(taps[case]).T
    grid, values, at_taps = temperatures(attempt, points)
    tap_rows = [dict(case=case, solve=label, axial_nodes=int(mesh[1:]), z_over_H=float(z),
                     observed_K=float(t), liquid_K=float(l), gas_K=float(g))
                for z, t, l, g in zip(points, observed, *at_taps, strict=True)]
    for phase, profile, predicted in zip(PHASES, values, at_taps, strict=True):
        i = int(np.argmax(profile))
        row.update({f"{phase}_tap_rmse_K": rmse(predicted - observed),
                    f"{phase}_peak_K": float(profile[i]), f"{phase}_peak_z_m": float(grid[i]),
                    f"{phase}_peak_z_over_H": float(grid[i] / grid[-1])})
    if arm == "fit_a" and accepted(row):
        row.update(fit_a_parity(case, attempt, points, at_taps))
    return row, tap_rows


def headline(rows, tap_rows):
    coverage, shifts = {}, []
    nominal = {(r["case"], r["arm"]): r for r in rows
               if r["arm"] in RATES and r["axial_nodes"] == nodes_for(r["case"]) and accepted(r)}
    for arm in RATES:
        cases = [row for (_, key), row in nominal.items() if key == arm]
        accepted_taps = {(r["case"], r["solve"], r["axial_nodes"]) for r in cases}
        taps = [r for r in tap_rows if (r["case"], r["solve"], r["axial_nodes"]) in accepted_taps]
        label = dict(cases=len(cases), taps=len(taps))
        if cases:
            label["capture_mae_pp"] = float(np.mean([abs(r["capture_error_pp"]) for r in cases]))
            for phase in PHASES:
                label[f"{phase}_tap_rmse_K"] = rmse([r[f"{phase}_K"] - r["observed_K"] for r in taps])
        coverage[arm] = label

    for case in CASES:
        if all((case, arm) in nominal for arm in RATES):
            fit_a, refit, fixed = (nominal[case, arm]["capture_pct"] for arm in RATES)
            shifts.append(dict(case=case, thermodynamics_pp=fixed - fit_a, rate_refit_pp=refit - fixed,
                               combined_pp=refit - fit_a))
    return nominal, coverage, shifts


def common_basis(case, nominal):
    """Confirm the actual wet feeds, policies, grids and settings match across arms."""
    if not all((case, arm) in nominal for arm in RATES):
        return None
    fit_a, refit, fixed = (read_attempt(Path(nominal[case, arm]["attempt"])) for arm in RATES)
    fit_inputs = fit_a["resolved_inputs"]
    numerics = fit_a["config"]["numerics"]
    return all(
        all(candidate["resolved_inputs"][key] == fit_inputs[key] for key in BASIS_KEYS)
        and candidate["config"]["model"] == fit_a["config"]["model"]
        and candidate["config"]["numerics"]["method"] == numerics["method"]
        and {**candidate["config"]["numerics"]["solver_settings"], "film_rate_multiplier": RATES["fit_a"]}
        == numerics["solver_settings"]
        and candidate["native_profile"]["grid"] == fit_a["native_profile"]["grid"]
        and candidate["engine"]["actual_sha256"] == fit_a["engine"]["actual_sha256"]
        for candidate in (refit, fixed)
    )


def mesh_check(rows, tap_rows):
    pair = {r["axial_nodes"]: r for r in rows if r["case"] == "3C" and r["arm"] == "pas_refit" and accepted(r)}
    if set(pair) != {33, 65}:
        return None
    taps = {n: [r for r in tap_rows if r["case"] == "3C" and r["solve"] == pair[n]["solve"] and r["axial_nodes"] == n]
            for n in pair}
    return {
        "case": "3C", "arm": "pas_refit",
        "capture_65_minus_33_pp": pair[65]["capture_pct"] - pair[33]["capture_pct"],
        **{f"{phase}_tap_delta_max_K": max(abs(b[f"{phase}_K"] - a[f"{phase}_K"])
                                           for a, b in zip(taps[33], taps[65], strict=True))
           for phase in PHASES},
        **{f"{phase}_peak_65_minus_33_K": pair[65][f"{phase}_peak_K"] - pair[33][f"{phase}_peak_K"]
           for phase in PHASES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN)
    root = parser.parse_args().output
    measured = {row["case"]: float(row["observed_capture_pct"])
                for row in csv_rows(OBSERVATIONS / "capture_comparison.csv")}
    taps = {case: [] for case in CASES}
    for row in csv_rows(OBSERVATIONS / "tap_temperatures_n65.csv"):
        taps[row["case_id"]].append((float(row["Position"]), float(row["reported_K"])))
    assert all(len(taps[case]) == 5 for case in CASES)
    rows, tap_rows = [], []
    for request_path in sorted(root.glob("*/*/*.request.json")):
        row, predictions = summarize_attempt(root, request_path, measured, taps)
        rows.append(row)
        tap_rows.extend(predictions)

    nominal, metrics, shifts = headline(rows, tap_rows)
    old_3c = {row["case"]: float(row["capture_percent"]) for row in csv_rows(ARCHIVE / "case_3c.csv")}
    parity = {arm: {"reference_pct": old_3c[arm], "capture_pct": row["capture_pct"],
                    "delta_pp": row["capture_pct"] - old_3c[arm],
                    "agrees_to_0p01_pp": round(row["capture_pct"], 2) == round(old_3c[arm], 2)}
              for (case, arm), row in nominal.items() if case == "3C"}
    thermo = root / "inputs/pas_thermodynamics.json"
    engine = read(thermo)["engine"]
    write(root / "summary.json", dict(engine=engine, thermodynamics_sha256=digest(thermo),
                                      arm_metrics=metrics, capture_shifts=shifts,
                                      matched_basis={case: common_basis(case, nominal) for case in CASES},
                                      issue114_dugas_3C_parity=parity, mesh_check=mesh_check(rows, tap_rows),
                                      attempts=rows))
    csv_write(root / "summary.csv", rows)
    if tap_rows:
        csv_write(root / "temperature_taps.csv", tap_rows)


if __name__ == "__main__":
    main()
