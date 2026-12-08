"""Build Paper 2 tables deterministically from the retained case and branch ledger."""

import argparse
import csv
from pathlib import Path

from run import (
    BOUNDARIES, LIMITS, MODELS, RUN, SLICES, STAGE3, TARIFFS, atomic_json, candidate, read_json,
)
from mea_absorption_column.Flowsheet.economic_opt import DESIGN_NAMES

METRICS = (
    "c_cap_usd_per_t", "q_reb_gj_per_t", "hx_area_m2", "lambda_t_reb", "lambda_f_flood",
    "wall_time_s", "iterations", "scaled_residual_inf", "scaled_bound_violation_inf",
    "scaled_kkt_stationarity_inf", "scaled_kkt_complementarity_inf", "scaled_kkt_dual_sign_inf",
    "plant_relative_material_error", "plant_energy_residual_w", "plant_charge_defect",
    "rich_hx_bubble_pressure_margin_pa",
)
RESULT_COLUMNS = ("case_id", "model", "case", "status", "flash_branch", "accepted", *DESIGN_NAMES, *METRICS)
BASIS_COLUMNS = ("case_id", "model", "case", "comparison_case_id", "delta_c_cap_usd_per_t")


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def result_row(record):
    result = candidate(record)
    context = {key: record[key] for key in ("case_id", "model", "case")}
    if result is None:
        return dict(**context, status=record["state"], accepted=False)
    return dict(**context, status=result["status"], accepted=True, flash_branch=result["flash_branch"],
                **result["design"], **{key: result.get(key) for key in METRICS})


def difference(record, baseline):
    row = result_row(record)
    left, right = candidate(record), candidate(baseline or {})
    row["comparison_case_id"] = baseline["case_id"] if baseline else record.get("comparison_case_id")
    if left and right:
        row["delta_c_cap_usd_per_t"] = left["c_cap_usd_per_t"] - right["c_cap_usd_per_t"]
    return row


def same_cost_basis(left, right):
    keys = ("nodes", "basis", "boundary", "t_reb_max_k", "f_flood_max", "absorber_film", "stripper_film")
    return all(left["specification"][key] == right["specification"][key] for key in keys)


def summarize(directory):
    records = {path.stem: read_json(path) for path in sorted((directory / "attempts").glob("*.json"))}
    optima, ledger, regret, sensitivities, meshes, attempts = [], [], [], [], [], []
    incumbents, basins = {}, {}
    for model in MODELS:
        starts = [records[f"{model}_{case}"] for case in STAGE3 if f"{model}_{case}" in records]
        ordered = sorted((row for row in starts if candidate(row)), key=lambda row: (
            candidate(row)["c_cap_usd_per_t"], row["case_id"],
        ))
        spread = (candidate(ordered[-1])["c_cap_usd_per_t"] - candidate(ordered[0])["c_cap_usd_per_t"]
                  if len(ordered) > 1 else None)
        basins[model] = dict(starts_completed=sum(row["state"] == "complete" for row in starts),
                             starts_accepted=len(ordered), multistart_spread_usd_per_t=spread,
                             basin_agreement=(spread < .05 if len(ordered) == len(STAGE3) else None))
        if ordered:
            incumbents[model] = ordered[0]
        comparisons = [records[f"{model}_{case}"] for case in SLICES["stage1_2"] if f"{model}_{case}" in records]
        if ordered:
            comparisons.append(ordered[0])
        for record in comparisons:
            row = result_row(record)
            if record["case"] in STAGE3:
                row.update(basins[model])
            optima.append(row)
            result = candidate(record)
            if result:
                for key, value in sorted(result["ledger"].items()):
                    ledger.append(dict(case_id=record["case_id"], model=model, case=record["case"],
                                       metric=key, value=value))

    for case_id, record in records.items():
        case, model = record["case"], record["model"]
        baseline = records.get(record.get("comparison_case_id"))
        if case == "stage3_transfer_regret":
            same = bool(baseline and same_cost_basis(record, baseline)) if "specification" in record else False
            row = difference(record, baseline) if same else result_row(record)
            row.update(source_hardware_case_id=record.get("source_hardware_id"), same_cost_basis=same)
            if "delta_c_cap_usd_per_t" in row:
                row["negative_regret"] = row["delta_c_cap_usd_per_t"] < 0.
            regret.append(row)
        if case in TARIFFS or case in LIMITS or case in BOUNDARIES:
            parameters = {**TARIFFS, **LIMITS, **{k: (v, True) for k, v in BOUNDARIES.items()}}
            parameter, value = parameters[case]
            sensitivities.append(dict(**difference(record, baseline), parameter=parameter, parameter_value=value))
        if case in ("mesh_33x33", "film_33x33"):
            row = difference(record, baseline)
            row.update(absorber_nodes=record.get("specification", {}).get("nodes", ["", ""])[0],
                       stripper_nodes=record.get("specification", {}).get("nodes", ["", ""])[1])
            if case == "mesh_33x33" and "delta_c_cap_usd_per_t" in row:
                row["mesh_target_met"] = abs(row["delta_c_cap_usd_per_t"]) < .10
            meshes.append(row)
        for generation, run in enumerate([*record.get("previous_runs", []), record], start=1):
            for index, result in enumerate(run["attempts"], start=1):
                attempts.append(dict(
                    case_id=case_id, model=model, case=case, generation=generation, branch_attempt=index,
                    state=run["state"], status=result["status"], flash_branch=result["flash_branch"],
                    accepted=result["accepted"], selected=result["flash_branch"] == run.get("selected_branch"),
                    failure_signature=" | ".join(result["failure_signature"]),
                    log=run["log"], seed_id=run.get("seed_id"),
                    **result.get("design", {}), **{key: result.get(key) for key in METRICS},
                ))
            if not run["attempts"] or run.get("running_branch"):
                attempts.append(dict(
                    case_id=case_id, model=model, case=case, generation=generation,
                    state=run["state"], status=run["state"], flash_branch=run.get("running_branch"),
                    accepted=False, failure_signature=" | ".join(run.get("failure_signature", [])), log=run["log"],
                ))

    for model, record in incumbents.items():
        spec = record["specification"]
        base_values = {key: spec["basis"][key] for key, _ in TARIFFS.values()}
        base_values.update((key, spec[key]) for key, _ in LIMITS.values())
        base_values.update((key, spec["boundary"][key]) for key in BOUNDARIES.values())
        for key, value in sorted(base_values.items()):
            sensitivities.append(dict(**difference(record, record), parameter=key, parameter_value=value))

    for case in ("mesh_33x33", "film_33x33"):
        pair = {row["model"]: row for row in meshes if row["case"] == case}
        if len(pair) != len(MODELS) or not all("delta_c_cap_usd_per_t" in row for row in pair.values()):
            continue
        left, right = (pair[model] for model in MODELS)
        reference = [result_row(records[row["comparison_case_id"]]) for row in (left, right)]
        low_left, low_right = reference
        left["ordering_preserved"] = right["ordering_preserved"] = (
            (left["c_cap_usd_per_t"] - right["c_cap_usd_per_t"])
            * (low_left["c_cap_usd_per_t"] - low_right["c_cap_usd_per_t"]) > 0.
        )
        signs = {
            name: ((left[name] > right[name]) - (left[name] < right[name])
                   == (low_left[name] > low_right[name]) - (low_left[name] < low_right[name]))
            for name in DESIGN_NAMES
        }
        left["design_shift_signs_preserved"] = right["design_shift_signs_preserved"] = all(signs.values())

    write_csv(directory / "thermal_vs_economic_optima.csv",
              (*RESULT_COLUMNS, "starts_completed", "starts_accepted", "multistart_spread_usd_per_t", "basin_agreement"),
              optima)
    write_csv(directory / "account_breakdown_optima.csv", ("case_id", "model", "case", "metric", "value"), ledger)
    write_csv(directory / "cross_evaluation_regret.csv",
              (*RESULT_COLUMNS, *BASIS_COLUMNS[3:], "source_hardware_case_id", "same_cost_basis", "negative_regret"), regret)
    write_csv(directory / "sensitivity_summary.csv",
              (*RESULT_COLUMNS, *BASIS_COLUMNS[3:], "parameter", "parameter_value"), sensitivities)
    write_csv(directory / "mesh_and_closure_verification.csv",
              (*RESULT_COLUMNS, *BASIS_COLUMNS[3:], "absorber_nodes", "stripper_nodes",
               "mesh_target_met", "ordering_preserved", "design_shift_signs_preserved"), meshes)
    write_csv(directory / "attempt_summary.csv",
              (*RESULT_COLUMNS, "generation", "branch_attempt", "state", "selected", "failure_signature", "log", "seed_id"),
              attempts)
    atomic_json(directory / "provenance.json", {
        "cost_currency": "2018 USD", "boundary": "B31B capture island at the partial-condenser outlet unless labeled",
        "cost_maturity": "AACE Class 4 conceptual estimate", "packing_cost": "B&V packing-volume proxy",
        "hsl_acknowledgment": "HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/",
        "basins": basins, "case_provenance": {key: record["provenance"] for key, record in records.items()},
        "case_specifications": {key: record.get("specification") for key, record in records.items()},
        "missing_cases": [f"{model}_{case}" for model in MODELS for cases in SLICES.values() for case in cases
                          if f"{model}_{case}" not in records],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RUN)
    directory = parser.parse_args().output_dir
    directory.mkdir(parents=True, exist_ok=True)
    summarize(directory)


if __name__ == "__main__":
    main()
