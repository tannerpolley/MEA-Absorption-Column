"""Build Paper 2 tables deterministically from the retained case and branch ledger."""

import argparse
import csv
from pathlib import Path

import numpy as np

from run import (
    BOUNDARIES, CAMPAIGN_CASES, LIMITS, MODELS, RETAINED, RUN, SLICES, STAGE3, TARIFFS, atomic_json, candidate,
    canonical_generations, cost_basis, design, hardware, read_json, result_reference, stage3_candidates,
)
from mea_absorption_column.Flowsheet.economic_opt import DESIGN_NAMES, DESIGN_SCALES, HX_AREA_SCALE, KKT_TOLERANCE
from mea_absorption_column.Flowsheet.stripper import TOLERANCE

METRICS = (
    "c_cap_usd_per_t", "q_reb_gj_per_t", "hx_area_m2", "lambda_f_flood",
    "common_ceiling_usd_per_t_k", "common_ceiling_sensitivity",
    "kettle_only_relaxation_usd_per_t_k", "kettle_only_relaxation_reason",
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


def result_row(record, result=None):
    if result is None:
        result = candidate(record)
    context = {key: record[key] for key in ("case_id", "model", "case")}
    if result is None:
        return dict(**context, status=record["state"], accepted=False)
    return dict(**context, status=result["status"], accepted=True, flash_branch=result["flash_branch"],
                **result["design"], **{key: result.get(key) for key in METRICS})


def _referenced_result(baseline, reference):
    if not baseline:
        return None
    if reference and reference.get("generation"):
        generations = [*baseline.get("previous_runs", []), baseline]
        index = int(reference["generation"]) - 1
        if 0 <= index < len(generations):
            run = generations[index]
            if reference.get("finished_at") and run.get("finished_at") != reference.get("finished_at"):
                return None
            branch = reference.get("selected_branch")
            return next(
                (r for r in reversed(run.get("attempts", [])) if r.get("accepted") and r["flash_branch"] == branch),
                None,
            )
        return None
    return candidate(baseline)


def difference(record, baseline, *, result=None):
    left = result if result is not None else candidate(record)
    reference = record.get("comparison_reference")
    right = result if record is baseline and result is not None else _referenced_result(baseline, reference)
    row = result_row(record, left)
    row["comparison_case_id"] = baseline["case_id"] if baseline else record.get("comparison_case_id")
    if reference:
        row["comparison_generation"] = reference.get("generation")
        row["comparison_branch"] = reference.get("selected_branch")
    if left and right:
        row["delta_c_cap_usd_per_t"] = left["c_cap_usd_per_t"] - right["c_cap_usd_per_t"]
    return row


def transfer_regret(record):
    result = candidate(record)
    row = result_row(record, result)
    frozen = record.get("transfer_reference")
    if not frozen:
        row["transfer_regret_unavailable_reason"] = "missing_frozen_reference"
        return row
    donor, receiver = frozen["donor"], frozen["receiver"]
    same_basis = cost_basis(record["specification"]) == receiver["cost_basis"] == donor["cost_basis"]
    row.update(comparison_case_id=receiver["case_id"], comparison_generation=receiver["generation"],
               comparison_branch=receiver["selected_branch"], source_hardware_case_id=donor["case_id"],
               source_hardware_generation=donor["generation"], source_hardware_branch=donor["selected_branch"],
               same_cost_basis=same_basis, baseline_c_cap_usd_per_t=receiver["c_cap_usd_per_t"])
    if result is None:
        row["transfer_regret_unavailable_reason"] = "transfer_not_accepted"
        return row
    actual = hardware(result)
    expected = donor["hardware"]
    concordant = np.allclose(list(actual.values()), [expected[key] for key in actual], rtol=0.,
                            atol=TOLERANCE * np.array([*DESIGN_SCALES[3:], HX_AREA_SCALE]))
    row["donor_hardware_matches"] = bool(concordant)
    if same_basis and concordant:
        delta = result["c_cap_usd_per_t"] - receiver["c_cap_usd_per_t"]
        row.update(delta_c_cap_usd_per_t=delta, negative_regret=delta < 0.)
    else:
        row["transfer_regret_unavailable_reason"] = "cost_basis_mismatch" if not same_basis else "donor_hardware_mismatch"
    return row


def same_stationary_point(left, right):
    if not np.allclose(design(left), design(right), rtol=0., atol=KKT_TOLERANCE * np.array(DESIGN_SCALES)):
        return False
    if abs(left["c_cap_usd_per_t"] - right["c_cap_usd_per_t"]) > KKT_TOLERANCE * 50.:
        return False
    left_blocks, right_blocks = left["blocks"], right["blocks"]
    return left_blocks.keys() == right_blocks.keys() and all(
        np.allclose(values, right_blocks[key], rtol=KKT_TOLERANCE, atol=KKT_TOLERANCE)
        for key, values in left_blocks.items()
    )


def basin_summary(starts, ordered):
    distinct = []
    for record, result in ordered:
        reference = result_reference(record, result)
        for representative, entry in distinct:
            if same_stationary_point(representative, result):
                entry["attempts"].append(reference)
                break
        else:
            distinct.append((result, dict(**result_row(record, result), attempts=[reference])))
    accepted_starts = len({record["case_id"] for record, _ in ordered})
    completed_starts = sum(bool(canonical_generations(row)) for row in starts)
    spread = ordered[-1][1]["c_cap_usd_per_t"] - ordered[0][1]["c_cap_usd_per_t"] if len(ordered) > 1 else None
    return dict(
        starts_completed=completed_starts, starts_accepted=accepted_starts,
        multistart_spread_usd_per_t=spread,
        basin_agreement=spread < .05 if accepted_starts == len(STAGE3) else None,
        incumbent=result_reference(*ordered[0]) if ordered else None,
        stationary_points=[entry for _, entry in distinct],
    )


def summarize(directory, source=None):
    source = directory if source is None else source
    records = {path.stem: read_json(path) for path in sorted((source / "attempts").glob("*.json"))}
    optima, ledger, regret, sensitivities, meshes, attempts = [], [], [], [], [], []
    incumbents, basins = {}, {}
    for model in MODELS:
        starts = [records[f"{model}_{case}"] for case in STAGE3 if f"{model}_{case}" in records]
        ordered = stage3_candidates(starts)
        basins[model] = basin_summary(starts, ordered)
        if ordered:
            incumbents[model] = ordered[0]
        comparisons = [(record, candidate(record)) for case in SLICES["stage1_2"]
                       if (record := records.get(f"{model}_{case}")) is not None]
        if ordered:
            comparisons.append(ordered[0])
        for record, result in comparisons:
            row = result_row(record, result)
            if record["case"] in STAGE3:
                row.update(basins[model])
            optima.append(row)
            if result:
                for key, value in sorted(result["ledger"].items()):
                    ledger.append(dict(case_id=record["case_id"], model=model, case=record["case"],
                                       metric=key, value=value))

    for case_id, record in records.items():
        case, model = record["case"], record["model"]
        canonical = record.get("retry_tag") is None
        baseline = records.get(record.get("comparison_case_id"))
        if canonical and case == "stage3_transfer_regret":
            regret.append(transfer_regret(record))
        if canonical and (case in TARIFFS or case in LIMITS or case in BOUNDARIES):
            parameters = {**TARIFFS, **LIMITS, **{k: (v, True) for k, v in BOUNDARIES.items()}}
            parameter, value = parameters[case]
            sensitivities.append(dict(**difference(record, baseline), parameter=parameter, parameter_value=value))
        if canonical and case in ("mesh_33x33", "film_33x33"):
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

    for record, result in incumbents.values():
        spec = record["specification"]
        base_values = {key: spec["basis"][key] for key, _ in TARIFFS.values()}
        base_values.update((key, spec[key]) for key, _ in LIMITS.values())
        base_values.update((key, spec["boundary"][key]) for key in BOUNDARIES.values())
        for key, value in sorted(base_values.items()):
            sensitivities.append(dict(**difference(record, record, result=result), parameter=key, parameter_value=value))

    for case in ("mesh_33x33", "film_33x33"):
        pair = {row["model"]: row for row in meshes if row["case"] == case}
        if len(pair) != len(MODELS) or not all("delta_c_cap_usd_per_t" in row for row in pair.values()):
            continue
        left, right = (pair[model] for model in MODELS)
        reference = [
            result_row(records[row["comparison_case_id"]],
                       _referenced_result(records[row["comparison_case_id"]],
                                          records[row["case_id"]].get("comparison_reference")))
            for row in (left, right)
        ]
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
              (*RESULT_COLUMNS, *BASIS_COLUMNS[3:], "baseline_c_cap_usd_per_t", "comparison_generation",
               "comparison_branch", "source_hardware_case_id", "source_hardware_generation", "source_hardware_branch",
               "same_cost_basis", "donor_hardware_matches", "negative_regret", "transfer_regret_unavailable_reason"), regret)
    write_csv(directory / "sensitivity_summary.csv",
              (*RESULT_COLUMNS, *BASIS_COLUMNS[3:], "comparison_generation", "comparison_branch", "parameter", "parameter_value"),
              sensitivities)
    write_csv(directory / "mesh_and_closure_verification.csv",
              (*RESULT_COLUMNS, *BASIS_COLUMNS[3:], "comparison_generation", "comparison_branch", "absorber_nodes", "stripper_nodes",
               "mesh_target_met", "ordering_preserved", "design_shift_signs_preserved"), meshes)
    write_csv(directory / "attempt_summary.csv",
              (*RESULT_COLUMNS, "generation", "branch_attempt", "state", "selected", "failure_signature", "log", "seed_id"),
              attempts)
    atomic_json(directory / "provenance.json", {
        "cost_currency": "2018 USD", "boundary": "B31B capture island at the partial-condenser outlet unless labeled",
        "cost_maturity": "AACE Class 4 conceptual estimate", "packing_cost": "B&V packing-volume proxy",
        "hsl_acknowledgment": "HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/",
        "basins": basins, "case_provenance": {key: record.get("provenance") for key, record in records.items()},
        "case_specifications": {key: record.get("specification") for key, record in records.items()},
        "missing_cases": [f"{model}_{case}" for model in MODELS for case in CAMPAIGN_CASES
                          if f"{model}_{case}" not in records],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=RUN)
    args = parser.parse_args()
    source = args.input_dir or (args.output_dir if (args.output_dir / "attempts").is_dir() else RETAINED)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summarize(args.output_dir, source)


if __name__ == "__main__":
    main()
