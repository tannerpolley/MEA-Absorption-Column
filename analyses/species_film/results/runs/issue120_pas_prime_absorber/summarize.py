"""Score matched observations and preserve every column disposition."""

import csv
import json
from pathlib import Path

import numpy as np

from columns import CASES, INTERCOOLED, ONE_BED, PART2, PART3, RUN, digest, read
from dugas import CONTROL, OUTPUT, P0_OUTPUT
from calibrate_dugas import HOLDOUT, read_lines, slope_error, statistics

ARMS = ("P0 (Fit A)", "PAS′ fixed", "PAS′ refit")
BASIS = ("case_id", "data_type", "feed_ids", "gas_flow_basis", "vapor_composition_mode",
         "parameters", "physical_input_sha256", "raw_input", "conserved_policy")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dugas():
    groups, predictions, diagnostics = [], [], []
    for label, directory in (("P0 (Fit A)", P0_OUTPUT), ("PAS′ refit", OUTPUT)):
        profile = read(directory / "profile.json")
        for group in range(8):
            frozen, = read_lines(directory / f"bounded_{group}.jsonl")
            for name in ("profile", "bounded"):
                records = read_lines(directory / f"{name}_{group}.jsonl")
                solves = [solve for row in records for solve in row["solves"]]
                diagnostics.append(dict(
                    arm=label, group=group, stage=name, samples=len(records), solves=len(solves),
                    failed_solves=sum(not solve["accepted"] for solve in solves),
                    **{f"max_{key}": max(float(np.max(np.abs(solve[key]))) for solve in solves) for key in (
                        "residual_inf", "omitted_balance_scaled", "charge_scaled", "current_scaled",
                        "element_flux_defect_scaled")},
                ))
            stats = statistics(frozen)
            groups.append(dict(arm=label, group=group, split="holdout" if group in HOLDOUT else "train",
                               multiplier=frozen["multiplier"],
                               group_multiplier=profile["group_best_multipliers"][str(group)]["multiplier"],
                               slope_error_fraction=slope_error(stats), **stats))
            predictions.extend(dict(arm=label, group=group, **row) for row in frozen["rows"])
    write_csv(RUN / "dugas_groups.csv", groups)
    write_csv(RUN / "dugas_predictions.csv", predictions)
    write_csv(RUN / "dugas_checks.csv", diagnostics)
    archived, replayed = (read(d / "profile.json") for d in (CONTROL, P0_OUTPUT))
    key = "bounded_multiplier"
    bound = "leave_one_training_group_out_range"
    max_changes = {}
    for group in range(8):
        frozen = [read_lines(d / f"bounded_{group}.jsonl")[0] for d in (CONTROL, P0_OUTPUT)]
        for prior, replay in zip(*(r["rows"] for r in frozen), strict=True):
            field = "predicted_flux_mol_m2_s"
            max_changes[group] = max(max_changes.get(group, 0.), abs(prior[field] - replay[field]))
    comparison = dict(
        archived_multiplier=archived[key], replayed_multiplier=replayed[key],
        archived_logo_range=archived[bound], replayed_logo_range=replayed[bound],
        max_flux_difference_by_group_mol_m2_s=max_changes,
    )
    (RUN / "dugas_p0_parity.json").write_text(json.dumps(comparison, indent=2) + "\n")


def observations(case):
    if case in ONE_BED:
        rows = [r for r in csv_rows(PART2 / "temperature_taps.csv") if
                r["case"] == case and r["solve"] == "fit_a"]
        assert len(rows) == 5
        return np.array([float(r["z_over_H"]) for r in rows]), np.array([float(r["observed_K"]) for r in rows])
    if case == "3A":
        rows = [r for r in csv_rows(PART3 / "3A_taps.csv") if r["arm"] == "fit_a_species"]
        assert len(rows) == 12
        return 1 - np.array([float(r["relative_depth"]) for r in rows]), np.array([float(r["measured_K"]) for r in rows])
    return [], []


def stats(path, case, arm, observed_capture, tap_rows, control=None):
    attempt = read(path)
    r = attempt.get("result") or {}
    c = attempt.get("physical_certification") or {}
    n = attempt["config"]["numerics"]["solver_settings"]
    film = c.get("species_film") or {}
    success = attempt["numerical_acceptance"] == attempt["physical_acceptance"] == "accepted"
    row = dict(case=case, arm=arm, attempt=str(path), sha256=digest(path), observed_capture_pct=observed_capture,
               numerical_acceptance=attempt["numerical_acceptance"], physical_acceptance=attempt["physical_acceptance"],
               execution=attempt["execution"]["status"], runtime_s=attempt["execution"].get("runtime_s"),
               failure=(attempt.get("failure") or {}).get("message"), solver_status=r.get("status"),
               iterations=r.get("iterations"), axial_nodes=n["nodes"], film_cells=n.get("film_cells"),
               rate_multiplier=n.get("film_rate_multiplier"), linear_solver=r.get("engine_liquid_linear_solver")
               or (r.get("engine_cost") or {}).get("liquid", {}).get("linear_solver"),
               column_scaled_residual_inf=r.get("scaled_residual_inf"),
               global_energy_defect_W=c.get("global_energy_residual_W"),
               max_cooler_blend_error_K=c.get("cooler_temperature_max_error_K"))
    for key, val in c.get("scaled_residual_inf", {}).items():
        row[f"column_{key}_scaled_residual"] = val
    for key, val in film.items():
        if key.startswith("scaled_"):
            row[f"film_{key}"] = float(np.max(np.abs(val)))
    if (capture := c.get("capture")) is not None:
        row.update(capture_pct=capture["percent"], capture_error_pp=capture["percent"] - observed_capture)
    if control is not None and success and arm != "PAS′ seed":
        original = control["config"]["numerics"]
        original_settings = {"liquid_density_source": "solved_state", **original["solver_settings"]}
        normalized = {**n, "film_rate_multiplier": original_settings["film_rate_multiplier"]}
        row["common_basis"] = (
            normalized == original_settings and
            attempt["config"]["numerics"]["method"] == original["method"] and
            attempt["config"]["model"] == control["config"]["model"] and
            attempt["engine"]["actual_sha256"] == control["engine"]["actual_sha256"] and
            attempt["native_profile"]["grid"] == control["native_profile"]["grid"] and
            all(attempt["resolved_inputs"].get(k) == control["resolved_inputs"].get(k) for k in BASIS)
        )
    points, measured = observations(case)
    row["tap_count"] = 0
    if len(points) and (native := attempt.get("native_profile")) and native["available"]:
        grid = np.asarray(native["grid"])
        liquid, gas = (np.interp(points * grid[-1], grid, phase) for phase in native["state_matrix"][4:6])
        for pos, obs, liq, vap in zip(points, measured, liquid, gas, strict=True):
            tap_rows.append(dict(case=case, arm=arm, z_over_H=pos, measured_K=obs, liquid_K=liq, gas_K=vap))
        row.update(tap_count=len(points), liquid_tap_rmse_K=float(np.sqrt(np.mean((liquid - measured)**2))),
                   gas_tap_rmse_K=float(np.sqrt(np.mean((gas - measured)**2))))
    return row


def nccc():
    controls = {
        r["case"]: r for r in csv_rows(PART2 / "summary.csv") + csv_rows(PART3 / "summary.csv")
        if r["arm"] in ("fit_a", "fit_a_species")
    }
    rows, tap_rows = [], []
    for case in CASES:
        baseline = controls[case]
        observed = float(baseline.get("observed_capture_pct") or baseline["measured_capture_pct"])
        control_path = Path(baseline["attempt"])
        control = read(control_path)
        rows.append(stats(control_path, case, ARMS[0], observed, tap_rows))
        for stage, arm in (("reduced", "PAS′ seed"), ("fixed", ARMS[1]), ("refit", ARMS[2])):
            folder = RUN / "columns" / case / stage
            path = folder / "attempt.json"
            if not path.exists():
                path = path.with_suffix(".json.gz")
            if path.exists():
                rows.append(stats(path, case, arm, observed, tap_rows, control))
                continue
            log = folder.with_suffix(".log")
            rows.append(dict(case=case, arm=arm, observed_capture_pct=observed,
                             execution="no attempt", failure=log.read_text().strip() if log.exists()
                             else "No attempt record; see candidate seed disposition and campaign log"))
    write_csv(RUN / "summary.csv", rows)
    write_csv(RUN / "temperature_taps.csv", tap_rows)


if __name__ == "__main__":
    dugas()
    nccc()
