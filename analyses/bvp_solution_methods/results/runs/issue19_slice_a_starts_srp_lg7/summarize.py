"""Check the retained starts and compare the two SRP-LG7 meshes."""
import csv
from itertools import combinations
import re

import numpy as np

from run_study import JOBS, SRP_CONTINUATIONS, SRP_RETRIES, STARTS, STUDY, read, write


TAP_SOURCE = "analyses/species_film/results/runs/seven_case/temperature_taps.csv"
RESIDUAL_LIMIT = 1e-7
CAPTURE_LIMIT_PP = 0.01
TAP_LIMIT_K = 0.01


def write_table(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (STUDY / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def trial_film_errors(stderr):
    """Count each reported IPOPT evaluation failure once, without traceback copies."""
    return re.findall(r"Assertion error: (.+?)\"\) \[.*ipopt_nlp\.cpp:\d+\]", stderr)


def row_for(label, attempt, identity):
    result = attempt.get("result") or {}
    certificate = attempt["physical_certification"]
    checks = certificate.get("scaled_residual_inf", {})
    profile = (attempt.get("native_profile") or {}).get("state_matrix")
    transport = attempt.get("transport") or (attempt.get("failure") or {}).get("transport") or {}
    errors = trial_film_errors(transport.get("stderr") or "")
    numerical = attempt["numerical_acceptance"] == "accepted"
    bounds = (certificate.get("original_bounds") or {}).get("accepted")
    residual = result.get("scaled_residual_inf")
    inf_pr = (result.get("solver_statistics") or {}).get("iterations", {}).get("inf_pr", [])
    checkpoint = (attempt.get("failure") or {}).get("last_checkpoint") or {}
    continuation = result.get("continuation") or checkpoint.get("continuation") or {}
    completed_stages = [stage["result"] for stage in continuation.get("stages", []) if "result" in stage]
    initial_inf_pr = ((completed_stages[0].get("solver_statistics") or {}).get("iterations", {}).get("inf_pr", [])
                      if completed_stages else inf_pr)
    iterations = (sum(stage.get("iterations") or 0 for stage in completed_stages)
                  if completed_stages else result.get("iterations"))
    case = "3C" if label in STARTS else "SRP-LG7"
    initialization = attempt["config"]["initialization"]
    row = {
        "attempt": label, "case": case, "nodes": attempt["config"]["numerics"]["solver_settings"]["nodes"],
        "initialization_policy": initialization["policy"],
        "seed_capture_fraction": initialization["values"].get("capture_fraction"),
        "seed_temperature_bulge_k": initialization["values"].get("temperature_bulge_k"),
        "execution_status": attempt["execution"]["status"], "ipopt_status": result.get("status"),
        "iterations": iterations, **read(STUDY / "attempts" / f"{label}.timing.json"),
        "continuation_last_accepted_multiplier": continuation.get("last_accepted_source_multiplier"),
        "continuation_completed_stages": len(completed_stages) if continuation else None,
        "continuation_final_stage_iterations": result.get("iterations") if continuation else None,
        "initial_ipopt_primal_inf": initial_inf_pr[0] if initial_inf_pr else None,
        "minimum_final_stage_ipopt_primal_inf": min(inf_pr) if inf_pr else None,
        "scaled_residual_inf": residual, "scaled_bound_violation_inf": result.get("scaled_bound_violation_inf"),
        "bounds_pass": bounds, "column_certificates_pass": certificate.get("accepted"),
        "gate_pass": bool(numerical and bounds and certificate.get("accepted") and residual is not None
                          and residual <= RESIDUAL_LIMIT),
        **{f"certificate_{key}_scaled_inf": value for key, value in checks.items()},
        "capture_percent": (certificate.get("capture") or {}).get("percent"),
        "linear_solver_engine_liquid_feed_probe": identity["engine_liquid_feed"][case],
        "linear_solver_column_plugin_probe": identity["column_ipopt"],
        "film_trial_errors": len(errors), "film_trial_error_messages": " | ".join(errors),
        "native_call_failures": sum(count["failed"] for count in (attempt.get("native_calls") or {}).values()),
        "liquid_actions_inclusive_wall_s": (attempt.get("native_calls") or {}).get("liquid_actions", {}).get("wall_s"),
        "failure_kind": (attempt.get("failure") or {}).get("kind"),
    }
    if profile is not None:
        amine = attempt["resolved_inputs"]["parameters"][0][1]
        row.update(rich_loading_mol_co2_per_mol_mea=profile[0][0] / amine,
                   liquid_peak_k=max(profile[4]), vapor_peak_k=max(profile[5]))
    return row


def compare_starts(attempts, rows):
    with open(TAP_SOURCE) as handle:
        positions = sorted({float(row["z_over_H"]) for row in csv.DictReader(handle) if row["case"] == "3C"})
    default = attempts["3C-default"]
    scale = np.asarray(default["scaling"]["state_scale"])[:, None]
    default_start = np.asarray(default["initial_profile"])
    for label in STARTS:
        attempt = attempts[label]
        grid_equal = attempt["result"]["grid"] == default["result"]["grid"]
        scales_equal = attempt["scaling"] == default["scaling"]
        input_equal = (attempt["resolved_inputs"]["physical_input_sha256"]
                       == default["resolved_inputs"]["physical_input_sha256"])
        policy_equal = (attempt["scaling"]["policy"]["branch_policy"]
                        == default["scaling"]["policy"]["branch_policy"])
        delta = (np.asarray(attempt["initial_profile"]) - default_start) / scale
        rows[label].update(initial_scaled_l2=float(np.linalg.norm(delta)),
                           initial_scaled_inf=float(np.max(np.abs(delta))),
                           common_3c_basis=grid_equal and scales_equal and input_equal and policy_equal)

    profiles, taps = {}, {}
    for label in STARTS:
        native = attempts[label]["native_profile"]
        if native["available"]:
            grid = np.asarray(native["grid"])
            profiles[label] = np.asarray(native["state_matrix"])
            taps[label] = np.array([np.interp(positions, grid / grid[-1], t) for t in profiles[label][4:6]])

    pairs = []
    for a, b in combinations(STARTS, 2):
        pair = {"start_a": a, "start_b": b, "agreement_pass": None}
        if a in profiles and b in profiles and rows[a]["common_3c_basis"] and rows[b]["common_3c_basis"]:
            tap_delta = np.max(np.abs(taps[b] - taps[a]), axis=1)
            capture_delta = abs(rows[b]["capture_percent"] - rows[a]["capture_percent"])
            state_inf = np.max(np.abs((profiles[b] - profiles[a]) / scale))
            pair.update(capture_abs_pp=capture_delta, liquid_tap_max_abs_k=float(tap_delta[0]),
                        vapor_tap_max_abs_k=float(tap_delta[1]), full_profile_scaled_inf=float(state_inf),
                        agreement_pass=bool(capture_delta <= CAPTURE_LIMIT_PP and max(tap_delta) <= TAP_LIMIT_K))
        pairs.append(pair)
    return positions, pairs


def compare_meshes(attempts, rows, labels):
    fields = ("capture_percent", "rich_loading_mol_co2_per_mol_mea", "liquid_peak_k", "vapor_peak_k")
    coarse, fine = (rows[label] for label in labels)
    shifts = {f"{field}_shift": fine[field] - coarse[field] for field in fields
              if coarse.get(field) is not None and fine.get(field) is not None}
    coarse_attempt, fine_attempt = (attempts[label] for label in labels)
    shifts["common_physical_basis"] = (
        coarse_attempt["resolved_inputs"]["physical_input_sha256"] == fine_attempt["resolved_inputs"]["physical_input_sha256"]
        and coarse_attempt["config"]["model"] == fine_attempt["config"]["model"]
        and coarse_attempt["engine"]["actual_sha256"] == fine_attempt["engine"]["actual_sha256"]
        and coarse_attempt["scaling"] == fine_attempt["scaling"]
    )
    before, after = (attempts[label]["native_profile"] for label in labels)
    if before["available"] and after["available"]:
        nested = np.array_equal(before["grid"], after["grid"][::2])
        shifts["nested_grids"] = nested
        if nested:
            delta = np.asarray(after["state_matrix"])[4:6, ::2] - np.asarray(before["state_matrix"])[4:6]
            shifts.update(liquid_max_abs_k_at_shared_nodes=float(np.max(np.abs(delta[0]))),
                          vapor_max_abs_k_at_shared_nodes=float(np.max(np.abs(delta[1]))))
    return shifts


def main():
    attempts = {label: read(STUDY / "attempts" / label / "attempt.json")
                for label in (*JOBS, *SRP_RETRIES, *SRP_CONTINUATIONS)}
    identity = read(STUDY / "linear_solvers.json")
    banner = (STUDY / "linear_solvers.log").read_text()
    identity["column_ipopt"] = re.search(r"running with linear solver (\w+)", banner)[1].lower()
    rows = {label: row_for(label, attempt, identity) for label, attempt in attempts.items()}
    positions, pairs = compare_starts(attempts, rows)
    mesh_labels = [
        next((label for label in (continuation, retry, default) if rows[label]["gate_pass"]), None)
        for continuation, retry, default in zip(SRP_CONTINUATIONS, SRP_RETRIES, JOBS[-2:], strict=True)
    ]
    shifts = compare_meshes(attempts, rows, mesh_labels) if all(mesh_labels) else None
    write_table("attempts.csv", list(rows.values()))
    write_table("3C-pairwise.csv", pairs)
    write(STUDY / "summary.json", {
        "case_3c_start_gate_pass": (all(rows[label]["gate_pass"] for label in STARTS)
                                     and all(pair["agreement_pass"] for pair in pairs)),
        "limits": {"scaled_residual_inf": RESIDUAL_LIMIT, "capture_pp": CAPTURE_LIMIT_PP,
                   "temperature_taps_k": TAP_LIMIT_K},
        "temperature_tap_z_over_h": positions, "temperature_tap_source": TAP_SOURCE,
        "attempts": rows, "case_3c_pairs": pairs, "srp_mesh_attempts": mesh_labels,
        "srp_fine_minus_coarse": shifts,
    })


if __name__ == "__main__":
    main()
