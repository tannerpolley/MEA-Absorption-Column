"""Summarize fit-A axial mesh refinement from the retained Case 1C–7C attempts."""

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
FIT_A = RUNS / "chapter3_mea_20261128" / "twelve_state"
CORRECTED = RUNS / "issue94_twelve_state"
DESIGN = RUNS.parents[2] / "absorber_optimization" / "results/runs/fitA_3c"
NODES = (17, 33, 65, 129)
Z_OVER_H = np.array([0., .2, .4, .6, .8, .85, .9, .95, 1.])


def read(path):
    return json.loads(path.read_text())


def relative(path):
    return str(path.resolve().relative_to(Path.cwd()))


def convergence(nodes, values):
    """Use uniform halving of the cosine-grid parameter, even on a nonuniform bed."""
    assert all(fine - 1 == 2 * (coarse - 1) for coarse, fine in zip(nodes, nodes[1:]))
    changes = np.diff(values)
    orders = [
        math.log2(abs(coarse / fine)) if coarse * fine > 0 else None
        for coarse, fine in zip(changes, changes[1:])
    ]
    limit_p1 = values[-1] + changes[-1]
    limit = values[-1] + changes[-1] / (2 ** orders[-1] - 1) if (orders[-1] or 0) > 0 else None
    return dict(nodes=nodes, values=values, signed_changes=changes.tolist(), observed_orders=orders,
                richardson_p1=float(limit_p1), richardson_last_order=limit)


def profile(attempt):
    result = attempt.get("result") or {}
    if result.get("profile") is None:
        return None, None
    return np.asarray(result["grid"]), np.asarray(result["profile"])


def capture(states):
    return float(100 * (1 - states[2, -1] / states[2, 0]))


def profile_quantities(attempt, taps):
    grid, states = profile(attempt)
    if grid is None:
        return None
    height = grid[-1]
    dx = np.diff(grid)
    gas_co2 = np.interp(Z_OVER_H * height, grid, states[2])
    gas_in = states[2, 0]
    liquid_temperature = np.interp(Z_OVER_H * height, grid, states[4])
    vapor_temperature = np.interp(Z_OVER_H * height, grid, states[5])
    gas_change = 100 * (gas_in - gas_co2) / gas_in
    physical = attempt.get("physical_certification") or {}
    sources = physical.get("sources")
    endpoint_source_difference = None
    if sources is not None:
        # The discrete gas balance divides the change per cell by its own length.
        # The difference below compares this source to the nodal trapezoid.
        gas_source = np.asarray(sources)[2]
        defect = np.diff(states[2]) - dx * (gas_source[:-1] + gas_source[1:]) / 2
        endpoint_source_difference = (100 * np.interp(
            Z_OVER_H * height, grid, np.r_[0., np.cumsum(defect)]
        ) / gas_in).tolist()
    return dict(
        nodes=grid.size, height_m=float(height), min_dz_m=float(dx.min()), max_dz_m=float(dx.max()),
        capture_pct=capture(states), z_over_h=Z_OVER_H.tolist(),
        cumulative_co2_uptake_pct_of_feed=gas_change.tolist(),
        cumulative_trapezoidal_gas_balance_defect_pct_of_feed=endpoint_source_difference,
        liquid_temperature_k=liquid_temperature.tolist(), vapor_temperature_k=vapor_temperature.tolist(),
        liquid_peak_k=float(states[4].max()), liquid_peak_z_over_h=float(grid[states[4].argmax()] / height),
        tap_temperature_errors_k=[
            dict(z_over_h=z, liquid_k=float(np.interp(z * height, grid, states[4]) - observed),
                 vapor_k=float(np.interp(z * height, grid, states[5]) - observed))
            for z, observed in taps
        ],
    )


def probe(request, interruption):
    config = read(request)
    run = Path(config["execution"]["output_dir"]) / "attempt.json"
    log = request.with_name(request.name.removesuffix("_request.json") + ".log")
    text = log.read_text()
    timing = re.search(r"elapsed_s=([\d.]+) user_s=([\d.]+) system_s=([\d.]+) peak_rss_kib=(\d+) exit=(\d+)", text)
    has_attempt = run.exists() and "158b42d" not in request.name
    record = dict(request=relative(request), run=relative(run) if has_attempt else None,
                  log=relative(log), method=config["numerics"]["method"],
                  settings=config["numerics"]["solver_settings"],
                  wall_limit_s=config["execution"]["wall_limit_s"])
    if interruption:
        return {**record, **interruption}
    if not timing:
        raise ValueError(f"Missing elapsed and CPU time in {log}")
    elapsed, user, system, rss, exit_code = timing.groups()
    record.update(wall_s=float(elapsed), cpu_s=float(user) + float(system),
                  peak_rss_kib=int(rss), exit_code=int(exit_code))
    if has_attempt:
        attempt = read(run)
        result = attempt.get("result") or {}
        physical = attempt.get("physical_certification") or {}
        certificate_residuals = physical.get("scaled_residual_inf", {})
        subset_checks_pass = (
            config.get("model", {}).get("film_model") == "enhancement_reference"
            and attempt.get("numerical_acceptance") == "accepted"
            and all(certificate_residuals.get(key, math.inf) <= physical["criteria"][key]
                    for key in ("boundary", "material", "energy", "interface"))
            and result["scaled_bound_violation_inf"] <= config["numerics"]["solver_settings"]["tolerance"]
        )
        record.update(
            numerical_acceptance=attempt.get("numerical_acceptance"),
            physical_acceptance=attempt.get("physical_acceptance"),
            execution=attempt["execution"], source_commit=attempt["source_identity"]["commit"],
            failure={key: attempt["failure"].get(key) for key in ("kind", "phase", "message")}
                    if attempt.get("failure") else None,
            solver_status=result.get("status"),
            iterations=result.get("iterations"), scaled_residual_inf=result.get("scaled_residual_inf"),
            solver_times_s={field: result["solver_statistics"][f"t_wall_{field}"]
                            for field in ("total", "nlp_g", "nlp_jac_g")
                            if f"t_wall_{field}" in (result.get("solver_statistics") or {})},
            scaled_bound_violation_inf=result.get("scaled_bound_violation_inf"),
            scaled_physical_residual_inf=certificate_residuals, physical_certification_scope=physical.get("scope"),
            enhancement_subset_checks_pass=subset_checks_pass,
            profile=profile_quantities(attempt, ()) if result.get("profile") is not None else None,
        )
        if result.get("design"):
            design = result["design"]
            record["design"] = {
                "decision": design["decision"], "capture_target": design["parameters"][-1],
                "capture_constraint_mol_s": design["rows"][0],
                "capture_multiplier_per_mol_s": design["lam_g"][-1] / design["row_scale"][0],
                "dsolvent_scale_dcapture_target": -design["lam_p"][-1],
            }
    return record


def verifiable(record):
    return record.get("physical_acceptance") == "accepted" or record.get("enhancement_subset_checks_pass")


def trapezoidal_refinements(probes):
    results = {}
    for name, coarse in probes.items():
        if not name.endswith("_trapezoidal_65") or not verifiable(coarse):
            continue
        fine_name = name.removesuffix("_65") + "_129"
        fine = probes.get(fine_name + "_restarted", probes.get(fine_name, {}))
        if not verifiable(fine):
            continue
        z_coarse, u_coarse = profile(read(Path(coarse["run"])))
        z_fine, u_fine = profile(read(Path(fine["run"])))
        different_nodes = max(abs(np.interp(z_fine, z_coarse, u_coarse[4]) - u_fine[4]))
        shared_nodes = max(abs(u_coarse[4] - u_fine[4, ::2]))
        row = dict(
            capture_pct=[capture(u_coarse), capture(u_fine)],
            max_liquid_temperature_difference_k=float(different_nodes),
            max_liquid_temperature_difference_shared_nodes_k=float(shared_nodes),
        )
        change = row["capture_pct"][1] - row["capture_pct"][0]
        row["capture_change_pp"] = change
        if "design" not in coarse:
            row.update(estimated_fine_capture_error_p2_pp=-change / 3,
                       estimated_coarse_capture_error_p2_pp=-4 * change / 3)
        if "design" in coarse:
            scales = [100 * record["design"]["decision"][0] for record in (coarse, fine)]
            change = scales[1] - scales[0]
            row.update(design_solvent_pct_of_reference=scales, design_solvent_change_pp=change,
                       estimated_coarse_design_solvent_error_p2_pp=-4 * change / 3,
                       estimated_fine_design_solvent_error_p2_pp=-change / 3)
            prefix = name.removesuffix("_65")
            coarsest = probes.get(prefix + "_33", {})
            if coarsest.get("physical_acceptance") == "accepted":
                scale_33 = 100 * coarsest["design"]["decision"][0]
                row["design_refinement"] = convergence((33, 65, 129), [scale_33, *scales])
        results[name.removesuffix("_65")] = row
    return results


def main():
    retained = read(CORRECTED / "summary.json")
    interruptions = read(OUT / "interruptions.json")
    probes = {
        path.name.removesuffix("_request.json"): probe(path, interruptions.get(path.name.removesuffix("_request.json")))
        for path in sorted(OUT.glob("*_request.json"))
    }
    capture_ladders = {
        film: {
            row["case"]: dict(
                **convergence(NODES, row["capture_pct"]),
                measured_capture_pct=row["measured_capture_pct"],
                run_paths=[run["path"] for run in row["runs"]],
            )
            for row in rows
        }
        for film, rows in retained["films"].items()
    }
    design_paths = [DESIGN / folder / "optimum.json" for folder in ("n17", "n33", "n65", "n129_from_sim")]
    design_runs = [read(path) for path in design_paths]
    scales = [100 * r["minimum_liquid_flow_kg_s"] / r["baseline_liquid_flow_kg_s"] for r in design_runs]
    with (FIT_A / "tap_temperatures.csv").open() as file:
        taps = [(float(r["Position"]), float(r["reported_K"])) for r in csv.DictReader(file) if r["case_id"] == "7C"]
    finite_rate_7c = capture_ladders["finite_rate_epcsaft_henry"]["7C"]
    profiles = {
        f"finite_rate_7c_upwind_{n}": profile_quantities(read(Path(path)), taps)
        for n, path in zip(NODES, finite_rate_7c["run_paths"])
    }
    for key, record in probes.items():
        if verifiable(record) and key.startswith(("finite_rate_7c", "enhancement_7c", "manifold_7c")):
            profiles[key] = profile_quantities(read(Path(record["run"])), taps)
    extended = {}
    for film, prefix in (("finite_rate_epcsaft_henry", "finite_rate_7c"), ("enhancement", "enhancement_7c")):
        extra = profiles.get(f"{prefix}_upwind_257")
        if extra:
            extended[film] = convergence((*NODES, 257), capture_ladders[film]["7C"]["values"] + [extra["capture_pct"]])
    design_probe = probes.get("manifold_3c_design_upwind_257", {})
    if design_probe.get("physical_acceptance") == "accepted":
        scales.append(100 * design_probe["design"]["decision"][0])
        design_paths.append(OUT / "manifold_3c_design_upwind_257/attempt.json")
    summary = dict(
        capture_ladders=capture_ladders, capture_7c_extended=extended,
        capture_mae_pp_1c_to_7c=retained["mean_absolute_error_1C_to_7C_pp"],
        capture_mae_pp_2c_to_7c=retained["mean_absolute_error_2C_to_7C_pp"],
        design_3c_minimum_solvent_pct_of_reference=dict(
            **convergence((*NODES, 257) if len(scales) == 5 else NODES, scales),
            baseline_flow_kg_s=design_runs[-1]["baseline_liquid_flow_kg_s"],
            run_paths=[relative(path) for path in design_paths],
        ),
        profiles_7c=profiles, new_probes=probes,
        trapezoidal_refinements=trapezoidal_refinements(probes),
        cpu_hours=(sum(r["cpu_s"] for r in probes.values()) + 1.45) / 3600.,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
