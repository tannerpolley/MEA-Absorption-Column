"""Summarize K4 attempts and evaluate driving force on accepted species profiles."""

import csv
import json
import re

import numpy as np

from run import COLUMN, HERE, PRIOR, read, write
from mea_absorption_column.config.column import resolve_column_config

BASE = "f176deed77575c573b80b6b16e294e587d4d361b"
LIMITS = {"column_inf": 1e-7, "film_inf": 1e-6,
          "energy_abs_W": 0.01, "cooler_abs_K": 1e-5}
FILM = ("scaled_omitted_balance_inf", "scaled_charge", "scaled_current_inf",
        "scaled_element_flux_defect_inf")


def position(profile, node):
    grid = np.asarray(profile["grid"])
    return {"node": int(node), "height_m": float(grid[node]),
            "bed_from_bottom": int(1 + np.count_nonzero(np.diff(grid[:node + 1]) == 0))}


def location_of_constraint(profile, global_row):
    n = len(profile["grid"])
    algebraic_start = 7 * (n - 1)
    algebraic_end = len(profile["state_matrix"]) * n - 7
    if global_row < algebraic_start:
        node, local_row = divmod(global_row, 7)
        kind = "cooler" if profile["grid"][node] == profile["grid"][node + 1] else "balance"
    elif global_row < algebraic_end:
        node, local_row = divmod(global_row - algebraic_start, len(profile["state_matrix"]) - 7)
        kind = "algebraic"
    else:
        return {"kind": "boundary", "row": global_row - algebraic_end}
    return {"kind": kind, "row": local_row, **position(profile, node)}


def read_attempt(directory):
    path = directory / "result" / "attempt.json"
    return read(path if path.exists() else path.with_suffix(".json.gz"))


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def analyze(directory, label, solver, nodes):
    attempt = read_attempt(directory)
    result = attempt.get("result") or {}
    stats = result.get("solver_statistics") or {}
    cert = attempt.get("physical_certification") or {}
    film = cert.get("species_film") or {}
    execution = attempt["execution"]
    failure = attempt.get("failure") or {}
    profile = attempt.get("native_profile") or {}
    iterations = read_log(directory / "iterations.jsonl")
    projection = read_log(directory / "projection.jsonl")
    if iterations and result.get("profile") is not None:
        np.testing.assert_allclose(iterations[-1]["g_inf"], result["scaled_residual_inf"],
                                   rtol=1e-8, atol=1e-12)
    film_values = {key: float(np.max(np.abs(film[key]))) for key in FILM if key in film}
    values = {
        "label": label, "outer_linear_solver": solver, "nodes_per_bed": nodes,
        "wall_limit_s": attempt["config"]["execution"]["wall_limit_s"],
        "runtime_s": execution.get("runtime_s"), "execution": execution["status"],
        "termination": result.get("status") or failure.get("kind"),
        "phase": failure.get("phase"),
        "numerical": attempt["numerical_acceptance"], "physical": attempt["physical_acceptance"],
        "iterations": result.get("iterations"),
        "column_inf": result.get("scaled_residual_inf"),
        "film_inf": max(film_values.values(), default=None),
        "energy_abs_W": abs(cert["global_energy_residual_W"]) if "global_energy_residual_W" in cert else None,
        "cooler_abs_K": cert.get("cooler_temperature_max_error_K"),
        "bounds": (cert.get("original_bounds") or {}).get("accepted"),
        "native_film_call_s": (attempt.get("native_calls", {}).get("film_actions") or {}).get("wall_s"),
        "outer_solver_s": stats.get("t_wall_total"), "outer_solver_cpu_s": stats.get("t_proc_total"),
        "constraint_s": stats.get("t_wall_nlp_g"), "jacobian_s": stats.get("t_wall_nlp_jac_g"),
    }
    values["all_gates_pass"] = (
        values["numerical"] == values["physical"] == "accepted" and values["bounds"] is True
        and all(values[key] is not None and values[key] <= cap for key, cap in LIMITS.items()))
    detail = {"film_certificates": film_values,
              "physical_input_sha256": (attempt.get("resolved_inputs") or {}).get("physical_input_sha256"),
              "engine_wheel_sha256": (attempt.get("engine") or {}).get("actual_sha256")}
    if stats.get("t_wall_total") is not None:
        detail["outer_other_wall_s"] = (
            stats["t_wall_total"] - stats["t_wall_nlp_jac_g"] - stats["t_wall_nlp_g"])
    transport = failure.get("transport") or {}
    if transport.get("stderr"):
        stderr = transport["stderr"]
        checkpoint = failure.get("last_checkpoint") or {}
        seed = checkpoint.get("initial_profile")
        reduced = read_attempt(PRIOR / f"reduced_{nodes}")
        if seed is not None:
            layout = {"grid": reduced["native_profile"]["grid"], "state_matrix": seed}
            rows = [int(row) for row in re.findall(r"NaN detected for output g, at \(row (\d+),", stderr)]
            detail["nan_constraint_trials"] = [
                {"global_row": row, **location_of_constraint(layout, row)} for row in rows]
        detail["outside_fit_temperature_warnings"] = stderr.count("kelvin")
    if iterations:
        best = min(iterations, key=lambda row: row["g_inf"])
        detail.update(first_iterate=iterations[0], best_iterate=best, last_iterate=iterations[-1])
        values.update(best_iterate_inf=best["g_inf"], last_iterate_inf=iterations[-1]["g_inf"])
        layout = profile
        if not layout.get("available"):
            grid = read_attempt(PRIOR / f"reduced_{nodes}")["native_profile"]["grid"]
            # The saved trace always uses the same square column system.
            with np.load(directory / "last_iterate.npz") as snapshot:
                size = len(snapshot["x"]) // len(grid)
            layout = {"grid": grid, "state_matrix": range(size)}
        detail["last_peak_location"] = location_of_constraint(layout, iterations[-1]["g_row"])
    if projection:
        detail["projection"] = {
            "nodes_attempted": len(projection), "nodes_adopted": sum(p["adopted"] for p in projection),
            "largest_before": max(projection, key=lambda p: p["before_inf"]),
            "largest_after": max(projection, key=lambda p: p["after_inf"]),
            "sum_node_s": sum(p["seconds"] for p in projection),
        }
    if profile.get("available"):
        algebraic = np.asarray(result["algebraic_residual"])
        scaled = np.abs(algebraic / np.asarray(attempt["scaling"]["algebraic_scale"])[:, None])
        row, i = np.unravel_index(np.argmax(scaled), scaled.shape)
        heat = algebraic[4]
        j = np.argmax(np.abs(heat))
        detail["max_algebraic"] = {"row": int(row), "scaled": float(scaled[row, i]), **position(profile, i)}
        detail["max_interfacial_heat"] = {"residual_W_m2": float(heat[j]), **position(profile, j)}
        detail["alpha_pr"] = (stats.get("iterations") or {}).get("alpha_pr")
        detail["coolers"] = cert.get("coolers")
        if "scaled_charge" in film:
            i = np.argmax(np.abs(film["scaled_charge"]))
            detail["max_film_charge"] = {"scaled": film["scaled_charge"][i], **position(profile, i)}
    if values["all_gates_pass"]:
        liquid_feed = attempt["resolved_inputs"]["parameters"][0]
        conserved = np.asarray(cert["conserved"])
        state = np.asarray(profile["state_matrix"])
        material = conserved[[2, 3]] - conserved[[0, 1]]
        duty_W = sum(cooler["Q_W"] for cooler in cert["coolers"])
        energy = conserved[5] - conserved[4]
        detail["recomputed"] = {
            "material_end_to_end_mol_s": (material[:, -1] - material[:, 0]).tolist(),
            "energy_end_to_end_W": float(energy[-1] - energy[0] + duty_W),
            "cooler_blend_K": [
                float(state[4, i] - ((1. - cooler["phi"]) * state[4, i + 1]
                                      + cooler["phi"] * cooler["T_return_K"]))
                for i, cooler in zip(reversed(result["interface_indices"]), cert["coolers"], strict=True)],
        }
        np.testing.assert_allclose(detail["recomputed"]["energy_end_to_end_W"],
                                   cert["global_energy_residual_W"], atol=1e-9, rtol=0)
        values.update(capture_pct=cert["capture"]["percent"],
                      rich_loading=profile["state_matrix"][0][0] / liquid_feed[1],
                      upper_cooler_kW=cert["coolers"][0]["Q_W"] / 1000,
                      lower_cooler_kW=cert["coolers"][1]["Q_W"] / 1000)
        detail["driving_force"] = driving_force(directory, attempt)
    return values, detail


def driving_force(directory, attempt):
    config = resolve_column_config(read(directory / "request.json"))
    assembly = COLUMN._prepare_conserved_column_in_process(config)["assembly"]
    profile = attempt["native_profile"]
    np.testing.assert_array_equal(assembly["coordinate"], profile["grid"])
    pg, pl = (assembly[key].output_index["fugacity:carbon-dioxide"] for key in ("vapor", "liquid"))
    rows = []
    nodes = attempt["config"]["numerics"]["solver_settings"]["nodes"]
    for index, state in enumerate(np.asarray(profile["state_matrix"]).T):
        liquid, gas = assembly["balance"](state[:8], state[8:11])[3:5]
        surface = attempt["physical_certification"]["species_film"]["nodes"][index]["surface_co2_fugacity_pa"]
        gas, liquid = float(gas[pg]), float(liquid[pl])
        assert np.isfinite([gas, liquid, surface]).all() and min(gas, liquid, surface) > 0
        rows.append({"node": index, "bed_from_bottom": index // nodes + 1,
                     "height_m": profile["grid"][index], "gas_CO2_fugacity_Pa": gas,
                     "bulk_liquid_CO2_fugacity_Pa": liquid, "surface_CO2_fugacity_Pa": surface,
                     "gas_minus_bulk_Pa": gas - liquid, "gas_minus_surface_Pa": gas - surface})
    write_csv(directory / "driving_force.csv", rows)
    return {"bottom": rows[0], "minimum": min(rows, key=lambda row: row["gas_minus_bulk_Pa"])}


def write_csv(path, rows):
    fields = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    directories = [(PRIOR / name, f"issue117_{name}", "mumps", nodes)
                   for name, nodes in (("species_17", 17), ("species_33", 33), ("species_33_projected", 33))]
    for directory in sorted((HERE / "attempts").iterdir()):
        study = read(directory / "study.json")
        directories.append((directory, directory.name, study["linear_solver"], study["nodes"]))
    pairs = [analyze(*spec) for spec in directories]
    rows = [row for row, _ in pairs]
    accepted = {row["nodes_per_bed"]: row for row in rows if row["all_gates_pass"]}
    delta = None
    if set(accepted) == {17, 33}:
        delta = {key: accepted[33][key] - accepted[17][key]
                 for key in ("capture_pct", "rich_loading", "upper_cooler_kW", "lower_cooler_kW")}
        details = {row["nodes_per_bed"]: detail["driving_force"] for row, detail in pairs
                   if row["all_gates_pass"]}
        for at in ("bottom", "minimum"):
            delta[f"{at}_gas_minus_bulk_Pa"] = (details[33][at]["gas_minus_bulk_Pa"]
                                                 - details[17][at]["gas_minus_bulk_Pa"])
    write_csv(HERE / "attempts.csv", rows)
    diagnostics = {path.stem: read(path) for path in HERE.glob("*probe*.json")}
    write(HERE / "summary.json", {"case": "K4", "base_commit": BASE, "gates": LIMITS,
                                 "attempts": [row | detail for row, detail in pairs],
                                 "jacobian_probes": diagnostics,
                                 "mesh_delta_33_minus_17": delta})


if __name__ == "__main__":
    main()
