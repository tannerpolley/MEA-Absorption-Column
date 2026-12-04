"""Measure the fixed-bulk film Jacobian and Newton agreement near an IPOPT iterate."""

import argparse
from pathlib import Path

import casadi as ca
import numpy as np

from run import COLUMN, HERE, read, write
from mea_absorption_column.config.column import resolve_column_config


def norm(values):
    return float(np.max(np.abs(values)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--node", type=int, action="append", required=True)
    parser.add_argument("--certificate", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    directory = HERE / "attempts" / args.attempt
    assert not args.output.exists()
    # Use a complete snapshot taken before any assembly work.
    with np.load(args.snapshot or (directory / "best_iterate.npz")) as data:
        flat_x, flat_g = data["x"], data["g"]
    np.savez_compressed(args.output.with_suffix(".npz"), x=flat_x, g=flat_g)
    config = resolve_column_config(read(directory / "request.json"))
    prepared = COLUMN._prepare_conserved_column_in_process(config)
    assembly = prepared["assembly"]
    grid = assembly["coordinate"]
    source = assembly["film_reference"]["scaling"]
    scale_x = np.r_[source["state_scale"][:11], np.ones(len(flat_x) // len(grid) - 11)]
    x = flat_x.reshape((len(scale_x), len(grid)), order="F")
    a = np.r_[source["algebraic_scale"][0], 1., source["algebraic_scale"][2:],
              np.ones(len(scale_x) - 7 - len(source["algebraic_scale"]))]
    packet = {"snapshot_column_inf": norm(flat_g), "nodes": []}
    if args.certificate:
        lower, upper = COLUMN._conserved_state_bounds(COLUMN._conserved_execution_policy(config))
        lower = np.r_[lower[:11], np.full(len(scale_x) - 11, -np.inf)]
        upper = np.r_[upper[:11], np.full(len(scale_x) - 11, np.inf)]
        result = {"profile": x * scale_x[:, None], "grid": grid}
        scales = source | {"algebraic_scale": a, "state_scale": scale_x,
                           "boundary_scale": np.asarray(source["boundary_scale"]),
                           "balance_scale": np.asarray(source["balance_scale"])}
        settings = config.numerics.as_dict()["solver_settings"]
        cert = COLUMN._equilibrium_physical_certification(
            result, assembly, prepared["resolved_inputs"]["parameters"][0],
            lower, upper, scales, settings["tolerance"], settings["quadrature_points"])
        packet["snapshot_certificate"] = {
            "physical_accepted": cert["accepted"], "bounds": cert["original_bounds"]["accepted"],
            "global_energy_residual_W": cert["global_energy_residual_W"],
            "cooler_temperature_max_error_K": cert["cooler_temperature_max_error_K"],
            "scaled_residual_inf": cert["scaled_residual_inf"],
            "film": {name: norm(values) for name, values in cert["species_film"].items()
                     if name.startswith("scaled_")},
        }
    state = ca.MX.sym("scaled_algebraic", len(a))
    context = ca.MX.sym("scaled_bulk_and_node", 8)
    physical = ca.vertcat(context[1:], state) * ca.DM(scale_x)
    g = assembly["node"](context[0], physical)[2] / ca.DM(a)
    value = ca.Function("algebraic_value", [state, context], [g])
    jacobian = ca.Function("algebraic_jacobian", [state, context], [ca.jacobian(g, state)])
    for i in args.node:
        u = x[7:, i]
        z = np.r_[assembly["node_coordinates"][i], x[:7, i]]
        before = np.asarray(value(u, z)).ravel()
        j = np.asarray(jacobian(u, z))
        s = np.linalg.svd(j, compute_uv=False)
        row = np.max(np.abs(j), axis=1)
        jr = j / row[:, None]
        col = np.max(np.abs(jr), axis=0)
        je = jr / col
        se = np.linalg.svd(je, compute_uv=False)
        step = np.linalg.solve(je, -before / row) / col
        trials = []
        for multiplier in (0.125, 0.25, 0.5, 1., 2., 4., 16., 64.):
            requested = multiplier * step
            trial = u + requested
            actual = np.asarray(value(trial, z)).ravel()
            predicted = before + j @ (trial - u)
            trials.append({"multiplier": multiplier, "actual_inf": norm(actual),
                           "predicted_inf": norm(predicted),
                           "nonlinear_minus_linear_inf": norm(actual - predicted),
                           "peak_row": int(np.argmax(np.abs(actual))),
                           "coordinate_change_inf": norm(trial - u)})
        peak = int(np.argmax(np.abs(before)))
        film = [np.asarray(output) for output in assembly["diagnostics"].species_film(
            z[0], x[:, i] * scale_x)]
        phase = assembly["diagnostics"].species_phase
        co2 = phase.solutes.index(phase.co2)
        # Twelve node rows precede the first cell's CO₂ balance.
        cells = range(film[3].shape[1])
        cell = max(cells, key=lambda k: abs(film[3][co2, k]))
        row_index = 12 + 11 * cell
        assert np.isclose(before[row_index], film[3][co2, cell] / film[-1].ravel()[co2],
                          atol=1e-11, rtol=1e-6)
        column = 11 - 7 + len(phase.solutes) * (1 + cell) + co2
        increments = []
        for h in (1e-16, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10):
            plus, minus = u.copy(), u.copy()
            plus[column] += h
            minus[column] -= h
            delta = np.asarray(value(plus, z)).ravel() - np.asarray(value(minus, z)).ravel()
            increments.append({"step": h, "actual_row_change": delta[row_index],
                               "linear_row_change": j[row_index, column] * (plus[column] - minus[column])})
        flux = film[1][co2]
        scale = film[-1].ravel()[co2]
        defect = film[3][co2, cell]
        packet["nodes"].append({"node": i, "height_m": grid[i], "g_inf": norm(before), "peak_row": peak,
                        "co2_film": {"cell": cell, "row": row_index, "scale_mol_m2_s": scale,
                                     "defect_mol_m2_s": defect, "left_flux_mol_m2_s": flux[cell],
                                     "right_flux_mol_m2_s": flux[cell + 1],
                                     "log_ratio_perturbations": increments},
                        "sigma_max": s[0], "sigma_min": s[-1], "condition_2": s[0] / s[-1],
                        "equilibrated_sigma_max": se[0], "equilibrated_sigma_min": se[-1],
                        "equilibrated_condition_2": se[0] / se[-1],
                        "newton_step_inf": norm(step), "trials": trials})
        write(args.output, packet)


if __name__ == "__main__":
    main()
