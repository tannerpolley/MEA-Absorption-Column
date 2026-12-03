"""Check analytic film limits and isothermal finite-volume refinement."""
import argparse
import json
from pathlib import Path

import casadi as ca
import numpy as np
from scipy.sparse.linalg import spsolve

from check_equilibrium import EPS100
from film_cases import ROOT, FilmCases, FilmSolve, conservation
from mea_absorption_column.Transport.Species_Film import face_flux, film_faces
from wetted_wall import ATM_PA, dugas_group, settings


def neutral_slabs():
    records = []
    for cells in (24, 48, 96):
        for hatta in (0., 1., 6., 37., 93., 178.):
            faces = film_faces(cells, hatta)
            positions = np.r_[0., (faces[1:] + faces[:-1]) / 2, 1.]
            distances = np.diff(positions)
            # D = thickness = c_surface = 1. Fick's law is the neutral limit
            # of the logarithmic mean activity-gradient operator.
            trial = ca.MX.sym("concentrations", cells)
            values = ca.vertcat(1., trial, 0.)
            flux = -(values[1:] - values[:-1]) / distances
            residual = flux[1:] - flux[:-1] + hatta**2 * np.diff(faces) * trial
            linear = ca.Function("neutral", [trial], [residual, ca.jacobian(residual, trial)])
            rhs, lhs = linear(np.zeros(cells))
            c = spsolve(lhs.sparse().tocsc(), -rhs.full().ravel())
            flux = -np.diff(np.r_[1., c, 0.]) / distances
            analytic = hatta / np.tanh(hatta) if hatta else 1.
            records.append({"cells": cells, "hatta": hatta, "flux": flux[0],
                            "analytic": analytic, "relative_error": abs(flux[0] / analytic - 1)})
    x = np.linspace(0, 1, 17)
    slab = []
    for drive in (-.5, .5):
        c = ca.DM([2 + drive * (1 - x)])
        flux = face_flux(c, ca.log(c), ca.DM(1), ca.DM(0), ca.DM(np.diff(x))).full().ravel()
        # Unit enhancement and equal Henry slope. Solve the gas and film
        # flux continuity using their separate expressions.
        henry, kg = 3.2, .3
        cb = 2.
        gas = henry * cb + drive
        ci = ca.MX.sym("interfacial_concentration")
        c_profile = cb + (ci - cb) * ca.DM([1 - x])
        film = face_flux(c_profile, ca.log(c_profile), ca.DM(1), ca.DM(0), ca.DM(np.diff(x)))
        residual = ca.Function("reaction_off", [ci], [film[0, 0] - kg * (gas - henry * ci)])
        solve = ca.rootfinder("gas_resistance", "newton", residual)
        interface = float(solve(cb))
        predicted = kg * (gas - henry * interface)
        expected = drive / (1 / kg + henry)
        slab.append({"drive": drive, "neutral_flux_normalized_error": float(np.max(abs(flux - drive)) / abs(drive)),
                     "two_resistance_flux": predicted, "analytic_two_resistance_flux": expected,
                     "two_resistance_normalized_error": abs(predicted - expected) / abs(drive / henry)})
    return {"slab": slab, "pseudo_first_order_mesh": records,
            "neutral_limit": EPS100, "two_resistance_limit": 1e-6, "pseudo_first_order_limit": .01}


def reaction_off(cases, log):
    kl, kg = 1e-4, 2e-6
    case = cases.case(313.15, 109500., .252, 7., kl)
    case["hatta"] = 0.
    solver = FilmSolve(cases.phase, 24, case)
    phase = cases.phase
    bulk = case["bulk"]
    feed = np.r_[case["tp"], .252, 1., 1 / (7. * phase.liquid.molar_masses[phase.water])]
    liquid = phase.liquid
    state = np.asarray(liquid(feed)).ravel()
    amounts, density = state[:len(phase.feed_ids)], state[liquid.output_index["molar-density"]]
    tangent = liquid.actions(feed, liquid.state_observables, (liquid.co2_input,))
    da, drho = tangent[:len(amounts)], tangent[-1]
    dc = (density * da[0] + amounts[0] * drho) / amounts.sum() - bulk.concentrations[0] * da.sum() / amounts.sum()
    equilibrium_slope = bulk.fugacity_pa * tangent[len(amounts)] / dc
    f_over_c = bulk.fugacity_pa / bulk.concentrations[0]
    # Independent tangent from pressure-closed states with only molecular CO₂
    # added or removed. No speciation equations are solved for these states.
    x = bulk.concentrations / bulk.concentrations.sum()
    endpoints = []
    property_at_point = phase.property_callback(1)
    for sign in (-1, 1):
        composition = x.copy()
        composition[0] *= 1 + sign * 1e-3
        composition /= composition.sum()
        properties = np.asarray(property_at_point(np.r_[case["tp"], composition])).ravel()
        endpoints.append([composition[0] * properties[-1], np.exp(properties[0])])
    delta_c, delta_a = np.subtract(*endpoints[::-1])
    henry = delta_a / delta_c * phase.liquid._gas_constant * case["tp"][0]
    rows = []
    for direction in (-1, 1):
        drive = direction * 1e-4 * bulk.fugacity_pa
        _, values, result = solver.solve(bulk.fugacity_pa + drive, kg, log, 30., multiplier=0.)
        expected = drive / (1 / kg + henry / kl)
        scale = kl * abs(drive) / henry
        equilibrium_expected = drive / (1 / kg + equilibrium_slope / kl)
        previous_activity_expected = drive / (1 / kg + f_over_c / kl)
        equilibrium_scale = kl * abs(drive) / equilibrium_slope
        rows.append(result | conservation(solver, values) | {
            "drive_pa": drive, "fixed_background_df_dc_pa_m3_mol": henry,
            "equilibrium_loading_df_dc_pa_m3_mol": equilibrium_slope, "bulk_f_over_c_pa_m3_mol": f_over_c,
            "equilibrium_loading_gamma_co2": equilibrium_slope / f_over_c,
            "equilibrium_loading_flux_mol_m2_s": equilibrium_expected,
            "previous_equilibrium_loading_normalized_difference": (
                abs(previous_activity_expected - equilibrium_expected) / equilibrium_scale),
            "linear_two_resistance_flux_mol_m2_s": expected, "imposed_diffusive_scale_mol_m2_s": scale,
            "normalized_error": abs(result["surface_flux"] - expected) / scale,
            "df_dc_reference_accepted": bool(abs(result["surface_flux"] - expected) / scale <= 1e-6),
        })
    return rows


def phase_properties(cases):
    """Cross-check fixed-composition values and exact neutral-tangent actions."""
    phase = cases.phase
    records = []
    for temperature, loading in ((313.15, .20), (333.15, .35), (350., .50)):
        pressure = 109500.
        feed = (loading, 1., .7 / .3 * phase.liquid.molar_masses[1] / phase.liquid.molar_masses[2])
        phase.bulk(temperature, pressure, feed)
        inputs = (temperature, pressure, *feed)
        _, native = phase.liquid.solve(inputs)
        x = np.array(native.phase_mole_fractions(0))
        center = np.r_[temperature, pressure, x]
        fixed = phase.actions(center, ())
        reference = phase.liquid.actions(inputs, phase.liquid.log_activities)
        actions = []
        gamma = np.asarray(phase.thermodynamic_factors(center)).ravel()
        gamma_actions = []
        for j, h in ((0, 1e-2), (1, 100.), (3, 1e-5), (6, 1e-5)):
            direction = phase._direction(j)
            step = h * np.r_[direction.temperature, direction.pressure, direction.composition]
            exact = phase.thermodynamic_factors.evaluate(center, (j,))
            numerical = (phase.thermodynamic_factors.evaluate(center + step)
                         - phase.thermodynamic_factors.evaluate(center - step)) / (2 * h)
            difference = float(np.max(abs(exact - numerical) / np.maximum(1., abs(numerical))))
            gamma_actions.append({"input_index": j, "step": h, "native_action": exact.tolist(),
                                  "numerical_action": numerical.tolist(), "maximum_scaled_difference": difference})
        for left, right in ((0, 1), (1, 2), (4, 5)):
            # Equal-charge exchanges are on the exact isobaric simplex tangent.
            dx = np.zeros(len(x))
            dx[left], dx[right] = 1., -1.
            direction = np.r_[0., 0., dx]
            exact = phase.actions(center, (), (left + 2,)) - phase.actions(center, (), (right + 2,))
            for fraction in (1e-2, 3e-3, 1e-3):
                h = fraction * min(x[left], x[right])
                central = (phase.actions(center + h * direction, ()) -
                           phase.actions(center - h * direction, ())) / (2 * h)
                actions.append({"species_exchange": [phase.feed_ids[left], phase.feed_ids[right]],
                                "step_mole_fraction": h, "native_action": exact.tolist(),
                                "numerical_action": central.tolist(),
                                "maximum_scaled_difference": float(np.max(abs(central - exact)
                                                                          / np.maximum(1, abs(exact))))})
        records.append({"temperature_K": temperature, "loading": loading, "pressure_pa": pressure,
                        "fixed_phase_log_activities": fixed[:-1].tolist(),
                        "native_equilibrium_log_activities": reference.tolist(),
                        "molar_density_defect": float(fixed[-1] - native.molar_densities[0]),
                        "maximum_log_activity_defect": float(max(abs(fixed[:-1] - reference))),
                        "actions": actions, "neutral_thermodynamic_factors": gamma.tolist(),
                        "neutral_thermodynamic_factor_actions": gamma_actions})
    return records


def audit_fast(cases, output):
    """Re-evaluate the worst scaled rows of the high-rate 60 °C holdout."""
    rows = settings()[-6:]
    pressure = ATM_PA + rows[0]["pressure_psig"] * 6894.757293168
    case = cases.case(333.15, pressure, .496, 7., rows[0]["product_kl_m_s"])
    case["hatta"] *= np.sqrt(1e7)
    rows = []
    with (output / "fast_holdout_audit_solves.jsonl").open("w") as log:
        for cells, equilibrium, gas in ((48, False, 0.), (96, False, 38452.), (96, True, 0.)):
            solver = FilmSolve(cases.phase, cells, case, equilibrium=equilibrium, finite_rate_sources=not equilibrium)
            _, values, result = solver.solve(gas, 2.16e-6, log, 30., 1e7)
            rows.append(result | conservation(solver, values) | {
                "min_face_center_distance_m": float(case["thickness"] * solver.faces[1] / 2),
                "maximum_cell_balance_defect_mol_m2_s": float(np.max(np.abs(values[3].full()))),
            })
    (output / "fast_holdout_audit.json").write_text(json.dumps(rows, indent=2) + "\n")


def column_states(cases, log, output):
    from mea_absorption_column.column import _prepare_conserved_column_in_process
    from mea_absorption_column.config.column import resolve_column_config
    from mea_absorption_column.Properties.Transport_Properties import diffusivity, viscosity

    source = ROOT / "analyses/nccc_validation/results/runs/issue109_twelve_state/baseline/finite_rate/3C"
    attempt = json.loads((source / "n129/attempt.json").read_text())
    request = json.loads((source / "n129.request.json").read_text())
    inputs = ROOT / "analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/inputs"
    request["case"].pop("physical_input_file")
    request["dependencies"].update(thermodynamics_input=str(inputs / "thermodynamics.json"),
                                   transport_input=str(inputs / "3C.transport.json"))
    assembly = _prepare_conserved_column_in_process(resolve_column_config(request))["assembly"]
    records = []
    feed = np.array(attempt["resolved_inputs"]["parameters"][0])
    for end, u in zip(("rich", "lean"), np.array(attempt["native_profile"]["state_matrix"]).T[[0, -1]], strict=True):
        temperature, pressure = u[[4, 6]]
        local_flow = np.array([u[0], feed[1], u[1]])
        masses = np.array(assembly["liquid"].molar_masses[:3])
        wt = local_flow * masses
        x = local_flow / local_flow.sum()
        eta, _ = viscosity(temperature, x, *wt[1:])
        liquid = np.array(assembly["liquid"](np.r_[temperature, pressure, local_flow])).ravel()
        rho = local_flow.sum() * liquid[11] / liquid[:9].sum()
        old_d = diffusivity(temperature, x, pressure, eta, rho)[0]
        coefficients = assembly["diagnostics"](u)
        kg = float(coefficients[3][0])
        kl = old_d / float(coefficients[2])
        gas = float(coefficients[7]) + u[8] / kg
        case = cases.case(temperature, pressure, x[0] / x[1], local_flow[1] / wt[2], kl)
        for cells in (24, 48, 96):
            solver = FilmSolve(cases.phase, cells, case, surface_water_flux=u[9])
            _, values, result = solver.solve(gas, kg, log, 30.)
            records.append(result | conservation(solver, values) | {
                "end": end, "T_K": temperature, "pressure_pa": pressure, "loading": x[0] / x[1],
                "kl_m_s": kl, "hatta": case["hatta"], "reduced_flux": u[8],
            })
    (output / "three_c.json").write_text(json.dumps(records, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("analytic", "3c", "dugas", "fast", "equilibrium", "phase", "fast-audit"))
    parser.add_argument("--group", type=int)
    parser.add_argument("--fast-factor", type=float, default=1000.)
    parser.add_argument("--fast-cells", type=int, choices=(24, 48), default=48)
    parser.add_argument("--mesh-factor", type=float)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "analytic":
        record = neutral_slabs()
        with (args.output / "reaction_off_solves.jsonl").open("w") as log:
            record["reaction_off_assembled"] = reaction_off(FilmCases(), log)
        (args.output / "analytic.json").write_text(json.dumps(record, indent=2) + "\n")
        assert max(row["neutral_flux_normalized_error"] for row in record["slab"]) <= EPS100
        assert max(row["two_resistance_normalized_error"] for row in record["slab"]) <= 1e-6
        assert max(row["relative_error"] for row in record["pseudo_first_order_mesh"] if row["cells"] == 96) <= .01
        assert all(row["accepted"] for row in record["reaction_off_assembled"])
        assert all(row["df_dc_reference_accepted"] for row in record["reaction_off_assembled"])
        return
    cases = FilmCases()
    if args.mode == "phase":
        record = phase_properties(cases)
        (args.output / "phase_properties.json").write_text(json.dumps(record, indent=2) + "\n")
    elif args.mode == "fast-audit":
        audit_fast(cases, args.output)
    elif args.mode == "3c":
        with (args.output / "three_c_solves.jsonl").open("w") as log:
            column_states(cases, log, args.output)
    else:
        rows = settings()
        rows = rows[6 * args.group: 6 * (args.group + 1)]
        with (args.output / f"{args.mode}_{args.group}_solves.jsonl").open("w") as log, (
                args.output / f"{args.mode}_{args.group}.jsonl").open("w") as record:
            if args.mode == "dugas":
                experiments = [(cells, 1., False) for cells in (24, 48, 96)]
            elif args.mode == "equilibrium":
                experiments = [(48, 1e4, True), (96, 1e4, True), (96, 1e5, True)]
            else:
                factor = args.fast_factor
                n = args.fast_cells
                experiments = [(n, factor / 10, False), (n, factor, False),
                               (2 * n, factor, False), (96, factor, True)]
            for cells, multiplier, equilibrium in experiments:
                result = dugas_group(cases, rows, cells, log, multiplier, equilibrium=equilibrium,
                                     include_outlets=args.mode == "dugas",
                                     finite_rate_sources=args.mode == "fast" and not equilibrium,
                                     mesh_multiplier=multiplier if args.mode == "equilibrium" else args.mesh_factor)
                record.write(json.dumps(result) + "\n")
                record.flush()


if __name__ == "__main__":
    main()
