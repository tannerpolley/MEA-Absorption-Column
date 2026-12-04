"""Conditional replay of Puxty's Table 2 regressions with the #114 species film."""

from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER

import argparse
import csv
import json
from math import log1p, pi, sqrt
from pathlib import Path
import signal
import sys
from time import monotonic

import numpy as np
from scipy.constants import g
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN.parent / "issue114_independent_crosschecks"))
from evaluate import (ATM_PA, DATASETS, FILM_TRACE_LOADINGS, ROW_LIMIT_S, SOLVE_LIMIT_S,
                      FilmCases, FilmSolve, bounded_newton, bulk_inputs, csv_out, provenance,
                      solvent_mass_fraction, stop)
from mea_absorption_column.Properties.Transport_Properties import diffusivity, viscosity

SOURCE = json.loads((RUN / "inputs/sources.json").read_text())["puxty2010"]
APPARATUS = SOURCE["apparatus"]
HEIGHT = APPARATUS["height_cm"] * 1e-2
INNER = APPARATUS["inner_diameter_cm"] * 1e-2
OUTER = APPARATUS["outer_diameter_cm"] * 1e-2
AREA = pi * INNER * HEIGHT
LIQUID_FLOW = APPARATUS["liquid_flow_mL_min"] * 1e-6 / 60
GAS_FLOW = APPARATUS["mea_gas_flow_L_min"] * 1e-3 / 60
INLET_PA = np.array(APPARATUS["nominal_inlet_co2_kPa"]) * 1e3
ARMS = {"fit_a": (1., FIT_A_FILM_RATE_MULTIPLIER), "pas": (1., .6430)}


def observations():
    with (RUN / "inputs/puxty.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            yield {key: value if key in ("row_id", "source_locator") else float(value)
                   for key, value in row.items()}


def gas_transport(temperature, gas_constant, flow_basis):
    reference_temperature = temperature if flow_basis == "reactor" else 273.15
    molar_flow = GAS_FLOW * ATM_PA / (gas_constant * reference_temperature)
    velocity = GAS_FLOW * temperature / reference_temperature / (pi * (OUTER**2 - INNER**2) / 4)
    # With just two components the Fuller mixture formula reduces to the
    # binary coefficient at any interior CO₂/N₂ composition.
    d_co2 = diffusivity(temperature, [.5, 0., .5, 0.], ATM_PA, None, None, phase="vapor")[0]
    diameter = OUTER - INNER
    sherwood = 1.075 * (velocity * diameter**2 / (d_co2 * HEIGHT))**.85
    return sherwood * d_co2 / diameter / (gas_constant * temperature), molar_flow


def liquid_transport(reference, inputs):
    temperature, pressure, loading, mea, water = inputs
    _, state = reference.phase.liquid.solve(inputs)
    bulk = reference.phase.bulk(temperature, pressure, [loading, mea, water])
    masses = reference.phase.liquid.molar_masses
    mass_mea, mass_water = mea * masses[1], water * masses[2]
    eta, _ = viscosity(temperature, [loading, mea, water], mass_mea, mass_water)
    rho = state.molar_densities[0] * np.dot(state.phase_mole_fractions(0), masses)
    flow_per_width = LIQUID_FLOW / (pi * INNER)
    thickness = (3 * eta * flow_per_width / (rho * g))**(1 / 3)
    exposure = HEIGHT / (1.5 * flow_per_width / thickness)
    # Only the molecular CO₂ diffusivity is used here. kl cancels from it.
    diffusion = reference.transport.coefficients(
        temperature, np.array([loading, mea, water]), bulk.concentrations, 1.
    )[0][0]
    penetration = diffusion * exposure / thickness**2
    if penetration >= .01:
        raise ValueError(f"Pigford short-contact formula outside its range: {penetration:g}")
    return float(2 * sqrt(diffusion / (pi * exposure))), dict(
        hydraulic_film_thickness_m=thickness, exposure_s=exposure, penetration=penetration,
        liquid_density_kg_m3=rho, liquid_viscosity_Pa_s=eta, co2_diffusivity_m2_s=diffusion,
    )


def log_mean_pressure(inlet, outlet):
    if min(inlet, outlet) <= 0.:
        return 0.  # Continuous limit with one zero endpoint.
    if inlet == outlet:
        return inlet
    return (outlet - inlet) / log1p((outlet - inlet) / inlet)


def gas_sweep(flux, total_mol_s):
    for inlet in INLET_PA:
        start = total_mol_s * inlet / ATM_PA
        inert = total_mol_s - start

        def derivative(_, co2):
            return [-AREA * float(flux(ATM_PA * co2[0] / (inert + co2[0])))]

        integrated = solve_ivp(derivative, (0., 1.), [start], rtol=1e-7, atol=1e-12)
        if not integrated.success:
            raise RuntimeError(integrated.message)
        end = integrated.y[0, -1]
        outlet = ATM_PA * end / (inert + end)
        yield dict(inlet_pa=inlet, predicted_outlet_pa=outlet,
                   representative_co2_pressure_Pa=log_mean_pressure(inlet, outlet),
                   predicted_flux_mol_m2_s=(start - end) / AREA)


def fit_sweep(sweep):
    pressure = [point["representative_co2_pressure_Pa"] for point in sweep]
    flux = [point["predicted_flux_mol_m2_s"] for point in sweep]
    return np.polyfit(pressure, flux, 1)


def prediction_curve(cases, base, pressures, kl, kg, rate, cells, ref, label, log):
    temperature, _, loading, molality = base
    trace = [loading] if loading else [.05, *FILM_TRACE_LOADINGS]
    states = {}
    previous = None
    terminal = {}
    prior_curve = None
    for a in trace:
        started = monotonic()
        case = cases.case(temperature, ATM_PA, a, molality, kl)
        case["hatta"] *= sqrt(rate)
        solver = FilmSolve(cases.phase, cells, case)
        _, bulk_state = cases.phase.liquid.solve(bulk_inputs(cases, temperature, ATM_PA, a, molality))
        bulk_p = case["bulk"].fugacity_pa
        ramp = 1 - np.linspace(0., 1., cells + 1)**4
        terminal = {}
        for side in (pressures[pressures >= bulk_p], pressures[pressures < bulk_p][::-1]):
            warm = solver.initial
            for pressure in side:
                if previous is not None:
                    warm = states[pressure].copy()
                    shift = previous.log_ratios - case["bulk"].log_ratios
                    warm[:8 * (cells + 1)] += (ramp[:, None] * shift).ravel()
                state, result = bounded_newton(solver, pressure, kg, rate, ref, warm)
                accepted = (result["material_residual_inf"] <= 1e-6
                            and result["charge_scaled"] <= 1e-6
                            and result["current_scaled"] <= 1e-6
                            and max(result["element_flux_defect_mol_m2_s"]) <= ref * 1e-6)
                result.update(representative_co2_pressure_Pa=pressure, loading_used_mol_mol=a,
                              bulk_fugacity_Pa=bulk_p, linear_solver=bulk_state.linear_solver,
                              bulk_residual_inf=max(map(abs, bulk_state.residuals)),
                              wall_limit_s=SOLVE_LIMIT_S, trace_stage_elapsed_s=monotonic() - started,
                              status="accepted" if accepted else "residual_target_missed")
                log.write(json.dumps(label | result) + "\n")
                log.flush()
                terminal[pressure] = result
                if accepted:
                    warm = state
                states[pressure] = state
        previous = case["bulk"]
        curve = np.array([terminal[p]["flux_mol_m2_s"] for p in pressures])
        if len(trace) > 1 and a == trace[-2]:
            prior_curve = curve
    return curve, list(terminal.values()), prior_curve


def compare_row(cases, reference, row, arm, log):
    temperature, a = row["temperature_K"], row["loading_mol_mol"]
    pressure = ATM_PA
    molality = solvent_mass_fraction(row["unloaded_mea_mass_pct"], cases.phase.liquid.molar_masses)
    inputs = bulk_inputs(reference, temperature, pressure, a or FILM_TRACE_LOADINGS[-1], molality)
    kl, liquid = liquid_transport(reference, inputs)
    kg, total = gas_transport(temperature, cases.phase.liquid._gas_constant, arm["gas_flow_basis"])
    observed_kg = row["kg_overall_mmol_m2_s_kPa"]
    obs_intercept = row["intercept_mmol_m2_s"]
    # The source slope × 10⁻⁶ is a scale for Newton weighting only.
    ref = max(kg, observed_kg * 1e-6) * max(INLET_PA)
    pressures = np.linspace(0., max(INLET_PA), arm["pressure_points"])
    curve, solves, prior_curve = prediction_curve(
        cases, (temperature, pressure, a, molality), pressures, kl, kg, arm["multiplier"],
        arm["cells"], ref, arm | row, log,
    )
    sweep = list(gas_sweep(PchipInterpolator(pressures, curve), total))
    slope, intercept = fit_sweep(sweep)
    for point in sweep:
        point["table2_regression_flux_mol_m2_s"] = (
            observed_kg * 1e-6 * point["representative_co2_pressure_Pa"] + obs_intercept * 1e-3)
    terminal_accepted = sum(s["status"] == "accepted" for s in solves)
    info = dict(row_id=row["row_id"], temperature_K=temperature, loading_mol_mol=a,
                mea_molality_mol_kg_water=molality, kl_m_s=kl, kg_mol_m2_s_Pa=kg,
                total_pressure_Pa=pressure, gas_total_mol_s=total, **liquid,
                linear_solver=solves[-1]["linear_solver"], terminal_accepted=terminal_accepted,
                terminal_attempted=len(solves),
                max_material_residual=max(s["material_residual_inf"] for s in solves),
                max_gas_flux_defect_mol_m2_s=max(abs(s["gas_flux_defect_mol_m2_s"]) for s in solves),
                max_element_flux_defect_mol_m2_s=max(max(s["element_flux_defect_mol_m2_s"]) for s in solves),
                max_trace_flux_change_mol_m2_s=max(abs(curve - prior_curve)) if prior_curve is not None else None,
                observed_kg_mmol_m2_s_kPa=observed_kg,
                observed_intercept_mmol_m2_s=obs_intercept,
                observed_regression_zero_kPa=-obs_intercept / observed_kg,
                bulk_fugacity_Pa=solves[-1]["bulk_fugacity_Pa"],
                predicted_kg_mmol_m2_s_kPa=slope * 1e6,
                predicted_intercept_mmol_m2_s=intercept * 1e3,
                predicted_regression_zero_kPa=-intercept / slope / 1e3,
                status="accepted" if terminal_accepted == len(solves) else "residual_target_missed")
    return info, sweep


def run(args):
    model = args.model
    multiplier = ARMS[model][args.scaled]
    arm = dict(model=model, multiplier=multiplier, cells=args.cells,
               pressure_points=args.pressure_points, gas_flow_basis=args.gas_flow_basis)
    name = f"{model}_{multiplier:g}_{args.cells}_{args.pressure_points}_{args.gas_flow_basis}"
    args.output.mkdir(parents=True, exist_ok=True)
    cases = FilmCases(DATASETS[model])
    reference = FilmCases(DATASETS["fit_a"]) if model != "fit_a" else cases
    results = []
    sweeps = []
    signal.signal(signal.SIGALRM, stop)
    with (args.output / f"film_{name}.jsonl").open("w") as log:
        for row in observations():
            if args.rows and row["row_id"] not in args.rows:
                continue
            signal.setitimer(signal.ITIMER_REAL, args.row_wall_limit)
            try:
                result, sweep = compare_row(cases, reference, row, arm, log)
            except (RuntimeError, ValueError) as error:
                result = {key: row[key] for key in ("row_id", "temperature_K", "loading_mol_mol")}
                result.update(status="error", failure=str(error))
                sweep = []
                log.write(json.dumps(arm | row | result) + "\n")
                log.flush()
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.)
            results.append(arm | result)
            sweeps.extend(arm | {"row_id": row["row_id"]} | point for point in sweep)
            print(name, row["row_id"], result["status"], result.get("predicted_kg_mmol_m2_s_kPa"), flush=True)
    fields = list(dict.fromkeys(key for result in results for key in result))
    with (args.output / f"kg_{name}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    if sweeps:
        csv_out(args.output / f"sweep_{name}.csv", sweeps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=ARMS, default="fit_a")
    parser.add_argument("--scaled", action="store_true")
    parser.add_argument("--cells", type=int, default=24)
    parser.add_argument("--pressure-points", type=int, default=11)
    parser.add_argument("--row-wall-limit", type=float, default=ROW_LIMIT_S)
    parser.add_argument("--gas-flow-basis", choices=("reactor", "standard"), default="reactor")
    parser.add_argument("--rows", nargs="+", choices=[row["row_id"] for row in observations()])
    parser.add_argument("--output", type=Path, default=RUN / "predictions")
    parser.add_argument("--provenance", action="store_true")
    args = parser.parse_args()
    if args.row_wall_limit <= 0:
        parser.error("--row-wall-limit must be positive")
    if args.provenance:
        args.output.mkdir(parents=True, exist_ok=True)
        provenance(args.output)
    else:
        run(args)


if __name__ == "__main__":
    main()
