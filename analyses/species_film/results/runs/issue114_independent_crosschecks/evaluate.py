"""Evaluate the pinned Engine and the existing species film on the extracted rows."""
import argparse
import csv
import json
from math import exp
from pathlib import Path
import signal
import sys
from time import monotonic
import warnings

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from extract import RUN, csv_out, digest

sys.path.insert(0, str(RUN.parents[2] / "scripts"))
from film_cases import DATASET, INPUTS, ROOT, FilmCases, FilmSolve, conservation
from mea_absorption_column.Thermodynamics.reactive_bundle import _pure_vapor_component
from mea_absorption_column.Transport.Species_Film import TRANSPORT_INPUTS

PAS = RUN.parent / "issue114_pas_dugas/MEA_PAS_provisional_unadopted"
DATASETS = {"fit_a": DATASET, "pas": PAS}
ATM_PA = 101325.
PHYSICAL_TRACE_LOADING = 1e-8
FILM_TRACE_LOADINGS = (1e-3, 1e-4, 1e-5)
SOLVE_LIMIT_S = 12.
ROW_LIMIT_S = 65.


def records(name):
    with (RUN / "inputs" / f"{name}.csv").open(newline="") as source:
        yield from csv.DictReader(source)


def solvent_mass_fraction(mass_pct, masses):
    w = mass_pct / 100
    return w / ((1 - w) * masses[1])


def solvent_molarity(molarity, masses):
    # Luo Eq. 15/16 at unloaded 298.15 K. Adopt 25 °C as the molarity
    # reference; the paper specifies gravimetric preparation but no reference T.
    coef = (269006.2, 415.28653) if molarity == 1 else (249573, 394.9888)
    temperature = 298.15
    density = (1 + coef[0] / temperature**2) * exp(-coef[1] / temperature) * 1000
    water_kg_m3 = density - 1000 * molarity * masses[1]
    return 1000 * molarity / water_kg_m3


def bulk_inputs(cases, temperature, pressure, loading, molality):
    return temperature, pressure, loading, 1., 1 / (molality * cases.phase.liquid.molar_masses[2])


def model_properties(cases, inputs):
    liquid = cases.phase.liquid
    temperature, pressure, *_ = inputs
    _, result = liquid.solve(inputs)
    x = np.array(result.phase_mole_fractions(0))
    rho = result.molar_densities[0]
    state = liquid.model.state(temperature, rho=rho, x=x)
    c = x[0] * rho
    hx = pressure * exp(state.log_fugacity_coefficient[0])
    return result, x, hx, c, hx * x[0]


def properties(name, output):
    cases = FilmCases(DATASETS[name])
    liquid = cases.phase.liquid
    vapor = _pure_vapor_component("carbon-dioxide", DATASETS[name])
    predictions = []
    for dataset in ("hartono", "wong"):
        for row in records(dataset):
            loading = float(row["loading_mol_mol"])
            wt = float(row["unloaded_mea_mass_pct"])
            molality = solvent_mass_fraction(wt, liquid.molar_masses)
            is_wong = dataset == "wong"
            t = float(row["temperature_K"]) if is_wong else float(row["temperature_C"]) + 273.15
            p = float(row["p_co2_bar"]) * 1e5 if is_wong else ATM_PA
            a = loading or PHYSICAL_TRACE_LOADING
            out = dict(row_id=row["row_id"], source=dataset, model=name, T_K=t, pressure_Pa=p,
                       loading_mol_mol=loading, loading_used_mol_mol=a, unloaded_mea_mass_pct=wt)
            signal.setitimer(signal.ITIMER_REAL, SOLVE_LIMIT_S)
            try:
                inputs = bulk_inputs(cases, t, p, a, molality)
                result, x, hx, c, f = model_properties(cases, inputs)
                out.update(linear_solver=result.linear_solver, residual_inf=max(map(abs, result.residuals)),
                           c_co2_mol_m3=c, f_co2_Pa=f, model_hx_true_Pa=hx,
                           model_hc_bulk_Pa_m3_mol=f / c,
                           meah_x=x[3], carbamate_x=x[4], bicarbonate_x=x[5])
                if is_wong:
                    phi = exp(vapor.state(t, P=p, phase="vapor").log_fugacity_coefficient[0])
                    h = float(row["h_printed"])
                    out.update(gas_phi_co2=phi, observed_pressure_over_c_Pa_m3_mol=h,
                               observed_hc_Pa_m3_mol=h * phi, model_pressure_over_c_Pa_m3_mol=f / (c * phi),
                               imposed_gas_fugacity_Pa=p * phi,
                               observed_c_co2_mol_m3=1000 * float(row["c_co2_mol_L"]))
                else:
                    # Remove molecular CO₂ with all other background species in
                    # their equilibrium proportions and close pressure on that chart.
                    x[0] = 1e-10
                    x /= x.sum()
                    trace = liquid.model.state(t, P=p, x=x, phase="liquid")
                    trace_hx = p * exp(trace.log_fugacity_coefficient[0])
                    trace_hc = trace_hx / trace.molar_density
                    apparent_rho = trace.molar_density * sum(inputs[2:]) / result.amounts[0]
                    out.update(observed_hc_Pa_m3_mol=float(row["hc_co2_analogy_Pa_m3_mol"]),
                               observed_hx_apparent_Pa=float(row["hx_co2_analogy_Pa"]),
                               model_hx_true_trace_Pa=trace_hx,
                               model_hc_trace_Pa_m3_mol=trace_hc,
                               model_hx_apparent_Pa=trace_hc * apparent_rho)
                out["status"] = "computed"
            except (RuntimeError, ValueError) as error:
                out.update(status="error", failure=str(error))
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.)
            predictions.append(out)
    csv_out(output / f"solubility_{name}.csv", predictions)
    print(name, "properties", len(predictions), {row["status"] for row in predictions}, flush=True)


def material_row_scale(solver, flux_unit):
    """Restore a usable Newton merit function as bulk carbon tends to zero."""
    balanced = [j for j, species in enumerate(solver.phase.solutes) if species != solver.phase.meah]
    scales = np.minimum(solver.flux_scale / flux_unit, 1.)
    return np.r_[scales[balanced[1:]], 1.,
                 np.tile(np.r_[scales[balanced], 1., 1., 1., 1.], solver.cells), scales[0]]


def bounded_newton(solver, p, kg, rate, reference_flux, state):
    """Solve the unmodified FilmSolve equations with a finite material scale."""
    wall = monotonic() + SOLVE_LIMIT_S
    evaluate = solver.evaluate
    args = (rate * solver.case["forward"], p, kg)
    row_weight = material_row_scale(solver, reference_flux)
    weighting = diags(row_weight, format="csc")
    attempts = []
    reason = "iteration limit"
    for iteration in range(36):
        values = evaluate(state, *args)
        residual = np.asarray(values[0]).ravel()
        scaled = residual * row_weight
        norm = np.linalg.norm(scaled, np.inf)
        attempts.append(float(norm))
        if norm < 1e-8:
            reason = "target met"
            break
        if monotonic() >= wall:
            reason = "wall limit"
            break
        jacobian = weighting @ solver.jacobian(state, *args).sparse().tocsc()
        step = spsolve(jacobian, -scaled)
        if not np.all(np.isfinite(step)):
            reason = "nonfinite Newton direction"
            break
        # Limit the step in log-composition, then shorten if the residual grows.
        length = min(1., 3. / max(3., np.max(abs(step[:8 * (solver.cells + 1)]))))
        while length >= 1e-6 and monotonic() < wall:
            trial = state + length * step
            try:
                trial_residual = np.asarray(evaluate(trial, *args)[0]).ravel() * row_weight
                if np.linalg.norm(trial_residual, np.inf) < norm:
                    state = trial
                    break
            except RuntimeError as error:
                attempts.append({"rejected_trial": str(error)})
            length /= 2
        else:
            reason = "merit line search stalled" if monotonic() < wall else "wall limit"
            break
    values = evaluate(state, *args)
    residual = np.asarray(values[0]).ravel()
    weighted_norm = np.linalg.norm(residual * row_weight, np.inf)
    report = dict(termination=reason, iterations=iteration, residual_inf=float(np.max(abs(residual))),
                  worst_residual_row=int(np.argmax(abs(residual * row_weight))),
                  material_residual_inf=float(weighted_norm), attempt_residuals=attempts,
                  gas_flux_defect_mol_m2_s=float(residual[-1] * solver.flux_scale[0]),
                  flux_mol_m2_s=float(values[1][0, 0]), surface_fugacity_pa=float(values[2]),
                  **conservation(solver, values))
    return state, report


def film_row(cases, row, cells, rate, log):
    temperature = float(row["temperature_C"]) + 273.15
    loading = float(row["loading_mol_mol"])
    molality = solvent_molarity(int(row["nominal_mea_mol_L"]), cases.phase.liquid.molar_masses)
    kl = float(row["kl_times_1e5_m_s"]) * 1e-5
    kg = float(row["kg_times_1e2_m_s"]) * 1e-2 / (cases.phase.liquid._gas_constant * temperature)
    pressure = (float(row["lmp_co2_kPa"]) + float(row["lmp_star_co2_kPa"])) * 1e3
    observed = float(row["flux_times_1e3_mol_m2_s"]) * 1e-3
    ref = max(kg * pressure, observed)
    arm = dict(row_id=row["row_id"], temperature_K=temperature, loading_mol_mol=loading,
               mea_molality_mol_kg_water=molality, kl_m_s=kl, kg_mol_m2_s_Pa=kg,
               total_pressure_Pa=ATM_PA, representative_co2_pressure_Pa=pressure,
               observed_flux_mol_m2_s=observed, cells=cells, multiplier=rate,
               source_eq5_consistent=row["source_eq5_consistent"] == "True")
    continuation = [loading] if loading else [.05, *FILM_TRACE_LOADINGS]
    state = None
    previous = None
    final = None
    solves = []
    for a in continuation:
        started = monotonic()
        case = cases.case(temperature, ATM_PA, a, molality, kl)
        case["hatta"] *= np.sqrt(rate)
        solver = FilmSolve(cases.phase, cells, case)
        initial = solver.initial.copy()
        if previous is not None:
            initial[:] = state
            shift = previous.log_ratios - case["bulk"].log_ratios
            # Preserve the previous profile near the gas face. Transition smoothly
            # to the new bulk value near the liquid boundary.
            ramp = 1 - np.linspace(0., 1., cells + 1)**4
            initial[:8 * (cells + 1)] += (ramp[:, None] * shift).ravel()
        state, final = bounded_newton(solver, pressure, kg, rate, ref, initial)
        _, bulk_state = cases.phase.liquid.solve(bulk_inputs(cases, temperature, ATM_PA, a, molality))
        final.update(loading_used_mol_mol=a, solve_s=monotonic() - started, wall_limit_s=SOLVE_LIMIT_S,
                     bulk_fugacity_Pa=case["bulk"].fugacity_pa, linear_solver=bulk_state.linear_solver,
                     bulk_residual_inf=max(map(abs, bulk_state.residuals)))
        solves.append(final)
        log.write(json.dumps(arm | final) + "\n")
        log.flush()
        previous = case["bulk"]
    diagnostics = dict((key, final[key]) for key in ("flux_mol_m2_s", "surface_fugacity_pa", "bulk_fugacity_Pa",
                       "loading_used_mol_mol", "residual_inf", "material_residual_inf",
                       "gas_flux_defect_mol_m2_s", "termination", "linear_solver", "current_scaled",
                       "omitted_balance_mol_m2_s", "charge_scaled"))
    diagnostics["max_element_flux_defect_mol_m2_s"] = max(final["element_flux_defect_mol_m2_s"])
    checked = (final["material_residual_inf"] <= 1e-6 and final["charge_scaled"] <= 1e-6
               and final["current_scaled"] <= 1e-6
               and diagnostics["max_element_flux_defect_mol_m2_s"] <= ref * 1e-6)
    if not loading:
        diagnostics["trace_flux_change_mol_m2_s"] = final["flux_mol_m2_s"] - solves[-2]["flux_mol_m2_s"]
        diagnostics["trace_previous_material_residual"] = solves[-2]["material_residual_inf"]
    return arm | diagnostics | {"status": "accepted" if checked else "residual_target_missed"}


def flux(name, rate, cells, output, selection):
    cases = FilmCases(DATASETS[name])
    rows = [row for row in records("luo") if row["apparatus"] == "WWC"]
    if selection:
        rows = [row for row in rows if row["row_id"] in selection]
    label = f"{name}_{rate:g}_{cells}"
    with (output / f"film_{label}.jsonl").open("w") as log, (output / f"flux_{label}.csv").open("w", newline="") as out:
        writer = None
        for row in rows:
            signal.setitimer(signal.ITIMER_REAL, ROW_LIMIT_S)
            try:
                prediction = film_row(cases, row, cells, rate, log)
            except (RuntimeError, ValueError) as error:
                prediction = dict(row_id=row["row_id"], status="error", failure=str(error))
                log.write(json.dumps(prediction) + "\n")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.)
            if writer is None:
                fields = ["row_id", "model", "status", "failure", "temperature_K", "loading_mol_mol",
                          "mea_molality_mol_kg_water", "kl_m_s", "kg_mol_m2_s_Pa", "total_pressure_Pa",
                          "representative_co2_pressure_Pa", "observed_flux_mol_m2_s", "cells", "multiplier",
                          "source_eq5_consistent", "flux_mol_m2_s", "surface_fugacity_pa", "bulk_fugacity_Pa",
                          "loading_used_mol_mol", "residual_inf", "material_residual_inf",
                          "gas_flux_defect_mol_m2_s", "termination", "linear_solver", "current_scaled",
                          "omitted_balance_mol_m2_s", "charge_scaled", "max_element_flux_defect_mol_m2_s",
                          "trace_flux_change_mol_m2_s", "trace_previous_material_residual"]
                writer = csv.DictWriter(out, fields, lineterminator="\n")
                writer.writeheader()
            writer.writerow(prediction | {"model": name})
            out.flush()
            print(f"{label} {row['row_id']} {prediction['status']}", flush=True)


def provenance(output):
    files = [*(INPUTS / f for f in TRANSPORT_INPUTS),
             *(p for dataset in DATASETS.values() for p in dataset.glob("*.json"))]
    lock = json.loads((ROOT / "integration/epcsaft_contract.json").read_text())
    (output / "model_inputs.json").write_text(json.dumps(
        {"engine": lock["final_identity"],
         "sha256": {str(p.relative_to(ROOT)): digest(p) for p in files}}, indent=2) + "\n")


def stop(*_):
    raise RuntimeError("Per-row wall time exceeded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["properties", "flux", "provenance"])
    parser.add_argument("--model", choices=DATASETS, default="fit_a")
    parser.add_argument("--rate", type=float, default=1.)
    parser.add_argument("--cells", type=int, default=24)
    parser.add_argument("--rows", nargs="+")
    parser.add_argument("--output", type=Path, default=RUN / "predictions")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("once", message=r".*mea-working-313-15-to-353-15-k.*")
    signal.signal(signal.SIGALRM, stop)
    if args.stage == "properties":
        properties(args.model, args.output)
    elif args.stage == "flux":
        flux(args.model, args.rate, args.cells, args.output, args.rows)
    else:
        provenance(args.output)


if __name__ == "__main__":
    main()
