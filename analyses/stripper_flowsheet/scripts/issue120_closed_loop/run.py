"""Issue #120 process campaign. Run one single-threaded process per model."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback
import warnings

import casadi as ca
import numpy as np
from scipy.optimize import brentq

from mea_absorption_column.Flowsheet.closed_loop import ClosedLoop, declared_diffusion
from mea_absorption_column.Flowsheet.stripper import CO2_KG_MOL, Stripper
from mea_absorption_column.Flowsheet.units import bubble_seed, exchanger_enthalpies
from mea_absorption_column.Properties.Thermophysical_Properties import vapor_pressure
from mea_absorption_column.Thermodynamics.reactive_bundle import PAS_PRIME, engine_liquid, engine_stripper_vapor
from mea_absorption_column.config.column import _column_grid

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / ".pse-runs/stripper_flowsheet/issue120_closed_loop"
PART1 = ROOT / "analyses/species_film/results/runs/issue120_pas_prime_absorber"
DATA = ROOT / "src/mea_absorption_column/data"
MODELS = {"P0": PART1 / "inputs/P0", "PAS-prime": PAS_PRIME}
CASES = ("3C", "5C", "K6")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(case):
    variant = "K6-corrected" if case == "K6" else case
    transport = json.loads((PART1 / f"inputs/{variant}.transport.json").read_text())
    path = ROOT / transport["case"]["repository_path"]
    # Exact Part 1 snapshot checked against the original retained inputs.
    assert sha(path) == transport["case"]["sha256"], path
    physical = json.loads(path.read_text())["physical_inputs"]
    physical["beds"] = len(physical.get("intercooler_draw_fractions", [])) + 1
    if "species_diffusivity_model" not in physical:
        # The intercooled case keeps transport in its paired input packet.
        mobilities = transport["species_diffusivities"]
        co2 = mobilities["carbon-dioxide"]
        physical["species_diffusivity_model"] = {
            "co2_prefactor_m2_s": co2["prefactor_m2_s"],
            "co2_activation_j_mol": co2["activation_j_mol"],
            "gas_constant_j_mol_k": co2["gas_constant_j_mol_k"],
            "other_species_m2_s": [mobilities[name]["constant_m2_s"] for name in (
                "monoethanolamine", "water", "protonated-monoethanolamine", "carbamate-anion",
                "bicarbonate-anion", "carbonate-anion", "hydronium-cation", "hydroxide-anion")],
        }
    return physical


def measurement(case, inputs, basis="raw_rich_measurement"):
    year = 2014 if case == "K6" else 2017
    with (DATA / f"NCCC_{year}_cases.csv").open() as stream:
        row = next(row for row in csv.DictReader(stream) if row["case_no"] == case)

    def value(key):
        return float(row[key])

    k = "stripper_" if case == "K6" else "absorber_"
    pressure = value("stripper_operating_pressure_kPa" if case == "K6" else "stripper_top_pressure_kPa") * 1e3
    temperature = value("stripper_inlet_solvent_temp_C" if case == "K6" else "stripper_rich_solvent_inlet_temp_C") + 273.15
    outlet = value("stripper_outlet_solvent_temp_C" if case == "K6" else "stripper_reboiler_temp_C") + 273.15
    loading, wt = value(k + "rich_loading_mol_co2_per_mol_mea"), value(k + "rich_mea_weight_fraction")
    mass = value(k + "rich_solvent_flow_kg_h") / 3600.
    # NCCC input convention: the MEA mass fraction excludes dissolved CO2.
    c, m, w = CO2_KG_MOL, .061084, .018015
    mea = mass / (m / wt + c * loading)
    rich = np.array([loading * mea, mea, (1 - wt) / wt * m * mea / w])
    lean_loading = value("absorber_lean_loading_mol_co2_per_mol_mea")
    capture_pct = value("capture_gas_side_pct" if case == "K6" else "absorber_capture_pct_avg")
    co2_in, water_in, nitrogen, oxygen = inputs["vapor_feed_mol_s"]
    gas_capture = co2_in * capture_pct / 100
    solvent_capture = rich[0] - lean_loading * mea
    outlet_water = None
    if basis == "gas_reconciled" and case in ("3C", "5C"):
        _, matched_mea, matched_water = inputs["liquid_feed_mol_s"]
        outlet_water_fraction = (vapor_pressure(value("absorber_outlet_gas_temp_C") + 273.15)
                                 / (1e3 * value("absorber_top_pressure_kPa")))
        dry_outlet = co2_in - gas_capture + nitrogen + oxygen
        outlet_water = dry_outlet * outlet_water_fraction / (1 - outlet_water_fraction)
        rich = np.array([lean_loading * matched_mea + gas_capture, matched_mea,
                         matched_water + water_in - outlet_water])
    elif basis != "raw_rich_measurement":
        raise ValueError(f"Unsupported pilot feed basis {basis!r} for {case}")
    return dict(pressure=pressure, rich=rich, rich_temperature=temperature, measured_outlet_k=outlet,
                loading=lean_loading, feed_basis=basis, gas_side_captured_co2_mol_s=gas_capture,
                gas_side_outlet_water_mol_s=outlet_water,
                solvent_inferred_captured_co2_mol_s=solvent_capture,
                measured_duty_kw=value("stripper_reboiler_duty_kW"),
                measured_capture_pct=capture_pct)


def verify_bundle(model):
    packet = json.loads((PAS_PRIME / "provenance.json").read_text())
    expected = packet["upstream_p0_sha256" if model == "P0" else "pas_prime_sha256"]
    actual = {name: sha(MODELS[model] / name) for name in expected}
    if actual != expected:
        raise ValueError(f"Unexpected {model} bundle digests: {actual}")
    return actual


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".temporary")
    tmp.write_text(json.dumps(data, default=json_value, indent=2) + "\n")
    tmp.replace(path)


def refined(warm, nodes):
    for name, height in (("absorber", 6.), ("stripper", 12.)):
        if name not in warm:
            continue
        profile = warm[name]
        grid = _column_grid(height, profile.shape[1], 1.)
        target = _column_grid(height, nodes, 1.)
        warm[name] = np.vstack([np.interp(target, grid, row) for row in profile])
    return warm


def reinitialize_stripper(dataset, inputs, request, warm):
    pressure, alpha, approach = (request[k] for k in ("pressure", "loading", "approach"))
    m = warm["mea"][0]
    bottom = warm["absorber"][:, 0]
    rich = np.r_[bottom[0], m, bottom[1]]
    liquid = engine_liquid(dataset, dataset / "ideal-gas-thermochemistry.json",
                           loading_policy=inputs["liquid_branch_policy"])
    vapor = engine_stripper_vapor(dataset)
    tr, _ = bubble_seed(liquid, vapor, pressure, ca.DM([alpha*m, m, warm["lean"][1]]))
    hot = tr - approach
    stripper = Stripper(dataset, pressure, rich, hot, alpha, declared_diffusion(inputs["species_diffusivity_model"]),
                        nodes=request["nodes"], film=request["stripper_film"], liquid=liquid)
    result = stripper.solve(180.)
    if not result["numerical_accepted"] or not result["battery_accepted"]:
        return result
    warm.update(result["blocks"])
    lean = ca.DM([warm["lean"][0], m, warm["lean"][1]])
    tr = warm["reboiler_temperature"][0]

    def exchange(temperature):
        a, b, c, d = exchanger_enthalpies(liquid, pressure, ca.DM(rich), lean, bottom[4], hot, tr, temperature)
        return float(c - d - b + a)

    warm["rich_hot"] = np.array([hot])
    warm["lean_cold"] = np.array([brentq(exchange, 298.15, tr)])
    return result


def compute(request):
    model, kind, case = (request[key] for key in ("model", "kind", "case"))
    dataset = MODELS[model]
    input_digests = verify_bundle(model)
    inputs = source(case)
    measured = measurement(case, inputs, request.get("feed_basis", "raw_rich_measurement"))
    start = perf_counter()
    warm = None
    staged = None
    if request.get("warm"):
        def read_seed(path):
            return {name: np.asarray(value) for name, value in
                    json.loads((ROOT / path).read_text())["result"]["blocks"].items()}

        warm = read_seed(request["warm"])
        if request.get("warm_secondary"):
            other = read_seed(request["warm_secondary"])
            a0 = warm["lean"][0] / warm["mea"][0]
            a1 = other["lean"][0] / other["mea"][0]
            fraction = (request["loading"] - a0) / (a1 - a0)
            warm = {name: (1. - fraction) * values + fraction * other[name] for name, values in warm.items()}
        if request["nodes"] != warm["stripper"].shape[1]:
            refined(warm, request["nodes"])
        if request.get("reinitialize_stripper"):
            staged = reinitialize_stripper(dataset, inputs, request, warm)
            if not staged["numerical_accepted"] or not staged["battery_accepted"]:
                return dict(failure="staged_stripper_rejected", stage=staged, input_digests=input_digests,
                            measurements=measured, elapsed_s=perf_counter() - start)
    if kind == "standalone":
        model_object = Stripper(dataset, measured["pressure"], measured["rich"], measured["rich_temperature"],
                               measured["loading"], declared_diffusion(inputs["species_diffusivity_model"]),
                               nodes=request["nodes"], warm=warm, film=request["stripper_film"])
        duty_kw = request.get("specified_duty_kw", measured["measured_duty_kw"])
        result = model_object.solve(180., duty=duty_kw * 1000 if request.get("duty_driven") else None)
    else:
        validation = kind == "pilot"
        model_object = ClosedLoop(
            dataset, inputs, request["pressure"], absorber_nodes=request["nodes"], stripper_nodes=request["nodes"],
            approach=request["approach"], fixed_mea=inputs["liquid_feed_mol_s"][1] if validation else None,
            water_ratio=(inputs["liquid_feed_mol_s"][2] / inputs["liquid_feed_mol_s"][1]) if validation else None,
            capture=measured["measured_capture_pct"] / 100 if validation else .90,
            loading=measured["loading"] if validation else .25, warm=warm,
            absorber_film=request["absorber_film"], stripper_film=request["stripper_film"])
        result = model_object.solve(request["loading"], objective_scale=request.get("objective_scale", 1.))
        if staged:
            result["initialization"]["stripper_at_new_pressure"] = staged
    return dict(result=result, input_digests=input_digests, measurements=measured, elapsed_s=perf_counter() - start)


def run(model, center_seed=None, section="all", lower_seed_loading=.20, pilot_case="K6"):
    folder = RUN / "attempts" / model

    def case_run(label, kind, case="3C", pressure=150e3, loading=.25, approach=10., warm=None,
                 nodes=17, verify=False, duty_driven=False, objective_scale=1., warm_secondary=None,
                 specified_duty_kw=None, reinitialize=False, feed_basis=None):
        path = folder / f"{label}.json"
        if "_retry" not in label:
            alternatives = [candidate for candidate in folder.glob(f"{label}_retry*.json")
                            if not candidate.name.endswith(".input.json") and accepted(candidate)]
            if alternatives:
                if path.exists() and accepted(path):
                    alternatives.append(path)
                return min(alternatives, key=duty) if kind == "optimum" else alternatives[0]
        if path.exists():
            return path if accepted(path) else None
        request = dict(label=label, kind=kind, model=model, case=case, pressure=pressure,
                       loading=loading, approach=approach, nodes=nodes,
                       warm=os.path.relpath(warm, ROOT) if warm else None,
                       warm_secondary=os.path.relpath(warm_secondary, ROOT) if warm_secondary else None,
                       absorber_film="finite_rate_film" if verify else "enhancement_reference",
                       stripper_film="reactive_film" if verify else "enhancement_reference",
                       duty_driven=duty_driven, objective_scale=objective_scale, reinitialize_stripper=reinitialize)
        if specified_duty_kw is not None:
            request["specified_duty_kw"] = specified_duty_kw
        if feed_basis is not None:
            request["feed_basis"] = feed_basis
        spec = path.with_suffix(".input.json")
        save(spec, request)
        start = perf_counter()
        with path.with_suffix(".log").open("w") as log:
            print(label, flush=True)
            # IPOPT caps each stage. The subprocess cap includes staged initialization.
            bound = 400 if kind == "standalone" else (650 if reinitialize else 325 if warm else 1000)
            try:
                exit_code = subprocess.run([sys.executable, __file__, "--case", str(spec)], env=os.environ,
                                           stdout=log, stderr=subprocess.STDOUT, timeout=bound).returncode
            except subprocess.TimeoutExpired:
                exit_code = "wall_limit"
        if not path.exists():
            save(path, dict(request=request, failure=exit_code, elapsed_s=perf_counter() - start))
        return path if accepted(path) else None

    if section in ("all", "pilot-reconciled"):
        for case in ("3C", "5C"):
            measured = measurement(case, source(case), "gas_reconciled")
            case_run(f"{case}_standalone_gas_reconciled", "standalone", case=case,
                     pressure=measured["pressure"], loading=measured["loading"],
                     feed_basis="gas_reconciled")
    if section == "pilot-reconciled":
        return

    if section == "recover":
        for pressure in (150, 175):
            pattern = list(folder.glob(f"{pressure}_*.json"))
            known, targets = {}, []
            for path in sorted(pattern):
                if path.name.endswith(".input.json"):
                    continue
                request = json.loads(path.read_text())["request"]
                if request["kind"] not in ("sweep", "continuation"):
                    continue
                alpha = request["loading"]
                if accepted(path):
                    known[alpha] = path
                elif request["kind"] == "sweep" and "_retry" not in request["label"]:
                    targets.append((alpha, request["label"]))
            for target, label in sorted(targets, key=lambda item: min(
                    (abs(a - item[0]) for a in known), default=np.inf)):
                if target in known or not known:
                    continue
                below, above = [a for a in known if a < target], [a for a in known if a > target]
                if below and above:
                    guess = case_run(label + "_retry_interpolation", "sweep", pressure=pressure * 1e3,
                                     loading=target, warm=known[max(below)], warm_secondary=known[min(above)])
                    if guess is not None:
                        known[target] = guess
                        continue
                start = min(known, key=lambda a: abs(a - target))
                prior = known[start]
                # Keep the initial Newton correction near the phase states of an
                # accepted solve after a larger step ran into a native action refusal.
                steps = int(np.ceil(abs(start - target) / .005))
                for alpha in np.linspace(start, target, steps + 1)[1:]:
                    if abs(alpha - target) < 1e-9:
                        name, kind = label + "_retry", "sweep"
                    else:
                        name, kind = f"{pressure}_continuation_{alpha:.5f}", "continuation"
                    prior = case_run(name, kind, pressure=pressure * 1e3, loading=float(alpha), warm=prior)
                    if prior is None:
                        break
                    known[float(alpha)] = prior
        return

    if section == "pressure-recover":
        for alpha in (.25, .22, .31, .34):
            label = f"175_{alpha:.2f}"
            path = folder / f"{label}.json"
            if not path.exists() or accepted(path):
                continue
            prefixes = (f"150_{alpha:.2f}.json", f"150_{alpha:.2f}_retry*.json")
            warm = next((candidate for prefix in prefixes for candidate in sorted(folder.glob(prefix))
                         if not candidate.name.endswith(".input.json") and accepted(candidate)), None)
            if warm is None:
                continue
            # Fixed capture and lean loading decouple the absorber from the
            # stripper pressure. Reuse that solved absorber branch verbatim.
            case_run(label + "_retry_staged", "sweep", pressure=175e3, loading=alpha, warm=warm, reinitialize=True)
        return

    if section == "duty-recover":
        measured = measurement(pilot_case, source(pilot_case))
        warm = folder / f"{pilot_case}_standalone.json"
        if not warm.exists() or not accepted(warm):
            return
        start = json.loads(warm.read_text())["result"]["blocks"]["reboiler_duty"][0] / 1e3
        target = measured["measured_duty_kw"]
        for duty_kw in np.linspace(start, target, int(np.ceil(abs(start-target)/12.)) + 1)[1:]:
            label = (f"{pilot_case}_duty_driven_retry" if duty_kw == target
                     else f"{pilot_case}_duty_continuation_{duty_kw:.2f}")
            warm = case_run(label, "standalone", case=pilot_case, pressure=measured["pressure"],
                            loading=measured["loading"], warm=warm, duty_driven=True, specified_duty_kw=float(duty_kw))
            if warm is None:
                break
        return

    if section in ("optima", "optima-recover"):
        for pressure in (150, 175):
            candidates = [path for path in folder.glob(f"{pressure}_*.json")
                          if not path.name.endswith(".input.json") and accepted(path)
                          and json.loads(path.read_text())["request"]["kind"] == "sweep"]
            if candidates:
                if section == "optima":
                    label, scale = f"{pressure}_optimum", 1.
                else:
                    label, scale = f"{pressure}_optimum_retry_scaled", .01
                case_run(label, "optimum", pressure=pressure * 1e3, loading=None, warm=min(candidates, key=duty),
                         objective_scale=scale)
        return

    if section == "optima-below-grid":
        prior = folder / "175_0.22_retry_staged.json"
        if prior.exists() and accepted(prior):
            candidates = [prior]
            # The reduced duty derivative was positive at the 0.22 grid
            # endpoint. Follow the same branch below the grid for an EO seed.
            for alpha in np.arange(.215, lower_seed_loading - .0025, -.005):
                path = case_run(f"175_continuation_{alpha:.3f}", "continuation", pressure=175e3,
                                loading=round(float(alpha), 3), warm=prior)
                if path is None:
                    break
                candidates.append(path)
                prior = path
            label = ("175_optimum_retry_below_grid" if lower_seed_loading == .20
                     else f"175_optimum_retry_below_grid_{lower_seed_loading:.3f}")
            case_run(label, "optimum", pressure=175e3, loading=None,
                     warm=min(candidates, key=duty), objective_scale=.001)
        return

    if section == "verify-175":
        optima = [path for path in folder.glob("175_optimum*.json")
                  if not path.name.endswith(".input.json") and accepted(path)]
        if optima:
            best = min(optima, key=duty)
            alpha = json.loads(best.read_text())["result"]["loading_lean"]
            mesh = case_run("175_mesh_retry_low", "verification", pressure=175e3, loading=alpha, nodes=33, warm=best)
            case_run("175_alternative_film_retry_low", "verification", pressure=175e3, loading=alpha, nodes=33,
                     warm=mesh or best, verify=True)
        return

    if section == "pilot":
        pressures = ()
    else:
        p150 = case_run("150_0.25", "sweep", warm=center_seed)
        p175 = case_run("175_0.28", "sweep", pressure=175e3, loading=.28, warm=p150)
        pressures = ((175, p175, [.25, .22], [.31, .34]),)
        if section != "high-pressure":
            pressures = ((150, p150, [.22, .20, .18, .16], [.28, .31, .34]), *pressures)
    for pressure, center, descending, ascending in pressures:
        accepted_paths = [center] if center else []
        for sequence in (descending, ascending):
            prior = center
            for loading in sequence:
                path = case_run(f"{pressure}_{loading:.2f}", "sweep", pressure=pressure * 1e3, loading=loading, warm=prior)
                if path is not None:
                    prior = path
                    accepted_paths.append(path)
        if accepted_paths:
            best = min(accepted_paths, key=duty)
            opt = case_run(f"{pressure}_optimum", "optimum", pressure=pressure * 1e3, loading=None, warm=best)
            if opt:
                alpha = json.loads(opt.read_text())["result"]["loading_lean"]
                mesh = case_run(f"{pressure}_mesh", "verification", pressure=pressure * 1e3,
                                loading=alpha, nodes=33, warm=opt)
                case_run(f"{pressure}_alternative_film", "verification", pressure=pressure * 1e3,
                         loading=alpha, nodes=33, warm=mesh or opt, verify=True)
                if pressure == 150:
                    for approach in (5., 15.):
                        case_run(f"150_hx_{approach:g}", "sensitivity", loading=alpha, approach=approach, warm=opt)
    for case in CASES if section in ("all", "pilot") else ():
        measured = measurement(case, source(case))
        loading, pressure = measured["loading"], measured["pressure"]
        stand = case_run(f"{case}_standalone", "standalone", case=case, loading=loading, pressure=pressure)
        if stand:
            case_run(f"{case}_duty_driven", "standalone", case=case, loading=loading, pressure=pressure,
                     warm=stand, duty_driven=True)
        pilot = case_run(f"{case}_pilot", "pilot", case=case, loading=loading, pressure=pressure)
        if case == "3C":
            if stand:
                case_run("3C_standalone_alternative_film", "standalone", case=case, loading=loading,
                         pressure=pressure, nodes=33, warm=stand, verify=True)
            if pilot:
                case_run("3C_pilot_alternative_film", "pilot", case=case, loading=loading,
                         pressure=pressure, nodes=33, warm=pilot, verify=True)


def accepted(path):
    result = json.loads(path.read_text()).get("result", {})
    return result.get("numerical_accepted", False) and result.get("plant_accepted", result.get("battery_accepted", False))


def duty(path):
    return json.loads(path.read_text())["result"]["q_reb_gj_per_t"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--center-seed", type=Path)
    parser.add_argument("--lower-seed-loading", type=float, default=.20)
    parser.add_argument("--pilot-case", choices=CASES, default="K6")
    parser.add_argument("--section", choices=("all", "sweep", "pilot", "pilot-reconciled", "high-pressure", "recover", "pressure-recover",
                                              "duty-recover", "optima", "optima-recover", "optima-below-grid", "verify-175"),
                        default="all")
    options = parser.parse_args()
    if any(os.getenv(key) != "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError("This campaign requires single-threaded numerical libraries")
    if not Path(os.environ["EPCSAFT_HSL_LIBRARY"]).is_file():
        raise ValueError("MA57 requires the configured HSL library")
    if options.case:
        request = json.loads(options.case.read_text())
        output = options.case.with_name(request["label"] + ".json")
        with output.with_suffix(".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if output.exists():
                return
            try:
                data = compute(request)
            except Exception as error:
                traceback.print_exc()
                data = dict(failure=type(error).__name__, diagnostic=str(error))
            save(output, dict(request=request, **data))
    elif options.model:
        run(options.model, options.center_seed, options.section, options.lower_seed_loading, options.pilot_case)
    else:
        parser.error("provide --model")


if __name__ == "__main__":
    # Advisory fitted-parameter metadata are distinct from the qualified, enforced R2 limit.
    warnings.filterwarnings("once")
    warnings.filterwarnings("ignore", message="joint-recalibration-170-stage5-smaller-dV/.*")
    main()
