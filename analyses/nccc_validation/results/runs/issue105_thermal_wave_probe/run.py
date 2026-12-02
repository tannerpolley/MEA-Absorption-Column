"""Probe the Case 7C equilibrium driving force on the retained 33-node graph."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import casadi as ca
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from mea_absorption_column.BVP import Coupled_Column as coupled

from mea_absorption_column.column import (
    _build_conserved_assembly, _case_frame, _conserved_state_bounds, _resolved_inputs,
    _safe, _source_identity, resolve_column_config,
)

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "issue105_energy"))
from probe import Iteration, read, reduced_input, solve_conservative_collocation

PRIOR = OUTPUT.parent / "issue105_energy/probes/7C"
SEEDS = {
    "hot": (("baseline_n33", 1.0),),
    "cool": (("water_transfer_0_n33_restart", 0.60), ("volatility_0.8_n33_restart", 0.40)),
}
TEMPERATURES_C = (40., 60., 80.)
SOLVENT_LOADING_RAMP = 0.005
TEMPERATURE_RAMP_K = 1.0


def write(path, data):
    path.write_text(json.dumps(_safe(data), indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _merge_inverted_replicates(points):
    """Merge adjacent inverted loading/pressure replicates so each isotherm is strictly monotone."""
    blocks = [[x, y, 1] for x, y in sorted(points)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i + 1][1] <= blocks[i][1] or blocks[i + 1][0] <= blocks[i][0]:
            w1, w2 = blocks[i][2], blocks[i + 1][2]
            w = w1 + w2
            blocks[i] = [
                (blocks[i][0] * w1 + blocks[i + 1][0] * w2) / w,
                (blocks[i][1] * w1 + blocks[i + 1][1] * w2) / w,
                w,
            ]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return [(x, y) for x, y, _ in blocks]


def isotherms(*, merge_inverted=True):
    """Load retained pressure rows with strictly monotone PCHIP isotherms by default."""
    directory = OUTPUT / "inputs"
    provenance = read(directory / "vle_provenance.json")
    tables = {}
    for source, identity in provenance["sources"].items():
        path = directory / identity["file"]
        if digest(path) != identity["sha256"]:
            raise ValueError(f"VLE snapshot hash mismatch: {path}")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        tables[source] = []
        for t in TEMPERATURES_C:
            points = sorted((float(row["loading_mol_CO2_mol_MEA"]), float(row["pCO2_kPa"]) * 1000)
                            for row in rows if float(row["temperature_C"]) == t)
            if merge_inverted:
                points = _merge_inverted_replicates(points)
            loading, pressure = np.asarray(points).T
            tables[source].append(PchipInterpolator(loading, np.log(pressure), extrapolate=False))
    interpolators = [curve for table in tables.values() for curve in table]
    bounds = (max(curve.x[0] for curve in interpolators), min(curve.x[-1] for curve in interpolators))
    return tables, bounds, provenance


def log_pressure_at_loading(curve, loading):
    def polynomial(i):
        d = loading - curve.x[i]
        c = curve.c[:, i]
        return ((c[0] * d + c[1]) * d + c[2]) * d + c[3]

    value = polynomial(len(curve.x) - 2)
    for i in reversed(range(len(curve.x) - 2)):
        value = ca.if_else(loading <= curve.x[i + 1], polynomial(i), value)
    return value


def smoothstep(value):
    fraction = ca.fmin(1., ca.fmax(0., value))
    return fraction**2 * (3. - 2. * fraction)


def pressure_and_weight(temperature, loading, curves, bounds, pressure_basis):
    """Common measured rectangle and a C1 return to fit A at its edges."""
    low_t, mid_t, high_t = np.asarray(TEMPERATURES_C) + 273.15
    low_a, high_a = bounds
    t = ca.fmin(high_t, ca.fmax(low_t, temperature))
    a = ca.fmin(high_a, ca.fmax(low_a, loading))
    p_low, p_mid, p_high = (log_pressure_at_loading(curve, a) for curve in curves)
    p_left = p_low + (p_mid - p_low) * (1/t - 1/low_t) / (1/mid_t - 1/low_t)
    p_right = p_mid + (p_high - p_mid) * (1/t - 1/mid_t) / (1/high_t - 1/mid_t)
    pressure = ca.exp(ca.if_else(t <= mid_t, p_left, p_right))
    if pressure_basis == "linear_pressure":
        left = ca.exp(p_low) + (ca.exp(p_mid) - ca.exp(p_low)) * (t - low_t) / (mid_t - low_t)
        right = ca.exp(p_mid) + (ca.exp(p_high) - ca.exp(p_mid)) * (t - mid_t) / (high_t - mid_t)
        pressure = ca.if_else(t <= mid_t, left, right)
    weight = (smoothstep((temperature - low_t) / TEMPERATURE_RAMP_K)
              * smoothstep((high_t - temperature) / TEMPERATURE_RAMP_K)
              * smoothstep((loading - low_a) / SOLVENT_LOADING_RAMP)
              * smoothstep((high_a - loading) / SOLVENT_LOADING_RAMP))
    return pressure, weight


def pressure_fields(u, l, v, liquid, vapor, liquid_feed, vapor_feed, tables, bounds, pressure_basis):
    fl_co2 = l[liquid.output_index[f"fugacity:{liquid.roles['co2']}"]]
    fv_co2 = v[vapor.output_index[f"fugacity:{vapor.roles['co2']}"]]
    vapor_p_co2 = u[6] * u[2] / (u[2] + u[3] + sum(vapor_feed[2:]))
    phi = fv_co2 / vapor_p_co2
    loading = u[0] / liquid_feed[1]
    fields = {"loading": loading, "vapor_p_co2_pa": vapor_p_co2, "vapor_f_co2_pa": fv_co2,
              "fit_a_bulk_f_co2_pa": fl_co2, "vapor_phi_co2": phi}
    for name, curves in tables.items():
        pressure, weight = pressure_and_weight(u[4], loading, curves, bounds, pressure_basis)
        correction = weight * (phi * pressure - fl_co2)
        fields.update({f"{name}_pressure_pa": pressure, f"{name}_weight": weight,
                       f"{name}_offset_pa": correction, f"{name}_bulk_gap_pa": fv_co2 - fl_co2 - correction})
    return fields


def build_probe(config, inputs, source, fraction, pressure_basis, water_volatility):
    tables, bounds, provenance = isotherms()
    original_balance = coupled.build_column_balance_functions
    original_interface = coupled.interface_balance_residuals
    native = {}

    def capture_balance(liquid, vapor, **kwargs):
        balance, boundary = original_balance(liquid, vapor, **kwargs)

        def record(u, transfer, *inlets):
            value = balance(u, transfer, *inlets)
            native["offset"] = fields(u, value[3], value[4], liquid, vapor).get(f"{source}_offset_pa", 0.)
            return value

        return record, boundary

    def fields(u, l, v, liquid, vapor):
        fl, fv = inputs["parameters"][:2]
        return pressure_fields(u, l, v, liquid, vapor, fl, fv, tables, bounds, pressure_basis)

    def interface(transfer, **kwargs):
        kwargs["interface_co2_fugacity_pa"] += fraction * native.get("offset", 0.)
        kwargs["liquid_water_fugacity_pa"] *= water_volatility
        return original_interface(transfer, **kwargs)

    if source != "fit_a":
        coupled.build_column_balance_functions = capture_balance
    coupled.interface_balance_residuals = interface
    try:
        assembly = _build_conserved_assembly(config, inputs)
    finally:
        coupled.build_column_balance_functions = original_balance
        coupled.interface_balance_residuals = original_interface
    u = ca.MX.sym("u", 12)
    _, _, _, l, v, _ = assembly["balance"](u[:8], u[8:11])
    values = fields(u, l, v, assembly["liquid"], assembly["vapor"])
    values["applied_offset_pa"] = fraction * values.get(f"{source}_offset_pa", 0.)
    driving = ca.Function("pressure_probe_driving", [u], list(values.values()), ["state"], list(values))
    return assembly, driving, bounds, provenance


def match_co2_film(position, state, assembly, lower, upper):
    """Initialize both CO2 film equations at the supplied bulk state."""
    node, diagnostics = assembly["node"], assembly["diagnostics"]

    def gas_film(log_loading):
        state[11] = log_loading
        film = diagnostics(state)
        state[8] = float(film[1] / (film[2] * film[-1]))
        return float(node(position, state)[2][2])

    midpoint = gas_film(0.)
    if midpoint == 0.:
        return
    direction = 1. if midpoint < 0 else -1.
    good, step = 0., 0.035
    for _ in range(14):
        trial = float(np.clip(good + direction * step, lower[11], upper[11]))
        if trial == good:
            break
        try:
            value = gas_film(trial)
        except RuntimeError as error:
            if "Finite-rate film G - D m must be positive" not in str(error):
                raise
            step *= 0.5
            continue
        if midpoint * value <= 0:
            root = brentq(gas_film, *sorted((good, trial)), xtol=1e-8)
            gas_film(root)
            return
        good, step = trial, step * 1.5
    raise ValueError(f"Admissible CO2 film seed has no bracket at {position:g} m")


def sample(function, profile):
    columns = [function(state=state) for state in np.asarray(profile).T]
    return {name: [float(column[name]) for column in columns] for name in function.name_out()}


def run(source, seed, output_root, fraction, restart, label, match_film, pressure_basis, water_volatility):
    seed_name = seed
    start = perf_counter()
    folder = output_root / (label or f"{source}_{seed_name}")
    folder.mkdir(parents=True, exist_ok=False)
    request, archived, _ = reduced_input("7C", 33)
    request["execution"].update(wall_limit_s=60, output_dir=str(folder.resolve()))
    config = resolve_column_config(request)
    frame, _ = _case_frame(config)
    inputs = _resolved_inputs(config, frame)
    assembly, driving, bounds, provenance = build_probe(
        config, inputs, source, fraction, pressure_basis, water_volatility)
    grid, node = assembly["coordinate"], assembly["node"]
    seed_records = {}
    initial = np.zeros((12, grid.size))
    for name, weight in SEEDS[seed_name]:
        path = PRIOR / name / "result.json"
        seed = read(path)["result"]
        np.testing.assert_array_equal(seed["grid"], grid)
        initial += weight * np.asarray(seed["profile"])
        seed_records[str(path.relative_to(Path.cwd()))] = {"weight": weight, "sha256": digest(path)}
    uncorrected = initial.copy()
    policy = archived["scaling"]["policy"]
    lower, upper = _conserved_state_bounds(policy)
    if restart:
        prior = read(restart)["result"]
        np.testing.assert_array_equal(prior["grid"], grid)
        initial = np.asarray(prior["profile"])
    settings = request["numerics"]["solver_settings"]
    scale = {k: np.asarray(archived["scaling"][k])
             for k in ("state_scale", "balance_scale", "algebraic_scale", "boundary_scale")}
    write(folder / "inputs.json", dict(case="7C", source=source, amplitude=fraction, seed=seed_name,
          seed_profiles=seed_records, co2_film_matched=match_film, pressure_basis=pressure_basis,
          water_volatility_factor=water_volatility, script_sha256=digest(Path(__file__)), restart=None if not restart else dict(path=str(restart), sha256=digest(restart)),
          request=request, config=config.as_dict(), resolved_inputs=inputs, source_identity=_source_identity(),
          scaling_policy=policy, archived_attempt_id=archived["attempt_id"], measured_loading_domain=bounds,
          measured_temperature_C=TEMPERATURES_C, temperature_ramp_k=TEMPERATURE_RAMP_K,
          loading_ramp=SOLVENT_LOADING_RAMP, vle_provenance=provenance["sources"].get(source),
          initial=initial, initial_before_algebraic_correction=uncorrected))
    if match_film or (seed_name == "cool" and not restart):
        for z, state in zip(grid, initial.T, strict=True):
            if match_film:
                match_co2_film(z, state, assembly, lower, upper)
            # Algebraically initialize water and then energy at the seed bulk state.
            state[9] -= float(node(z, state)[2][3])
            state[10] -= float(node(z, state)[2][4])
    record_inputs = read(folder / "inputs.json")
    record_inputs["initial"] = initial
    write(folder / "inputs.json", record_inputs)
    seed_driving = sample(driving, initial)
    write(folder / "initial_driving.json", dict(z_m=grid, **seed_driving))
    if seed_name == "hot":
        for key in ("aronu", "jou"):
            gap = np.asarray(seed_driving[f"{key}_bulk_gap_pa"])
            print(f"hot-seed {key} negative nodes: {grid[gap < 0]}", flush=True)
    callback = Iteration(folder / "iterate.json", scale["state_scale"], grid.size, start, 44)
    result = solve_conservative_collocation(
        node, assembly["boundary"], grid, initial, lower, upper, **scale,
        iteration_callback=callback, scheme="trapezoidal", tolerance=settings["tolerance"],
        max_iterations=settings["max_iterations"],
    )
    record = dict(result=result, scaling=scale, runtime_s=perf_counter()-start)
    if result["profile_finite"]:
        profile = np.asarray(result["profile"])
        values = [node(pos, state) for pos, state in zip(grid, profile.T, strict=True)]
        record.update(conserved=np.column_stack([np.asarray(value[0]).ravel() for value in values]),
                      sources=np.column_stack([np.asarray(value[1]).ravel() for value in values]),
                      driving=sample(driving, profile))
        native = assembly["liquid"]._accepted
        record["engine_liquid_linear_solver"] = getattr(native[1], "linear_solver", None) if native else None
    write(folder / "result.json", record)
    print(folder.name, result["status"], result["scaled_residual_inf"], "runtime", record["runtime_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("fit_a", "aronu", "jou"))
    parser.add_argument("seed", choices=SEEDS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT / "attempts")
    parser.add_argument("--fraction", type=float, default=1.)
    parser.add_argument("--restart", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--match-film", action="store_true")
    parser.add_argument("--pressure-basis", choices=("log_pressure", "linear_pressure"), default="log_pressure")
    parser.add_argument("--water-volatility", type=float, default=1.)
    run(**vars(parser.parse_args()))
