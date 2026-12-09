"""Bounded, conservative Shahid R2 calculation with study-specific transport."""
import argparse
import csv
import hashlib
import json
import math
import runpy
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from mea_absorption_column.BVP.Coupled_Column import build_column_balance_functions
from mea_absorption_column.Properties.Amine_Properties import MDEA_PROPERTIES
from mea_absorption_column.Thermodynamics.casadi_reactive import build_caloric_flow_function
from mea_absorption_column.Thermodynamics.reactive_bundle import engine_liquid, engine_vapor
from mea_absorption_column.Transport.Hydraulic_Variables_Correlations import (
    holdup_expression, interfacial_area_expression,
)
from mea_absorption_column.Transport.Pressure_Drop import pressure_drop_expression
from mea_absorption_column.Transport.Transfer_Coefficients import (
    gas_mass_transfer_expression, heat_transfer_expression, liquid_mass_transfer_expression,
)

ROOT = Path(__file__).resolve().parents[4]
HERE = ROOT / "analyses/mdea_shahid_r2/results/runs/issue102_exploratory_r2"
OUTPUT = ROOT / ".pse-runs/mdea_shahid_r2/issue102_exploratory_r2"
DATA = ROOT / "src/mea_absorption_column/data/epcsaft_datasets"
B1 = DATA / "MDEA_B1_217026ab"
STAGE4 = ROOT / "analyses/bvp_solution_methods/results/runs/issue85_stage4_20261030/declared"
VAPOR_IDS = ("carbon-dioxide", "water", "methane")
MW_V = np.array([0.04401, 0.01801528, 0.016043])
LENGTH = 2.04
AREA = math.pi * 0.046**2 / 4
Q_LEAN = AREA * 3.6 / 3600
PRESSURE = 4e6
PACKING = np.array([500., 0.95, 0.203, 0.35, 0.017, 0.292, 0.119])
H_REF = np.array([-393522.4, -241826.4])
SCALE = np.array([0.01, 0.1, 0.01, 1e-4, 10., 10., 100.])
OFFSET = np.array([0., 0., 0., 0., 303.15, 303.15, PRESSURE])
BALANCE_SCALE = np.array([0.01, 1e-4, 0.01, 1e-4, 100., 100., 100.])
BOUNDARY_SCALE = np.array([0.01, 0.1, 0.01, 1e-4, 10., 10., 100.])
CASES = {
    "baseline": {},
    "cold_inlets": {"liquid_t": 298.15, "gas_t": 298.15},
    "warm_inlets": {"liquid_t": 308.15, "gas_t": 308.15},
    "low_loading": {"loading": 0.001},
    "high_loading": {"loading": 0.10},
    "slow_kinetics": {"kinetics_multiplier": 0.5},
    "fast_kinetics": {"kinetics_multiplier": 2.0},
    "less_area": {"area_multiplier": 0.75},
    "more_area": {"area_multiplier": 1.25},
}
DEFAULTS = dict(liquid_t=303.15, gas_t=303.15, loading=0.01, inlet_water=1e-6,
                kinetics_multiplier=1., area_multiplier=1., sigma_multiplier=1.)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False,
                               default=lambda x: np.asarray(x).tolist()) + "\n")


def figure_data():
    with (HERE / "shahid_table3.csv").open(newline="") as handle:
        data = np.array([[float(r["depth_m"]), float(r["co2_mol_percent"])]
                         for r in csv.DictReader(handle)])
    return data[:, 0], data[:, 1] / 100


def materialize_inputs(output):
    """Select the CO2–water submodel and add only the pinned methane record."""
    params = read(DATA / "MEA_neutral_vapor/parameters.json")
    methane = read(HERE / "methane-engine-record.json")
    params["document_id"] = "shahid-r2-exploratory-methane-vapor"
    params["purpose"] = "Study-local neutral CO2–water–methane vapor"
    params["components"] = [c for c in params["components"] if c["component_id"] in VAPOR_IDS]
    params["components"].append(methane["component"])
    params["domains"] = [d for d in params["domains"]
                         if d["domain_id"] not in ("nitrogen-fit-range", "oxygen-fit-range")]
    params["domains"].extend(methane["domains"])
    params["sources"] = [s for s in params["sources"] if s["source_id"] != "thermopack-oxygen-d68c794"]
    params["pairs"] = [p for p in params["pairs"]
                       if {p["component_id_a"], p["component_id_b"]} == set(VAPOR_IDS[:2])]
    # Methane has no association sites. Unfitted cross-dispersion corrections
    # must be explicitly declared for the pinned Engine.
    params["sources"].append(dict(
        source_id="shahid-r2-methane-combining-rule",
        citation="Issue #102 exploratory declaration",
        use_basis="Unfitted zero correction to standard methane cross-dispersion mixing",
    ))
    for first, second in (("carbon-dioxide", "methane"), ("methane", "water")):
        pair = deepcopy(params["pairs"][0])
        pair.update(component_id_a=first, component_id_b=second)
        coefficient = pair["coefficients"][0]
        coefficient["identity"] = f"pair/{first}/{second}/k_ij"
        coefficient.pop("source_sha256")
        coefficient["value"]["magnitude"] = 0.
        coefficient["provenance"].update(
            locator="Explicit zero correction for the exploratory run",
            source_id="shahid-r2-methane-combining-rule",
        )
        params["pairs"].append(pair)
    caloric = read(B1 / "caloric.json")
    del caloric["components"]["methyldiethanolamine"]
    caloric["components"]["methane"] = dict(
        representation="shomate_cp", range_k=[298., 1300.],
        coefficients=[-0.703029, 108.4773, -42.52157, 5.862788, 0.678565],
    )
    write(output / "vapor-parameters.json", params)
    write(output / "vapor-caloric.json", caloric)
    reactions = read(STAGE4 / "reactions.json")
    reactions["schema"] = "absorber-engine-reactions-v1"
    write(output / "liquid-reactions.json", reactions)


def make_phases():
    handoff = read(B1 / "handoff.json")
    checks = {"parameters.json": handoff["fitted_parameter_document"]["B1"]["sha256"],
              "caloric.json": next(row["sha256"] for row in handoff["files"]
                                   if row["path"] == "inputs/caloric.json")}
    for name, expected in checks.items():
        if hashlib.sha256((B1 / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Retained B1 {name} hash disagrees with its handoff")
    declaration = read(STAGE4 / "declaration.json")
    declaration["roles"]["inert_gases"] = ["methane"]
    liquid = engine_liquid(B1, B1 / "caloric.json", name="shahid_liquid",
                           declarations=declaration, reaction_path=HERE / "liquid-reactions.json",
                           row_tolerance=1e-10)
    vapor = engine_vapor(HERE / "vapor-parameters.json", HERE / "vapor-caloric.json",
                         name="shahid_vapor", declarations=dict(
                             roles=declaration["roles"], vapor_feed_order=VAPOR_IDS,
                             vapor_support=VAPOR_IDS))
    return liquid, vapor


def sigma_unloaded(temperature, mole_fraction):
    # Alvarez et al. Table 5, normal inlet composition bracket, mN/m.
    t_c = temperature - 273.15
    return np.interp(mole_fraction, [0.091, 0.131],
                     [55.9114 - 0.1531*t_c, 53.7714 - 0.1525*t_c]) * 1e-3


def vapor_transport(temperature, pressure, y):
    # CO2/H2O viscosity laws from Transport_Properties; CH4 at 300 K with T^0.7.
    pure_mu = np.array([2.148e-6 * temperature**0.46 / (1 + 290/temperature),
                        1.7096e-8 * temperature**1.1146,
                        1.10e-5 * (temperature/300)**0.7])
    mass_ratio = MW_V[:, None] / MW_V
    phi = (1 + np.sqrt(pure_mu[:, None]/pure_mu) / mass_ratio**0.25)**2
    phi /= np.sqrt(8 * (1 + mass_ratio))
    viscosity = np.sum(y * pure_mu / (phi @ y))
    # Fuller binary volume method, mixture average, nominal 1/P scaling.
    volume = np.cbrt([26.9, 12.7, 25.14])
    binary = (1.013e-2 * temperature**1.75 / pressure
              * np.sqrt(1e-3 * (1/MW_V[:, None] + 1/MW_V))
              / (volume[:, None] + volume)**2)
    inverse = 1/binary
    np.fill_diagonal(inverse, 0)
    return viscosity, ((1-y) / (inverse @ y))[:2]


def co2_film(temperature, pressure_fugacity, free_concentration, free_amine,
             liquid_diffusivity, amine_diffusivity, kl, kg, vapor_fugacity, kinetics):
    """Match gas-film flux to a Camacho-rate, Shahid Eq. 16 liquid film."""
    henry = pressure_fugacity / free_concentration
    rate = kinetics * math.exp(22.4 - 6243.5 / temperature) / 1000
    hatta = math.sqrt(rate * free_amine * liquid_diffusivity) / kl

    def enhancement(f_interface):
        c_interface = f_interface / henry
        ei_minus_one = amine_diffusivity * free_amine / (liquid_diffusivity * c_interface)
        e1_minus_one = hatta / math.tanh(hatta) - 1
        return 1 + (ei_minus_one**-1.35 + e1_minus_one**-1.35)**(-1/1.35)

    def mismatch(f_interface):
        return kg * (vapor_fugacity - f_interface) - (
            enhancement(f_interface) * kl / henry * (f_interface - pressure_fugacity)
        )

    f_interface = brentq(mismatch, *sorted((pressure_fugacity, vapor_fugacity)), xtol=0.01)
    return (kg * (vapor_fugacity - f_interface), enhancement(f_interface), hatta,
            henry, f_interface, mismatch(f_interface))


class Column:
    def __init__(self, case):
        self.case = case
        self.liquid, self.vapor = make_phases()
        self.caloric = build_caloric_flow_function(self.vapor)
        tl, tv = case["liquid_t"], case["gas_t"]
        c, a = 3000 * case["loading"], 3000.
        # Engine true liquid volume targets 3 mol MDEA per litre at the inlet.
        target_volume = 1e-3
        c, a = c * target_volume, a * target_volume

        def liquid_volume_error(w):
            state = np.asarray(self.liquid([tl, PRESSURE, c, w, a])).ravel()
            return state[:8].sum() / state[10] - target_volume

        water = brentq(liquid_volume_error, 30., 50., xtol=1e-6)
        self.fl = np.array([c, water, a]) * Q_LEAN / target_volume
        dry_co2 = figure_data()[1][-1]
        y_h2o = case["inlet_water"]
        y_feed = np.array([dry_co2 * (1-y_h2o), y_h2o, (1-dry_co2) * (1-y_h2o)])
        self.fv = y_feed * (1.8 / 3600) / (y_feed @ MW_V)
        self.balance, self.boundary_fn = build_column_balance_functions(
            self.liquid, self.vapor, liquid_feed_mol_s=self.fl, vapor_feed_mol_s=self.fv,
            liquid_temperature_k=tl, vapor_temperature_k=tv, bottom_pressure_pa=PRESSURE,
            area_m2=AREA, packing=PACKING,
            prescribed_closures=dict(area_per_length={"value": 1.}, holdup={"value": 0.},
                                     pressure_gradient={"value": 0.}),
        )
        self.amine_index = self.liquid.component_ids.index("methyldiethanolamine")
        self.co2_index = self.liquid.component_ids.index("carbon-dioxide")
        self._node_cache = {}
        self.wall_limit_s = math.inf
        self.started = time.monotonic()

    def node(self, scaled):
        """Return shared conservative balances with the R2 transfer closure."""
        key = scaled.tobytes()
        if key in self._node_cache:
            return self._node_cache[key]
        if time.monotonic() - self.started > self.wall_limit_s:
            raise TimeoutError("R2 case exceeded execution.wall_limit_s")
        fc_l, fw_l, fc_v, fw_v, tl, tv, pressure = scaled * SCALE + OFFSET
        state = [fc_l, fw_l, fc_v, fw_v, tl, tv, pressure, 0.]
        conserved, _, _, l, v, hydraulics = [np.asarray(a).ravel() for a in
                                            self.balance(state, [0., 0., 0.])]
        q_l, q_v, rho_l, rho_v = hydraulics[:4]
        liquid_flow = np.array([fc_l, self.fl[2], fw_l])
        liquid_x = liquid_flow / liquid_flow.sum()
        mass = liquid_flow * np.array([MW_V[0], self.liquid.molar_masses[self.amine_index], MW_V[1]])
        mass /= mass.sum()
        mu_l, _ = MDEA_PROPERTIES.viscosity_correlation(tl, liquid_x, mass[1], mass[2])
        d_l, d_mdea, d_ion = MDEA_PROPERTIES.diffusivity_correlation(
            tl, liquid_x, pressure, mu_l, liquid_flow.sum()/q_l)
        sigma = self.case["sigma_multiplier"] * sigma_unloaded(tl, self.fl[2]/(self.fl[2]+fw_l))
        vapor_flow = np.array([fc_v, fw_v, self.fv[2]])
        vapor_y = vapor_flow / vapor_flow.sum()
        mu_v, d_v = vapor_transport(tv, pressure, vapor_y)
        ul, uv = q_l/AREA, q_v/AREA
        h_l, h_v = holdup_expression(ul, mu_l, rho_l, PACKING)
        _, ae_area = interfacial_area_expression(rho_l, sigma, ul, AREA, PACKING)
        ae_area *= self.case["area_multiplier"]
        gradient = pressure_drop_expression(h_l, rho_l, rho_v, mu_l, mu_v, AREA, ul, uv, PACKING)
        kl = liquid_mass_transfer_expression(d_l, mu_l, rho_l, ul, PACKING)
        kg, kg_w = [gas_mass_transfer_expression(d, mu_v, rho_v, uv, h_v, tv, PACKING) for d in d_v]
        free_co2, free_mdea = l[[self.co2_index, self.amine_index]] / q_l
        li, vi = self.liquid.output_index, self.vapor.output_index
        f_l_co2, f_v_co2 = l[li["fugacity:carbon-dioxide"]], v[vi["fugacity:carbon-dioxide"]]
        j_c, enhancement, hatta, henry, f_interface, interface_error = co2_film(
            tl, f_l_co2, free_co2, free_mdea, d_l, d_mdea, kl, kg, f_v_co2,
            self.case["kinetics_multiplier"])
        j_w = kg_w * (v[vi["fugacity:water"]] - l[li["fugacity:water"]])
        _, cp_v, partial_h = self.caloric([tv, pressure, *vapor_flow])
        cp_v, partial_h = float(cp_v), np.asarray(partial_h).ravel()
        conductivity = mu_v * cp_v / (vapor_y @ MW_V) / 0.75
        heat = heat_transfer_expression(pressure, kg, conductivity, cp_v, v[2], d_v[0])
        enthalpy = heat * (tv-tl) + partial_h @ [j_c, j_w]
        sources = np.asarray(self.balance(state, ae_area * np.array([j_c, j_w, enthalpy]))[1]).ravel()
        sources[6] = -gradient
        # Remove common formation-enthalpy offsets from both phases and sources.
        for vector in (conserved, sources):
            vector[4] -= H_REF @ vector[:2]
            vector[5] -= H_REF @ vector[2:4]

        diagnostics = dict(wet_co2=vapor_y[0], dry_co2=fc_v/(fc_v+self.fv[2]),
                           co2_flux=j_c, water_flux=j_w, area_m2_m3=ae_area/AREA,
                           enhancement=enhancement, hatta=hatta, henry_pa_m3_mol=henry,
                           interface_co2_fugacity_pa=f_interface, interface_flux_error=interface_error,
                           gas_co2_fugacity_pa=f_v_co2, liquid_co2_fugacity_pa=f_l_co2,
                           liquid_mdea_mol_m3=self.fl[2]/q_l, liquid_viscosity_pa_s=mu_l,
                           surface_tension_n_m=sigma, co2_diffusivity_m2_s=d_l,
                           mdea_diffusivity_m2_s=d_mdea, proxy_ion_diffusivity_m2_s=d_ion,
                           liquid_holdup=h_l, liquid_density_kg_m3=rho_l,
                           component_error_mol_s=np.asarray(list(self.liquid.components.values())) @ l[:8]
                                                 - [fc_l, fw_l, self.fl[2]],
                           charge_error_mol_s=np.dot(self.liquid.charges, l[:8]))
        if len(self._node_cache) > 4096:
            self._node_cache.clear()
        self._node_cache[key] = (conserved, sources, diagnostics)
        return self._node_cache[key]

    def boundary(self, scaled):
        bottom, top = scaled[[0, -1]] * SCALE + OFFSET
        return np.asarray(self.boundary_fn([*bottom, 0.], [*top, 0.])).ravel() / BOUNDARY_SCALE

    def initial_state(self, z):
        gas_c = self.fv[0] * (1 - 0.45*z/LENGTH)
        liquid_c = self.fl[0] + gas_c - gas_c[-1]
        gas_w = self.fv[1] + 2.0e-5*z/LENGTH
        liquid_w = self.fl[1] + gas_w - gas_w[-1]
        tl = self.case["liquid_t"] + 14*(1-z/LENGTH)
        tv = tl + (self.case["gas_t"]-tl[0]) * np.exp(-15*z)
        return (np.column_stack([liquid_c, liquid_w, gas_c, gas_w, tl, tv,
                                 PRESSURE - 10*z]) - OFFSET) / SCALE


def assemble(column, z, states):
    conserved, sources, diagnostics = zip(*(column.node(point) for point in states), strict=True)
    conserved, sources = np.array(conserved), np.array(sources)
    cells = (np.diff(conserved, axis=0)
             - np.diff(z)[:, None]*(sources[:-1] + sources[1:])*0.5)
    boundary = column.boundary(states)
    residual = np.r_[(cells / BALANCE_SCALE).ravel(), boundary]
    return residual, cells, conserved, diagnostics


def jacobian(column, z, states):
    """Differentiate each node once, then assemble the neighboring blocks."""
    count, width = states.shape
    d_conserved, d_source = np.empty((2, count, width, width))
    for i, point in enumerate(states):
        conserved, source, _ = column.node(point)
        for j in range(width):
            step = 3e-5
            shifted = point.copy()
            shifted[j] += step
            next_b, next_r, _ = column.node(shifted)
            d_conserved[i, :, j] = (next_b - conserved) / (step * BALANCE_SCALE)
            d_source[i, :, j] = (next_r - source) / (step * BALANCE_SCALE)

    rows, cols, entries = [], [], []
    for i, spacing in enumerate(np.diff(z)):
        left = -d_conserved[i] - spacing * 0.5*d_source[i]
        right = d_conserved[i+1] - spacing * 0.5*d_source[i+1]
        row, col = np.indices((width, 2*width))
        rows.extend((row + i*width).ravel())
        cols.extend((col + i*width).ravel())
        entries.extend(np.column_stack((left, right)).ravel())

    boundary = column.boundary(states)
    for i in (0, count-1):
        for j in range(width):
            step = 3e-5
            shifted = states.copy()
            shifted[i, j] += step
            derivative = (column.boundary(shifted) - boundary) / step
            rows.extend(range((count-1)*width, count*width))
            cols.extend([i*width+j]*width)
            entries.extend(derivative)
    return coo_matrix((entries, (rows, cols)), shape=(count*width, count*width)).tocsc()


def newton(column, z, states, result, path):
    # The physical bounds apply to Newton trials. Accepted residuals are retained.
    for iteration in range(19):
        residual, cells, conserved, diagnostics = assemble(column, z, states)
        maximum = max(abs(residual))
        physical = states * SCALE + OFFSET
        print(f"iteration={iteration} scaled_max={maximum:.5g} "
              f"gas_out_dry={diagnostics[-1]['dry_co2']:.6f} "
              f"liquid_T_range={physical[:, 4].min():.2f}..{physical[:, 4].max():.2f}",
              flush=True)
        result.update(iterations=iteration, scaled_residual_max=maximum, scaled_residual=residual,
                      cells_residual=cells, states=physical, nodes=diagnostics,
                      elapsed_s=time.monotonic()-column.started,
                      liquid_native_solves=column.liquid.stats["native_solves"],
                      vapor_native_solves=column.vapor.stats["native_solves"],
                      conservation=dict(
                          co2_mol_s=float(np.ptp(conserved[:, 0]-conserved[:, 2])),
                          water_mol_s=float(np.ptp(conserved[:, 1]-conserved[:, 3])),
                          shifted_energy_w=float(np.ptp(conserved[:, 4]-conserved[:, 5])),
                      ))
        write(path, result)
        if maximum < 2e-6:
            return True

        direction = spsolve(jacobian(column, z, states), -residual).reshape(states.shape)
        norm = np.linalg.norm(residual)
        for power in range(12):
            trial = states + 0.5**power * direction
            physical = trial * SCALE + OFFSET
            if (np.min(physical[:, :4]) <= 0 or np.min(physical[:, 4:6]) < 298.0
                    or np.max(physical[:, 4:6]) > 355 or np.min(physical[:, 6]) < 0.99*PRESSURE):
                continue
            try:
                next_r = assemble(column, z, trial)[0]
            except (ValueError, RuntimeError) as error:
                print(f"iteration={iteration} backtrack={power}: {error}", flush=True)
                continue
            if np.linalg.norm(next_r) < norm:
                states = trial
                break
        else:
            result.update(stopping_reason="line search exhausted",
                          undamped_step_scaled_inf=np.max(abs(direction)))
            return False
    result["stopping_reason"] = "iteration budget exhausted"
    return False


def case_grid(refinement):
    grid = np.array([0., .006, .016, .035, .07, .13, .22, .34, .51, .68, .85, 1.02,
                     1.19, 1.36, 1.53, 1.70, 1.87, 2.04])
    return np.r_[np.concatenate([np.linspace(l, r, refinement, endpoint=False)
                                 for l, r in zip(grid[:-1], grid[1:], strict=True)]), LENGTH]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=CASES)
    parser.add_argument("--label")
    parser.add_argument("--materialize-inputs", action="store_true")
    parser.add_argument("--refinement", type=int, default=1, choices=(1, 2, 4))
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--wall-limit-s", type=float, default=180)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.materialize_inputs:
        args.output.mkdir(parents=True, exist_ok=True)
        materialize_inputs(args.output)
        return
    if not args.case or not args.label:
        parser.error("a case and --label are required")
    started = time.monotonic()
    case = DEFAULTS | CASES[args.case]
    z = case_grid(args.refinement)
    out = args.output / "attempts" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    runtime = runpy.run_path(str(ROOT / "scripts/check_epcsaft_integration.py"))
    contract = runtime["load_contract"]()
    engine = runtime["resolve_epcsaft"](contract)
    if engine["wheel_sha256"] != contract["final_identity"]["wheel_sha256"]:
        raise RuntimeError("R2 requires the frozen Engine wheel")
    result = dict(case=args.case, inputs=case, execution=dict(wall_limit_s=args.wall_limit_s),
                  engine_wheel=Path(engine["wheel_path"]).name, engine_wheel_sha256=engine["wheel_sha256"],
                  z_from_gas_inlet_m=z, status="started")
    write(out, result)
    try:
        column = Column(case)
        column.started, column.wall_limit_s = started, args.wall_limit_s
        result.update(lean_feed_mol_s=column.fl, gas_feed_mol_s=column.fv)
        if args.seed is None:
            states = column.initial_state(z)
        else:
            seed = read(args.seed)
            physical = np.array(seed["states"])
            states = np.column_stack([np.interp(z, seed["z_from_gas_inlet_m"], row)
                                      for row in physical.T])
            old = seed["inputs"]
            states[:, 4] += case["liquid_t"] - old["liquid_t"]
            states[:, 5] += case["gas_t"] - old["gas_t"]
            states[:, :2] += column.fl[:2] - np.array(seed["lean_feed_mol_s"])[:2]
            states[:, 2:4] += column.fv[:2] - np.array(seed["gas_feed_mol_s"])[:2]
            states = (states - OFFSET) / SCALE
        solved = newton(column, z, states, result, out)
        result["status"] = "converged" if solved else "numerical gate missed"
        _, liquid_state = column.liquid.solve(tuple([
            case["liquid_t"], result["states"][-1, 6], *column.fl]))
        result["liquid_linear_solver"] = liquid_state.linear_solver
        result["liquid_native_inlet_tolerance_met"] = liquid_state.requested_tolerance_met
    except Exception as error:
        result.update(status="interrupted", exact_error=str(error))
        raise
    finally:
        result["elapsed_s"] = time.monotonic()-started
        write(out, result)
    if not solved:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
