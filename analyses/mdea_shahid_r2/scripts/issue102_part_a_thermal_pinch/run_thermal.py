"""Run Shahid R2 wall and inlet scenarios on the retained exploratory closure."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import runpy
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "issue102_exploratory_r2"
sys.dont_write_bytecode = True  # Keep archived inputs read-only, including on import.
sys.path.insert(0, str(ARCHIVE))
import run_r2 as r2

RETAINED = r2.HERE / "attempts/baseline_mesh2.json"
OUTPUT = r2.OUTPUT.with_name("issue102_part_a_thermal_pinch")
WALL_PERIMETER = 2 * np.sqrt(np.pi * r2.AREA)
PIN = "38fba6d496b64f932c3235359f86fc4ffa7393cf"
ENERGY_LIMIT_W = 1e-4
MOLAR_LIMIT_MOL_S = 1e-12
WALL_LIMIT_S = 120
LADDER = (2.5, 5, 10, 15, 20, 30, 50)


def scenario(wall=0, ambient=298.15, liquid_t=303.15, gas_t=None, loading=0.01, **changes):
    return r2.DEFAULTS | dict(wall=wall, ambient=ambient, liquid_t=liquid_t,
                              gas_t=liquid_t if gas_t is None else gas_t, loading=loading) | changes


def matrix():
    cases = {"zero_wall": (scenario(), 2, None)}
    for ambient in (298.15, 300.15):
        seed = "zero_wall"
        for wall in LADDER:
            label = f"wall_{wall:g}_amb_{ambient:g}"
            cases[label] = (scenario(wall, ambient), 2, seed)
            seed = label
    cases["isothermal"] = (scenario("isothermal"), 2, "wall_50_amb_298.15")
    for wall in (0, 5, 15):
        anchor = "zero_wall" if wall == 0 else f"wall_{wall}_amb_298.15"
        for temp in (298.15, 300.15, 308.15):
            cases[f"inlet_{temp:g}_wall_{wall}"] = (scenario(wall, liquid_t=temp), 2, anchor)
        if wall:
            for temp in (300.15, 303.15, 308.15):
                seed = anchor if temp == 303.15 else f"inlet_{temp:g}_wall_{wall}"
                cases[f"inlet_ambient_{temp:g}_wall_{wall}"] = (scenario(wall, temp, temp), 2, seed)
        for gas_t in (298.15, 308.15):
            cases[f"gas_{gas_t:g}_wall_{wall}"] = (
                scenario(wall, 300.15, 300.15, gas_t), 2, f"inlet_300.15_wall_{wall}")
        for loading in (0.0001, 0.001, 0.05, 0.10):
            cases[f"loading_{loading:g}_wall_{wall}"] = (scenario(wall, loading=loading), 2, anchor)
    for wall in (0, 15):
        anchor = f"sensitivity_wall_{wall}"
        case = scenario(wall, 300.15, 300.15, loading=0.001)
        cases[anchor] = (case, 2, f"inlet_300.15_wall_{wall}")
        for label, changes in (
            ("slow", {"kinetics_multiplier": 0.5}), ("fast", {"kinetics_multiplier": 2.}),
            ("less_area", {"area_multiplier": 0.75}), ("more_area", {"area_multiplier": 1.25}),
        ):
            cases[f"{anchor}_{label}"] = (case | changes, 2, anchor)
    cases["sensitivity_wall_15_mesh69"] = (cases["sensitivity_wall_15"][0], 4, "sensitivity_wall_15")
    for label in ("wall_50_amb_298.15", "isothermal"):
        cases[f"{label}_mesh69"] = (cases[label][0], 4, label)
    return cases


def trapezoids(z, rate):
    return np.diff(z) * (rate[:-1] + rate[1:]) / 2


class ThermalColumn(r2.Column):
    def node(self, scaled):
        conserved, source, diagnostics = super().node(scaled)
        tl = scaled[4] * r2.SCALE[4] + r2.OFFSET[4]
        if self.case["wall"] == "isothermal":
            # Eliminate the thermostat duty by replacing the liquid energy
            # balance with T_L(z) = T_L at the upstream liquid boundary.
            conserved, source = conserved.copy(), source.copy()
            diagnostics = diagnostics | dict(liquid_shifted_enthalpy_w=conserved[4],
                                             liquid_interphase_source_w_m=source[4])
            conserved[4], source[4] = tl, 0.
        else:
            q_wall = self.case["wall"] * WALL_PERIMETER * (tl - self.case["ambient"])
            source = source.copy()
            source[4] += q_wall
            diagnostics = diagnostics | dict(wall_w_m=q_wall)
        return conserved, source, diagnostics


def balance_errors(z, conserved, cells, nodes, isothermal):
    enthalpy = conserved[:, 4].copy()
    if isothermal:
        enthalpy = np.array([node["liquid_shifted_enthalpy_w"] for node in nodes])
        interphase = np.array([node["liquid_interphase_source_w_m"] for node in nodes])
        wall_cells = np.diff(enthalpy) - trapezoids(z, interphase)
    else:
        wall_cells = trapezoids(z, np.array([node["wall_w_m"] for node in nodes]))
    q_wall = np.r_[0., np.cumsum(wall_cells)]
    gas_h = conserved[:, 5]
    invariant = enthalpy - gas_h - q_wall
    molar = conserved[:, :2] - conserved[:, 2:4]
    molar_global = abs(molar[-1] - molar[0])
    molar_nodal = np.ptp(molar, axis=0)
    molar_cells = np.max(abs(cells[:, :4]), axis=0)
    energy_global = abs(enthalpy[-1] + gas_h[0] - (enthalpy[0] + gas_h[-1] + q_wall[-1]))
    energy_nodal = np.ptp(invariant)
    energy_cells = np.max(abs(cells[:, 5:6] if isothermal else cells[:, 4:6]), axis=0)
    return dict(wall_cell_duty_w=wall_cells, cumulative_wall_duty_w=q_wall,
                molar_global_mol_s=molar_global, molar_nodal_span_mol_s=molar_nodal,
                molar_phase_cell_max_mol_s=molar_cells, energy_global_w=energy_global,
                energy_nodal_span_w=energy_nodal, energy_phase_cell_max_w=energy_cells,
                passed=bool(max(*molar_global, *molar_nodal, *molar_cells) <= MOLAR_LIMIT_MOL_S
                            and max(energy_global, energy_nodal, *energy_cells) <= ENERGY_LIMIT_W))


def initial_state(column, z, seed):
    states = np.column_stack([np.interp(z, seed["z_from_gas_inlet_m"], row)
                              for row in np.asarray(seed["states"]).T])
    states[:, :2] += column.fl[:2] - np.asarray(seed["lean_feed_mol_s"])[:2]
    for index, key in ((4, "liquid_t"), (5, "gas_t")):
        states[:, index] += column.case[key] - seed["inputs"][key]
    if column.case["wall"] == "isothermal":
        states[:, 4] = column.case["liquid_t"]
    return (states - r2.OFFSET) / r2.SCALE


def solve(column, z, states, result, output):
    for iteration in range(19):
        residual, cells, conserved, nodes = r2.assemble(column, z, states)
        maximum = max(abs(residual))
        physical = states * r2.SCALE + r2.OFFSET
        checks = balance_errors(z, conserved, cells, nodes, column.case["wall"] == "isothermal")
        print(f"iter={iteration} scaled_max={maximum:.5g} energy_span_w="
              f"{checks['energy_nodal_span_w']:.5g} dry_out={nodes[-1]['dry_co2']:.8f} "
              f"Tmax={max(physical[:, 4]):.4f}", flush=True)
        result.update(iterations=iteration, scaled_residual_max=maximum, scaled_residual=residual,
                      cells_residual=cells, states=physical, nodes=nodes, conservation=checks,
                      liquid_native_solves=column.liquid.stats["native_solves"],
                      vapor_native_solves=column.vapor.stats["native_solves"])
        r2.write(output, result)
        if maximum < 2e-6 and checks["passed"]:
            return "passed"
        direction = spsolve(r2.jacobian(column, z, states), -residual).reshape(states.shape)
        norm = np.linalg.norm(residual)
        for power in range(12):
            trial = states + 0.5**power * direction
            physical = trial * r2.SCALE + r2.OFFSET
            if (physical[:, :4].min() <= 0 or physical[:, 4:6].min() < 288
                    or physical[:, 4:6].max() > 355 or physical[:, 6].min() < 0.99*r2.PRESSURE):
                continue
            try:
                trial_residual = r2.assemble(column, z, trial)[0]
            except (ValueError, RuntimeError) as error:
                print(f"iter={iteration} backtrack={power}: {error}", flush=True)
                continue
            if np.linalg.norm(trial_residual) < norm:
                states = trial
                break
        else:
            result["undamped_step_scaled_inf"] = np.max(abs(direction))
            return "line search exhausted"
    return "iteration budget exhausted"


def run_case(label, output_dir):
    started = time.monotonic()
    case, refinement, dependency = matrix()[label]
    seed = RETAINED if dependency is None else output_dir / f"{dependency}.json"
    z = r2.case_grid(refinement)
    output = output_dir / f"{label}.json"
    result = dict(case=label, inputs=case, z_from_gas_inlet_m=z, status="started",
                  execution=dict(wall_limit_s=WALL_LIMIT_S, seed=seed.stem))
    try:
        runtime = runpy.run_path(str(r2.ROOT / "scripts/check_epcsaft_integration.py"))
        contract = runtime["load_contract"]()
        identity = contract["final_identity"]
        engine = runtime["resolve_epcsaft"](contract)
        if identity["engine_commit"] != PIN or engine["wheel_sha256"] != identity["wheel_sha256"]:
            raise RuntimeError("Part A requires the frozen 38fba6d4 Engine wheel")
        result.update(engine_commit=PIN, engine_wheel_sha256=engine["wheel_sha256"])
        column = ThermalColumn(case)
        column.started, column.wall_limit_s = started, WALL_LIMIT_S
        result.update(lean_feed_mol_s=column.fl, gas_feed_mol_s=column.fv)
        result["status"] = solve(column, z, initial_state(column, z, r2.read(seed)), result, output)
        _, inlet = column.liquid.solve((case["liquid_t"], result["states"][-1, 6], *column.fl))
        result.update(liquid_linear_solver=inlet.linear_solver,
                      liquid_native_inlet_tolerance_met=inlet.requested_tolerance_met)
    except Exception as error:
        result.update(status="interrupted", exact_error=str(error))
        raise
    finally:
        result["elapsed_s"] = time.monotonic() - started
        r2.write(output, result)


def campaign(output_dir, jobs):
    """Run each case in its own process and keep its solve log and last iterate."""
    cases = matrix()

    def launch(label):
        log = output_dir / f"{label}.log"
        print(f"Starting {label}", flush=True)
        with log.open("x") as handle:
            try:
                run = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--case", label,
                                      "--attempts", str(output_dir)], stdout=handle,
                                     stderr=subprocess.STDOUT, timeout=WALL_LIMIT_S + 5)
            except subprocess.TimeoutExpired:
                handle.write("\nHard case wall limit reached. Last written iterate is retained.\n")
                return "process wall limit"
        if run.returncode:
            return f"process exit {run.returncode}"
        return r2.read(output_dir / f"{label}.json")["status"]

    passed, failed = set(), set()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while todo := list(cases.keys() - passed - failed):
            ready = [label for label in cases if label in todo
                     and (cases[label][2] is None or cases[label][2] in passed)]
            if not ready:
                break
            for label, status in zip(ready, pool.map(launch, ready), strict=True):
                print(f"{label} {status}", flush=True)
                (passed if status == "passed" else failed).add(label)
    if len(passed) != len(cases):
        raise SystemExit(f"Missed: {sorted(failed)}. Unrun: {sorted(cases.keys() - passed - failed)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, default=OUTPUT / "attempts")
    parser.add_argument("--case", choices=matrix())
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    args.attempts.mkdir(parents=True, exist_ok=True)
    if args.case:
        if (args.attempts / f"{args.case}.json").exists():
            parser.error("choose a fresh attempt directory to retain previous results")
        run_case(args.case, args.attempts)
    else:
        if any(args.attempts.iterdir()):
            parser.error("choose an empty attempt directory to retain previous results")
        campaign(args.attempts.resolve(), args.jobs)


if __name__ == "__main__":
    main()
