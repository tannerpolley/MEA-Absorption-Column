"""One-at-a-time probes in the Fit A reduced-film column graph."""
import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import casadi as ca
import numpy as np

from mea_absorption_column.BVP import Coupled_Column as coupled
from mea_absorption_column.BVP.Methods.Casadi_Collocation import solve_conservative_collocation
from mea_absorption_column.column import (
    _build_conserved_assembly, _case_frame, _conserved_state_bounds, _resolved_inputs, _safe,
    _source_identity, resolve_column_config,
)

OUTPUT = Path(__file__).resolve().parent
SEVEN_CASE = Path("analyses/species_film/results/runs/seven_case")
PROBES = {
    "baseline": ("none", 0, "Reproduce the archived reduced prediction on the same grid."),
    "water_transfer_0": ("water_transfer", 0, "Suppressing interphase water transfer should remove the latent-heat loop and cool the upper taps."),
    "water_transfer_0.5": ("water_transfer", 0.5, "Halving the gas-side water coefficient should weaken latent-heat recirculation."),
    "volatility_0.8": ("volatility", 0.8, "Less liquid water fugacity should weaken evaporation into the hot plume."),
    "volatility_0.9": ("volatility", 0.9, "A smaller fugacity decrease tests whether the condensation response is nonlinear."),
    "volatility_1.2": ("volatility", 1.2, "More liquid water fugacity should divert more heat to evaporation."),
    "heat_transfer_0.5": ("heat_transfer", 0.5, "Weaker gas-side conduction should allow greater phase temperature separation."),
    "heat_transfer_2": ("heat_transfer", 2, "Greater conduction should reduce the interphase temperature difference."),
    "heat_capacity_1.05": ("heat_capacity", 1.05, "Test the heat capacity response near the archived branch."),
    "heat_capacity_1.1": ("heat_capacity", 1.1, "Continue the heat capacity test on the same branch."),
    "heat_capacity_1.2": ("heat_capacity", 1.2, "Greater liquid heat capacity should cool the liquid rise above the lean feed temperature."),
    "heat_of_absorption": ("heat_of_absorption", 10000, "A smaller heat release per mole of CO2 should cool the hot region."),
    "wall_loss": ("wall_loss", 20, "An ambient heat sink should cool the hot region and relieve any temperature-driven CO2 equilibrium pinch."),
    "wall_loss_100": ("wall_loss", 100, "A larger heat sink tests the heat loss scale needed to match the taps."),
    "humidity_half": ("humidity", 0.5, "A drier inlet at fixed dry species flows should consume more heat for evaporation."),
    "gas_temperature": ("gas_temperature", 5, "A warmer inlet at fixed humidity should warm the bottom more than the upper taps."),
    "lean_loading": ("lean_loading", -0.01, "At a CO2 equilibrium pinch, a lower liquid loading should restore driving force and increase capture."),
}


def read(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return json.load(stream)


def reduced_input(case, nodes):
    directory = SEVEN_CASE / case
    reference = read(directory / "species_n65_m96/attempt.json.gz")
    request = read(directory / "species_n65_m96.request.json")
    request["model"] = {"film_model": "finite_rate_film", "henry_basis": "epcsaft_free_co2"}
    settings = request["numerics"]["solver_settings"]
    for key in ("film_cells", "film_rate_multiplier", "film_mobility_power"):
        settings.pop(key, None)
    settings["nodes"] = nodes
    request.pop("initialization", None)
    # Each one-factor run uses a grid-matched reduced seed where available.
    mesh = OUTPUT.parent / "issue103_mesh"
    seed = read(directory / "reduced_n33/attempt.json") if case == "7C" else read(
        mesh / f"finite_rate_{case.lower()}_trapezoidal_65/attempt.json")
    if case == "7C" and nodes == 65:
        seed = read(directory / "reduced_n65_seed.json")
    return request, seed, reference


class Iteration(ca.Callback):
    def __init__(self, path, scale, nodes, start, wall_limit):
        super().__init__()
        self.path, self.scale, self.nodes = path, scale, nodes
        self.start, self.wall_limit = start, wall_limit
        self.construct("retain_iterate")

    def get_n_in(self):
        return ca.nlpsol_n_out()

    def get_n_out(self):
        return 1

    def get_name_in(self, index):
        return ca.nlpsol_out(index)

    def get_sparsity_in(self, index):
        name = ca.nlpsol_out(index)
        size = {"f": 1, "lam_p": 0}.get(name, self.nodes * self.scale.size)
        return ca.Sparsity.dense(size, 1)

    def eval(self, args):
        state = np.asarray(args[0]).reshape((self.scale.size, self.nodes), order="F")
        data = dict(profile=state * self.scale[:, None], scaled_residual_inf=float(ca.norm_inf(args[2])))
        self.path.write_text(json.dumps(_safe(data)) + "\n")
        return [int(perf_counter() - self.start > self.wall_limit)]


def run(case, label, nodes, restart, output_root):
    start = perf_counter()
    factor, value, prediction = PROBES[label]
    request, seed, _ = reduced_input(case, nodes)
    suffix = "_restart" if restart else ""
    output = output_root / case / f"{label}_n{nodes}{suffix}"
    output.mkdir(parents=True, exist_ok=False)
    request["execution"].update(wall_limit_s=60, output_dir=str(output.resolve()))
    config = resolve_column_config(request)
    frame, _ = _case_frame(config)
    inputs = _resolved_inputs(config, frame)
    data = dict(case=case, factor=factor, value=value, prediction=prediction, request=request,
                config=config.as_dict(), source_identity=_source_identity(), resolved_inputs=inputs,
                seed_attempt_id=seed["attempt_id"], restart=restart)
    (output / "inputs.json").write_text(json.dumps(_safe(data), indent=2) + "\n")

    original_interface = coupled.interface_balance_residuals

    def interface(transfer, **kwargs):
        if factor == "volatility":
            kwargs["liquid_water_fugacity_pa"] *= value
        elif factor == "heat_transfer":
            kwargs["heat_coefficient_w_m2_k"] *= value
        elif factor == "water_transfer":
            kg = kwargs["gas_coefficients_mol_m2_s_pa"]
            kwargs["gas_coefficients_mol_m2_s_pa"] = ca.vertcat(kg[0], value * kg[1])
        return original_interface(transfer, **kwargs)

    coupled.interface_balance_residuals = interface
    try:
        assembly = _build_conserved_assembly(config, inputs)
    finally:
        coupled.interface_balance_residuals = original_interface

    original_node, original_boundary = assembly["node"], assembly["boundary"]
    grid = assembly["coordinate"]
    liquid_feed, vapor_feed, tl_in = inputs["parameters"][:3]
    liquid = assembly["liquid"]
    liquid_in = np.r_[tl_in, inputs["parameters"][7], liquid_feed]
    liquid_cp = liquid.enthalpy_temperature_derivative(liquid_in)
    perimeter = 2 * np.sqrt(np.pi * inputs["parameters"][6])
    z, u = ca.MX.sym("z"), ca.MX.sym("u", 12)
    conserved, sources, algebraic = original_node(z, u)
    conserved_l = conserved[4]
    if factor == "heat_capacity":
        conserved_l += (value - 1) * liquid_cp * (u[4] - tl_in)
    elif factor == "heat_of_absorption":
        conserved_l += value * (u[0] - liquid_feed[0])
    conserved = ca.vertcat(conserved[:4], conserved_l, conserved[5:])
    if factor == "wall_loss":
        loss = value * perimeter * (u[4] - 298.15)
        sources = ca.vertcat(sources[:4], sources[4] + loss, sources[5:])
    bottom, top = ca.MX.sym("bottom", 12), ca.MX.sym("top", 12)
    boundary_residual = original_boundary(bottom, top)
    offsets = np.zeros(7)
    if factor == "humidity":
        offsets[3] = vapor_feed[1] * (value - 1)
    elif factor == "gas_temperature":
        offsets[5] = value
    elif factor == "lean_loading":
        offsets[0] = liquid_feed[1] * value
    node = ca.Function("probe_column", [z, u], [conserved, sources, algebraic])
    boundary = ca.Function("probe_boundary", [bottom, top], [boundary_residual - offsets])
    matched = output.parent / f"baseline_n{nodes}/result.json"
    if factor != "none" and matched.is_file():
        prior = read(matched)["result"]
        seed = {**seed, "native_profile": {"grid": prior["grid"], "state_matrix": prior["profile"]}}
    old_grid = seed["native_profile"]["grid"]
    initial = np.array([np.interp(grid, old_grid, row) for row in seed["native_profile"]["state_matrix"][:12]])
    for row, offset in ((0, offsets[0]), (3, offsets[3]), (5, offsets[5])):
        initial[row] += offset
    if factor == "water_transfer" and value == 0:
        initial[1], initial[3] = liquid_feed[2], vapor_feed[1]
        initial[4] = tl_in + 80000 * (initial[0] - liquid_feed[0]) / liquid_cp
        initial[5] = initial[4] + (inputs["parameters"][3] - initial[4, 0]) * np.exp(-grid / 0.15)
    if factor != "none":
        for k, position in enumerate(grid):
            state = initial[:, k]
            state[9] -= float(node(position, state)[2][3])
            state[10] -= float(node(position, state)[2][4])
    if restart:
        previous = read(restart)["result"]
        initial = np.array([np.interp(grid, previous["grid"], row) for row in previous["profile"]])
    lower, upper = _conserved_state_bounds(seed["scaling"]["policy"])
    scale = {k: np.asarray(seed["scaling"][k]) for k in ("state_scale", "balance_scale", "algebraic_scale", "boundary_scale")}
    settings = request["numerics"]["solver_settings"]
    callback = Iteration(output / "iterate.json", scale["state_scale"], nodes, start, 44)
    result = solve_conservative_collocation(
        node, boundary, grid, initial, lower, upper, **scale,
        iteration_callback=callback,
        scheme="trapezoidal", tolerance=settings["tolerance"], max_iterations=settings["max_iterations"],
    )
    data = dict(runtime_s=perf_counter()-start, inlet_liquid_cp_w_k=liquid_cp,
                wall_perimeter_m=perimeter, boundary_offsets=offsets, result=result, scaling=scale)
    if result["profile_finite"]:
        profile = np.asarray(result["profile"])
        states = [node(position, state) for position, state in zip(grid, profile.T, strict=True)]
        data.update(conserved=np.asarray([np.asarray(state[0]).ravel() for state in states]).T,
                    sources=np.asarray([np.asarray(state[1]).ravel() for state in states]).T)
        print(case, label, result["status"], result["scaled_residual_inf"], "runtime", data["runtime_s"], flush=True)
    (output / "result.json").write_text(json.dumps(_safe(data), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("probe", choices=PROBES)
    parser.add_argument("--nodes", type=int, default=33)
    parser.add_argument("--restart")
    parser.add_argument("--output-root", type=Path, default=OUTPUT / "probes")
    args = parser.parse_args()
    run(args.case, args.probe, args.nodes, args.restart, args.output_root)
