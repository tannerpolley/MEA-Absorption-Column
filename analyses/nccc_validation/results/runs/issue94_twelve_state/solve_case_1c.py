"""Test whether the corrected 17-node equations converge near the previous solution.

Call the collocation kernel directly with the archived 17-node state as an
initial iterate. Keep the public retained-profile certification requirement
and the original run records intact.
"""
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np

from mea_absorption_column.BVP.Methods.Casadi_Collocation import solve_conservative_collocation
from mea_absorption_column.column import (
    _initialize_conserved_column,
    _prepare_conserved_column_in_process,
    _safe,
    _source_identity,
)
from mea_absorption_column.config.column import resolve_column_config

runs = Path("analyses/nccc_validation/results/runs")
current = runs / "issue94_twelve_state"
seed_path = runs / "chapter3_mea_20261128/twelve_state/enhancement_1C_n17_fresh/attempt.json"
request = json.loads((current / "enhancement_1C_n17_fresh_request.json").read_text())
name = "enhancement_1C_n17_previous_solution"
request["execution"].update(output_dir=str(current / name), wall_limit_s=300)
config = resolve_column_config(request)

started = monotonic()
prepared = _prepare_conserved_column_in_process(config)
checkpoint = {}
policy = config.solvent.transport["execution_policy"]
_, lower, upper = _initialize_conserved_column(
    config, prepared, policy["initial_bulk_state"], policy["initial_interface_bracket"],
    policy["physical_residual_tolerance"], checkpoint,
)
assembly = prepared["assembly"]
node, boundary = assembly["node"], assembly["boundary"]
grid, height = assembly["coordinate"], assembly["height_m"]
scales = {key: checkpoint["scaling"][key] for key in
          ("state_scale", "balance_scale", "algebraic_scale", "boundary_scale")}
settings = config.as_dict()["numerics"]["solver_settings"]
tolerance = settings["tolerance"]
seed = json.loads(seed_path.read_text())
assert seed["numerical_acceptance"] == "accepted"
assert seed["engine"]["actual_sha256"] == prepared["engine"]["actual_sha256"]
for key in ("raw_input", "parameters", "physical_input_sha256", "feed_ids"):
    assert seed["resolved_inputs"][key] == prepared["resolved_inputs"][key], key
np.testing.assert_array_equal(grid, seed["result"]["grid"])
profile = np.asarray(seed["result"]["profile"])
assert np.isfinite(profile).all() and np.all(profile >= lower[:, None]) and np.all(profile <= upper[:, None])
result = solve_conservative_collocation(
    node, boundary, grid, profile, lower, upper, **scales, tolerance=tolerance,
    max_iterations=settings["max_iterations"], scheme="upwind",
    cell_sources=("lower", "lower", "upper", "upper", "lower", "upper", "upper", *["cell"] * 5),
)
physical = None
if result["profile"] is not None:
    profile = np.asarray(result["profile"])
    evaluated = [tuple(np.asarray(value).ravel() for value in node(z, state))
                 for z, state in zip(grid, profile.T, strict=True)]
    conserved = np.column_stack([value[0] for value in evaluated])
    interface = np.column_stack([value[2] for value in evaluated])
    drift = conserved[[2, 3, 5]] - conserved[[0, 1, 4]]
    drift -= drift[:, :1]
    residual = {
        "material": drift[:2], "energy": drift[2], "interface": interface,
        "boundary": np.asarray(boundary(profile[:, 0], profile[:, -1])).ravel(),
    }
    scaled = {
        "material": float(np.max(abs(residual["material"] / scales["boundary_scale"][:2, None]))),
        "energy": float(np.max(abs(residual["energy"] / (scales["balance_scale"][4] * height)))),
        "interface": float(np.max(abs(interface / scales["algebraic_scale"][:, None]))),
        "boundary": float(np.max(abs(residual["boundary"] / scales["boundary_scale"]))),
    }
    physical = {
        "accepted": False,
        "original_residuals": residual,
        "scaled_residual_inf": scaled,
        "criteria": dict.fromkeys(scaled, tolerance),
        "scope": "Native grid conservation, interface, boundary and original bounds",
    }
accepted = (
    result["accepted"] and result["scaled_residual_inf"] <= tolerance
    and result["scaled_bound_violation_inf"] <= tolerance
    and physical is not None and max(physical["scaled_residual_inf"].values()) <= tolerance
    and 0 < profile[2, -1] < profile[2, 0]
)
attempt = {
    "config": config.as_dict(),
    "source_identity": _source_identity(),
    "engine": prepared["engine"],
    "resolved_inputs": prepared["resolved_inputs"],
    "execution": {"runtime_s": monotonic() - started, "status": "completed"},
    "initialization": {
        "policy": "lower-level collocation with a supplied initial iterate",
        "source_file": str(seed_path),
        "source_sha256": hashlib.sha256(seed_path.read_bytes()).hexdigest(),
    },
    "initial_profile": seed["result"]["profile"],
    "scaling": scales,
    "result": result,
    "physical_certification": physical,
    "numerical_acceptance": "accepted" if accepted else "rejected",
}
output = current / name
output.mkdir(exist_ok=False)
(output / "attempt.json").write_text(json.dumps(_safe(attempt), indent=2) + "\n")
print(result["status"], result["iterations"], result["scaled_residual_inf"], attempt["execution"]["runtime_s"])
