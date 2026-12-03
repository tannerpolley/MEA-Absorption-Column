"""Evaluate the original SRP-LG7 equations at starts and the 33-node endpoint."""
from unittest.mock import patch

import casadi as ca
import numpy as np

from mea_absorption_column.BVP.Methods.Casadi_Collocation import solve_conservative_collocation
from mea_absorption_column.column import (
    _conserved_state_bounds,
    _initialize_conserved_column,
    _prepare_conserved_column_in_process,
)
from mea_absorption_column.config.column import resolve_column_config

from run_study import STUDY, read, write


BALANCES = ("liquid_co2", "liquid_water", "vapor_co2", "vapor_water", "liquid_energy", "vapor_energy", "pressure")
ALGEBRAIC = ("holdup", "film_integral", "co2_flux", "water_flux", "heat_flux")


def scaled_start_residual(label):
    request = read(STUDY / "inputs" / f"{label}.request.json")
    config = resolve_column_config(request)
    prepared = _prepare_conserved_column_in_process(config)
    policy = config.solvent.transport["execution_policy"]
    checkpoint = {}
    initial, _, _ = _initialize_conserved_column(
        config, prepared, policy["initial_bulk_state"], policy["initial_interface_bracket"],
        policy["physical_residual_tolerance"], checkpoint,
    )
    assembly = prepared["assembly"]
    grid = assembly["coordinate"]
    values = [assembly["node"](z, u) for z, u in zip(grid, initial.T, strict=True)]
    conserved, source, algebraic = [np.column_stack(group) for group in zip(*values, strict=True)]
    scaling = checkpoint["scaling"]
    defects_per_m = np.diff(conserved) / np.diff(grid) - 0.5 * (source[:, 1:] + source[:, :-1])
    boundary = np.asarray(assembly["boundary"](initial[:, 0], initial[:, -1])).ravel()
    return {
        "balance_scaled_inf": dict(zip(BALANCES, np.max(np.abs(defects_per_m / scaling["balance_scale"][:, None]), axis=1))),
        "algebraic_scaled_inf": dict(zip(ALGEBRAIC, np.max(np.abs(algebraic / scaling["algebraic_scale"][:, None]), axis=1))),
        "boundary_scaled_inf": float(np.max(np.abs(boundary / scaling["boundary_scale"]))),
    }


def endpoint_probe():
    """Check whether the rejected endpoint permits a bounded residual-reducing Newton step."""
    label = "SRP-LG7-n33"
    request = read(STUDY / "inputs" / f"{label}.request.json")
    result = read(STUDY / "attempts" / label / "attempt.json")
    prepared = _prepare_conserved_column_in_process(resolve_column_config(request))
    assembly = prepared["assembly"]
    state = np.asarray(result["native_profile"]["state_matrix"])
    scales = {name: np.asarray(result["scaling"][name]) for name in
              ("state_scale", "balance_scale", "algebraic_scale", "boundary_scale")}
    lower, upper = _conserved_state_bounds(result["scaling"]["policy"])
    diagnostics = {}

    class ProbeComplete(Exception):
        pass

    def inspect_solver(name, plugin, expressions, options):
        residual_function = ca.Function("endpoint_residual", [expressions["x"]], [expressions["g"]])

        def evaluate(*, x0, lbx, ubx, **_):
            residual, jacobian = map(np.asarray, options["jac_g"](x0, ca.DM.zeros(0)))
            step = np.linalg.solve(jacobian, -residual).ravel()
            diagnostics.update(
                scaled_residual_inf=float(np.max(np.abs(residual))),
                jacobian_condition_2=float(np.linalg.cond(jacobian)),
                newton_scaled_step_inf=float(np.max(np.abs(step))),
                worst_constraint_row=int(np.argmax(np.abs(residual))),
                trial_steps=[],
            )
            for fraction in (1.0, 0.5, 0.25):
                trial = x0 + fraction * step
                within_bounds = bool(np.all((lbx <= trial) & (trial <= ubx)))
                entry = {"step_fraction": fraction, "within_bounds": within_bounds}
                if within_bounds:
                    entry["scaled_residual_inf"] = float(np.max(np.abs(np.asarray(residual_function(trial)))))
                diagnostics["trial_steps"].append(entry)
            raise ProbeComplete

        return evaluate

    with patch.object(ca, "nlpsol", inspect_solver):
        try:
            solve_conservative_collocation(
                assembly["node"], assembly["boundary"], assembly["coordinate"], state, lower, upper,
                **scales, tolerance=1e-7, max_iterations=60, scheme="trapezoidal",
            )
        except ProbeComplete:
            return diagnostics
    raise RuntimeError("The endpoint probe did not reach the column's IPOPT callbacks")


if __name__ == "__main__":
    comparison = {label: scaled_start_residual(label) for label in ("SRP-LG7-n33", "SRP-LG7-n33-linear")}
    write(STUDY / "SRP-LG7-start-residuals.json", comparison)
    write(STUDY / "SRP-LG7-endpoint-probe.json", endpoint_probe())
