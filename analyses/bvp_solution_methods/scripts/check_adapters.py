"""Retain the small analytic adapter check; no absorber physics or cost ranking."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import casadi as ca
import numpy as np
from run_case import clean


from mea_absorption_column.BVP.Methods.Casadi_Collocation import solve_conservative_collocation
from mea_absorption_column.BVP.Methods.Conserved_Reduction import ConservedReduction, solve_reduced_bvp, dop853_dense_derivative


def analytic_case():
    z, u = ca.MX.sym("z"), ca.MX.sym("u", 3)
    node = ca.Function("analytic_node", [z, u],
                       [ca.vertcat(u[0], u[1]**2), ca.vertcat(-u[2], -2*u[2]), u[2]-u[0]])
    left, right = ca.MX.sym("left", 3), ca.MX.sym("right", 3)
    boundary = ca.Function("analytic_boundary", [left, right], [ca.vertcat(left[0]-2, right[1]-3)])
    return node, boundary


def analytic_profile(z):
    c = 2*np.exp(-z)
    return np.array([c, np.sqrt(9+4*(np.exp(-z)-np.exp(-1))), c])


def reduction(node=None, **overrides):
    options = dict(initial_state=[2., 3.2, 2.], lower=[0., .1, 0.], upper=[10., 10., 10.],
                   state_scale=[2., 3., 2.], conserved_scale=[2., 10.], algebraic_scale=[2.],
                   boundary_scale=[2., 3.], tolerance=1e-11, solver_tolerance=1e-13,
                   max_evaluations=30, max_condition=1e8)
    options.update(overrides)
    default_node, boundary = analytic_case()
    return ConservedReduction(default_node if node is None else node, boundary, **options)


def solve_analytic_case(method, count):
    """Shared reproduction of this analytic verification, not a physical case factory."""
    grid = np.linspace(0., 1., count)**1.2
    initial = np.tile([1.5, 3.2, 1.5], (count, 1)).T
    if method in ("trapezoidal", "central"):
        return solve_conservative_collocation(*analytic_case(), grid, initial,
            [0., .1, 0.], [10., 10., 10.], state_scale=[2., 3., 2.],
            balance_scale=[2., 10.], algebraic_scale=[2.], boundary_scale=[2., 3.],
            tolerance=1e-9, max_iterations=50, scheme=method,
            boundary_slots=[(0, 0), (1, -1)] if method == "central" else None)
    return solve_reduced_bvp(reduction(), grid, initial, method=method,
        tolerance=1e-7, boundary_tolerance=1e-8, max_nodes=100,
        max_evaluations=40, ivp_rtol=1e-9, ivp_atol=1e-11)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    rows, results = [], []
    for method in ("trapezoidal", "central", "shooting", "collocation"):
        for count in (9, 17):
            result = solve_analytic_case(method, count)
            solver_grid = result.get("solver_grid")
            row = dict(method=method, initial_nodes=count, accepted=result["accepted"],
                       final_nodes=len(result["grid"] if solver_grid is None else solver_grid),
                       profile_samples=len(result["grid"]), state_error_inf=None,
                       boundary_residual_inf=None, algebraic_residual_inf=None, failure=result.get("failure"))
            if result.get("profile") is not None:
                row["state_error_inf"] = float(np.max(abs(result["profile"]-analytic_profile(result["grid"]))))
            if result.get("boundary_residual") is not None:
                row["boundary_residual_inf"] = float(np.max(abs(result["boundary_residual"])))
            if result.get("algebraic_residual") is not None:
                row["algebraic_residual_inf"] = float(np.max(abs(result["algebraic_residual"])))
            # Allow the observed second-order grid error for the fixed-grid stencils.
            # The adaptive methods instead resolve the O(1) state to relative tolerance 1e-7.
            state_limit = (1e-2 if count == 9 else 3e-3) if method in ("central", "trapezoidal") else 1e-6
            row["state_error_limit"] = state_limit
            row["verification_pass"] = (
                bool(row["accepted"])
                and row["state_error_inf"] is not None and np.isfinite(row["state_error_inf"])
                and row["boundary_residual_inf"] is not None and np.isfinite(row["boundary_residual_inf"])
                and row["algebraic_residual_inf"] is not None and np.isfinite(row["algebraic_residual_inf"])
                and row["state_error_inf"] <= state_limit
                and row["boundary_residual_inf"] <= 1e-7
                and row["algebraic_residual_inf"] <= 1e-7
            )
            rows.append(row)
            results.append(dict(method=method, initial_nodes=count, result=result))
    source_paths = [Path(__file__),
                   root/"src/mea_absorption_column/BVP/Methods/Conserved_Reduction.py",
                   root/"src/mea_absorption_column/BVP/Methods/Casadi_Collocation.py"]
    report = dict(scope="Independent analytic DAE verification; no absorber or matched-accuracy cost claim",
                  equations="u=(c,T,j), B=(c,T^2), R=(-j,-2j), a=j-c; c(0)=2,T(1)=3; positive T",
                  exact="c=j=2exp(-z), T=sqrt(9+4(exp(-z)-exp(-1)))",
                  source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                  boundary_and_algebraic_residual_limit=1e-7,
                  rows=rows, results=results)
    (args.output/"analytic_methods.json").write_text(json.dumps(clean(report), indent=2, allow_nan=False)+"\n")
    with (args.output/"analytic_methods.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(clean(rows), indent=2))
    if not all(row["verification_pass"] for row in rows):
        raise SystemExit("Analytic verification contains failures; retained without omission")


if __name__ == "__main__":
    main()
