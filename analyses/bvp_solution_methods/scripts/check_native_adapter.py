"""One native derivative-connection check; not a local-root or column solve."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from mea_absorption_column.column import _prepare_conserved_column_in_process
from mea_absorption_column.config.column import resolve_column_config
from mea_absorption_column.BVP.Methods.Conserved_Reduction import ConservedReduction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parents[3]
    case_path = root/"analyses/bvp_solution_methods/input/case_3c.json"
    start = time.perf_counter()
    report = dict(scope="Case 3C inlet derivative connection; no interface or column solve", failure=None)
    try:
        config = resolve_column_config({"case": {"physical_input_file": str(case_path)}})
        prepared = _prepare_conserved_column_in_process(config)
        assembly = prepared["assembly"]
        report.update(engine_identity=prepared["engine"], config_sha256=config.resolved_config_sha256)
        node, boundary = assembly["node"], assembly["boundary"]
        bulk = json.loads(case_path.read_text())["initial_bulk_state"]
        point = np.r_[bulk, 1e-4, 0., 0., .05]
        su = np.array([.2, 8., 3., 2., 300., 300., 1e5, .1, .001, .001, 1000., 1.])
        sq = np.array([.2, 8., 3., 2., 100., 100., 1e5])
        sa = np.array([.1, 1e-7, .001, .001, 1000.])
        model = ConservedReduction(node, boundary, initial_state=point,
            lower=[0., 0., 0., 0., 293.15, 293.15, 1., .97*np.finfo(float).eps, -np.inf, -np.inf, -np.inf, -np.inf],
            upper=[np.inf, np.inf, np.inf, np.inf, 393.15, 393.15, 1e7, .97*(1-np.finfo(float).eps), np.inf, np.inf, np.inf, np.inf],
            state_scale=su, conserved_scale=sq, algebraic_scale=sa, boundary_scale=[.2, 8., 3., 2., 40., 40., 100.],
            tolerance=1e-7, solver_tolerance=1e-10, max_evaluations=1, max_condition=1e12)
        bu, ru, au = (np.asarray(v) for v in model.jacobian(0., point))
        b, r, a = (np.asarray(v).ravel() for v in node(0., point))
        matrix = np.vstack((bu/sq[:, None], au/sa[:, None]))*su
        rhs = np.vstack((np.eye(7), np.zeros((5, 7))))
        action = np.linalg.solve(matrix, rhs)
        defect = float(np.max(abs(matrix@action-rhs)))
        report.update(state=point.tolist(), conserved=b.tolist(), sources=r.tolist(),
                      original_algebraic_residual=a.tolist(), state_scale=su.tolist(),
                      conserved_scale=sq.tolist(), algebraic_scale=sa.tolist(),
                      scaled_matrix_condition=float(np.linalg.cond(matrix)),
                      implicit_linear_solve_residual_inf=defect,
                      node_jacobian_shape=[bu.shape[0]+ru.shape[0]+au.shape[0], bu.shape[1]],
                      derivatives_finite=bool(all(np.all(np.isfinite(v)) for v in (bu, ru, au, action))),
                      algebraically_consistent=bool(np.max(abs(a/sa)) <= model.tolerance))
        assert report["derivatives_finite"] and defect < 1e-9
    except Exception as error:
        report.update(failure=str(error), failure_type=type(error).__name__)
        raise
    finally:
        report["diagnostic_wall_s"] = time.perf_counter()-start
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: report[k] for k in ("derivatives_finite", "scaled_matrix_condition",
                     "implicit_linear_solve_residual_inf", "algebraically_consistent", "diagnostic_wall_s")}))


if __name__ == "__main__":
    main()
