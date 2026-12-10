"""Bounded conservative collocation with explicit thermodynamic variables."""
from __future__ import annotations

import casadi as ca
import numpy as np


def trapezoidal_defects(evaluated, physical, grid, scale, temperature_scale,
                        coolers, source_multiplier=None, *, length_factor=1., cooler_duties=None):
    """Scale physical cell widths by H/H_ref while keeping row scales fixed."""
    widths = np.diff(grid)
    defects = ca.horzcat(*[
        right[0] - left[0] - .5 * width * length_factor
        * ((right[1] + left[1]) if source_multiplier is None
           else source_multiplier * (right[1] + left[1]))
        for left, right, width in zip(evaluated[:-1], evaluated[1:], widths, strict=True)
    ])
    denominator = scale[:, None] * widths[None, :]
    for k, (fraction, temperature) in coolers.items():
        denominator[:, k] = scale * (grid[-1] - grid[0])
        if cooler_duties is None:
            denominator[4, k] = temperature_scale
            defects[4, k] = physical[4, k] - ((1 - fraction) * physical[4, k+1] + fraction * temperature)
        else:
            defects[4, k] = evaluated[k][0][4] - evaluated[k+1][0][4] - cooler_duties[k]
    return defects, ca.vec(defects / denominator)


def solve_conservative_collocation(
    node, boundary, grid, initial, lower, upper, *, state_scale,
    balance_scale, algebraic_scale, boundary_scale, tolerance=1e-8,
    max_iterations=200, iteration_callback=None, scheme="trapezoidal", boundary_slots=None, source_multiplier=None,
    cell_sources=None, design=None, coolers: dict[int, tuple[float, float]] | None = None,
    node_coordinates=None,
):
    """Solve dB(z,u)/dz=R(z,u), a(z,u)=0 with countercurrent boundaries.

    ``node(z,u)`` returns column vectors B, R and a; ``boundary(bottom,top)``
    returns the physical boundary residual. For m balances and q algebraic
    equations, u has m+q entries and boundary has m entries. The supplied model
    must establish local regularity of (B,a) with respect to u.

    Temperatures belong in u; evaluate total enthalpy in B, avoiding an
    independent enthalpy/temperature inversion. Bounds apply at nodes, not to
    every coupled thermodynamic constraint or an interpolated nonlinear state.
    Scales have the units of u, dB/dz, a and boundary respectively. Failed
    returned candidates remain available but rejected; exceptions never
    substitute the initial profile for a candidate. No numerical derivatives
    or alternative-solver recovery are enabled.

    ``central`` instead differentiates B on the supplied nonuniform grid,
    retaining every nodal algebraic equation. ``boundary_slots`` lists the
    (balance row, endpoint 0 or -1) differential equations replaced by the m
    inlet conditions. All raw endpoint differential residuals remain reported.
    The default trapezoidal discretization is unchanged.

    ``upwind`` is the countercurrent mixing-cell scheme: each interval is one
    cell whose source R and algebraic equations are evaluated at one outlet
    state, B(u_k+1)-B(u_k)=h*R(u_cell). ``cell_sources`` gives, per state,
    "lower" (downflowing phase leaves at node k), "upper" (upflowing phase
    leaves at node k+1) or "cell" (one of q new per-cell unknowns). Each phase
    is implicit Euler along its own flow. For linear exchange K(y-mx) the
    node-to-node mode ratio is (1+hKm/L)/(1+hK/G) > 0 for every h, tending
    to the equilibrium-stage (Kremser) ratio mG/L as hK grows: stiff modes of
    either sign never alternate. One shared cell source keeps every linear
    invariant exact on the grid. Nodes keep their own algebraic equations.
    First order in h.

    A cooler replaces the liquid enthalpy equation at a repeated height with a
    liquid temperature blend. The other six conserved quantities are continuous.
    Cooler indices identify the lower side. Optional node_coordinates select the
    film reference at each node independently of its physical elevation.

    With design, node and boundary also take inlets(decision, parameters).
    Minimize objective(decision, parameters) subject to the column equations
    and rows(bottom, top, decision, parameters) / row_scale <= 0.
    Returned lam_p is the negative optimum objective derivative. Row multipliers
    are in solver units, so the physical multiplier is lam_g / row_scale.
    """
    grid = np.asarray(grid, dtype=float)
    initial = np.asarray(initial, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or np.any(~np.isfinite(grid)):
        raise ValueError("Collocation grid must be finite and strictly increasing")
    coolers = coolers or {}
    widths = np.diff(grid)
    if grid[-1] <= grid[0] or np.any(widths < 0) or set(np.flatnonzero(widths == 0)) != coolers.keys():
        raise ValueError("Collocation grid must be strictly increasing except at declared cooler interfaces")
    if coolers and (scheme != "trapezoidal" or source_multiplier is not None):
        raise ValueError("Coolers require trapezoidal collocation without source homotopy")
    coordinates = grid if node_coordinates is None else np.asarray(node_coordinates, dtype=float)
    if coordinates.shape != grid.shape or not np.isfinite(coordinates).all():
        raise ValueError("Expected one finite coordinate per node")
    arity = 2 if design is None else 3
    if node.n_in() != arity or node.n_out() != 3 or boundary.n_in() != arity or boundary.n_out() != 1:
        raise ValueError("Expected node(z,u)->(B,R,a) and boundary(bottom,top)")
    n, m, q = node.size1_in(1), node.size1_out(0), node.size1_out(2)
    if (m < 1 or n != m + q or node.size_in(0) != (1, 1)
            or node.size_in(1) != (n, 1) or node.size_out(0) != (m, 1)
            or node.size_out(1) != (m, 1) or node.size_out(2) != (q, 1)
            or boundary.size_out(0) != (m, 1)
            or any(boundary.size_in(i) != (n, 1) for i in (0, 1))):
        raise ValueError("Differential/algebraic dimensions or boundary equation count disagree")
    scales = [np.asarray(v, dtype=float).reshape(-1) for v in (
        state_scale, balance_scale, algebraic_scale, boundary_scale,
    )]
    for scale, size in zip(scales, (n, m, q, m), strict=True):
        if scale.size != size or np.any(~np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("Every physical scale must have the required size and be finite positive")
    state_scale, balance_scale, algebraic_scale, boundary_scale = scales
    lower, upper = (np.asarray(v, dtype=float).reshape(-1) for v in (lower, upper))
    if (lower.size != n or upper.size != n or np.any(np.isnan(lower)) or np.any(np.isnan(upper))
            or np.any(lower >= upper) or initial.shape != (n, grid.size)
            or np.any(~np.isfinite(initial)) or np.any(initial < lower[:, None])
            or np.any(initial > upper[:, None])):
        raise ValueError("Initial profile and original physical bounds are inconsistent")
    if not np.isfinite(tolerance) or tolerance <= 0 or int(max_iterations) != max_iterations or max_iterations < 1:
        raise ValueError("Tolerance and iteration limit must be positive")
    if scheme not in ("trapezoidal", "central", "upwind"):
        raise ValueError("Unknown conservative difference scheme")
    if source_multiplier is not None:
        if (isinstance(source_multiplier, (bool, np.bool_)) or not np.isfinite(source_multiplier)
                or not 0 <= source_multiplier <= 1 or scheme != "trapezoidal"):
            raise ValueError("Source multiplier must be finite in [0,1] and applies only to trapezoidal differences")
    if scheme == "central":
        if (grid.size < 3 or boundary_slots is None or len(boundary_slots) != m
                or sorted(row for row, _ in boundary_slots) != list(range(m))
                or any(end not in (0, -1) for _, end in boundary_slots)):
            raise ValueError("Central differences need >=3 nodes and one endpoint replacement per balance row")
    elif boundary_slots is not None:
        raise ValueError("Boundary row replacements apply only to central differences")
    if (cell_sources is not None) != (scheme == "upwind") or (cell_sources is not None and (
            len(cell_sources) != n or any(v not in ("lower", "upper", "cell") for v in cell_sources)
            or list(cell_sources).count("cell") != q)):
        raise ValueError("Upwind cells need one lower/upper/cell source per state, with q cell unknowns")

    parameters, inlet_args = [], []
    if design is not None:
        decision = ca.MX.sym("decision", len(design["initial"]))
        parameter = ca.MX.sym("p", len(design["parameters"]))
        parameters = [parameter]
        inlet_args = [design["inlets"](decision, parameter)]
        row_scale = np.asarray(design["row_scale"], dtype=float)
        if np.any(~np.isfinite(row_scale)) or np.any(row_scale <= 0):
            raise ValueError("Design row scales must be finite positive")

    variables = ca.MX.sym("scaled_nodes", n, grid.size)
    physical = ca.repmat(ca.DM(state_scale), 1, grid.size) * variables
    evaluated = [node.call([ca.MX(float(z)), physical[:, k], *inlet_args], False, False) for k, z in enumerate(coordinates)]
    cell_rows = [i for i, v in enumerate(cell_sources or ()) if v == "cell"]
    cells = ca.MX.sym("scaled_cells", len(cell_rows), grid.size - 1)
    cell_algebraic = []
    if scheme == "upwind":
        cell_physical = ca.repmat(ca.DM(state_scale[cell_rows]), 1, grid.size - 1) * cells
        columns = []
        for k, h in enumerate(np.diff(grid)):
            state = [physical[i, k] if v == "lower" else physical[i, k + 1] if v == "upper"
                     else cell_physical[cell_rows.index(i), k] for i, v in enumerate(cell_sources)]
            _, source, algebraic_value = node.call([ca.MX(float(grid[k] + h / 2)), ca.vertcat(*state), *inlet_args], False, False)
            columns.append(evaluated[k + 1][0] - evaluated[k][0] - h * source)
            cell_algebraic.append(algebraic_value)
        defects = ca.horzcat(*columns)
        balance_constraints = ca.vec(defects / (balance_scale[:, None] * np.diff(grid)[None, :]))
    elif scheme == "trapezoidal":
        defects, balance_constraints = trapezoidal_defects(
            evaluated, physical, grid, balance_scale, boundary_scale[4] if coolers else None, coolers, source_multiplier)
    else:
        derivative = [(evaluated[1][0]-evaluated[0][0])/(grid[1]-grid[0])]
        for k in range(1, grid.size-1):
            hm, hp = grid[k]-grid[k-1], grid[k+1]-grid[k]
            derivative.append(-hp/(hm*(hm+hp))*evaluated[k-1][0]
                              +(hp-hm)/(hm*hp)*evaluated[k][0]
                              +hm/(hp*(hm+hp))*evaluated[k+1][0])
        derivative.append((evaluated[-1][0]-evaluated[-2][0])/(grid[-1]-grid[-2]))
        defects = ca.horzcat(*[d-v[1] for d, v in zip(derivative, evaluated)])
        scaled_defects = ca.vec(defects / ca.repmat(ca.DM(balance_scale), 1, grid.size))
        replaced = {row+m*(0 if end == 0 else grid.size-1) for row, end in boundary_slots}
        balance_constraints = scaled_defects[[i for i in range(m*grid.size) if i not in replaced]]
    algebraic = ca.horzcat(*[v[2] for v in evaluated], *cell_algebraic)
    boundary_residual = boundary(physical[:, 0], physical[:, -1], *inlet_args)
    scaled = ca.vertcat(balance_constraints,
                       ca.vec(algebraic / ca.repmat(ca.DM(algebraic_scale), 1, algebraic.size2())),
                       boundary_residual / boundary_scale)
    unknowns = ca.vertcat(ca.vec(variables), ca.vec(cells))
    objective, constraint, lbg = 0., scaled, 0.
    if design is not None:
        unknowns = ca.vertcat(unknowns, decision)
        objective = design["objective"](decision, parameter)
        rows = design["rows"](physical[:, 0], physical[:, -1], decision, parameter)
        constraint = ca.vertcat(scaled, rows / row_scale)
        lbg = np.r_[np.zeros(scaled.numel()), np.full(rows.numel(), -np.inf)]
    residuals = ca.Function("physical_residuals", [unknowns, *parameters], [defects, algebraic, boundary_residual, scaled])
    result = {"accepted": False, "profile": None, "grid": grid.copy(), "status": None,
              "failure": None, "profile_finite": None, "defects": None, "algebraic_residual": None,
              "boundary_residual": None, "bound_violation": None,
              "balance_residual_per_length": None, "scaled_residual_inf": None,
              "scaled_bound_violation_inf": None, "iterations": None, "solver_statistics": None,
              "scheme": scheme, "boundary_slots": boundary_slots,
              "nlp_scaling_method": "none",
              "cell_profile": None, "cell_sources": cell_sources,
              "defect_units": "B per metre" if scheme == "central" else "B"}
    try:
        # Share identical native callback expressions between g and its exact
        # Jacobian; the autogenerated graph repeats their value work.
        jacobian = ca.Function("column_constraint_jacobian", [unknowns, *(parameters or [ca.MX.sym("p", 0)])],
                               [constraint, ca.jacobian(constraint, unknowns)], {"cse": True})
        solver = ca.nlpsol("conservative_column", "ipopt", {
            "x": unknowns, "f": objective, "g": constraint,
            **({"p": parameter} if design is not None else {}),
        }, {"print_time": False, "record_time": True, "error_on_fail": False, "enable_fd": False,
            "jac_g": jacobian,
            **({"calc_lam_p": True} if design is not None else {}),
            **({"iteration_callback": iteration_callback} if iteration_callback is not None else {}),
            "ipopt.print_level": 5 if design is not None and "check" in design else 0, "ipopt.max_iter": int(max_iterations),
            # Physical variables/equations are already scaled above. Automatic
            # gradient scaling repeats the costly initial constraint Jacobian.
            "ipopt.nlp_scaling_method": "none",
            "ipopt.tol": tolerance, "ipopt.constr_viol_tol": tolerance,
            "ipopt.bound_relax_factor": 0., "ipopt.hessian_approximation": "limited-memory"})
        # Cell unknowns start from the mean of their two nodes.
        cell_initial = (.5 * (initial[cell_rows, :-1] + initial[cell_rows, 1:]) / state_scale[cell_rows, None]).ravel(order="F")
        x0 = np.r_[(initial / state_scale[:, None]).ravel(order="F"), cell_initial]
        lbx = np.r_[np.tile(lower / state_scale, grid.size), np.tile((lower / state_scale)[cell_rows], grid.size - 1)]
        ubx = np.r_[np.tile(upper / state_scale, grid.size), np.tile((upper / state_scale)[cell_rows], grid.size - 1)]
        parameter_values = []
        if design is not None:
            x0, lbx, ubx = np.r_[x0, design["initial"]], np.r_[lbx, design["lower"]], np.r_[ubx, design["upper"]]
            parameter_values = [design["parameters"]]
        candidate = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=0.,
                           **({"p": parameter_values[0]} if design is not None else {}))
        stats = solver.stats()
        result.update(status=stats["return_status"], iterations=stats.get("iter_count"), solver_statistics=stats)
        solution = np.asarray(candidate["x"]).ravel()
        cell_end = n * grid.size + cells.numel()
        if design is not None:
            scaled_rows = np.asarray(candidate["g"]).ravel()[scaled.numel():]
            result["design"] = {
                "decision": solution[cell_end:], "objective": float(candidate["f"]),
                "parameters": parameter_values[0], "rows": scaled_rows * row_scale, "row_scale": row_scale,
                **{name: np.asarray(candidate[name]).ravel() for name in ("lam_g", "lam_x", "lam_p")},
            }
        coordinates = solution[:n * grid.size].reshape((n, grid.size), order="F")
        profile = coordinates * state_scale[:, None]
        result["profile"] = profile
        if cell_rows:
            result["cell_profile"] = solution[n * grid.size:cell_end].reshape((len(cell_rows), -1), order="F") * state_scale[cell_rows, None]
        result["profile_finite"] = bool(np.all(np.isfinite(profile)))
        violation = np.maximum(np.maximum(lower[:, None] - profile, profile - upper[:, None]), 0.)
        if cell_rows:
            cell_violation = np.maximum(np.maximum(lower[cell_rows, None] - result["cell_profile"],
                                                   result["cell_profile"] - upper[cell_rows, None]), 0.)
            violation = np.c_[violation, np.zeros((n, grid.size - 1))]
            violation[cell_rows, grid.size:] = cell_violation
        result.update(bound_violation=violation,
                      scaled_bound_violation_inf=float(np.max(violation / state_scale[:, None])))
        if not result["profile_finite"]:
            result["failure"] = "Solver returned a non-finite candidate"
            return result
        defect, alg, bc, scaled_value = (np.asarray(v) for v in residuals(solution, *parameter_values))
        differential = defect
        if coolers:
            # Interface jumps are point conditions. Only finite-width intervals have a derivative.
            interface_indices = sorted(coolers)
            result["interface_indices"] = interface_indices
            result["cooler_temperature_residual_K"] = defect[4, interface_indices].copy()
            result["interface_continuity_residuals"] = np.delete(defect[:, interface_indices], 4, axis=0)
            differential = defect[:, widths > 0]
        result.update(defects=differential, algebraic_residual=alg, boundary_residual=bc,
                      balance_residual_per_length=defect if scheme == "central" else differential / widths[widths > 0][None, :],
                      scaled_residual_inf=float(np.max(np.abs(scaled_value))))
        if design is not None:
            result["scaled_residual_inf"] = float(np.max(np.r_[np.abs(scaled_value).ravel(), scaled_rows]))
            result["scaled_bound_violation_inf"] = float(np.max(np.r_[0., lbx - solution, solution - ubx]))
            scaled_value = np.r_[scaled_value.ravel(), scaled_rows]
        finite = all(np.all(np.isfinite(v)) for v in (profile, defect, alg, bc, scaled_value, violation))
        if design is not None:
            finite = finite and all(np.all(np.isfinite(v)) for v in result["design"].values())
        result["accepted"] = bool(stats["success"] and finite
                                  and result["scaled_residual_inf"] <= tolerance
                                  and result["scaled_bound_violation_inf"] <= tolerance)
        if result["accepted"] and design is not None and "check" in design:
            result["design_checks"] = design["check"](solver, candidate, lbx, ubx, parameter_values[0], profile)
        if not result["accepted"]:
            result["failure"] = "Solver termination or original residual/bound checks failed"
    except RuntimeError as error:
        result["failure"] = str(error)
    return result
