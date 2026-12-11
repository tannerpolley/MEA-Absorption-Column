"""Standalone packed stripper and its reusable simultaneous EO equations."""

from pathlib import Path
from time import perf_counter

import casadi as ca
import numpy as np
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve

from ..BVP.Coupled_Column import build_coupled_column_functions
from ..BVP.Methods.Casadi_Collocation import trapezoidal_defects
from ..Thermodynamics.reactive_bundle import engine_condenser_liquid, engine_liquid, engine_stripper_vapor
from ..column import _co2_direction_accepted, _signed_interface_bracket
from ..config.column import _column_grid
from .units import (
    COMMERCIAL_ENERGY_SCALE, COMMERCIAL_PRESSURE_SCALE, COMMERCIAL_TEMPERATURE_MIN,
    CONDENSER_TEMPERATURE, FLASH_FLOW_SCALES, TEMPERATURE_CEILING, TEMPERATURE_MAX, TEMPERATURE_MIN,
    bubble_seed, condenser_rows, condenser_seed, liquid_flow, mixer_rows, phase_at, reboiler_rows,
)

PACKING = (250., .97, .203, .35, .017, .292, .119)
STRIPPER_AREA = np.pi * .59**2 / 4
TOLERANCE = 1e-7
CO2_KG_MOL = .044009


class Equations:
    """Scaled variables and residuals shared by standalone and plant assemblies."""

    def __init__(self, *, common_commercial_scales=False):
        self.blocks = []
        self.rows = []
        self.row_bounds = []
        self.row_scales = []
        self.row_names = []
        self.common_commercial_scales = common_commercial_scales

    def variable(self, name, initial, scale, lower=-np.inf, upper=np.inf):
        initial = np.atleast_1d(initial).astype(float)
        scale, lower, upper = [np.broadcast_to(v, initial.shape) for v in (scale, lower, upper)]
        rows, *columns = initial.shape
        symbol = ca.MX.sym(name, rows, *columns)
        self.blocks.append((name, ca.vec(symbol), initial, scale, lower, upper))
        return ca.DM(scale) * symbol

    def add(self, residual, scale, *, lbg=0., ubg=0., name=None):
        """Add rows with physical bounds, returning their slice in the scaled NLP."""
        residual = ca.MX(residual)
        scale = np.broadcast_to(np.asarray(ca.DM(scale)), residual.shape)
        lower, upper = (
            (np.broadcast_to(np.asarray(ca.DM(bound)), residual.shape) / scale).ravel(order="F")
            for bound in (lbg, ubg)
        )
        if (np.any(~np.isfinite(scale)) or np.any(scale <= 0) or
                np.any(np.isnan(lower) | np.isnan(upper) | (lower > upper)) or
                np.any(np.isposinf(lower) | np.isneginf(upper))):
            raise ValueError("Constraint rows require positive finite scales and ordered bounds")
        start = sum(row.numel() for row in self.rows)
        self.rows.append(ca.vec(residual / ca.DM(scale)))
        self.row_bounds.append((lower, upper))
        self.row_scales.append(scale.ravel(order="F"))
        self.row_names.append(name)
        return slice(start, start + residual.numel())

    def solve(self, wall_limit_s, objective=0., warm=None, *, observables=None, expected_dof=None,
              audit_kkt=False, hsl_library=None, checkpoint=None):
        """Solve the scaled NLP and return its multipliers in scaled row/variable order."""
        x = ca.vertcat(*(block[1] for block in self.blocks))
        g = ca.vertcat(*self.rows)
        lbg, ubg = (tuple(np.concatenate(v) for v in zip(*self.row_bounds, strict=True))
                    if self.rows else (np.empty(0), np.empty(0)))
        equality = np.equal(lbg, ubg)
        dof = x.numel() - int(np.count_nonzero(equality))
        optimize = not ca.MX(objective).is_constant()
        if ((expected_dof is not None and dof != expected_dof)
                or (optimize and dof < 1) or (not optimize and dof != 0)):
            raise ValueError(f"Unexpected flowsheet degree of freedom: {dof}")
        warm = warm or {}
        values = lambda which: np.concatenate([
            (np.asarray(warm.get(name, initial) if which == 2 else block[which]) / scale).ravel(order="F")
            for block in self.blocks for name, _, initial, scale, _, _ in (block,)
        ])
        low, high = values(4), values(5)
        guess = np.clip(values(2), low, high)
        p = ca.MX.sym("p", 0)
        residual = ca.Function("flowsheet_rows", [x], [g])
        jac = ca.Function("flowsheet_jacobian", [x, p], [g, ca.jacobian(g, x)], {"cse": True})
        warm_arguments, warm_options = {}, {}
        initial_reduced_gradient = None
        if dof == 1 and np.all(equality) and self.blocks[0][0] == "loading":
            # A feasible fixed-loading start already determines the equality
            # multipliers in every direction except the free loading.
            initial_residual = np.asarray(residual(guess)).ravel() - lbg
            if np.max(abs(initial_residual)) <= TOLERANCE:
                _, gradient = jac(guess, ca.DM())
                objective_gradient = np.asarray(
                    ca.Function("flowsheet_objective_gradient", [x], [ca.gradient(objective, x)])(guess)
                ).ravel()
                rows = gradient.sparse()
                multipliers = spsolve(rows[:, 1:].T, -objective_gradient[1:])
                if np.all(np.isfinite(multipliers)):
                    initial_reduced_gradient = float(objective_gradient[0] + rows[:, 0].T.dot(multipliers)[0])
                    warm_arguments["lam_g0"] = multipliers
                    warm_options = {"ipopt.warm_start_init_point": "yes", "ipopt.warm_start_bound_push": 1e-9,
                                    "ipopt.warm_start_bound_frac": 1e-9, "ipopt.warm_start_mult_bound_push": 1e-9,
                                    "ipopt.mu_init": 1e-6}
        options = {
            "jac_g": jac, "print_time": False, "error_on_fail": False, "enable_fd": False,
            "ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.max_wall_time": float(wall_limit_s),
            "ipopt.tol": TOLERANCE, "ipopt.constr_viol_tol": TOLERANCE,
            "ipopt.nlp_scaling_method": "none", "ipopt.bound_relax_factor": 0.,
            "ipopt.hessian_approximation": "limited-memory", **warm_options,
        }
        if hsl_library:
            options.update({"ipopt.linear_solver": "ma57", "ipopt.hsllib": str(hsl_library)})
        solver = ca.nlpsol("mea_flowsheet", "ipopt", {"x": x, "f": objective, "g": g}, options)
        start = perf_counter()
        candidate = solver(x0=guess, lbx=low, ubx=high, lbg=lbg, ubg=ubg, **warm_arguments)
        wall_time = perf_counter() - start
        vector = np.asarray(candidate["x"]).ravel()
        stats = solver.stats()
        status, iterations = stats["return_status"], stats["iter_count"]
        dual_residuals = stats.get("iterations", {}).get("inf_du", ())
        stationarity = float(dual_residuals[-1]) if dual_residuals else None
        blocks, cursor = {}, 0
        for name, _, initial, scale, _, _ in self.blocks:
            size = initial.size
            blocks[name] = vector[cursor:cursor + size].reshape(initial.shape, order="F") * scale
            cursor += size
        try:
            value = np.asarray(residual(vector)).ravel()
            norm = float(np.max(np.r_[0., lbg - value, value - ubg]))
            residual_failure = None
        except RuntimeError as error:
            norm = None
            residual_failure = str(error)
        violation = float(np.max(np.r_[0., low - vector, vector - high]))
        result = dict(status=status, iterations=iterations, wall_time_s=wall_time, scaled_residual_inf=norm, dof=dof,
                    variable_count=x.numel(), equality_count=int(np.count_nonzero(equality)),
                    inequality_count=int(np.count_nonzero(~equality)),
                    objective=float(candidate["f"]), lam_g=np.asarray(candidate["lam_g"]).ravel(),
                    lam_x=np.asarray(candidate["lam_x"]).ravel(),
                    scaled_bound_violation_inf=violation, scaled_kkt_stationarity_inf=stationarity,
                    numerical_accepted=bool(status == "Solve_Succeeded" and norm is not None
                                            and norm <= TOLERANCE and violation <= TOLERANCE),
                    initial_reduced_gradient=initial_reduced_gradient, residual_failure=residual_failure, blocks=blocks)
        result["linear_solver"] = options.get("ipopt.linear_solver", "mumps")
        if checkpoint is not None:
            checkpoint(result)
        if audit_kkt:
            result["ipopt_options"] = {name.removeprefix("ipopt."): value for name, value in options.items()
                                       if name.startswith("ipopt.")}
        if audit_kkt and norm is not None:
            result["scaled_rows"] = value
            try:
                _, derivative = jac(vector, ca.DM())
                gradient = ca.Function("objective_gradient", [x], [ca.gradient(objective, x)])(vector)
                jacobian = derivative.sparse()
                lam_g, lam_x = result["lam_g"], result["lam_x"]
                equality_jacobian = jacobian[equality, :].toarray()
                stationarity = np.asarray(gradient).ravel() + jacobian.T @ lam_g + lam_x
                lower = np.r_[lbg[~equality], low]
                upper = np.r_[ubg[~equality], high]
                primal = np.r_[value[~equality], vector]
                dual = np.r_[lam_g[~equality], lam_x]
                has_lower, has_upper = np.isfinite(lower), np.isfinite(upper)
                products = np.r_[np.minimum(dual[has_lower], 0.) * (lower[has_lower] - primal[has_lower]),
                                 np.maximum(dual[has_upper], 0.) * (upper[has_upper] - primal[has_upper])]
                result.update(
                    equality_jacobian_rank=int(np.linalg.matrix_rank(equality_jacobian)),
                    scaled_kkt_stationarity_inf=float(np.max(abs(stationarity))),
                    scaled_kkt_complementarity_inf=float(np.max(np.r_[0., abs(products)])),
                    scaled_kkt_dual_sign_inf=float(np.max(np.r_[0., -dual[~has_lower], dual[~has_upper]])),
                )
            except (RuntimeError, np.linalg.LinAlgError) as error:
                result["kkt_audit_error"] = str(error)
        if observables:
            evaluate = ca.Function("flowsheet_observables", [x], list(observables.values()))
            try:
                result["observables"] = {
                    key: float(value) if value.is_scalar() else np.asarray(value).ravel()
                    for key, value in zip(observables, evaluate.call([vector]), strict=True)
                }
            except RuntimeError as error:
                result["observable_error"] = str(error)
        return result


class PackedColumn:
    def __init__(self, liquid, vapor, nominal, grid, area, packing, diffusion, *,
                 isobaric=False, film="enhancement_reference", quadrature_points=5, coolers=None,
                 enthalpy_cooling=False,
                 commercial=False, top_pressure=None, smooth_high_re_pressure_drop=False,
                 mea_diffusivity_anchors=False):
        self.liquid, self.vapor = liquid, vapor
        self.nominal, self.grid, self.void, self.area = np.asarray(nominal), np.asarray(grid), packing[1], area
        self.vapor_size = len(vapor.feed_ids)
        self.coolers = coolers or {}
        self.enthalpy_cooling = enthalpy_cooling
        self.film = film
        self.commercial, self.top_pressure = commercial, top_pressure
        self.temperature_min = COMMERCIAL_TEMPERATURE_MIN if commercial else TEMPERATURE_MIN
        self._inputs = dict(
            species_diffusivities=diffusion, quadrature_points=quadrature_points,
            mea_diffusivity_anchors=mea_diffusivity_anchors,
            co2_model=film, henry_basis="epcsaft_free_co2", isobaric=isobaric,
            smooth_high_re_pressure_drop=smooth_high_re_pressure_drop,
            liquid_feed_mol_s=nominal[:3], vapor_feed_mol_s=nominal[3:-3],
            liquid_temperature_k=nominal[-3], vapor_temperature_k=nominal[-2],
            bottom_pressure_pa=nominal[-1], area_m2=area, packing=packing,
        )
        self.node, self.boundary, self.diagnostics = self._build(area_from_inlet=False)
        self.balance = self.node._thermodynamic_callbacks[0]
        self._variable_area_functions = None

    def _build(self, *, area_from_inlet):
        inlet = ca.MX.sym("column_inlets", self.nominal.size + int(area_from_inlet))
        return build_coupled_column_functions(
            self.liquid, self.vapor, inlet=inlet, area_from_inlet=area_from_inlet, **self._inputs)

    def _geometry(self, inlet, area_m2):
        if area_m2 is None:
            return inlet, self.node, self.boundary
        if self._variable_area_functions is None:
            self._variable_area_functions = self._build(area_from_inlet=True)
        node, boundary, _ = self._variable_area_functions
        return ca.vertcat(inlet, area_m2), node, boundary

    def seed(self, inlet, liquid_bottom_co2, liquid_bottom_water, vapor_top_co2, liquid_bottom_temperature):
        """Use conserved linear component exchange and solve each signed interface seed."""
        co2, _, water, gas_co2, steam = inlet[:5]
        tl_top, tv_bottom, pressure = inlet[-3:]
        fraction = self.grid / self.grid[-1]
        initial = np.vstack([
            (liquid_bottom_co2 + fraction * (co2 - liquid_bottom_co2) if self.coolers
             else np.linspace(liquid_bottom_co2, co2, len(fraction))),
            (liquid_bottom_water + fraction * (water - liquid_bottom_water) if self.coolers
             else np.linspace(liquid_bottom_water, water, len(fraction))),
            gas_co2 + fraction * (vapor_top_co2 - gas_co2),
            steam + fraction * (water - liquid_bottom_water),
            liquid_bottom_temperature + fraction * (tl_top - liquid_bottom_temperature),
            tv_bottom + fraction * (tl_top - tv_bottom),
            np.full(len(fraction), pressure), np.full(len(fraction), .05),
            np.zeros((4, len(fraction))),
        ])
        initial[4:6] = np.clip(initial[4:6], self.temperature_min, TEMPERATURE_MAX)
        for k, (draw, returned) in self.coolers.items():
            incoming = initial[4, k+1]
            mixed = (1 - draw) * incoming + draw * returned
            if self.enthalpy_cooling and 0 < draw < 1 and returned != incoming:
                flow = ca.DM([initial[0, k+1], inlet[1], initial[1, k+1]])

                def enthalpy(t):
                    return float(phase_at(self.liquid, t, pressure, flow)[-1])

                target = (1 - draw) * enthalpy(incoming) + draw * enthalpy(returned)
                mixed = brentq(lambda t: enthalpy(t) - target, *sorted((returned, incoming)))
            initial[4, k] = mixed
        for point in initial.T:
            point[7] -= float(self.balance(point[:8], point[8:11], inlet)[2])
        self.refresh_interface(initial, inlet)
        return initial

    def refresh_interface(self, profile, inlet):
        """Solve the four interfacial rows while holding the bulk profile fixed."""
        for i, point in enumerate(profile.T):
            try:
                self._seed_interface_node(point, inlet)
            except (ValueError, RuntimeError) as error:
                raise ValueError(f"{self.film} node {i}: {error}") from error

    def _seed_interface_node(self, point, inlet):
        point[8:12] = 0.
        _, _, _, l, v, _ = self.balance(point[:8], point[8:11], inlet)
        vf, lf = [np.array([float(values[phase.output_index[f"fugacity:{phase.roles[r]}"]])
                            for r in ("co2", "water")])
                  for phase, values in ((self.vapor, v), (self.liquid, l))]

        def evaluate(loading):
            point[11] = loading
            d = self.diagnostics(point, inlet)
            drive = vf[0] - float(d[7])
            flux = float(d[1] / d[2])
            if self.film == "finite_rate_film":
                rate = drive / float(d[10] + d[11])
                return flux - float(d[13]) * rate, rate, d
            return flux - float(d[3][0]) * drive, flux, d

        probes = {}

        def defect(value):
            if value not in probes:
                probes[value] = evaluate(value)[0]
            return probes[value]

        lower, upper = _signed_interface_bracket(defect)
        loading = 0.
        if lower != upper:
            outer = lower or upper
            endpoint = outer
            reachable, refused = 0., None
            refusal = None
            while True:
                try:
                    value = defect(endpoint)
                except RuntimeError as error:
                    if "Finite-rate film G - D m must be positive" not in str(error):
                        raise
                    refused, refusal = endpoint, str(error).splitlines()[-1]
                else:
                    if np.sign(value) != np.sign(probes[0.]):
                        loading = brentq(defect, *sorted((0., endpoint)))
                        break
                    reachable = endpoint
                # The formal endpoint can lie beyond the finite-rate domain.
                # Find a sign change on its admissible side without changing the model.
                if refused is not None and abs(refused - reachable) > 1e-12:
                    endpoint = (refused + reachable) / 2
                else:
                    raise ValueError(
                        f"interface bracket [{lower}, {upper}], signed defects {probes}, "
                        f"property refusal at {refused}: {refusal}"
                    )
        _, point[8], d = evaluate(loading)
        point[9] = float(d[3][1]) * (vf[1] - lf[1])
        point[10] = float(d[4]) * (point[5] - point[4]) + point[8:10] @ np.asarray(d[6][:2]).ravel()

    def add(self, system, name, inlet, initial, *, height_m=None, area_m2=None,
            cooler_controls=None, cooler_seed_depression=None, observables=None):
        if self.commercial:
            initial = initial.copy()
            initial[4:6] = np.clip(initial[4:6], self.temperature_min, TEMPERATURE_MAX)
        nominal = self.nominal
        pressure = nominal[-1]
        flows = np.max(initial[:4], axis=1)
        span = 100.
        caloric_scales = [
            phase.enthalpy_temperature_derivative(np.r_[temperature, pressure, feed])
            for phase, temperature, feed in ((self.liquid, nominal[-3], nominal[:3]),
                                              (self.vapor, nominal[-2], nominal[3:-3]))
        ] if not self.commercial else [COMMERCIAL_ENERGY_SCALE / span] * 2
        if self.commercial:
            vapor_scales = (400., 500.) if self.vapor_size == 4 else (1e3, 1e3)
            flows = np.r_[FLASH_FLOW_SCALES, vapor_scales]
            pressure = COMMERCIAL_PRESSURE_SCALE
        if self.commercial and system.common_commercial_scales:
            # Round the B31B admission flux, heat and film-thickness scales once
            # so thermodynamic bundle and continuation do not rescale the NLP.
            fluxes, heat, thickness = (
                (np.array([.004, .2]), 5e4, 1.25e-4) if self.vapor_size == 4
                else (np.array([.003, .03]), 7e3, 1.1e-4)
            )
        else:
            fluxes = np.maximum(np.max(abs(initial[8:10]), axis=1), .001)
            heat = max(1e3, np.max(abs(initial[10])))
            thickness = float(self.diagnostics(initial[:, 0], nominal)[2])
        temperature_scale = span if self.commercial else 300.
        state_scale = np.r_[flows, temperature_scale, temperature_scale, pressure, self.void, fluxes, heat, 1.]
        low = np.r_[flows * 1e-6, self.temperature_min, self.temperature_min, 1., 1e-9, [-np.inf] * 4]
        high = np.r_[[np.inf] * 4, TEMPERATURE_MAX, TEMPERATURE_MAX, 1e7, self.void - 1e-9, [np.inf] * 4]
        lower = np.broadcast_to(low[:, None], initial.shape).copy()
        if self.top_pressure is not None:
            lower[6, 0] = self.top_pressure
        nodes = system.variable(name, initial, state_scale[:, None], lower, high[:, None])
        inlet, node, boundary = self._geometry(inlet, area_m2)
        length_factor = (1. if height_m is None else
                         ca.MX(height_m).attachAssert(height_m > 0., "Column height must be positive") / self.grid[-1])
        evaluated = [node(float(z) * length_factor, nodes[:, k], inlet) for k, z in enumerate(self.grid)]
        scale = np.r_[flows, np.asarray(caloric_scales) * span, pressure] / self.grid[-1]
        duties = None
        if self.enthalpy_cooling:
            duties = {}
            controls = self.coolers.values() if cooler_controls is None else cooler_controls
            for stage, (k, (draw, returned)) in enumerate(zip(self.coolers, controls, strict=True), 1):
                upper = nodes[:, k+1]
                flow = liquid_flow(upper[:2], inlet[1])
                duties[k] = draw * (phase_at(self.liquid, returned, upper[6], flow)[-1] - evaluated[k+1][0][4])
                if cooler_controls is not None:
                    approach = upper[4] - returned
                    row = f"ic_stage_{stage}_temperature_drop_k"
                    if cooler_seed_depression is None:
                        system.add(approach, 10., lbg=0., ubg=np.inf, name=row)
                    else:
                        system.add(approach - cooler_seed_depression, 10., name=row)
                    observables.update({
                        f"ic_{stage}_draw_fraction": draw, f"ic_{stage}_return_k": returned,
                        f"ic_{stage}_inlet_k": upper[4], f"ic_{stage}_duty_w": duties[k],
                        f"ic_{stage}_height_m": self.grid[k] * length_factor,
                    })
        _, defects = trapezoidal_defects(evaluated, nodes, self.grid, scale, span, self.coolers,
                                         length_factor=length_factor, cooler_duties=duties)
        system.add(defects, 1.)
        system.add(ca.horzcat(*(node[2] for node in evaluated)),
                   np.r_[self.void, fluxes[0] * thickness, fluxes, heat])
        rows = boundary(nodes[:, 0], nodes[:, -1], inlet)
        if self.top_pressure is not None:
            rows = ca.vertcat(rows[:-1], nodes[6, -1] - self.top_pressure)
        system.add(rows, np.r_[flows, span, span, pressure])
        return nodes

    def observables(self, nodes, inlet, *, area_m2=None):
        inlet, node, _ = self._geometry(inlet, area_m2)
        hydraulic = node._thermodynamic_callbacks[0].hydraulic_observables
        values = [hydraulic(nodes[:8, k], inlet) for k in range(self.grid.size)]
        return {**{name: ca.vertcat(*items) for name, items in
                   zip(hydraulic.name_out(), zip(*values, strict=True), strict=True)},
                "bed_pressure_drop_pa": nodes[6, 0] - nodes[6, -1],
                "liquid_temperature_k": nodes[4, :].T, "vapor_temperature_k": nodes[5, :].T}

    def hydraulic_audit(self, profile, inlet, area_m2):
        """Re-evaluate hydraulics at collocation nodes and state midpoints."""
        inlet, node, _ = self._geometry(ca.DM(inlet), area_m2)
        balance = node._thermodynamic_callbacks[0]
        hydraulic = balance.hydraulic_observables
        cells = np.flatnonzero(np.diff(self.grid) > 0.)
        points = np.c_[profile, .5 * (profile[:, cells + 1] + profile[:, cells])]
        values = np.column_stack([np.array([float(v) for v in hydraulic(p[:8], inlet)]) for p in points.T])
        gradients = [float(balance(p[:8], p[8:11], inlet)[-1][-1]) for p in points.T]
        return dict(zip(hydraulic.name_out(), values, strict=True), pressure_gradient_pa_m=np.asarray(gradients))

    def charge_defect(self, profile, mea):
        return max(charge_defect(self.liquid, row[4], row[6], [row[0], mea, row[1]]) for row in profile.T)


def charge_defect(liquid, temperature, pressure, flow):
    amounts = np.asarray(phase_at(liquid, temperature, pressure, ca.DM(flow))).ravel()[:len(liquid.charges)]
    return abs(float(amounts @ np.asarray(liquid.charges))) / sum(flow)


class Stripper:
    def __init__(self, dataset, pressure, rich, rich_temperature, loading, diffusion, *,
                 nodes=17, film="enhancement_reference", isobaric=True, liquid=None, warm=None,
                 height_m=12., area_m2=STRIPPER_AREA, packing=PACKING, commercial=False,
                 smooth_high_re_pressure_drop=False, quadrature_points=5,
                 mea_diffusivity_anchors=False, reseed_interface=False):
        dataset = Path(dataset)
        self.pressure, self.rich, self.rich_temperature = pressure, np.asarray(rich), rich_temperature
        self.loading = loading
        self.commercial = commercial
        self.temperature_min = COMMERCIAL_TEMPERATURE_MIN if commercial else TEMPERATURE_MIN
        self.liquid = liquid or engine_liquid(dataset, dataset / "ideal-gas-thermochemistry.json")
        self.vapor, self.condensate = engine_stripper_vapor(dataset), engine_condenser_liquid(dataset)
        c, m, w = self.rich
        grid = _column_grid(height_m, nodes, 1.)
        if warm is not None:
            self.seed = warm
            top, boil = warm["top"], warm["boil"] + warm.get("lvc_vapor_flow", 0.)
            inlet = np.r_[top[0], m, top[1], boil, warm["mixer_temperature"],
                          warm.get("lvc_mixed_temperature", warm["reboiler_temperature"]), pressure]
            if commercial:
                inlet[-3:-1] = np.clip(inlet[-3:-1], self.temperature_min, TEMPERATURE_MAX)
            self.column = PackedColumn(self.liquid, self.vapor, inlet, grid, area_m2, packing,
                                       diffusion, isobaric=isobaric, film=film, commercial=commercial,
                                       smooth_high_re_pressure_drop=smooth_high_re_pressure_drop,
                                       quadrature_points=quadrature_points,
                                       mea_diffusivity_anchors=mea_diffusivity_anchors)
            if reseed_interface:
                self.column.refresh_interface(warm["stripper"], inlet)
            self.energy_scale = (COMMERCIAL_ENERGY_SCALE if commercial else
                                 max(abs(warm["reboiler_duty"][0]), abs(warm["condenser_duty"][0]), 1e4))
            return
        temperature, composition = bubble_seed(self.liquid, self.vapor, pressure, ca.DM([loading * m, m, w]),
                                               temperature_min=self.temperature_min)
        self.temperature = temperature
        desorbed = c - loading * m
        boil = 1.5 * desorbed * composition / composition[1]
        if desorbed <= 0:
            raise ValueError("Rich feed loading must exceed lean bubble-seed loading")
        product, reflux = condenser_seed(self.vapor, self.condensate, pressure, [boil[0] + desorbed, boil[1]])
        top = self.rich[[0, 2]] + reflux
        mix_temperature = brentq(lambda t: float(mixer_rows(
            self.liquid, self.condensate, pressure, ca.DM(self.rich[[0, 2]]), rich_temperature,
            ca.DM(top), t, m, ca.DM(reflux))[1]), CONDENSER_TEMPERATURE, rich_temperature)
        inlet = np.r_[top[0], m, top[1], boil, mix_temperature, temperature, pressure]
        self.column = PackedColumn(self.liquid, self.vapor, inlet, grid,
                                   area_m2, packing, diffusion, isobaric=isobaric, film=film, commercial=commercial,
                                   smooth_high_re_pressure_drop=smooth_high_re_pressure_drop,
                                   quadrature_points=quadrature_points,
                                   mea_diffusivity_anchors=mea_diffusivity_anchors)
        profile = self.column.seed(inlet, loading * m + boil[0], w + boil[1] - product[1],
                                   product[0] + reflux[0], temperature)
        lean = np.array([loading * m, w - product[1]])
        duty = -float(reboiler_rows(self.liquid, self.vapor, pressure, m, profile[:, 0],
                                   ca.DM(lean), ca.DM(boil), temperature, 0.)[-1])
        cooling = -float(condenser_rows(self.vapor, self.condensate, profile[:, -1],
                                        ca.DM(product), ca.DM(reflux), 0.)[-1])
        self.seed = dict(stripper=profile, top=top, mixer_temperature=[mix_temperature],
                         product=product, reflux=reflux, condenser_duty=[cooling], lean=lean,
                         boil=boil, reboiler_temperature=[temperature], reboiler_duty=[max(1., duty)])
        self.energy_scale = COMMERCIAL_ENERGY_SCALE if commercial else max(abs(duty), abs(cooling), 1e4)

    def add(self, system, rich, rich_temperature, loading, mea, *, duty=None, temperature=None,
            open_loop=False, pressure=None, height_m=None, area_m2=None, observables=None, flash=None,
            reboiler_temperature_max=TEMPERATURE_MAX, lean_vapor=None, kettle_streams=None):
        seed = self.seed
        pressure = self.pressure if pressure is None else pressure
        def flow(name):
            initial = np.asarray(seed[name])
            scale = (np.array(FLASH_FLOW_SCALES if name in ("top", "lean") else [1e3, 1e3])
                     if self.commercial else np.maximum(abs(initial), .001))
            return system.variable(name, initial, scale, 1e-6 * scale)

        top, product, reflux = (flow(name) for name in ("top", "product", "reflux"))
        temperature_scale = 100. if self.commercial else 300.
        mixer_t = system.variable("mixer_temperature", seed["mixer_temperature"], temperature_scale,
                                  self.temperature_min, TEMPERATURE_MAX)
        qc = system.variable("condenser_duty", seed["condenser_duty"], self.energy_scale, upper=0.)
        if open_loop:
            boil, tr = ca.DM(seed["boil"]), ca.DM(seed["reboiler_temperature"])
        else:
            lean, boil = flow("lean"), flow("boil")
            tr = system.variable("reboiler_temperature", seed["reboiler_temperature"], temperature_scale,
                                 self.temperature_min, reboiler_temperature_max)
            qr = system.variable("reboiler_duty", seed["reboiler_duty"], self.energy_scale, lower=1e-6)
            if kettle_streams is not None:
                kettle_streams.update(liquid=liquid_flow(lean, mea), vapor=boil, reflux=reflux)
        bottom_vapor, bottom_temperature = boil, tr
        if lean_vapor is not None:
            flashed_lean, bottom_vapor, bottom_temperature = lean_vapor(lean, boil, tr)
        else:
            flashed_lean = None if open_loop else lean
        inlet = ca.vertcat(liquid_flow(top, mea), bottom_vapor, mixer_t, bottom_temperature, pressure)
        nodes = self.column.add(system, "stripper", inlet, seed["stripper"], height_m=height_m, area_m2=area_m2)
        if observables is not None:
            observables.update(self.column.observables(nodes, inlet, area_m2=area_m2))
        bottom, outlet = nodes[:, 0], nodes[:, -1]
        rich_pressure, extra_vapor, extra_enthalpy = pressure, None, 0.
        bypass, bypass_enthalpy = None, 0.
        if flash is not None:
            rich, rich_temperature, extra_vapor, extra_enthalpy, bypass, bypass_enthalpy = flash(outlet[6])
            rich_pressure = outlet[6]
            mixed_temperature = system.variable(
                "overhead_mixed_temperature", seed.get("overhead_mixed_temperature", [seed["stripper"][5, -1]]),
                temperature_scale, self.temperature_min, TEMPERATURE_MAX)
            feed_enthalpy = phase_at(self.vapor, outlet[5], outlet[6], outlet[2:4])[-1] + extra_enthalpy
            mixed_enthalpy = phase_at(self.vapor, mixed_temperature, outlet[6], outlet[2:4] + extra_vapor)[-1]
            system.add(mixed_enthalpy - feed_enthalpy, self.energy_scale)
            if observables is not None:
                observables["overhead_mixed_temperature_k"] = mixed_temperature
        liquid_scales = FLASH_FLOW_SCALES if self.commercial else seed["top"]
        vapor_scales = (1e3, 1e3) if self.commercial else seed["product"] + seed["reflux"]
        pressure_scale = COMMERCIAL_PRESSURE_SCALE if self.commercial else self.pressure
        for residual, scale in zip(mixer_rows(
            self.liquid, self.condensate, outlet[6], rich, rich_temperature, top, mixer_t, mea, reflux,
            rich_pressure=rich_pressure, bypass=bypass, bypass_enthalpy=bypass_enthalpy,
        ), (liquid_scales, self.energy_scale), strict=True):
            system.add(residual, scale)
        for residual, scale in zip(condenser_rows(
            self.vapor, self.condensate, outlet, product, reflux, qc,
            extra_vapor=extra_vapor, extra_enthalpy=extra_enthalpy,
        ), (vapor_scales, pressure_scale, self.energy_scale), strict=True):
            system.add(residual, scale)
        if open_loop:
            return
        for residual, scale in zip(reboiler_rows(self.liquid, self.vapor, pressure, mea,
                                                bottom, lean, boil, tr, qr),
                                   (FLASH_FLOW_SCALES if self.commercial else seed["lean"],
                                    pressure_scale, self.energy_scale), strict=True):
            system.add(residual, scale)
        if duty is not None:
            system.add(qr - duty, self.energy_scale)
        elif temperature is not None:
            system.add(tr - temperature, 100.)
        else:
            system.add(flashed_lean[0] - loading * mea,
                       FLASH_FLOW_SCALES[0] if self.commercial else seed["lean"][0])
        return flashed_lean, tr, qr, qc, product, outlet[6]

    def solve(self, wall_limit_s=180., *, duty=None, temperature=None, hsl_library=None, checkpoint=None):
        if duty is not None and temperature is not None:
            raise ValueError("Specify either the reboiler duty or the temperature")
        c, m, w = self.rich
        seed = Equations()
        self.add(seed, ca.DM([c, w]), self.rich_temperature, self.loading, m, open_loop=True)
        opened = seed.solve(wall_limit_s, hsl_library=hsl_library, checkpoint=checkpoint)
        system = Equations()
        self.add(system, ca.DM([c, w]), self.rich_temperature, self.loading, m, duty=duty, temperature=temperature)
        result = system.solve(wall_limit_s, warm=opened["blocks"], hsl_library=hsl_library, checkpoint=checkpoint)
        result["open_loop_status"] = opened["status"]
        result["open_loop"] = opened
        try:
            result.update(self.certificate(result["blocks"], self.rich, self.rich_temperature))
        except (ValueError, RuntimeError) as error:
            result.update(battery_accepted=False, certificate_error=str(error))
        return result

    def certificate(self, blocks, rich, rich_temperature, *, pressure=None, rich_pressure=None,
                    bypass=None, bypass_enthalpy=0., vapor_return=None, return_enthalpy=0.):
        p = self.pressure if pressure is None else pressure
        m = float(rich[1] + (0. if bypass is None else bypass[1]))
        profile = blocks["stripper"]
        tr, qr, qc = [blocks[name][0] for name in ("reboiler_temperature", "reboiler_duty", "condenser_duty")]
        lean, product = blocks["lean"], blocks["product"]
        lean_full = np.array([lean[0], m, lean[1]])
        enthalpy_in = float(phase_at(self.liquid, rich_temperature,
                                   p if rich_pressure is None else rich_pressure, ca.DM(rich))[-1])
        enthalpy_out = (float(phase_at(self.liquid, tr, p, ca.DM(lean_full))[-1])
                        + float(phase_at(self.vapor, CONDENSER_TEMPERATURE, profile[6, -1], ca.DM(product))[-1]))
        total_feed = rich.copy()
        if bypass is not None:
            total_feed += bypass
            enthalpy_in += bypass_enthalpy
        if vapor_return is not None:
            total_feed[[0, 2]] += vapor_return
            enthalpy_in += return_enthalpy
        energy = float(enthalpy_in + qr + qc - enthalpy_out)
        material = float(max(abs((total_feed - lean_full - np.r_[product[0], 0., product[1]]) / total_feed)))
        charge = max(self.column.charge_defect(profile, m), charge_defect(self.liquid, tr, p, lean_full))
        _, native = self.liquid.solve((tr, p, *lean_full))
        margin = TEMPERATURE_CEILING - max(np.max(profile[4:6]), tr, blocks["mixer_temperature"][0], rich_temperature)
        direction = _co2_direction_accepted(profile, "stripper")
        return dict(battery_energy_residual_w=energy, battery_relative_material_error=material,
                    battery_charge_defect=float(charge), battery_temperature_margin_k=float(margin),
                    reboiler_temperature_margin_k=float(TEMPERATURE_CEILING-tr),
                    engine_linear_solver=native.linear_solver,
                    desorption_direction_accepted=direction,
                    q_reb_gj_per_t=float(qr / (product[0] * CO2_KG_MOL * 1e6)),
                    battery_accepted=bool(direction and margin >= 0 and material <= TOLERANCE
                                          and charge <= TOLERANCE and abs(energy) <= min(1., 1e-4 * qr)))
