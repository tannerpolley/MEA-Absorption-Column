"""Native Engine values and exact actions in absorber coordinates.

Inputs are u = (T [K], P [Pa], absolute feed amounts [mol]); with an Amounts
feed every output is extensive and no unit-feed normalization exists. Product
and chain rules (H = N h, f = a R T rho0, the loading direction) are CasADi
expressions; the Engine supplies only solved-state directional actions.
"""
from __future__ import annotations

import math
from functools import lru_cache

import casadi as ca
import numpy as np

from .solvent_inputs import StateDomainFailure, NativeEvaluationFailure


class ActionUnavailable(NativeEvaluationFailure):
    """Typed refusal of a consumed Engine action: no value, never zero or a difference estimate."""

    def __init__(self, phase, observable, directions, status, message):
        self.status = status
        super().__init__(f"{phase}: {observable} along input directions {directions} is unavailable: "
                         f"{status}: {message}")


class EnginePhase:
    """One Engine mixture in one declared phase, solved at exact inputs.

    Values [n_i (liquid only), f_CO2, f_water (Pa), rho (mol/m3), H (J)] come
    from calling the object on u; f = a R T rho0 with rho0 = 1 mol/m3. A failed
    cold solve with a loading policy follows the case's native continuation
    from the last accepted state (else its anchor CO2/MEA loading). Keep the object alive while CasADi
    graphs containing it are in use.
    """

    def __init__(self, name, mapping, thermochemistry, *, kind, feed_ids=None, molar_masses=None,
                 reactions=(), neutral_reference=None, loading_policy=None, roles=None, support=None, domain=None,
                 component_order=None, row_tolerance=None):
        import epcsaft
        from epcsaft import equilibrium

        self._q, self._gas_constant = equilibrium, epcsaft.GAS_CONSTANT_J_PER_MOL_K
        self.name, self.kind = name, kind
        parameters = epcsaft.Parameters.from_mapping(mapping, components=component_order)
        model = epcsaft.Pure if len(parameters.component_ids) == 1 else epcsaft.Mixture
        self.model = model(parameters, thermochemistry=thermochemistry)
        self.row_tolerance = row_tolerance
        self.component_ids = tuple(self.model.component_ids)
        self.feed_ids = self.component_ids if feed_ids is None else tuple(feed_ids)
        self.roles = roles or {"co2": "carbon-dioxide", "water": "water", "amines": []}
        self.support = tuple(self.component_ids if support is None else support)
        self.domain = domain
        self.feed_index = {s: i for i, s in enumerate(self.feed_ids)}
        self.co2_input = 2 + self.feed_index[self.roles["co2"]] if self.roles["co2"] in self.feed_index else None
        fixed = {c["component_id"]: c["fixed"] for c in mapping["components"]}
        if any(fixed[c]["molar_mass"]["value"]["unit"] not in ("kilogram / mole", "kg / mol") for c in self.component_ids):
            raise ValueError("Molar masses must be declared in kg/mol")
        self.molar_masses = tuple(molar_masses or (float(fixed[c]["molar_mass"]["value"]["magnitude"])
                                                   for c in self.component_ids))
        self.charges = tuple(float(fixed[c]["charge_number"]["value"]["magnitude"]) for c in self.component_ids)
        self.reactions, self.neutral_reference = tuple(reactions), neutral_reference
        self.loading_policy = loading_policy
        self.amount_count = len(self.component_ids) if kind == "liquid" else 0
        fugacity_ids = tuple(self.roles[r] for r in ("co2", "water") if self.roles[r] in self.component_ids)
        self.output_ids = (tuple(f"amount:{c}" for c in self.component_ids[:self.amount_count])
                           + tuple(f"fugacity:{c}" for c in fugacity_ids) + ("molar-density", "total-enthalpy"))
        self.output_index = {s: i for i, s in enumerate(self.output_ids)}
        kinds, index = equilibrium.SolvedStateObservableKind, self.component_ids.index
        enthalpy = epcsaft.PropertyObservable.TotalEnthalpy
        self.log_activities = tuple(equilibrium.SolvedStateObservable(kinds.PhaseLogActivity, 0, i)
                                    for i in range(len(self.component_ids)))
        self.enthalpy = equilibrium.SolvedStateObservable(kinds.PhaseProperty, 0, 0, enthalpy)
        self.state_observables = (
            tuple(equilibrium.SolvedStateObservable(kinds.PhaseComponentAmount, 0, i)
                  for i in range(len(self.component_ids)) if kind == "liquid")
            + tuple(self.log_activities[index(c)] for c in fugacity_ids)
            + (equilibrium.SolvedStateObservable(kinds.PhaseMolarDensity, 0),))
        self.stats = dict(native_solves=0, continuations=0)
        self._accepted = None
        self.solve = lru_cache(maxsize=4096)(self._solve)
        # Separate callbacks keep Jacobians of H-free, inlined graph slices from requesting enthalpy
        # actions; an unavailable action (e.g. caloric second order) refuses, typed and without a value.
        self._state = ActionCallback(name + "_state", self, self.state_observables)
        self._molar_enthalpy = ActionCallback(name + "_enthalpy", self, (self.enthalpy,))

    def caloric_callback(self, name):
        """Optional molar enthalpy [J/mol] and entropy [J/(mol K)] on the Engine datum."""
        from epcsaft import PropertyObservable

        entropy = self._q.SolvedStateObservable(
            self._q.SolvedStateObservableKind.PhaseProperty, 0, 0, PropertyObservable.TotalEntropy)
        return ActionCallback(name, self, (self.enthalpy, entropy))

    def condensation_stability(self, inputs, liquid_guess):
        """Native tangent-plane evidence for a declared liquid trial at a vapor state."""
        from epcsaft import _core

        compiled, central = self.solve(tuple(inputs))
        trial = _core.PhaseSpec()
        trial.name = "condensation"
        trial.kind = _core.PhaseKind.Liquid
        trial.support = list(range(len(self.component_ids)))
        trial.support_declared = True
        trial.composition_guess = list(liquid_guess)
        options = self._q.StabilityOptions()
        options.trials = [trial]
        report = self._q.stability_test(compiled, central, options)
        return dict(completed=report.completed, descent=report.descent, message=report.message)

    def __call__(self, inputs):
        inputs = inputs if isinstance(inputs, ca.MX) else ca.DM(inputs)
        state = self.state_values(inputs)
        total = ca.sum1(state[:self.amount_count]) if self.amount_count else ca.sum1(inputs[2:])
        return ca.vertcat(state, total * self._molar_enthalpy(inputs))

    def state_values(self, inputs):
        """Amounts, fugacities and density in full phase output order."""
        inputs = inputs if isinstance(inputs, ca.MX) else ca.DM(inputs)
        y, count = self._state(inputs), self.amount_count
        return ca.vertcat(y[:count], ca.exp(y[count:-1]) * self._gas_constant * inputs[0], y[-1])

    def fugacities(self, inputs):
        """Isothermal equilibrium observables without requiring caloric availability."""
        return self.state_values(inputs)[self.amount_count:-1]

    def _problem(self, temperature, pressure, feed):
        q = self._q
        return q.Problem(phases=[q.Phase(self.kind, kind=self.kind, support=self.support)], T=temperature, P=pressure,
                         feed=q.Amounts(dict(zip(self.feed_ids, feed))), reactions=self.reactions,
                         neutral_reference=self.neutral_reference, row_tolerance=self.row_tolerance)

    def _solve(self, inputs):
        temperature, pressure, *feed = inputs
        if len(feed) != len(self.feed_ids) or not all(math.isfinite(v) and v > 0 for v in inputs):
            raise StateDomainFailure(f"{self.name}: invalid state {inputs}; requires positive T [K], P [Pa], feed [mol]")
        if self.domain and (not self.domain['temperature_k'][0] <= temperature <= self.domain['temperature_k'][1]
                            or pressure > self.domain['pressure_pa']['maximum_inclusive']):
            raise StateDomainFailure(f"{self.name}: T={temperature} K, P={pressure} Pa outside {self.domain}; state={inputs}")
        problem = self._problem(temperature, pressure, feed)
        self.stats["native_solves"] += 1
        try:
            result = self._q.solve_equilibrium(self.model, problem)
            if not result.success and self.loading_policy is not None:
                self.stats["continuations"] += 1
                result = self.continue_to(inputs)
        except (ValueError, RuntimeError) as error:
            raise NativeEvaluationFailure(f"{self.name} at {inputs}: {error}") from error
        if not result.success:
            raise NativeEvaluationFailure(f"{self.name} equilibrium failed at {inputs}: {result.message}")
        self._accepted = (inputs, result)
        return self._q.compile_problem(self.model, problem), result

    def continue_to(self, inputs):
        """Native continuation from the last accepted state, else the case's anchor loading at these T, P.

        The equilibrium is locally unique; the start changes the path, not the state. The
        case policy bounds the first log-feed step and the step budget.
        """
        temperature, pressure, *feed = inputs
        anchor, step, steps = (self.loading_policy[k] for k in ("loading_anchor", "max_log_loading_step", "max_loading_steps"))
        anchored = list(feed)
        anchored[self.co2_input - 2] = anchor * sum(feed[self.feed_index[s]] for s in self.roles["amines"])
        start, start_result = self._accepted or ((temperature, pressure, *anchored), None)
        distance = max(abs(math.log(a / b)) for a, b in zip(feed, start[2:]))
        options = self._q.Continuation(initial_step=min(1., step / max(distance, step)), minimum_step=1. / steps,
                                       max_steps=steps, max_retries_per_step=4)
        path = self._q.continue_equilibrium(self.model, self._problem(start[0], start[1], start[2:]),
                                            self._problem(temperature, pressure, feed), options, start_result)
        return path.states[-1] if path.success else path

    def flow(self, co2, water, fixed):
        return ca.vertcat(*[co2 if s == self.roles["co2"] else water if s == self.roles["water"] else fixed[i]
                            for i, s in enumerate(self.feed_ids)])

    def _direction(self, index):
        values = np.zeros(2 + len(self.feed_ids))
        if index is not None:
            values[index] = 1.
        feed = [0.] * len(self.component_ids)
        for name, value in zip(self.feed_ids, values[2:]):
            feed[self.component_ids.index(name)] = float(value)
        return self._q.SolvedStateActionDirection(float(values[0]), float(values[1]), feed, [])

    def actions(self, inputs, observables, directions=()):
        """D^k O[e_d1, ..., e_dk] over input indices d (k = 0: values); refusal raises ActionUnavailable."""
        compiled, central = self.solve(tuple(float(v) for v in np.asarray(inputs).ravel()))
        request = self._q.SolvedStateActionRequest(
            list(observables), [self._direction(d) for d in directions] or [self._direction(None)])
        batch = self._q.solved_state_actions(compiled, central, request)
        return self._action_values(batch, directions)

    def first_actions(self, inputs, observables, indices):
        """Return ordered independent first-action columns at one solved bulk state."""
        compiled, central = self.solve(tuple(float(v) for v in np.asarray(inputs).ravel()))
        batches = self._q.solved_state_first_actions(
            compiled, central, list(observables), [self._direction(j) for j in indices])
        return np.column_stack([self._action_values(batch, (j,))
                                for j, batch in zip(indices, batches, strict=True)])

    def _action_values(self, batch, directions):
        values = []
        for item in batch.results:
            value = item.action if directions else item.value
            if item.status.name != "Available" or value is None or not math.isfinite(value):
                raise ActionUnavailable(self.name, item.observable.kind.name, tuple(directions),
                                        item.status.name, item.diagnostic_message)
            values.append(value)
        return np.asarray(values)

    def enthalpy_temperature_derivative(self, inputs):
        """(dH/dT)_{P,feed} [J/K] by the product rule on first actions."""
        observables = self.state_observables[:self.amount_count] + (self.enthalpy,)
        y, dy = (self.actions(inputs, observables, d) for d in ((), (0,)))
        total = y[:-1].sum() if len(y) > 1 else float(np.sum(np.asarray(inputs)[2:]))
        return float(dy[:-1].sum() * y[-1] + total * dy[-1])


class ActionCallback(ca.Callback):
    """Order-k Engine actions of fixed observables; the exact Jacobian adds one input direction.

    along=None returns values (Jacobian: first actions). along=(d,...) returns
    first actions D O[e_d] for each listed input index (Jacobian: second
    actions D^2 O[e_d, e_j]). No higher order is provided.
    Point columns are independent and have a block-diagonal Jacobian.
    """

    def __init__(self, name, phase, observables, along=None, *, points=1):
        self.phase, self.observables, self.along = phase, tuple(observables), along
        self.points = points
        self._owned = []
        super().__init__()
        self.construct(name, {"enable_fd": False})

    def get_n_in(self):
        return 1

    def get_n_out(self):
        return 1

    def get_sparsity_in(self, index):
        return ca.Sparsity.dense(2 + len(self.phase.feed_ids), self.points)

    def get_sparsity_out(self, index):
        return ca.Sparsity.dense(len(self.observables) * (1 if self.along is None else len(self.along)), self.points)

    def evaluate(self, inputs, extra=()):
        if self.along is None:
            return self.phase.actions(inputs, self.observables, extra)
        if not extra and len(self.along) > 1 and hasattr(self.phase, "first_actions"):
            return self.phase.first_actions(inputs, self.observables, self.along).ravel(order="F")
        return np.concatenate([self.phase.actions(inputs, self.observables, (d,) + extra) for d in self.along])

    def has_eval_buffer(self):
        return True

    def eval_buffer(self, arguments, results):
        inputs = np.frombuffer(arguments[0]).reshape(self.points, self.size1_in(0))
        values = np.frombuffer(results[0]).reshape(self.points, self.size1_out(0))
        for index, (point, output) in enumerate(zip(inputs, values, strict=True)):
            try:
                output[:] = self.evaluate(point)
            except Exception as exc:
                if self.points > 1:
                    _attach_point_context(exc, index, point)
                raise
        return 0

    def has_jacobian(self):
        return True

    def has_jac_sparsity(self, output, input_):
        return True

    def get_jac_sparsity(self, output, input_, symmetric):
        block = ca.Sparsity.dense(self.size1_out(0), self.size1_in(0))
        return ca.diagcat(*[block] * self.points)

    def get_jacobian(self, name, inames, onames, opts):
        jacobian = _ActionJacobian(name, self, inames, onames, opts)
        self._owned.append(jacobian)
        return jacobian


class _ActionJacobian(ca.Callback):
    def __init__(self, name, parent, inames, onames, opts):
        self.parent, self.inames, self.onames = parent, inames, onames
        super().__init__()
        self.construct(name, {**opts, "enable_fd": False})

    def get_n_in(self):
        return 2

    def get_n_out(self):
        return 1

    def get_name_in(self, index):
        return self.inames[index]

    def get_name_out(self, index):
        return self.onames[index]

    def get_sparsity_in(self, index):
        return self.parent.sparsity_in(0) if index == 0 else self.parent.sparsity_out(0)

    def get_sparsity_out(self, index):
        return self.parent.get_jac_sparsity(0, 0, False)

    def _columns(self, inputs):
        step = getattr(self.parent.phase, "fd_relative_step", None)
        if step is not None:
            base = self.parent.evaluate(inputs)
            differences = [self.parent.evaluate(inputs + h) - base for h in np.diag(step * inputs)]
            return np.asarray(differences).T / (step * inputs)
        indices = range(self.parent.size1_in(0))
        phase = self.parent.phase
        if self.parent.along is None and hasattr(phase, "first_actions"):
            return phase.first_actions(inputs, self.parent.observables, indices)
        return np.column_stack([self.parent.evaluate(inputs, (j,)) for j in indices])

    def has_eval_buffer(self):
        return True

    def eval_buffer(self, arguments, results):
        # CasADi stores dense point columns and sparse Jacobian blocks in column-major order.
        points, rows, columns = self.parent.points, self.parent.size1_out(0), self.parent.size1_in(0)
        inputs = np.frombuffer(arguments[0]).reshape(points, columns)
        blocks = np.frombuffer(results[0]).reshape(points, columns, rows)
        for index, (point, block) in enumerate(zip(inputs, blocks, strict=True)):
            try:
                block[:] = self._columns(point).T
            except Exception as exc:
                if points > 1:
                    _attach_point_context(exc, index, point)
                raise
        return 0


def _attach_point_context(exc, index, point):
    state = tuple(float(value) for value in point)
    exc.point_index = index
    exc.point_state = state
    detail = f"point {index} (T={state[0]!r}, P={state[1]!r}, composition={list(state[2:])!r})"
    message = f"{detail}: {exc}"
    exc.args = (message, *exc.args[1:]) if exc.args else (message,)


def build_loading_path_function(liquid, *, state_only=False):
    """Liquid values and loading tangent t = D ln a[v], v = u_CO2 e_CO2, at u_CO2 = F_CO2 exp(lambda).

    The tangent's outer derivative consumes second actions D^2 ln a[v, e]. Retain
    the returned function to own its callback. The default includes enthalpy.
    """
    bulk, loading = ca.MX.sym("bulk", 2 + len(liquid.feed_ids)), ca.MX.sym("loading")
    i = liquid.co2_input
    inputs = ca.vertcat(*[bulk[j] * ca.exp(loading) if j == i else bulk[j] for j in range(bulk.numel())])
    slope = ActionCallback(liquid.name + "_loading_slope", liquid, liquid.log_activities, along=(i,))
    values = getattr(liquid, "state_values", liquid) if state_only else liquid
    path = ca.Function("native_loading_path", [bulk, loading], [values(inputs), inputs[i] * slope(inputs)])
    path._thermodynamic_callbacks = (liquid, slope)
    return path


def build_caloric_flow_function(vapor, *, partial_enthalpy_indices=(0, 1)):
    """Extensive H [W], molar Cp = dh/dT [J/(mol K)] and partial H_i = h + N dh/dF_i [J/mol] of the vapor.

    Fixed vapor composition makes (dH/dT)/N = dh/dT. Outer derivatives consume
    second enthalpy actions.
    """
    inputs = ca.MX.sym("caloric_inputs", 2 + len(vapor.feed_ids))
    slopes = ActionCallback(vapor.name + "_caloric", vapor, (vapor.enthalpy,),
                            along=(0, *(2 + i for i in partial_enthalpy_indices)))
    enthalpy = vapor(inputs)[-1]
    total, dh = ca.sum1(inputs[2:]), slopes(inputs)
    caloric = ca.Function("native_caloric_flow", [inputs], [enthalpy, dh[0], enthalpy / total + total * dh[1:]])
    caloric._thermodynamic_callbacks = (vapor, slopes)
    return caloric
