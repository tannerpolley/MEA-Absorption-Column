"""Fixed-composition reactive liquid properties for the species film."""
from dataclasses import dataclass
from functools import lru_cache

import epcsaft
import numpy as np

from .casadi_reactive import ActionCallback, ActionUnavailable


@dataclass
class FilmBulk:
    log_ratios: np.ndarray
    concentrations: np.ndarray
    log_activities: np.ndarray
    log_constants: np.ndarray
    native_affinities: np.ndarray
    fugacity_pa: float


class FilmPhase:
    """Pressure-closed phase properties on the neutral composition simplex."""

    def __init__(self, liquid, *, pressure_state_capacity=4096):
        self.liquid = liquid
        self.model = liquid.model
        self.name = "film_liquid"
        self.feed_ids = liquid.component_ids
        amine, = liquid.roles["amines"]
        mdea = amine == "methyldiethanolamine"
        required = {"carbon-dioxide", "water", "hydronium-cation", "hydroxide-anion",
                    "bicarbonate-anion", "carbonate-anion", amine, "protonated-" + amine}
        if amine == "monoethanolamine":
            required.add("carbamate-anion")
            if self.feed_ids != ("carbon-dioxide", amine, "water", "protonated-" + amine, "carbamate-anion",
                                 "bicarbonate-anion", "carbonate-anion", "hydronium-cation", "hydroxide-anion"):
                raise ValueError("MEA film transport requires the fit-A MEA species order")
        elif not mdea:
            raise ValueError(f"Species film has no reaction topology for {amine}")
        if set(self.feed_ids) != required:
            raise ValueError(f"Species film requires the complete {amine} species set")
        self.water = self.feed_ids.index("water")
        self.co2 = self.feed_ids.index("carbon-dioxide")
        self.amine = self.feed_ids.index(amine)
        self.meah = self.feed_ids.index("protonated-" + amine)
        self.neutrals = [self.co2, self.amine]
        self.elements = np.array([[liquid.formulas[s].get(e, 0) for s in self.feed_ids]
                                  for e in ("C", "H", "N", "O")])
        if mdea:
            names = [reaction.name for reaction in liquid.reactions]
            r1, r2, r3, r4 = (names.index(s) for s in ("R1", "R2", "R3", "MDEA-dissociation"))
            basis = np.eye(4, dtype=int)
            self.instantaneous = [r1, r3, r4]
            self.finite_projection = np.array([basis[r2] - basis[r4], basis[r2] - basis[r1]])
            self.forward_partners = [self.amine, self.feed_ids.index("hydroxide-anion")]
            self.common_row = r2
        else:
            self.common_row = 4
        self.charge = np.array(liquid.charges)
        self.solutes = [j for j in range(len(self.feed_ids)) if j != self.water]
        self.stoichiometry = np.array([
            [reaction.stoichiometry.get(s, 0) for s in self.feed_ids]
            for reaction in liquid.reactions
        ], dtype=int)
        self._anchor = None
        self._states = lru_cache(maxsize=pressure_state_capacity)(self._state)
        self._neutral_addition_actions = lru_cache(maxsize=4096)(self._neutral_addition_action)
        self.thermodynamic_factors = ActionCallback("neutral_thermodynamic_factors",
                                                    NeutralThermodynamicFactors(self), (0, 1))

    def property_callback(self, points):
        return ActionCallback(self.name, self, range(1 + len(self.feed_ids)), points=points)

    def _state(self, inputs):
        temperature, pressure, *x = inputs
        try:
            return self.model.state(temperature, P=pressure, x=x, phase="liquid", anchor=self._anchor)
        except epcsaft.ConvergenceError:
            # The native anchor bracket only spans ±1% in density. If an
            # iterate leaves it, use the Engine's liquid-branch search.
            return self.model.state(temperature, P=pressure, x=x, phase="liquid")

    def _direction(self, j):
        dt, dp = int(j == 0), int(j == 1)
        dx = np.zeros(len(self.feed_ids))
        if j >= 2:
            dx[j - 2] = 1.
            dx[self.meah] -= self.charge @ dx
            dx[self.water] -= dx.sum()
        return epcsaft.PressureActionDirection(dt, dp, dx)

    def actions(self, inputs, observables, directions=()):
        u = tuple(np.asarray(inputs).ravel())
        if not directions:
            temperature, pressure, *x = u
            state = self._states(u)
            # EOS density standard, a = f / (RT * 1 mol/m³).
            log_a = np.log(np.array(x) * pressure / (epcsaft.GAS_CONSTANT_J_PER_MOL_K * temperature))
            return np.r_[log_a + state.log_fugacity_coefficient, state.molar_density]

        (j,) = directions
        return self._first_actions(u, (j,))[:, 0]

    def first_actions(self, inputs, observables, indices):
        return self._first_actions(tuple(np.asarray(inputs).ravel()), indices)

    def _first_actions(self, u, indices):
        temperature, pressure, *x = u
        # The extended chart uses water and the singly charged cation
        # as dependent composition coordinates. Their basis actions vanish.
        active = [(column, j, self._direction(j)) for column, j in enumerate(indices)
                  if j not in (self.water + 2, self.meah + 2)]
        columns = np.zeros((len(x) + 1, len(indices)), order="F")
        if active:
            directions = [direction for _, _, direction in active]
            batches = self._pressure_first_actions(temperature, pressure, x, self._states(u), directions)
            for (column, j, direction), batch in zip(active, batches, strict=True):
                columns[:, column] = self._pressure_column(temperature, pressure, x, batch, direction, j)
        return columns

    def _pressure_first_actions(self, temperature, pressure, x, anchor, directions):
        observables = [epcsaft.PropertyObservable.LogFugacityCoefficient]
        batch = getattr(self.model, "pressure_first_actions", None)
        if batch is not None:
            yield from batch(temperature, pressure, x=x, phase="liquid", anchor=anchor,
                             observables=observables, directions=directions)
            return
        # Older wheels use the mixed-action API with one direction per column.
        for direction in directions:
            yield self.model.pressure_actions(temperature, pressure, x=x, phase="liquid", anchor=anchor,
                                              observables=observables, directions=[direction])

    def _pressure_column(self, temperature, pressure, x, action, direction, j):
        dx = np.asarray(direction.composition)
        # This extension agrees with the derivative on the neutral simplex.
        for item in action.results:
            if item.action is None:
                raise ActionUnavailable(self.name, "log fugacity coefficient", (j,),
                                        item.status.name, str(item.status))
        if not action.density_action:
            raise ActionUnavailable(self.name, "molar density", (j,),
                                    action.density_status.name, action.density_message)
        return np.r_[np.array([item.action for item in action.results]) + dx / x + direction.pressure / pressure
                     - direction.temperature / temperature, action.density_action[0]]

    def _neutral_addition_action(self, u, j=None):
        temperature, pressure, *x = u
        # Add species i while keeping every other species amount fixed.
        additions = np.eye(len(x))[self.neutrals] - x
        directions = [epcsaft.PressureActionDirection(composition=dx) for dx in additions]
        anchor = self._states(u)
        if j is None:
            actions = self._pressure_first_actions(temperature, pressure, x, anchor, directions)
        else:
            chart = self._direction(j)
            actions = (
                self.model.pressure_actions(temperature, pressure, x=x, phase="liquid", anchor=anchor,
                    observables=[epcsaft.PropertyObservable.LogFugacityCoefficient], directions=[direction, chart])
                for direction in directions
            )
        return np.array([self._neutral_addition_values(action, i, j)
                         for i, action in zip(self.neutrals, actions, strict=True)]).T

    def _neutral_addition_values(self, action, i, j):
        item = action.results[i]
        if item.action is None:
            raise ActionUnavailable(self.name, "log fugacity coefficient", (i, j), item.status.name, str(item.status))
        if j is None:
            drho = next(iter(action.density_action), None)
        else:
            drho = action.density_mixed_action
        if drho is None:
            raise ActionUnavailable(self.name, "molar density", (i, j),
                                    action.density_status.name, action.density_message)
        return item.action, drho

    def bulk(self, temperature, pressure, feed):
        """Bulk state and equilibrium constants on one system-pressure molality standard."""
        _, state = self.liquid.solve((temperature, pressure, *feed))
        x = np.array(state.phase_mole_fractions(0))
        self._anchor = self.model.state(temperature, rho=state.molar_densities[0], x=x)
        native = epcsaft.equilibrium.reaction_activities(self.model, state)
        source_k = np.array([law.a + law.b / temperature
                             + law.c * np.log(temperature / law.reference_temperature)
                             + law.d * temperature + law.e / temperature**2 + law.f * temperature**2
                             for law in (r.correlation for r in self.liquid.reactions)])
        if any(row.log_quotient is None for row in native):
            raise ValueError([row.cause for row in native])
        native_affinities = np.array([row.log_quotient for row in native]) - source_k
        # Map each source quotient and its constant to one system-pressure
        # species standard. B1 dissociation uses a fixed 1 bar reference.
        common = np.array(native[self.common_row].species.log_activities)
        log_constants = np.array([k + nu @ (common - row.species.log_activities)
                                  for k, nu, row in zip(source_k, self.stoichiometry, native, strict=True)])
        fugacity = np.exp(self.liquid.actions((temperature, pressure, *feed),
                                             (self.liquid.log_activities[self.co2],))[0])
        return FilmBulk(np.log(x[self.solutes] / x[self.water]), x * state.molar_densities[0],
                        common, log_constants, native_affinities,
                        fugacity * epcsaft.GAS_CONSTANT_J_PER_MOL_K * temperature)


class NeutralThermodynamicFactors:
    """Fixed-background d ln(f)/d ln(c) for molecular CO₂ and the free amine."""

    def __init__(self, phase):
        self.phase = phase
        self.feed_ids = phase.feed_ids
        self._base = lru_cache(maxsize=4096)(self._evaluate_base)

    def _evaluate_base(self, u):
        phase = self.phase
        rho = phase._states(u).molar_density
        x = np.asarray(u[2:])[phase.neutrals]
        dphi, drho = phase._neutral_addition_actions(u)
        ideal = 1. / x - 1.
        dlog_f, dlog_c = ideal + dphi, ideal + drho / rho
        return rho, x, drho, dlog_c, dlog_f / dlog_c

    def actions(self, inputs, observables, directions=()):
        if not directions:
            return self._base(tuple(np.asarray(inputs).ravel()))[-1]
        (j,) = directions
        return self.first_actions(inputs, observables, (j,))[:, 0]

    def first_actions(self, inputs, observables, indices):
        phase = self.phase
        u = tuple(np.asarray(inputs).ravel())
        base = self._base(u)
        chart = phase.first_actions(u, (), indices)
        columns = np.zeros((len(phase.neutrals), len(indices)), order="F")
        for column, j in enumerate(indices):
            if j not in (phase.water + 2, phase.meah + 2):
                columns[:, column] = self._parameter_derivative(u, j, chart[:, column], base)
        return columns

    def _parameter_derivative(self, u, j, w, base):
        phase = self.phase
        rho, x, drho, dlog_c, factor = base
        idx = phase.neutrals
        direction = phase._direction(j)
        dx = np.asarray(direction.composition)[idx]
        mixed_phi, mixed_rho = phase._neutral_addition_actions(u, j)
        # The addition direction e_i - x also varies as composition moves.
        dphi_direction = w[idx] - dx / x if j >= 2 else 0.
        drho_direction = w[-1] if j >= 2 else 0.
        ideal_w = -dx / x**2
        f_w = ideal_w + mixed_phi - dphi_direction
        c_w = ideal_w + (mixed_rho - drho_direction) / rho - (drho / rho) * (w[-1] / rho)
        return (f_w - factor * c_w) / dlog_c
