"""Fixed-composition fit-A liquid properties for the species film."""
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

    def __init__(self, liquid):
        self.liquid = liquid
        self.model = liquid.model
        self.name = "film_liquid"
        self.feed_ids = liquid.component_ids
        if self.feed_ids != (
            "carbon-dioxide", "monoethanolamine", "water", "protonated-monoethanolamine",
            "carbamate-anion", "bicarbonate-anion", "carbonate-anion", "hydronium-cation", "hydroxide-anion",
        ):
            raise ValueError("Species film requires the fit-A MEA species order")
        self.water = self.feed_ids.index("water")
        self.meah = self.feed_ids.index("protonated-monoethanolamine")
        self.charge = np.array(liquid.charges)
        self.solutes = [j for j in range(len(self.feed_ids)) if j != self.water]
        self.stoichiometry = np.array([
            [reaction.stoichiometry.get(s, 0) for s in self.feed_ids]
            for reaction in liquid.reactions
        ], dtype=int)
        self._anchor = None
        self._states = lru_cache(maxsize=4096)(self._state)
        self.properties = ActionCallback(self.name, self, range(1 + len(self.feed_ids)))

    def _state(self, inputs):
        temperature, pressure, *x = inputs
        try:
            return self.model.state(temperature, P=pressure, x=x, phase="liquid", anchor=self._anchor)
        except epcsaft.ConvergenceError:
            # The native anchor bracket only spans ±1% in density. If an
            # iterate leaves it, use the Engine's liquid-branch search.
            return self.model.state(temperature, P=pressure, x=x, phase="liquid")

    def actions(self, inputs, observables, directions=()):
        u = tuple(np.asarray(inputs).ravel())
        temperature, pressure, *x = u
        if not directions:
            state = self._states(u)
            # EOS density standard, a = f / (RT * 1 mol/m³).
            log_a = np.log(np.array(x) * pressure / (epcsaft.GAS_CONSTANT_J_PER_MOL_K * temperature))
            return np.r_[log_a + state.log_fugacity_coefficient, state.molar_density]

        (j,) = directions
        # The extended chart uses water and the singly charged cation
        # as dependent composition coordinates. Their basis actions vanish.
        if j in (self.water + 2, self.meah + 2):
            return np.zeros(len(x) + 1)
        state = self._states(u)
        dt, dp = int(j == 0), int(j == 1)
        dx = np.zeros(len(x))
        if j >= 2:
            dx[j - 2] = 1.
            dx[self.meah] -= self.charge @ dx
            dx[self.water] -= dx.sum()
        # This extension agrees with the derivative on the neutral simplex.
        action = self.model.pressure_actions(
            temperature, pressure, x=x, phase="liquid", anchor=state,
            observables=[epcsaft.PropertyObservable.LogFugacityCoefficient],
            directions=[epcsaft.PressureActionDirection(dt, dp, dx)],
        )
        for item in action.results:
            if item.action is None:
                raise ActionUnavailable(self.name, "log fugacity coefficient", directions,
                                        item.status.name, str(item.status))
        if not action.density_action:
            raise ActionUnavailable(self.name, "molar density", directions,
                                    action.density_status.name, action.density_message)
        return np.r_[np.array([item.action for item in action.results]) + dx / x + dp / pressure
                     - dt / temperature, action.density_action[0]]

    def bulk(self, temperature, pressure, feed):
        """Fit-A bulk and equilibrium constants on the common molality standard."""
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
        # The R5 species readout is already on the common molality standard.
        # Transfer R1 and R3 from the raw mole-fraction source standard by
        # applying the same stoichiometric species factors to K as to Q.
        common = np.array(native[4].species.log_activities)
        log_constants = source_k.copy()
        for j in (0, 2):
            log_constants[j] += self.stoichiometry[j] @ (common - native[j].species.log_activities)
        fugacity = np.exp(self.liquid.actions((temperature, pressure, *feed),
                                             (self.liquid.log_activities[0],))[0])
        return FilmBulk(np.log(x[self.solutes] / x[self.water]), x * state.molar_densities[0],
                        common, log_constants, native_affinities,
                        fugacity * epcsaft.GAS_CONSTANT_J_PER_MOL_K * temperature)
