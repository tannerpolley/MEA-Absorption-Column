"""Standalone six-species liquid equilibrium, in the absorber's species order."""
from functools import lru_cache

import mea_enrtl
import numpy as np

SPECIES = ("CO2", "MEA", "H2O", "MEAH+", "MEACOO-", "HCO3-")


class EnrtlLiquid:
    def __init__(self, preset):
        self.model = mea_enrtl.load(preset)
        if set(self.model.species) != set(SPECIES):
            raise ValueError("Unexpected eNRTL species set")
        self.stats = {"solves": 0, "outside_validated_domain": 0, "max_residual": 0.0}
        self.solve = lru_cache(maxsize=2048)(self._solve)

    def _solve(self, temperature, feed):
        state = self.model.solve(temperature, dict(zip(SPECIES[:3], feed, strict=True)))
        self.stats["solves"] += 1
        self.stats["max_residual"] = max(self.stats["max_residual"], state.residual)
        self.stats["outside_validated_domain"] += int(not state.in_validated_domain)
        return state

    @staticmethod
    def species_properties(state, apparent_density):
        fractions = np.array([state.true_mole_fractions[name] for name in SPECIES])
        # Upstream amounts are mol true species per mol of total apparent feed.
        concentrations = apparent_density * np.array([state.true_amounts[name] for name in SPECIES])
        return fractions, concentrations
