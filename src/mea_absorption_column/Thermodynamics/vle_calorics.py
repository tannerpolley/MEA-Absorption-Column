"""Extensive liquid loading enthalpy on the shared unloaded-solvent reference."""
from functools import lru_cache

import numpy as np

from ..config.Constants import R
from ..Properties.Thermophysical_Properties import enthalpy, heat_capacity


def differential_heat(fugacity, temperature, feed, pressure):
    """Van 't Hoff differential absorption enthalpy [J/mol] at fixed apparent feed."""
    dt = .001
    plus = fugacity(temperature + dt, feed, pressure)
    minus = fugacity(temperature - dt, feed, pressure)
    return -R * temperature**2 * np.log(plus / minus) / (2 * dt)


class VleCalorics:
    def __init__(self, liquid, points=8):
        self.liquid = liquid
        self.nodes, self.weights = np.polynomial.legendre.leggauss(points)
        self.properties = lru_cache(maxsize=4096)(self._properties)

    def enthalpy(self, temperature, feed, pressure):
        return self.properties(temperature, feed, pressure)[0]

    def _properties(self, temperature, feed, pressure):
        carbon, mea, water = feed
        anchor = 1e-5 * mea
        half = (carbon - anchor) / 2
        amounts = np.r_[anchor, anchor + half * (self.nodes + 1), carbon]
        weights = np.r_[anchor, half*self.weights, 0.]
        heat, heat_t, heat_w = self.liquid.heat_actions(temperature, [(n,mea,water) for n in amounts])
        x = np.array(feed)/sum(feed)
        solvent = enthalpy(temperature,x)[0]
        cp = heat_capacity(temperature,x)[0]
        gas = [1.,0.,0.,0.]
        vapor = enthalpy(temperature,gas,phase="vapor")[0][0]
        cp_vapor = heat_capacity(temperature,gas,phase="vapor")[0][0]
        h = solvent[1:] @ feed[1:] + carbon*vapor + weights @ heat
        capacity = np.dot(cp[1:],feed[1:]) + carbon*cp_vapor + weights @ heat_t
        return h, capacity, vapor + heat[-1], solvent[2] + weights @ heat_w
