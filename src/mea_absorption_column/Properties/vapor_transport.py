"""Extend the hash-pinned flue-gas transport laws to inert-free vapor."""

import casadi as ca
import numpy as np

from .Thermophysical_Properties import thermal_conductivity as flue_conductivity
from .Transport_Properties import diffusivity as flue_diffusivity, viscosity as flue_viscosity
from ..config.Constants import MWs_v


def _species_count(y):
    count = y.numel() if isinstance(y, (ca.MX, ca.SX, ca.DM)) else len(y)
    if count not in (2, 4):
        raise ValueError("Vapor transport requires CO2/H2O, optionally with N2/O2")
    return count


def _flue_basis(y):
    return [y[0], y[1], 0., 0.] if _species_count(y) == 2 else y


def vapor_viscosity(temperature, y, w_mea, w_water):
    viscosity, species = flue_viscosity(temperature, _flue_basis(y), w_mea, w_water, phase="vapor")
    return viscosity, species[:_species_count(y)]


def vapor_conductivity(temperature, y, viscosities):
    # Zero inert mole fractions remove their terms, while dummy positive
    # viscosities keep unused Wilke ratios defined.
    if _species_count(y) == 2:
        viscosities = [*viscosities, viscosities[0], viscosities[0]]
    return flue_conductivity(temperature, _flue_basis(y), viscosities)


def vapor_diffusivity(temperature, y, pressure, liquid_viscosity, liquid_density):
    if _species_count(y) == 4:
        return flue_diffusivity(temperature, y, pressure, liquid_viscosity, liquid_density, phase="vapor")
    # The mixture-averaged expression reduces to Fuller D12 for both
    # components, including the pure-feed limits where it would be 0/0.
    pair = (1.013e-2 * temperature**1.75 / pressure * np.sqrt(1e-3 * (1 / MWs_v[0] + 1 / MWs_v[1]))
            / (26.7 ** (1 / 3) + 13.1 ** (1 / 3)) ** 2)
    return pair, pair, pair
