"""Unit balances on the selected native enthalpy datum (mol/s, K, Pa, W)."""

import casadi as ca
import numpy as np
from scipy.optimize import brentq, least_squares

TEMPERATURE_MIN = 293.15
TEMPERATURE_CEILING = 393.15
TEMPERATURE_MAX = 393.149
CONDENSER_TEMPERATURE = 313.15


class StripperEnvelopeRefusal(ValueError):
    """A specified liquid feed cannot boil within the reaction domain."""


def phase_at(phase, temperature, pressure, flow):
    return phase(ca.vertcat(temperature, pressure, flow))


def fugacities(phase, state):
    return state[[phase.output_index[f"fugacity:{phase.roles[role]}"] for role in ("co2", "water")]]


def liquid_flow(pair, mea):
    return ca.vertcat(pair[0], mea, pair[1])


def reboiler_rows(liquid, vapor, pressure, mea, bottom, lean, boil, temperature, duty):
    inlet = phase_at(liquid, bottom[4], pressure, liquid_flow(bottom[:2], mea))
    l = phase_at(liquid, temperature, pressure, liquid_flow(lean, mea))
    v = phase_at(vapor, temperature, pressure, boil)
    return (lean + boil - bottom[:2],
            fugacities(vapor, v) - fugacities(liquid, l),
            duty - (l[-1] + v[-1] - inlet[-1]))


def condenser_rows(vapor, condensate, top, product, reflux, duty):
    temperature = CONDENSER_TEMPERATURE
    pressure = top[6]
    v = phase_at(vapor, temperature, pressure, product)
    l = phase_at(condensate, temperature, pressure, reflux)
    inlet = phase_at(vapor, top[5], pressure, top[2:4])
    return (product + reflux - top[2:4],
            fugacities(vapor, v) - fugacities(condensate, l),
            duty - (v[-1] + l[-1] - inlet[-1]))


def mixer_rows(liquid, condensate, pressure, rich, rich_temperature, top, top_temperature, mea, reflux,
               *, rich_pressure=None):
    h_rich = phase_at(liquid, rich_temperature, pressure if rich_pressure is None else rich_pressure,
                      liquid_flow(rich, mea))[-1]
    h_reflux = phase_at(condensate, CONDENSER_TEMPERATURE, pressure, reflux)[-1]
    h_top = phase_at(liquid, top_temperature, pressure, liquid_flow(top, mea))[-1]
    return top - rich - reflux, h_top - h_rich - h_reflux


def exchanger_enthalpies(liquid, pressure, rich, lean, rich_cold, rich_hot, lean_hot, lean_cold):
    return tuple(phase_at(liquid, temperature, pressure, flow)[-1] for temperature, flow in (
        (rich_cold, rich), (rich_hot, rich), (lean_hot, lean), (lean_cold, lean)))


def rich_pump_work(liquid, temperature, inlet_pressure, outlet_pressure, rich):
    return (phase_at(liquid, temperature, outlet_pressure, rich)[-1]
            - phase_at(liquid, temperature, inlet_pressure, rich)[-1])


def makeup_trim_rows(liquid, water, absorber_feed, temperature, pressure, lean_water, cold_lean_enthalpy,
                     makeup, duty):
    h_water = phase_at(water, CONDENSER_TEMPERATURE, pressure, 1.)[-1]
    h_lean_in = phase_at(liquid, temperature, pressure, absorber_feed)[-1]
    return (makeup - absorber_feed[2] + lean_water,
            duty - (h_lean_in - cold_lean_enthalpy - makeup * h_water))


def _vapor_at_total_pressure(liquid_fugacity, vapor, temperature, pressure):
    """Match the less abundant bulk component before evaluating the other defect."""
    match = int(np.argmin(liquid_fugacity))
    other = 1 - match

    def residual(fraction):
        composition = [fraction, 1. - fraction] if match == 0 else [1. - fraction, fraction]
        return float(vapor.fugacities([temperature, pressure, *composition])[match]
                     - liquid_fugacity[match])

    fraction = brentq(residual, 1e-12, 1. - 1e-12, xtol=1e-14)
    composition = np.array([fraction, 1. - fraction] if match == 0 else [1. - fraction, fraction])
    vf = vapor.fugacities([temperature, pressure, *composition])
    return composition, float(vf[other] - liquid_fugacity[other])


def bubble_seed(liquid, vapor, pressure, lean):
    """Solve both fugacity equations below the strict NLP temperature bound."""
    def trial(temperature):
        lf = np.asarray(liquid.fugacities(ca.vertcat(temperature, pressure, lean))).ravel()
        return _vapor_at_total_pressure(lf, vapor, temperature, pressure)

    _, high = trial(TEMPERATURE_MAX)
    if high > 0:
        _, ceiling = trial(TEMPERATURE_CEILING)
        raise StripperEnvelopeRefusal(
            f"Liquid bubble point exceeds {TEMPERATURE_MAX} K at {pressure} Pa. "
            f"Unmatched vapor-minus-liquid fugacity at {TEMPERATURE_CEILING} K is {ceiling:.9g} Pa.")
    temperature = brentq(lambda t: trial(t)[1], TEMPERATURE_MIN, TEMPERATURE_MAX, xtol=1e-9)
    return temperature, trial(temperature)[0]


def condenser_seed(vapor, condensate, pressure, feed):
    """Find tie-line endpoints first, then apply the two-component lever rule."""
    temperature = CONDENSER_TEMPERATURE

    def residual(fractions):
        v, l = [fugacities(phase, phase_at(phase, temperature, pressure, ca.DM([x, 1. - x])))
                for phase, x in zip((vapor, condensate), fractions, strict=True)]
        return np.asarray(ca.log(v / l)).ravel()

    sol = least_squares(residual, [.95, .0005], bounds=([.5, 1e-8], [1. - 1e-8, .025]),
                        xtol=1e-13, ftol=1e-13, gtol=1e-13)
    if max(abs(sol.fun)) > 1e-10:
        raise ValueError(f"Condenser fugacity residual {sol.fun} at pressure {pressure}")
    y, x = sol.x
    product, reflux = np.linalg.solve([[y, x], [1. - y, 1. - x]], feed)
    if min(product, reflux) <= 0:
        raise ValueError(f"Condenser feed {feed} is outside the two-phase tie line")
    return product * np.array([y, 1. - y]), reflux * np.array([x, 1. - x])
