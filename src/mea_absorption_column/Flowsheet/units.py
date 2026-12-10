"""Unit balances on the selected native enthalpy datum (mol/s, K, Pa, W)."""

import casadi as ca
import numpy as np
from scipy.optimize import brentq, least_squares

from ..config.Constants import g

TEMPERATURE_MIN = 293.15
COMMERCIAL_TEMPERATURE_MIN = 298.15
INTERCOOLER_RETURN_MIN = 302.15
INTERCOOLER_DRAW_MIN = 1e-5
TEMPERATURE_CEILING = 393.15
TEMPERATURE_MAX = 393.149
CONDENSER_TEMPERATURE = 313.15
COMMERCIAL_PRESSURE_SCALE = 2e5
COMMERCIAL_ENERGY_SCALE = 1e8
FLASH_FLOW_SCALES = (1e3, 1e4)
VAPOR_FRACTION_MIN = 1e-8
BLOWER_FIXED_DROP = 5e3
BLOWER_SUCTION_PA = 105e3
BLOWER_SUCTION_K = 313.15
RICH_BUBBLE_MARGIN = 50e3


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


def condenser_rows(vapor, condensate, top, product, reflux, duty, *, extra_vapor=None, extra_enthalpy=0.):
    temperature = CONDENSER_TEMPERATURE
    pressure = top[6]
    v = phase_at(vapor, temperature, pressure, product)
    l = phase_at(condensate, temperature, pressure, reflux)
    inlet = phase_at(vapor, top[5], pressure, top[2:4])
    feed = top[2:4] if extra_vapor is None else top[2:4] + extra_vapor
    return (product + reflux - feed,
            fugacities(vapor, v) - fugacities(condensate, l),
            duty - (v[-1] + l[-1] - inlet[-1] - extra_enthalpy))


def mixer_rows(liquid, condensate, pressure, rich, rich_temperature, top, top_temperature, mea, reflux,
               *, rich_pressure=None, bypass=None, bypass_enthalpy=0.):
    h_rich = phase_at(liquid, rich_temperature, pressure if rich_pressure is None else rich_pressure,
                      liquid_flow(rich, mea if bypass is None else mea - bypass[1]))[-1]
    h_reflux = phase_at(condensate, CONDENSER_TEMPERATURE, pressure, reflux)[-1]
    h_top = phase_at(liquid, top_temperature, pressure, liquid_flow(top, mea))[-1]
    if bypass is not None:
        rich = rich + bypass[[0, 2]]
        h_rich = h_rich + bypass_enthalpy
    return top - rich - reflux, h_top - h_rich - h_reflux


def exchanger_enthalpies(liquid, pressure, rich, lean, rich_cold, rich_hot, lean_hot, lean_cold, *,
                         rich_pressure=None):
    rich_pressure = pressure if rich_pressure is None else rich_pressure
    return tuple(phase_at(liquid, temperature, p, flow)[-1] for temperature, p, flow in (
        (rich_cold, rich_pressure, rich), (rich_hot, rich_pressure, rich),
        (lean_hot, pressure, lean), (lean_cold, pressure, lean)))


def rich_pump_work(liquid, temperature, inlet_pressure, outlet_pressure, rich):
    return (phase_at(liquid, temperature, outlet_pressure, rich)[-1]
            - phase_at(liquid, temperature, inlet_pressure, rich)[-1])


def makeup_trim_rows(liquid, water, absorber_feed, temperature, pressure, lean_water, cold_lean_enthalpy,
                     makeup, duty, *, mixed_temperature=None):
    h_water = phase_at(water, CONDENSER_TEMPERATURE, pressure, 1.)[-1]
    h_lean_in = phase_at(liquid, temperature, pressure, absorber_feed)[-1]
    feed_enthalpy = cold_lean_enthalpy + makeup * h_water
    if mixed_temperature is not None:
        mixed_enthalpy = phase_at(liquid, mixed_temperature, pressure, absorber_feed)[-1]
        return (makeup - absorber_feed[2] + lean_water, duty - h_lean_in + mixed_enthalpy,
                mixed_enthalpy - feed_enthalpy)
    return (makeup - absorber_feed[2] + lean_water,
            duty - (h_lean_in - feed_enthalpy))


def vapor_composition(co2_fraction):
    return ca.vertcat(co2_fraction, 1. - co2_fraction)


def vapor_fugacity_gap(liquid, vapor, temperature, pressure, flow, composition):
    args = (temperature, pressure)
    return ca.log(vapor.fugacities(ca.vertcat(*args, composition))
                  / liquid.fugacities(ca.vertcat(*args, flow)))


def rich_hx_pressure(bubble_pressure, absorber_pressure, stripper_top_pressure, rich_density, stripper_height):
    def maximum(a, b):
        return .5 * (a + b + ca.sqrt((a - b)**2 + 100.**2))

    hydraulic_pressure = (maximum(absorber_pressure, stripper_top_pressure)
                          + rich_density * g * stripper_height + 25e3 + 30e3)
    return maximum(bubble_pressure + RICH_BUBBLE_MARGIN, hydraulic_pressure)


def flash_rows(liquid, vapor, pressure, rich, rich_enthalpy, temperature, fraction, beta, gap, liquid_pair, *,
               branch):
    """Return flash equations and downstream streams, with EOS on unit vapor flow."""
    composition = vapor_composition(fraction)
    pair = rich[[0, 2]]
    vapor_amount = 0. if branch == "liquid" else beta * ca.sum1(pair)
    vapor_flow = vapor_amount * composition
    liquid_out = liquid_flow(liquid_pair, rich[1])
    vapor_h = vapor_amount * phase_at(vapor, temperature, pressure, composition)[-1]
    liquid_h = phase_at(liquid, temperature, pressure, liquid_out)[-1]
    rows = (liquid_pair + vapor_flow - pair,
            vapor_fugacity_gap(liquid, vapor, temperature, pressure, liquid_out, composition) - gap,
            liquid_h + vapor_h - rich_enthalpy)
    if branch != "active":
        rows += (beta if branch == "liquid" else gap,)
    return rows, vapor_flow, vapor_h


def blower_balance(vapor, feed, bottom_pressure, temperature):
    suction = phase_at(vapor, BLOWER_SUCTION_K, BLOWER_SUCTION_PA, feed)
    volume = ca.sum1(feed) / suction[vapor.output_index["molar-density"]]
    discharge = bottom_pressure + BLOWER_FIXED_DROP
    shaft = volume * (discharge - BLOWER_SUCTION_PA) / .75
    outlet = phase_at(vapor, temperature, bottom_pressure, feed)
    return outlet[-1] - suction[-1] - shaft, shaft, volume, discharge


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


def bubble_seed(liquid, vapor, pressure, lean, *, temperature_min=TEMPERATURE_MIN):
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
    temperature = brentq(lambda t: trial(t)[1], temperature_min, TEMPERATURE_MAX, xtol=1e-9)
    return temperature, trial(temperature)[0]


def condenser_tie_line(vapor, condensate, pressure):
    """CO₂ fractions of the vapor and liquid at the 313.15 K tie-line endpoints."""
    temperature = CONDENSER_TEMPERATURE

    def residual(fractions):
        v, l = [fugacities(phase, phase_at(phase, temperature, pressure, ca.DM([x, 1. - x])))
                for phase, x in zip((vapor, condensate), fractions, strict=True)]
        return np.asarray(ca.log(v / l)).ravel()

    sol = least_squares(residual, [.95, .0005], bounds=([.5, 1e-8], [1. - 1e-8, .025]),
                        xtol=1e-13, ftol=1e-13, gtol=1e-13)
    if max(abs(sol.fun)) > 1e-10:
        raise ValueError(f"Condenser fugacity residual {sol.fun} at pressure {pressure}")
    return sol.x


def condenser_seed(vapor, condensate, pressure, feed):
    """Find tie-line endpoints first, then apply the two-component lever rule."""
    y, x = condenser_tie_line(vapor, condensate, pressure)
    product, reflux = np.linalg.solve([[y, x], [1. - y, 1. - x]], feed)
    if min(product, reflux) <= 0:
        raise ValueError(f"Condenser feed {feed} is outside the two-phase tie line")
    return product * np.array([y, 1. - y]), reflux * np.array([x, 1. - x])
