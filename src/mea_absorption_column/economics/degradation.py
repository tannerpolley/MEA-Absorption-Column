"""Kettle-only thermal MEA loss and the declared oxidative loss scenario."""

from math import exp, log, log1p

import casadi as ca

_REFERENCE_K = 408.15
_FOURTEEN_DAYS_S = 14 * 86400
_RATE_S_INV = log(7. / 6.3) / _FOURTEEN_DAYS_S
_ACTIVATION_OVER_R_K = 29_000 * 4.184 / 8.314462618
# Davis & Rochelle, Table 1, 120 °C and 0.4 loading: model prediction
# versus the 6.7 molal measurement from 7.0 molal after fourteen days.
# The unrounded nominal prediction is 2.657%, which reports as 2.7%.
_TABLE_1_PREDICTED_LOG_SURVIVAL = -_FOURTEEN_DAYS_S * _RATE_S_INV * exp(
    _ACTIVATION_OVER_R_K * (1 / _REFERENCE_K - 1 / 393.15)
)
TABLE_1_RATE_MULTIPLIER = log1p(-.043) / _TABLE_1_PREDICTED_LOG_SURVIVAL


def thermal_rate_constant(temperature_k, loading, multiplier=1.):
    """Pseudo-first-order rate in s^-1, referenced to the 135 °C Table 1 row."""
    return (_RATE_S_INV * multiplier * (loading / .4)
            * ca.exp(_ACTIVATION_OVER_R_K * (1 / _REFERENCE_K - 1 / temperature_k)))


def degradation_losses(temperature_k, loading, mea_kg_s, capture_kg_s, *,
                       residence_min, oxidative_kg_t, multiplier):
    inventory = mea_kg_s * (60 * residence_min)
    rate = thermal_rate_constant(temperature_k, loading, multiplier)
    thermal = inventory * rate
    oxidative = oxidative_kg_t * capture_kg_s / 1000
    return dict(kettle_mea_inventory_kg=inventory, kinetic_rate_s_inv=rate,
                thermal_kg_s_train=thermal, oxidative_kg_s_train=oxidative,
                thermal_kg_t=1000 * thermal / capture_kg_s, oxidative_kg_t=oxidative_kg_t,
                total_kg_t=1000 * (thermal + oxidative) / capture_kg_s)
