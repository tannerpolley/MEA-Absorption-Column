"""Liquid-side heat resistance for aqueous MEA in a packed absorber."""
import casadi as ca

from ..Thermodynamics.casadi_reactive import ActionCallback


def filippov(w_mea):
    """Ambient CO2-free solvent conductivity, Ghasem et al. (2016), Eq. 1."""
    return 0.3000 * w_mea + 0.6015 * (1 - w_mea) - 0.72 * w_mea * (1 - w_mea) * (0.6015 - 0.3000)


def loaded_mea_conductivity(temperature, w_mea, loading):
    """W/(m K), referenced to 5 M MEA. Temperature in K, loading in mol/mol.

    US20260091345A1, Example 6, Table 5 (hot wire). Bilinear interpolation
    with constant continuation outside 30–50 °C and 0–0.37 mol/mol. Only the
    small solvent-composition correction uses the unloaded Filippov slope.
    """
    t = (temperature - 303.15) / 10
    lower = ca.fmin(1., ca.fmax(0., t))
    upper = ca.fmin(1., ca.fmax(0., t - 1))
    def at_temperature(k30, k40, k50):
        return k30 + (k40 - k30) * lower + (k50 - k40) * upper

    unloaded = at_temperature(0.46657, 0.47486, 0.48163)
    lean = at_temperature(0.45472, 0.45913, 0.45836)
    rich = at_temperature(0.48353, 0.48629, 0.48680)
    k = (unloaded + (lean - unloaded) * ca.fmin(1., ca.fmax(0., loading / 0.24))
         + (rich - lean) * ca.fmin(1., ca.fmax(0., (loading - 0.24) / 0.13)))
    # Nominal 5 mol/L stock; Table 3 unloaded density at 30 °C, kg/L.
    reference_w = 5 * 0.061084 / 1.009
    return k + filippov(w_mea) - filippov(reference_w)


def higbie_interface(liquid, inputs, volume, mass, lp, dl, kl, state, resistance, conductivity):
    """Eliminate interface temperature with the liquid-side total energy flux."""
    co2, amine, water = lp
    h = liquid._q.SolvedStateObservable(liquid._q.SolvedStateObservableKind.SystemEnthalpy)
    action = ActionCallback("liquid_interface_calorics", liquid, (h,), along=(0, 2 + co2, 2 + water))
    caloric = action(inputs)
    cp_vol = (caloric[0] / volume).attachAssert(caloric[0] > 0., "Liquid heat capacity must be positive")
    k = conductivity(state[4], mass[amine] / (mass[amine] + mass[water]), inputs[2 + co2] / inputs[2 + amine])
    hl = kl * ca.sqrt(k * cp_vol / dl)
    liquid_sensible = state[10] - ca.dot(state[8:10], caloric[1:])
    ti = state[4] + resistance * liquid_sensible / hl
    return ti, hl, k, caloric[1:], action
