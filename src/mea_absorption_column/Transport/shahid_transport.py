"""Shahid R2 column inputs. SI units, analytical feeds CO2/H2O/MDEA and CO2/H2O/CH4."""

import csv
import json
from pathlib import Path

import casadi as ca
import numpy as np

from ..Properties.Amine_Properties import (
    mdea_co2_diffusivity,
    snijder_mdea_diffusivity,
    water_viscosity,
    weiland_mdea_viscosity,
)
from ..config.Constants import R, g
from .Hydraulic_Variables_Correlations import holdup_expression, interfacial_area_expression
from .Pressure_Drop import pressure_drop_expression
from .Transfer_Coefficients import (
    gas_mass_transfer_expression,
    heat_transfer_expression,
    liquid_mass_transfer_expression,
)

MW_V = np.array([0.04401, 0.01801528, 0.016043])
MDEA_MW = 0.119164
ION_IDS = {
    "bicarbonate-anion": "HCO3-",
    "carbonate-anion": "CO3-2",
    "hydronium-cation": "H3O+",
    "hydroxide-anion": "OH-",
}
# m³/(mol s), K. Pacheco Eq. 8 is converted from m³/(kmol s).
MDEA_RATES = {
    "versteeg": (1.19e5, 5103.0),
    "pacheco": (2.576e6, 6024.0),
    "camacho": (np.exp(22.4) / 1000.0, 6243.5),
}


def pinto_viscosity(T, w, loading):
    """Pinto 2017 NRTL-DVIS, Tables 3 and 5, working in mPa s (see run basis)."""
    amounts = ca.vertcat((1 - w) / 0.01801528, w / 0.11916222, loading * w / 0.11916222)
    x = amounts / ca.sum1(amounts)
    dt = T - 281.585
    log_pure = ca.vertcat(
        ca.log(100 / (2.1482 * (dt + ca.sqrt(8078.4 + dt**2)) - 120)),
        -161.1719 + 11706.4774 / T + 22.1564 * ca.log(T),
        0.0,
    )
    a = ca.DM([[0, 1.1675, -6.8301], [-3.1023, 0, -2.0516], [-120.3213, 19.1633, 0]])
    b = ca.DM([[0, 931.1475, 2570.5062], [596.5876, 0, 2780.1421], [43551.824, -5658.7962, 0]])
    tau = a + b / T
    weight = ca.exp(-0.2 * tau)
    excess = ca.dot(x, ((tau * weight).T @ x) / (weight.T @ x))
    return 0.001 * ca.exp(ca.dot(x, log_pure) + 6.48803 * excess)


def gas_transport(T, pressure, y):
    """Wilke viscosity and Fuller mixture diffusivities on the R2 gas basis."""
    mu = ca.vertcat(2.148e-6 * T**0.46 / (1 + 290 / T), 1.7096e-8 * T**1.1146, 1.10e-5 * (T / 300) ** 0.7)
    ratio = MW_V[:, None] / MW_V
    phi = (1 + ca.sqrt(ca.repmat(mu, 1, 3) / ca.repmat(mu.T, 3, 1)) / ratio**0.25) ** 2 / np.sqrt(
        8 * (1 + ratio)
    )
    volume = np.cbrt([26.9, 12.7, 25.14])
    inv_d = (volume[:, None] + volume) ** 2 / (0.01013 * np.sqrt(0.001 * (1 / MW_V[:, None] + 1 / MW_V)))
    np.fill_diagonal(inv_d, 0.0)
    return ca.dot(y, mu / (phi @ y)), ((1 - y) / (inv_d @ y))[:2] * T**1.75 / pressure


class ShahidTransport:
    def __init__(self, viscosity_model="weiland", packing_model="tsai", sigma_multiplier=1.0):
        self.viscosity = {"weiland": weiland_mdea_viscosity, "pinto": pinto_viscosity}[viscosity_model]
        self.packing_model = packing_model
        self.sigma_multiplier = sigma_multiplier

    def liquid(self, temperature, feed):
        c, w, a = (feed[i] for i in range(3))
        fraction = a * MDEA_MW / (a * MDEA_MW + w * MW_V[1])
        mu = self.viscosity(temperature, fraction, c / a)
        co2 = mdea_co2_diffusivity(temperature, mu)
        return mu, co2, fraction

    def hydraulics(self, state, liquid_flow, vapor_flow, q_l, q_v, rho_l, rho_v, area, packing):
        tl, tv = state[4], state[5]
        mu, _, _ = self.liquid(tl, liquid_flow)
        y = vapor_flow / ca.sum1(vapor_flow)
        mu_v, _ = gas_transport(tv, state[6], y)
        ul, uv = q_l / area, q_v / area
        holdup = holdup_expression(ul, mu, rho_l, packing)[0]
        if self.packing_model == "tsai":
            x = liquid_flow[2] / (liquid_flow[2] + liquid_flow[1])
            fraction = ca.fmin(1.0, ca.fmax(0.0, (x - 0.091) / 0.040))
            t_c = tl - 273.15
            sigma = ((1 - fraction) * (55.9114 - 0.1531 * t_c) + fraction * (53.7714 - 0.1525 * t_c)) * 0.001
            ae = interfacial_area_expression(rho_l, self.sigma_multiplier * sigma, ul, area, packing)[1]
        elif self.packing_model in ("bx", "bx_area_only"):
            # Rocha 1996 eq. 14, Sulzer BX corrugation-side analogue (8.9 mm, 492 m²/m³).
            specific_area = 492.0 if self.packing_model == "bx_area_only" else packing[0]
            ae = area * specific_area * (1 - 1.203 * (ul**2 / (0.0089 * g)) ** 0.111)
        else:
            raise ValueError(f"Unknown R2 packing model {self.packing_model}")
        gradient = pressure_drop_expression(state[7], rho_l, rho_v, mu, mu_v, area, ul, uv, packing)
        return holdup, ae, gradient

    def transfer(self, state, liquid_flow, vapor_flow, hydraulics, area, packing, cp, vapor_molar_density):
        mu, dl, _ = self.liquid(state[4], liquid_flow)
        ul, uv = hydraulics[0] / area, hydraulics[1] / area
        y = vapor_flow / ca.sum1(vapor_flow)
        mu_v, dv = gas_transport(state[5], state[6], y)
        if self.packing_model == "bx":
            # Rocha 1996, eqs. 5–7, 9. State holdup is per bed volume.
            slope = np.sin(np.pi / 3)
            vle, vge = ul / (state[7] * slope), uv / ((packing[1] - state[7]) * slope)
            kl = 2 * ca.sqrt(dl * 0.9 * vle / (np.pi * 0.0089))
            kg = (
                0.054
                * dv
                / 0.0089
                * ((vge + vle) * hydraulics[3] * 0.0089 / mu_v) ** 0.8
                * (mu_v / (dv * hydraulics[3])) ** 0.33
                / (R * state[5])
            )
        else:
            kl = liquid_mass_transfer_expression(dl, mu, hydraulics[2], ul, packing)
            kg = ca.vertcat(
                *(
                    gas_mass_transfer_expression(
                        dv[i], mu_v, hydraulics[3], uv, packing[1] - state[7], state[5], packing
                    )
                    for i in range(2)
                )
            )
        conductivity = mu_v * cp / ca.dot(y, MW_V) / 0.75
        heat = heat_transfer_expression(state[6], kg[0], conductivity, cp, vapor_molar_density, dv[0])
        return dl, kl, kg, heat


class MdeaFilmTransport:
    def __init__(
        self,
        phase,
        column_transport,
        ions_path,
        kinetics="versteeg",
        cation="walden",
        amine_loading_power=0.6,
    ):
        self.phase = phase
        self.column = column_transport
        self.rate = MDEA_RATES[kinetics]
        self.cation = cation
        self.amine_loading_power = amine_loading_power
        ions_path = Path(ions_path)
        self.ions = {row["ion"]: row for row in json.loads(ions_path.read_text())["ions"]}
        with (ions_path.parents[1] / "rate_coefficients.csv").open() as f:
            gondal = next(
                row for row in csv.DictReader(f) if row["reaction"] == "OH" and row["E_over_R_K"] == "5090.9"
            )
        self.oh_rate = float(gondal["A"]) / 1000.0, float(gondal["E_over_R_K"])

    def coefficients(self, T, feed, concentrations, kl, *, sensitivity_power=0, gondal_enabled=True):
        phase = self.phase
        mu, co2, fraction = self.column.liquid(T, feed)
        mu_unloaded = self.column.viscosity(T, fraction, 0.0)
        total_amine = concentrations[phase.amine] + concentrations[phase.meah]
        amine = snijder_mdea_diffusivity(T, total_amine) * (mu_unloaded / mu) ** self.amine_loading_power
        # Nernst–Einstein on the dilute water basis, 46.51 S cm²/mol.
        cation_ref = 0.004651 * R * 298.15 / 96485.33212**2 if self.cation == "walden" else 0.748e-9
        diff = {phase.co2: co2, phase.amine: amine}
        for i in phase.solutes:
            if i in diff:
                continue
            if i == phase.meah:
                d_ref, factor = cation_ref, 3.0
            else:
                row = self.ions[ION_IDS[phase.feed_ids[i]]]
                d_ref, factor = row["reference_D_m2_s"], row["sensitivity_factor"]
            diff[i] = d_ref * (T / 298.15) * (water_viscosity(298.15) / mu) * factor**sensitivity_power
        k_m = self.rate[0] * ca.exp(-self.rate[1] / T)
        k_oh = self.oh_rate[0] * ca.exp(-self.oh_rate[1] / T) if gondal_enabled else 0.0
        forward = concentrations[phase.co2] * ca.vertcat(
            k_m * concentrations[phase.amine], k_oh * concentrations[phase.feed_ids.index("hydroxide-anion")]
        )
        thickness = co2 / kl
        hatta = thickness * ca.sqrt(ca.sum1(forward) / (co2 * concentrations[phase.co2]))
        return ca.vertcat(*(diff[i] for i in phase.solutes)), thickness, forward, hatta
