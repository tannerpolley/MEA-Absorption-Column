"""Fit-A Case 7C with finite liquid-side sensible heat-transfer resistance."""
import casadi as ca

from mea_absorption_column.Thermodynamics.casadi_reactive import ActionCallback
from mea_absorption_column.BVP import Coupled_Column as coupled
from mea_absorption_column.column import _build_conserved_assembly

# Ghasem, Abdul Rahim & Al-Marzouqi (2016), Table 2, Sec. 3.2 and Eq. (1).
# Unloaded aqueous MEA proxy at nominal ambient temperature, in W/(m K).
K_MEA = 0.3000
K_WATER = 0.6015
FILIPPOV = 0.72


def build(config, inputs, amplitude):
    assembly = _build_conserved_assembly(config, inputs)
    original = assembly["node"]
    liquid = assembly["liquid"]
    fl = inputs["parameters"][0]
    area = inputs["parameters"][6]
    packing = inputs["parameters"][8]
    settings = config.numerics.as_dict()["solver_settings"]
    co2, water = (liquid.roles[key] for key in ("co2", "water"))
    amine = liquid.roles["amines"][0]
    indices = [liquid.feed_index[species] for species in (co2, amine, water)]
    i_co2, i_mea, i_water = indices
    f_co2, f_water = (liquid.output_index[f"fugacity:{species}"] for species in (co2, water))

    z, u = ca.MX.sym("z"), ca.MX.sym("u", 12)
    tl, tg, p = u[4], u[5], u[6]
    mass_flux, total_flux = u[8:10], u[10]
    conserved, sources, old_algebraic = original(z, u)
    _, _, _, bulk, _, hydraulics = assembly["balance"](u[:8], u[8:11])
    volume, density = hydraulics[0], hydraulics[2]
    diagnostic = assembly["diagnostics"](state=u)
    kg, hg = diagnostic["gas_coefficients"], diagnostic["heat_coefficient"]
    hg_partial = diagnostic["vapor_partial_enthalpies"][:2]

    flow = liquid.flow(u[0], u[1], fl)
    feed = ca.vertcat(tl, p, flow)
    mass = flow * ca.DM([liquid.molar_masses[liquid.component_ids.index(s)] for s in liquid.feed_ids])
    x, w = flow / ca.sum1(flow), mass / ca.sum1(mass)
    mu, _ = coupled.viscosity(tl, x[indices], w[i_mea], w[i_water])
    mu *= settings.get("liquid_viscosity_multiplier", 1.)
    dl, _, _ = coupled.diffusivity(tl, x[indices], p, mu, ca.sum1(flow) / volume)
    dl *= settings.get("liquid_co2_diffusivity_multiplier", 1.)
    kl = coupled.liquid_mass_transfer_expression(dl, mu, density, volume / area, packing)
    kl *= settings.get("liquid_co2_transfer_multiplier", 1.)

    # On a liquid with reactive speciation, dH/dF_i is the apparent-feed
    # partial enthalpy, including chemical heat on the native reference.
    enthalpy_observable = liquid._q.SolvedStateObservable(liquid._q.SolvedStateObservableKind.SystemEnthalpy)
    slopes = ActionCallback("probe_liquid_calorics", liquid, (enthalpy_observable,),
                            along=(0, 2 + i_co2, 2 + i_water))
    calorics = slopes(feed)
    cp_vol = (calorics[0] / volume).attachAssert(calorics[0] > 0., "Liquid heat capacity must be positive")
    hl_partial = calorics[1:]
    w_mea = mass[i_mea] / (mass[i_mea] + mass[i_water])
    k_th = K_MEA * w_mea + K_WATER * (1. - w_mea) - FILIPPOV * w_mea * (1. - w_mea) * (K_WATER - K_MEA)
    alpha = k_th / cp_vol
    hl = cp_vol * kl * ca.sqrt(alpha / dl)

    # Eliminate T_i exactly from Q = J·hbar_L + h_L*(T_i-T_L)/amplitude.
    # At amplitude zero this gives the production isothermal closure.
    liquid_sensible = total_flux - ca.dot(mass_flux, hl_partial)
    ti_minus_tl = amplitude * liquid_sensible / hl
    ti = tl + ti_minus_tl
    interface_flow = liquid.flow(u[0] * ca.exp(u[11]), u[1], fl)
    equilibrium_co2_delta = (
        liquid(ca.vertcat(ti, p, interface_flow))[f_co2]
        - liquid(ca.vertcat(tl, p, interface_flow))[f_co2]
    )
    equilibrium_water_delta = liquid(ca.vertcat(ti, p, flow))[f_water] - bulk[f_water]
    gas_sensible = hg * (tg - ti)
    latent = mass_flux * (hg_partial - hl_partial)
    algebraic = ca.vertcat(
        old_algebraic[:2], old_algebraic[2] + kg[0] * equilibrium_co2_delta,
        old_algebraic[3] + kg[1] * equilibrium_water_delta,
        total_flux - gas_sensible - ca.dot(mass_flux, hg_partial),
    )
    assembly["node"] = ca.Function("finite_liquid_htc_node", [z, u], [conserved, sources, algebraic])
    terms = dict(
        interface_temperature_k=ti, interface_minus_liquid_k=ti_minus_tl,
        thermal_conductivity_w_m_k=k_th, liquid_thermal_diffusivity_m2_s=alpha,
        bulk_co2_diffusivity_m2_s=dl, liquid_k_m_s=kl,
        liquid_cp_j_kg_k=cp_vol / density, liquid_rho_kg_m3=density,
        liquid_h_w_m2_k=hl, gas_h_w_m2_k=hg,
        gas_sensible_w_m2=gas_sensible, co2_absorption_w_m2=latent[0],
        water_condensation_w_m2=latent[1], liquid_sensible_w_m2=liquid_sensible,
        interface_balance_w_m2=liquid_sensible - gas_sensible - ca.sum1(latent),
        co2_fugacity_shift_pa=equilibrium_co2_delta, water_fugacity_shift_pa=equilibrium_water_delta,
        co2_liquid_partial_j_mol=hl_partial[0], water_liquid_partial_j_mol=hl_partial[1],
    )
    fields = ca.Function("finite_liquid_htc_fields", [u], list(terms.values()), ["state"], list(terms))
    assembly["node"]._owners = (original, slopes)
    fields._owners = (assembly["diagnostics"], slopes)
    return assembly, fields, dict(
        amplitude=amplitude, conductivity=dict(water_w_m_k=K_WATER, mea_w_m_k=K_MEA, filippov=FILIPPOV),
        mass_transfer="Fit A liquid-film law at bulk T; native fugacities corrected at the interface T",
        equation="T_interface = T_liquid + amplitude * (Q - J dot hbar_liquid) / h_liquid",
        penetration_analogy="h_liquid = rho_liquid*cp_liquid*k_liquid*sqrt(alpha_liquid/D_CO2)",
    )
