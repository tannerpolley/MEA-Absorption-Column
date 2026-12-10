"""Conservative reactive-column balances, independent of interface closure."""
from __future__ import annotations

from time import perf_counter

import casadi as ca
import numpy as np

from ..config.Constants import g
from ..Properties.Thermophysical_Properties import surface_tension, density_expression
from ..Properties.Thermophysical_Properties import henrys_law
from ..Properties.Transport_Properties import viscosity, diffusivity
from ..Properties.vapor_transport import vapor_conductivity, vapor_diffusivity, vapor_viscosity
from ..Thermodynamics.casadi_reactive import build_loading_path_function, build_caloric_flow_function
from ..Transport.Hydraulic_Variables_Correlations import holdup_expression, interfacial_area_expression
from ..Transport.Pressure_Drop import pressure_drop_expression
from ..Transport.Enhancement_Factor import enhancement_reference_expression
from ..Transport.Enhancement_Factor import LUO_MEA_KINETICS, amine_rate_coefficient
from ..Transport.Reactive_Film import (
    equilibrium_manifold_conductance_integral, interface_balance_residuals, finite_rate_film_fractions,
)
from ..Transport.Transfer_Coefficients import (
    liquid_mass_transfer_expression, gas_mass_transfer_expression, heat_transfer_expression,
)


def flooding_fraction_expression(mass_flow_l, mass_flow_v, rho_mass_l, rho_mass_v, mu_l, area_m2, packing):
    """IDAES MEAsolvent_column GPDC on positive mass-flow inputs in SI units."""
    a_p, void = packing[:2]
    x = (mass_flow_l / mass_flow_v) * (rho_mass_v / rho_mass_l) ** .5
    exp = ca.exp if isinstance(x, (ca.MX, ca.SX, ca.DM)) else np.exp
    flooding_velocity = (g * void ** 3 / a_p * rho_mass_l / rho_mass_v
                         * (mu_l / .001) ** -.2 * exp(-4 * x ** .25)) ** .5
    return (mass_flow_v / rho_mass_v) / (area_m2 * flooding_velocity)


def _high_re_pressure_drop(h_l, rho_l, rho_v, mu_l, mu_v, area, ul, uv, packing):
    """Evaluate the pinned pressure drop on its high-Re branch for every positive Re."""
    a_p = packing[0]
    re_reference = 10.
    viscosity_reference = ul * rho_l / (a_p * re_reference)
    gradient = pressure_drop_expression(h_l, rho_l, rho_v, viscosity_reference, mu_v, area, ul, uv, packing)
    # At fixed ul, high-Re h_Ls scales as mu_l^(1/3) Re^(1/6) = const * Re^(-1/6).
    # The gradient contains h_Ls^(-0.3), so its only remaining Re dependence is Re^0.05.
    return gradient * (viscosity_reference / mu_l) ** .05


def build_column_balance_functions(
    liquid, vapor, *, liquid_feed_mol_s, vapor_feed_mol_s,
    liquid_temperature_k, vapor_temperature_k, bottom_pressure_pa, area_m2, packing, liquid_density_source="solved_state", prescribed_closures=None, inlet=None,
    liquid_viscosity_multiplier=1., transport=None, wall=None, isobaric=False, area_from_inlet=False,
    smooth_high_re_pressure_drop=False,
):
    """Build native balance(state, transfer) and boundary(bottom, top).

    liquid_density_source selects hydraulic density only; solved_state preserves the default.
    Correlation volume uses conserved mass flow, not true-species molar flow.

    State: apparent Fl_CO2, Fl_H2O, Fv_CO2, Fv_H2O [mol/s], Tl, Tv [K],
    P [Pa], h_L [bed-volume fraction]. Nonvolatile amine/inert flows are fixed by feeds.
    Feed order and fixed species roles come from the liquid and vapor declarations.

    Transfer: CO2 and water flux [mol/(m² s)] and TOTAL interphase energy
    flux [W/m²], positive gas to liquid. Total energy flux includes transported
    enthalpy as well as conduction; do not add reaction heat to the balances.
    Flux closure is intentionally not supplied by this balance assembly.

    Seven conserved rows are four apparent flows, H_L, H_V [W], P [Pa].
    z increases upward in metres; both positive phase-flow magnitudes have
    the same negative transfer source. Pressure decreases upward. Kinetic
    and potential energy, axial conduction and external heat loss are omitted.

    Raw holdup is an algebraic equation, not a saturation transform. Bound
    the independent h_L in (0,epsilon); pressure drop uses this bounded state,
    so an infeasible raw holdup is a violated equation, not a fractional power
    of negative vapor void. Scalar bounds alone do not ensure EOS admissibility.

    Returned balance outputs: B, R, holdup residual, native liquid and vapor
    outputs, hydraulics [Q_L,Q_V (m³/s),rho_L,rho_V (kg/m³),raw h_L,a_e*A
    (m²/m),pressure-drop magnitude (Pa/m)]. The returned balance owns the native
    callbacks; retain it while evaluating any graph derived from it.
    Prescribed transfer gives 8 states, 7 balances and 1 algebraic equation;
    Adding 3 fluxes and an interface loading requires 4 interface equations.
    The seven inlet conditions fix pressure only at the gas inlet (bottom).
    With area_from_inlet, the symbolic inlet has one trailing area [m²]
    after the feeds, two temperatures and pressure. area_m2 is the nominal area.
    """
    if liquid_density_source not in ("solved_state", "correlation"):
        raise ValueError("liquid_density_source must be solved_state or correlation")
    fl, fv = (np.asarray(v, dtype=float) for v in (liquid_feed_mol_s, vapor_feed_mol_s))
    roles = liquid.roles
    lf, vf = liquid.feed_index, vapor.feed_index
    lp = [lf[s] for s in (roles["co2"], *roles["amines"], roles["water"])]
    vp = [vf[s] for s in (roles["co2"], roles["water"], *(s for s in roles["inert_gases"] if s in vf))]
    n, li, vi = len(liquid.component_ids), liquid.output_index, vapor.output_index
    packing = np.asarray(packing, dtype=float)
    if (fl.shape != (len(liquid.feed_ids),) or fv.shape != (len(vapor.feed_ids),) or packing.shape != (7,)
            or any(np.any(~np.isfinite(v)) or np.any(v <= 0.) for v in (fl, fv, packing))
            or not 0. < packing[1] < 1.
            or any(not np.isfinite(v) or v <= 0. for v in
                   (liquid_temperature_k, vapor_temperature_k, bottom_pressure_pa, area_m2))):
        raise ValueError("Column feeds, temperatures, pressure, area and packing must be finite positive; 0<epsilon<1")
    if liquid.output_ids[-1] != "total-enthalpy" or vapor.output_ids[-1] != "total-enthalpy":
        raise ValueError("Column requires native caloric callbacks")

    inlet_args = [] if inlet is None else [inlet]
    if area_from_inlet and (inlet is None or inlet.numel() != fl.size + fv.size + 4):
        raise ValueError("Variable area requires one trailing area in the column inlet")
    if inlet is not None:
        n_l, n_v = fl.size, fv.size
        fl, fv = inlet[:n_l], inlet[n_l:n_l + n_v]
        liquid_temperature_k, vapor_temperature_k, bottom_pressure_pa = ca.vertsplit(inlet[n_l + n_v:n_l + n_v + 3])
        if area_from_inlet:
            area_m2 = inlet[-1].attachAssert(inlet[-1] > 0., "Column area must be positive")

    state, transfer = ca.MX.sym("bulk", 8), ca.MX.sym("transfer", 3)
    liquid_flow = liquid.flow(state[0], state[1], fl)
    vapor_flow = vapor.flow(state[2], state[3], fv)
    total_l, total_v = ca.sum1(liquid_flow), ca.sum1(vapor_flow)
    apparent_x, vapor_y = liquid_flow / total_l, vapor_flow / total_v
    liquid_values = liquid(ca.vertcat(state[4], state[6], liquid_flow))
    vapor_values = vapor(ca.vertcat(state[5], state[6], vapor_flow))
    # Extensive native outputs: [n_i (liquid), f_CO2, f_water, rho, H] (see EnginePhase).
    true_amounts, rho_l, rho_v = liquid_values[:n], liquid_values[li["molar-density"]], vapor_values[vi["molar-density"]]
    true_x = true_amounts / ca.sum1(true_amounts)
    # Reaction changes true mole count, but not mass or conserved components.
    volume_l = ca.sum1(true_amounts) / rho_l
    volume_v = total_v / rho_v
    mass_density_l = rho_l * ca.dot(true_x, ca.DM(liquid.molar_masses))
    if liquid_density_source == "correlation":
        _, mass_density_l, _ = density_expression(state[4], [apparent_x[i] for i in lp], state[6])
        volume_l = ca.dot(liquid_flow, ca.DM([liquid.molar_masses[liquid.component_ids.index(s)] for s in liquid.feed_ids])) / mass_density_l
    mass_density_v = rho_v * ca.dot(vapor_y, ca.DM(vapor.molar_masses))
    ul, uv = volume_l / area_m2, volume_v / area_m2
    if transport is not None:
        raw_holdup, area_per_length, gradient = transport.hydraulics(
            state, liquid_flow, vapor_flow, volume_l, volume_v,
            mass_density_l, mass_density_v, area_m2, packing)
    elif prescribed_closures is not None:
        area_per_length = prescribed_closures['area_per_length']['value']
        raw_holdup = prescribed_closures['holdup']['value']
        gradient = prescribed_closures['pressure_gradient']['value']
    else:
        apparent_mass = liquid_flow * ca.DM([liquid.molar_masses[liquid.component_ids.index(s)] for s in liquid.feed_ids])
        mass_fraction = apparent_mass / ca.sum1(apparent_mass)
        mul, _ = viscosity(state[4], apparent_x[lp], mass_fraction[lf[roles["amines"][0]]], mass_fraction[lf[roles["water"]]])
        mul = liquid_viscosity_multiplier * mul
        muv, _ = vapor_viscosity(state[5], vapor_y[vp], mass_fraction[lf[roles["amines"][0]]], mass_fraction[lf[roles["water"]]])
        sigma = surface_tension(state[4], apparent_x[lp], mass_fraction[lf[roles["amines"][0]]], mass_fraction[lf[roles["water"]]])
        _, area_per_length = interfacial_area_expression(mass_density_l, sigma, ul, area_m2, packing)
        raw_holdup, _ = holdup_expression(ul, mul, mass_density_l, packing)
        gradient_law = _high_re_pressure_drop if smooth_high_re_pressure_drop else pressure_drop_expression
        gradient = 0. if isobaric else gradient_law(
            state[7], mass_density_l, mass_density_v, mul, muv, area_m2, ul, uv, packing)
    if isobaric:
        gradient = 0.
    conserved = ca.vertcat(state[:4], liquid_values[-1], vapor_values[-1], state[6])
    exchange = transfer * area_per_length
    sources = -ca.vertcat(exchange[0], exchange[1], exchange[0], exchange[1], exchange[2], exchange[2], gradient)
    if wall is not None:
        coefficient, diameter, ambient = wall
        sources[4] += coefficient * np.pi * diameter * (state[4] - ambient)
    balance = ca.Function("column_balances", [state, transfer, *inlet_args], [conserved, sources,
        state[7] - raw_holdup, liquid_values, vapor_values,
        ca.vertcat(volume_l, volume_v, mass_density_l, mass_density_v, raw_holdup, area_per_length, gradient)],
        ["state", "transfer"] + (["inlet"] if inlet_args else []), ["conserved", "sources", "holdup_residual", "liquid", "vapor", "hydraulics"])
    # CasADi graphs do not own Python Callback lifetimes.
    balance._thermodynamic_callbacks = (liquid, vapor)
    if transport is None and prescribed_closures is None:
        flood = flooding_fraction_expression(volume_l * mass_density_l, volume_v * mass_density_v,
                                             mass_density_l, mass_density_v, mul, area_m2, packing)
        reynolds = ul * mass_density_l / (packing[0] * mul)
        balance.hydraulic_observables = ca.Function(
            "column_hydraulics", [state, *inlet_args], [flood, reynolds, ul, volume_l, volume_v,
                                                       mass_density_l, mass_density_v],
            ["state"] + (["inlet"] if inlet_args else []),
            ["flooding_fraction", "reynolds_l", "velocity_l_m_s", "volume_l_m3_s", "volume_v_m3_s",
             "density_l_kg_m3", "density_v_kg_m3"],
        )

    bottom, top = ca.MX.sym("bottom", 8), ca.MX.sym("top", 8)
    residual = ca.vertcat(top[0] - fl[lf[roles["co2"]]], top[1] - fl[lf[roles["water"]]], bottom[2] - fv[vf[roles["co2"]]], bottom[3] - fv[vf[roles["water"]]],
                         top[4] - liquid_temperature_k, bottom[5] - vapor_temperature_k, bottom[6] - bottom_pressure_pa)
    boundary = ca.Function("column_inlets", [bottom, top, *inlet_args], [residual])
    return balance, boundary


def build_coupled_column_functions(
    liquid, vapor, *, species_diffusivities, quadrature_points=9,
    co2_model="reactive_film", film_thickness_multiplier=1., inlet=None,
    henry_basis=None, finite_rate_multiplier=1., mea_diffusivity_anchors=False,
    liquid_viscosity_multiplier=1., liquid_co2_diffusivity_multiplier=1.,
    liquid_co2_transfer_multiplier=1., species_film_options=None, liquid_heat_resistance=0.,
    interface_film_temperature=False, conductivity_law=None, **column_inputs,
):
    """Twelve-state native node, inlet residuals and physical diagnostics.

    State is the eight bulk variables above, j_CO2, j_water, total energy flux,
    and signed interface log-loading. Seven conservative balances and five
    algebraic equations include raw holdup and all four interface equations.
    Trapezoidal quadrature integrates from zero to the signed interface loading.

    species_diffusivities(T) supplies one positive estimate per declared species [m²/s] in
    native liquid species order; no missing ionic mobilities are fabricated.
    Pair diffusivities use the existing harmonic-mean closure. Film thickness
    is D_CO2/k_L using the existing bulk correlation on the apparent basis.
    Water retains its separate gas-film law. Transfer enthalpies are the vapor
    partial total enthalpies at bulk Tv/P/y, as in the retained energy closure.

    co2_model="enhancement_reference" replaces only the liquid CO2 relation
    with E*k_L*(c_interface-c_bulk), using native molecular concentrations
    and the same nonlinear interface fugacity. It retains the declared
    reference kinetics, common-property diffusivities
    and E bounds. Its conductance diagnostic is empty; integral is thickness
    times reference flux, and an enhancement_factor output is appended.
    A positive liquid_heat_resistance opts into two-sided interfacial energy
    transfer using the Higbie analogy. One gives the physical estimate. Both
    surface fugacities use the interface temperature. Liquid film transport and
    kinetics use bulk T unless interface_film_temperature is enabled.
    The positive thickness multiplier applies only to reactive_film; species
    diffusivity changes do not alter the independently defined thickness.
    The finite-rate transport study scales viscosity in both hydraulics and
    transport, molecular CO2 diffusivity before film assembly, and k_L after
    its correlation. The dependent film quantities use those scaled values.

    A1 suffices for evaluation. Exact node derivatives also require native
    second equilibrium AND caloric actions. This builder does not imply their
    availability, physical acceptance, or default-solver adoption. Runtime
    assertions reject nonpositive diffusivities, Cp and quadrature conductance,
    and holdup outside the strict void interval. EOS failures propagate.
    Retain node or diagnostics for callback ownership.
    """
    if isinstance(quadrature_points, bool) or int(quadrature_points) != quadrature_points or quadrature_points < 2:
        raise ValueError("Film quadrature requires an integer point count >= 2")
    finite_rate = co2_model == "finite_rate_film"
    resolved_film = co2_model == "species_film"
    if not np.isfinite(liquid_heat_resistance) or liquid_heat_resistance < 0:
        raise ValueError("Liquid heat resistance must be finite and nonnegative")
    if liquid_heat_resistance and (not (finite_rate or resolved_film)
                                   or tuple(liquid.roles["amines"]) != ("monoethanolamine",)):
        raise ValueError("Finite liquid heat resistance requires the native aqueous MEA film")
    if interface_film_temperature and not (resolved_film and liquid_heat_resistance):
        raise ValueError("Interface film properties require species film and finite heat resistance")
    if resolved_film and "methyldiethanolamine" in liquid.roles["amines"]:
        if column_inputs.get("transport") is None or not (species_film_options or {}).get("transport_factory"):
            raise ValueError("MDEA species film requires explicit column and film transport")
    if co2_model not in ("reactive_film", "enhancement_reference", "finite_rate_film", "species_film"):
        raise ValueError(f"Unsupported CO2 model: {co2_model}")
    if finite_rate and henry_basis not in ("n2o_analogy", "epcsaft_free_co2"):
        raise ValueError("Finite-rate film requires a declared Henry basis")
    if not np.isfinite(film_thickness_multiplier) or film_thickness_multiplier <= 0.:
        raise ValueError("Film thickness multiplier must be finite positive")
    if co2_model != "reactive_film" and film_thickness_multiplier != 1.:
        raise ValueError("Film thickness perturbations apply only to reactive_film")
    multipliers = (liquid_viscosity_multiplier, liquid_co2_diffusivity_multiplier, liquid_co2_transfer_multiplier)
    if any(not np.isfinite(value) or value <= 0. for value in multipliers):
        raise ValueError("Liquid transport multipliers must be finite and positive")
    if not finite_rate and multipliers != (1., 1., 1.):
        raise ValueError("Liquid transport multipliers require the finite-rate film")
    balance, bulk_boundary = build_column_balance_functions(
        liquid, vapor, inlet=inlet, liquid_viscosity_multiplier=liquid_viscosity_multiplier, **column_inputs,
    )
    liquid_state = getattr(liquid, "state_values", liquid)
    loading_path = (build_loading_path_function(liquid, state_only=True)
                    if not resolved_film and co2_model != "enhancement_reference" else None)
    roles = liquid.roles
    lf, vf = liquid.feed_index, vapor.feed_index
    lp = [lf[s] for s in (roles["co2"], *roles["amines"], roles["water"])]
    vp = [vf[s] for s in (roles["co2"], roles["water"], *(s for s in roles["inert_gases"] if s in vf))]
    n, li, vi = len(liquid.component_ids), liquid.output_index, vapor.output_index
    vapor_caloric = build_caloric_flow_function(vapor, partial_enthalpy_indices=tuple(vp[:2]))
    count = 12
    if resolved_film:
        solutes = n - 1
        instantaneous = len(liquid.film_phase.instantaneous) if hasattr(liquid, "film_phase") else 3
        if species_film_options.get("equilibrium", False):
            instantaneous += 1 if "methyldiethanolamine" in liquid.roles["amines"] else 2
        count = 11 + solutes + (solutes + instantaneous) * species_film_options["cells"]
    state, z = ca.MX.sym("coupled", count), ca.MX.sym("z")
    fl, fv = column_inputs["liquid_feed_mol_s"], column_inputs["vapor_feed_mol_s"]
    inlet_args = [] if inlet is None else [inlet]
    packing, area = column_inputs["packing"], column_inputs["area_m2"]
    if inlet is not None:
        fl, fv = inlet[:len(fl)], inlet[len(fl):len(fl) + len(fv)]
        if column_inputs.get("area_from_inlet"):
            area = inlet[-1]
    liquid_flow = liquid.flow(state[0], state[1], fl)
    vapor_flow = vapor.flow(state[2], state[3], fv)
    liquid_inputs = ca.vertcat(state[4], state[6], liquid_flow)
    bounded_bulk = state[:8].attachAssert(ca.logic_and(state[7] > 0., state[7] < packing[1]),
                                         "Column holdup must satisfy 0 < h_L < epsilon")
    conserved, sources, holdup, l, v, hydraulics = balance(bounded_bulk, state[8:11], *inlet_args)
    x, y = liquid_flow / ca.sum1(liquid_flow), vapor_flow / ca.sum1(vapor_flow)
    prescribed = column_inputs.get('prescribed_closures')
    transport = column_inputs.get("transport")
    if transport is not None:
        if not resolved_film:
            raise ValueError("Explicit column transport requires a species film")
        _, cp, partial_h = vapor_caloric(ca.vertcat(state[5], state[6], vapor_flow))
        cp = cp.attachAssert(cp > 0., "Native vapor Cp must be positive for heat transfer")
        dl, kl, kg, heat = transport.transfer(state, liquid_flow, vapor_flow, hydraulics, area, packing,
                                             cp, v[vi["molar-density"]])
        thickness = dl / kl
    elif prescribed is not None:
        if co2_model != 'reactive_film':
            raise ValueError('Mathematical closures require equilibrium-manifold film')
        dl = ca.MX(prescribed['bulk_diffusivity']['value'])
        kl = prescribed['liquid_transfer']['value']
        kg = ca.DM.ones(2)*prescribed['gas_transfer']['value']
        thickness = film_thickness_multiplier*dl/kl
        _, cp, partial_h = vapor_caloric(ca.vertcat(state[5], state[6], vapor_flow))
        cp = cp.attachAssert(cp > 0., 'Mathematical vapor Cp must be positive')
        heat = prescribed['heat_transfer']['value']
    else:
        mass = liquid_flow * ca.DM([liquid.molar_masses[liquid.component_ids.index(s)] for s in liquid.feed_ids])
        w = mass / ca.sum1(mass)
        mul, _ = viscosity(state[4], x[lp], w[lp[1]], w[lp[2]])
        mul = liquid_viscosity_multiplier * mul
        muv, species_viscosities = vapor_viscosity(state[5], y[vp], w[lp[1]], w[lp[2]])
        # Apparent concentration = apparent flow / actual reactive liquid volume.
        dl, dl_mea, dl_ion = diffusivity(state[4], x[lp], state[6], mul, ca.sum1(liquid_flow) / hydraulics[0])
        dl = liquid_co2_diffusivity_multiplier * dl
        dl = dl.attachAssert(dl > 0., "Bulk liquid CO2 diffusivity must be positive")
        dv = vapor_diffusivity(state[5], y[vp], state[6], mul, l[li["molar-density"]])
        kl = liquid_mass_transfer_expression(dl, mul, hydraulics[2], hydraulics[0] / area, packing)
        kl = liquid_co2_transfer_multiplier * kl
        kg = ca.vertcat(*[gas_mass_transfer_expression(
            d, muv, hydraulics[3], hydraulics[1] / area, packing[1] - state[7], state[5], packing,
        ) for d in dv[:2]])
        thickness = film_thickness_multiplier * dl / kl
        _, cp, partial_h = vapor_caloric(ca.vertcat(state[5], state[6], vapor_flow))
        cp = cp.attachAssert(cp > 0., "Native vapor Cp must be positive for heat transfer")
        heat = heat_transfer_expression(state[6], kg[0],
            vapor_conductivity(state[5], y[vp], species_viscosities), cp, v[vi["molar-density"]], dv[0])
    ti, thermal_fields, thermal_owners = state[4], {}, ()
    water_fugacity = l[li[f"fugacity:{roles['water']}"]]
    if liquid_heat_resistance:
        from ..Transport.Liquid_Heat import higbie_interface, loaded_mea_conductivity

        ti, hl, k, partial_l, owner = higbie_interface(
            liquid, liquid_inputs, hydraulics[0], mass, lp, dl, kl, state,
            liquid_heat_resistance, conductivity_law or loaded_mea_conductivity)
        water_fugacity = liquid_state(ca.vertcat(ti, state[6], liquid_flow))[li[f"fugacity:{roles['water']}"]]
        latent = state[8:10] * (partial_h[:2] - partial_l)
        thermal_fields = dict(interface_temperature_k=ti, liquid_h_w_m2_k=hl, conductivity_w_m_k=k,
                              gas_sensible_w_m2=heat*(state[5]-ti), co2_latent_w_m2=latent[0],
                              water_latent_w_m2=latent[1], area_per_length_m=hydraulics[5],
                              partial_liquid_enthalpies=partial_l)
        thermal_owners = (owner,)
    conductances, film_values, film_names = [], [], []
    if resolved_film:
        species_outputs, interface_fugacity, thickness, seed, seed_s, species_owners = _species_film_node(
            species_film_options, liquid, state, z, liquid_inputs, liquid_flow, l, kg[0],
            v[vi[f"fugacity:{roles['co2']}"]], kl, ti if liquid_heat_resistance else None, interface_film_temperature,
        )
        loading_thickness = thickness
        phase = species_owners[0]
        co2_slot = phase.solutes.index(getattr(phase, "co2", 0))
        integral = thickness * species_outputs[1][co2_slot, 0]
    elif loading_path is not None:
        species_d = species_diffusivities(state[4])
        if finite_rate:
            # The common-property correlations supply no liquid water coefficient.
            neutral_d = {roles["co2"]: dl, roles["amines"][0]: dl_mea,
                         roles["water"]: species_d[liquid.component_ids.index(roles["water"])]}
            # Jerng and Gallant (2022), Fig. 7A: loaded MEA/MEAH+ and carbamate DOSY.
            anchors = {"monoethanolamine": 8.4e-10, "protonated-monoethanolamine": 8.4e-10,
                       "carbamate-anion": 6.8e-10} if mea_diffusivity_anchors else {}
            species_d = ca.vertcat(*(anchors.get(name, dl_ion if charge else neutral_d[name])
                for name, charge in zip(liquid.component_ids, liquid.charges, strict=True)))
        integral, conductances, at_loading, tangent = equilibrium_manifold_conductance_integral(
            loading_path, liquid_inputs, state[11], species_d,
            liquid.components["co2"], liquid.film_constraints, li["molar-density"], quadrature_points, bulk_state=l)
    else:
        at_loading = liquid_state(ca.vertcat(
            *[liquid_inputs[j] * ca.exp(state[11]) if j == liquid.co2_input else liquid_inputs[j]
              for j in range(liquid_inputs.numel())]))
        bulk_concentrations = l[li["molar-density"]] * l[:n] / ca.sum1(l[:n])
        interface_co2_concentration = at_loading[li["molar-density"]] * at_loading[liquid.component_ids.index(roles["co2"]) ] / ca.sum1(at_loading[:n])
        enhancement = enhancement_reference_expression(state[4], bulk_concentrations, kl, ca.vertcat(dl, dl_mea, dl_ion))
        integral = thickness * enhancement * kl * (interface_co2_concentration - bulk_concentrations[0])
        film_values, film_names = [enhancement], ["enhancement_factor"]
    co2_fugacity = li[f"fugacity:{roles['co2']}"]
    if not resolved_film:
        interface_fugacity, loading_thickness = at_loading[co2_fugacity], thickness
    if finite_rate:
        co2_index = liquid.component_ids.index(roles["co2"])
        bulk_free_co2 = l[li["molar-density"]] * l[co2_index] / ca.sum1(l[:n])
        henry = henrys_law(state[4], x[lp]) if henry_basis == "n2o_analogy" else l[co2_fugacity] / bulk_free_co2
        true_concentrations = at_loading[li["molar-density"]] * at_loading[:n] / ca.sum1(at_loading[:n])
        concentrations = dict(zip(liquid.component_ids, ca.vertsplit(true_concentrations), strict=True))
        rate = finite_rate_multiplier * concentrations[roles["amines"][0]] * amine_rate_coefficient(
            state[4], concentrations, LUO_MEA_KINETICS, ca.exp)
        ha, theta, remainder = finite_rate_film_fractions(
            thickness, dl, rate, conductances[-1], interface_fugacity * tangent[co2_index] / henry)
        kinetic_resistance = theta * henry / kl
        manifold_resistance = ca.if_else(state[8] != 0., (interface_fugacity - l[co2_fugacity]) / state[8], np.nan)
        film_values = [ha, theta, 1. / kg[0], kinetic_resistance, manifold_resistance, remainder]
        film_names = ["hatta", "theta", "gas_resistance", "kinetic_resistance", "manifold_resistance", "one_minus_theta"]
        loading_thickness = thickness * remainder
        if liquid_heat_resistance:
            surface_feed = liquid.flow(state[0] * ca.exp(state[11]), state[1], fl)
            interface_fugacity = liquid_state(ca.vertcat(ti, state[6], surface_feed))[co2_fugacity]
        interface_fugacity += kinetic_resistance * state[8]
    interface = interface_balance_residuals(state[8:11], liquid_conductance_integral=integral,
        film_thickness_m=loading_thickness, vapor_fugacities_pa=v[[vi[f"fugacity:{roles[r]}"] for r in ("co2", "water")]],
        interface_co2_fugacity_pa=interface_fugacity, liquid_water_fugacity_pa=water_fugacity,
        gas_coefficients_mol_m2_s_pa=kg, heat_coefficient_w_m2_k=heat,
        vapor_temperature_k=state[5], liquid_temperature_k=ti, transfer_enthalpies_j_mol=partial_h[:2])
    if resolved_film:
        film_residual = ca.vertcat((state[8] - species_outputs[1][co2_slot, 0]) / species_outputs[-1][co2_slot], species_outputs[0])
        interface = ca.vertcat(film_residual[0], interface[1:], film_residual[1:])
    node = ca.Function("coupled_column", [z, state, *inlet_args], [conserved, sources, ca.vertcat(holdup, interface)])
    position_args = [z] if resolved_film else []
    diagnostics = ca.Function("coupled_column_diagnostics", [*position_args, state, *inlet_args],
        [ca.vertcat(*conductances), integral, thickness, kg, heat, cp, partial_h, interface_fugacity] + film_values,
        (["z"] if resolved_film else []) + ["state"] + (["inlet"] if inlet_args else []), ["conductances", "integral", "thickness", "gas_coefficients", "heat_coefficient",
                    "vapor_cp", "vapor_partial_enthalpies", "interface_fugacity"]
        + film_names)
    if thermal_fields:
        diagnostics.liquid_heat = ca.Function("liquid_heat_fields", [state], list(thermal_fields.values()),
                                             ["state"], list(thermal_fields))
    for function in (node, diagnostics):
        function._thermodynamic_callbacks = (balance, loading_path, vapor_caloric, liquid, vapor) + thermal_owners
    if resolved_film:
        diagnostics.species_film = ca.Function("column_species_film", [z, state], species_outputs)
        diagnostics.species_seed = seed
        diagnostics.species_seed_s = seed_s
        diagnostics.species_phase = species_owners[0]
        diagnostics.species_faces = species_owners[1].axial_faces
        node._thermodynamic_callbacks += species_owners
        diagnostics._thermodynamic_callbacks += species_owners
    bottom, top = ca.MX.sym("bottom", count), ca.MX.sym("top", count)
    boundary = ca.Function("coupled_inlets", [bottom, top, *inlet_args], [bulk_boundary(bottom[:8], top[:8], *inlet_args)])
    return node, boundary, diagnostics


def _species_film_node(options, liquid, state, z, liquid_inputs, feed, bulk, kg, gas_fugacity, kl, ti=None, interface_film_temperature=False):
    from ..Thermodynamics.film_phase import FilmPhase
    from ..Transport.Species_Film import FINITE, INSTANTANEOUS, FilmTransport, film_faces, species_film

    cells, multiplier = options["cells"], options["multiplier"]
    # Keep one axial sweep of cell centers, the interface, and the bulk.
    surface_points = int(ti is not None and not interface_film_temperature)
    phase = getattr(liquid, "film_phase", None) or FilmPhase(liquid, pressure_state_capacity=len(options["grid"]) * (cells + 2 + surface_points))
    solutes = len(phase.solutes)
    instantaneous = getattr(phase, "instantaneous", INSTANTANEOUS)
    source_start = 11 + solutes * (cells + 1)
    transport = (options["transport_factory"](phase) if "transport_factory" in options
                 else FilmTransport(options["inputs"], phase))
    amounts = bulk[:len(liquid.component_ids)]
    concentrations = bulk[liquid.output_index["molar-density"]] * amounts / ca.sum1(amounts)
    c_solutes = concentrations[phase.solutes]
    log_ratios = ca.log(amounts[phase.solutes] / amounts[phase.water])
    diffusion, thickness, forward, hatta = transport.coefficients(
        state[4], feed, concentrations, kl, sensitivity_power=options["mobility_power"],
        gondal_enabled=options.get("gondal_enabled", True),
    )
    hatta *= np.sqrt(multiplier)
    reference = ca.Function("film_reference", [state], [log_ratios, hatta, liquid_inputs,
                            gas_fugacity - state[8] / kg, diffusion * c_solutes / thickness])
    seed_started = perf_counter()
    seed = np.zeros((state.numel(), len(options["grid"])))
    seed[:11] = options["reduced"][:11]
    meshes = []
    liquid_state = getattr(liquid, "state_values", liquid)
    for i, u in enumerate(seed.T):
        ratios, ha, inputs, surface_f, _ = reference(u)
        faces = film_faces(cells, float(ha))
        meshes.append(faces)
        points = np.r_[0., (faces[1:] + faces[:-1]) / 2]
        # Seed on the electroneutral loading path of the matched reduced film.
        # Add its gas-side free CO₂ fugacity excess over the short kinetic layer.
        path = np.asarray(inputs).ravel()
        bulk_co2_flow = path[liquid.co2_input]
        knots = np.array([0., .5, 1.])
        x_path = []
        for fraction in knots:
            path[liquid.co2_input] = bulk_co2_flow * np.exp(options["reduced"][11, i] * fraction)
            if hasattr(liquid, "film_phase"):
                amounts = liquid.solve(tuple(path))
                x_path.append(amounts / sum(amounts))
            else:
                _, solution = liquid.solve(tuple(path))
                x_path.append(np.asarray(solution.phase_mole_fractions(0)))
        interface_f = float(liquid_state(path)[liquid.output_index["fugacity:carbon-dioxide"]])
        x = np.array([np.interp(1 - points, knots, row) for row in np.array(x_path).T])
        guesses = np.log(x[phase.solutes] / x[phase.water])
        guesses[phase.solutes.index(getattr(phase, "co2", 0))] += np.log(float(surface_f) / interface_f) * np.exp(-float(ha) * points)
        seed[11:source_start, i] = (guesses - np.asarray(ratios)).ravel(order="F")

    seed_s = perf_counter() - seed_started
    positions = ca.interpolant("film_faces_on_reference_grid", "linear", [options["grid"]], np.ravel(meshes))(z).T
    film_t = state[4]
    if interface_film_temperature:
        # Re-equilibrate the apparent bulk feed at the uniform film temperature.
        # The frozen film mesh above is always built from the same reduced seed.
        at_temperature = ca.Function("film_transport_at_temperature", [state],
                                     [log_ratios, diffusion, thickness, c_solutes, forward])
        film_state = ca.vertcat(state[:4], ti, state[5:])
        log_ratios, diffusion, thickness, c_solutes, forward = at_temperature(film_state)
        film_t = ti
    separate_surface_t = ti is not None and not interface_film_temperature
    equilibrium = options.get("equilibrium", False)
    film = species_film(phase, cells, equilibrium=equilibrium, separate_surface_temperature=separate_surface_t)
    log_compositions = ca.reshape(state[11:source_start], solutes, -1) + ca.repmat(log_ratios, 1, cells + 1)
    rates = ca.reshape(state[source_start:], film.size1_in("instantaneous_sources"), cells)
    # Measure affinities relative to the equilibrated bulk. Its exact
    # equilibrium constants cancel the base composition at the same T and P.
    args = [log_compositions, rates, log_ratios, ca.vertcat(film_t, state[6]), diffusion, thickness, c_solutes,
            ca.DM.zeros(len(phase.stoichiometry)), multiplier * forward, state[9], positions]
    if separate_surface_t:
        args.append(ti)
    outputs = film(*args)
    flux_scale = diffusion * c_solutes / thickness
    # Project the initial per-cell transport defects onto instantaneous
    # stoichiometry in the same scaled rows used by the film.
    source_fit = ca.Function("film_source_fit", [z, state], [outputs[4], flux_scale])
    stoichiometry = phase.stoichiometry[instantaneous][:, phase.solutes].T
    if equilibrium:
        independent = [0] if hasattr(phase, "forward_partners") else [0, 2]
        finite_nu = np.asarray(getattr(phase, "finite_projection", FINITE))[independent] @ phase.stoichiometry
        stoichiometry = np.column_stack([stoichiometry, finite_nu[:, phase.solutes].T])
    seed_started = perf_counter()
    for i, u in enumerate(seed.T if instantaneous else []):
        residual, scale = source_fit(options["grid"][i], u)
        scale = np.asarray(scale)
        action = -stoichiometry * (scale.max() / scale)
        correction = np.linalg.lstsq(action, -np.asarray(residual) / np.diff(meshes[i]), rcond=None)[0]
        seed[source_start:, i] = correction.ravel(order="F")
    seed_s += perf_counter() - seed_started
    film.axial_faces = np.array(meshes)
    return [*outputs, flux_scale], outputs[2], thickness, seed, seed_s, (phase, film)
