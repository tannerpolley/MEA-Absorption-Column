import numpy as np
import time

from ..config.column import ENRTL_PRESETS
from ..config.Constants import MWs_l, MWs_v
from ..Properties.Thermophysical_Properties import (density, surface_tension, heat_capacity,
                                                      thermal_conductivity, henrys_law, enthalpy, vapor_pressure,
                                                      WATER_VAPORIZATION_ENTHALPY)
from ..Properties.Transport_Properties import viscosity, diffusivity
from ..Thermodynamics.Fugacity import fugacity
from ..Thermodynamics.Chemical_Equilibrium import chemical_equilibrium_with_model, record_coupled_result
from ..Thermodynamics.reactive_bundle import (MODEL as REACTIVE_MODEL, reactive_liquid,
                                              neutral_vapor_state, bulk_vapor_state, wet_co2_fugacity, BULK_VAPOR)
from ..Thermodynamics.thermo_models import neutral_vapor_composition
from ..Transport.Hydraulic_Variables_Correlations import velocity, holdup, interfacial_area, flooding_fraction
from ..Transport.Transfer_Coefficients import mass_transfer_coeff, heat_transfer_coeff
from ..Transport.Pressure_Drop import pressure_drop
from ..Transport.Enhancement_Factor import enhancement_factor
from ..Transport.Flux import molar_flux, enthalpy_flux
from ..misc.Get_Temperature_Enthalpy import get_liquid_temperature, get_vapor_temperature
from ..misc.special_functions import f_dHl_dT
from .robust_core import record_domain_guard


def abs_column(zi, Y_scaled, parameters, run_type='simulating', column_names=False, jacobian=None):
    # region - Unpack System Parameters
    if len(parameters) == 6:
        scales, eq_scales, const_flow, H, A, packing = parameters
        model_options = {}
    else:
        scales, eq_scales, const_flow, H, A, packing, model_options = parameters
    thermo_model = model_options.get('thermo_model', 'ideal_henry')
    solver_diagnostics = model_options.get('solver_diagnostics')
    guard_invalid_states = model_options.get('guard_invalid_states', True)
    mass_transfer_factor = float(model_options.get('mass_transfer_factor', 1.0))
    heat_transfer_factor = float(model_options.get('heat_transfer_factor', 1.0))
    thermal_state_mode = model_options.get('thermal_state_mode', 'enthalpy')
    co2_flux_mode = model_options.get('co2_flux_mode', 'bidirectional')
    eta_psi = float(model_options.get('eta_psi', 1.0))
    epcsaft_fugacity_blend = float(model_options.get('epcsaft_fugacity_blend', 1.0))
    chemical_equilibrium_model = model_options.get('chemical_equilibrium_model', 'legacy')
    co2_mass_transfer_model = model_options.get('co2_mass_transfer_model', 'enhancement_factor')
    enrtl = thermo_model in ENRTL_PRESETS
    reactive = enrtl or thermo_model == REACTIVE_MODEL
    if ((reactive or chemical_equilibrium_model in (*ENRTL_PRESETS, REACTIVE_MODEL))
            and chemical_equilibrium_model != thermo_model):
        raise ValueError("Coupled liquid chemistry and fugacity must be selected together")
    engine_density = reactive and model_options.get('liquid_density_source') == 'epcsaft'
    engine_energy = reactive and model_options.get('energy_model') == 'epcsaft'
    fit_a_loading_heat = not enrtl and model_options.get('energy_model') == 'van_t_hoff'
    engine_water = reactive and model_options.get('water_transfer_source') == 'epcsaft'
    if engine_energy and thermal_state_mode != 'temperature':
        raise ValueError("ePC-SAFT phase enthalpies require temperature states")
    gas_velocity_area_exponent = float(model_options.get('gas_velocity_area_exponent', 0.0) or 0.0)
    gas_velocity_area_reference_m_s = model_options.get('gas_velocity_area_reference_m_s')
    gas_velocity_area_bounds = model_options.get('gas_velocity_area_bounds', (0.1, 3.0))
    Fl_MEA, Fv_N2, Fv_O2 = const_flow
    # endregion

    # region - Define System Variables
    Y = np.array(Y_scaled) * np.array(scales)

    Fl_CO2, Fl_H2O, Fv_CO2, Fv_H2O, Hlf, Hvf, P = Y

    Fl_T = Fl_CO2 + Fl_MEA + Fl_H2O
    Fv_T = Fv_CO2 + Fv_H2O + Fv_N2 + Fv_O2

    Fl = [Fl_CO2, Fl_MEA, Fl_H2O]
    Fv = [Fv_CO2, Fv_H2O, Fv_N2, Fv_O2]

    x = [Fl[i] / Fl_T for i in range(len(Fl))]
    y = [Fv[i] / Fv_T for i in range(len(Fv))]

    if thermal_state_mode == 'temperature':
        Tl = float(Hlf)
        Tv = float(Hvf)
    else:
        Hl = Hlf / Fl_T
        Hv = Hvf / Fv_T
        Tl = get_liquid_temperature(x, Hl)
        Tv = get_vapor_temperature(y, Hv)
    temperature_bounds = model_options.get('temperature_bounds_K', (250.0, 500.0))
    if guard_invalid_states and not _temperatures_in_bounds(Tl, Tv, temperature_bounds):
        record_domain_guard(
            solver_diagnostics,
            "thermal_state",
            f"temperature outside bounds {temperature_bounds}: Tl={Tl!r}, Tv={Tv!r}",
        )
        raise ValueError("thermal_state: temperature outside absorber correlation bounds")

    w = [MWs_l[i] * x[i] / sum([MWs_l[j] * x[j] for j in range(len(Fl))]) for i in range(len(Fl))]

    alpha = x[0] / x[1]
    w_MEA = w[1]
    w_H2O = w[2]
    # endregion

    # region -- Chemical Equilibrium
    native_state = None
    wet_vapor = None
    channels = model_options.get('enrtl_channels', 'both')
    if reactive:
        liquid = model_options.get('reactive_liquid')
        if liquid is None:
            if enrtl:
                raise ValueError('eNRTL requires its selected liquid evaluator')
            liquid = reactive_liquid()
    if enrtl:
        enrtl_state = liquid.solve(Tl, tuple(Fl))
    if reactive and (not enrtl or channels != 'both'):
        engine = model_options['attribution_liquid'] if enrtl else liquid
        started = time.perf_counter()
        native_state = engine.solve(Tl, P, Fl, state_input_derivatives=jacobian is not None or
                                   model_options.get('co2_vapor_basis') != 'wet_pcsaft', caloric=engine_energy or fit_a_loading_heat,
                                   water=engine_water, caloric_jacobian=engine_energy and jacobian is not None)
        if engine_density or engine_energy or engine_water:
            wet_vapor = bulk_vapor_state(Tv, float(P), tuple(Fv), liquid.dataset, engine_energy,
                                        model_options.get('bulk_vapor_parameters', BULK_VAPOR))
        record_coupled_result(solver_diagnostics, native_state, time.perf_counter()-started)
        x_true = native_state['composition']
        Cl_true = x_true * native_state['density_mol_m3']
        if solver_diagnostics is not None:
            solver_diagnostics['reactive_evaluations'] = dict(engine.stats)

    # region - Properties

    # region -- Thermophysical Properties

    # region --- Henry's Law
    H_CO2_mix = henrys_law(Tl, x)
    # endregion

    # region --- Density
    if engine_density:
        V_l = sum(native_state['amounts_mol']) / native_state['density_mol_m3']
        rho_mol_l = 1. / V_l
        rho_mass_l = rho_mol_l * sum(x[i]*MWs_l[i] for i in range(3))
        volume = [V_l, np.nan, np.nan, np.nan]
        rho_mol_v = wet_vapor['density']
        rho_mass_v = rho_mol_v * sum(y[i]*MWs_v[i] for i in range(4))
    else:
        rho_mol_l, rho_mass_l, volume = density(Tl, x, P, phase='liquid')
        rho_mol_v, rho_mass_v = density(Tv, y, P, phase='vapor')
    # endregion

    if enrtl and channels != 'fugacity':
        x_true, Cl_true = liquid.species_properties(enrtl_state, rho_mol_l)

    # region --- Surface Tension
    sigma = surface_tension(Tl, x, w_MEA, w_H2O)
    # endregion

    if engine_energy:
        dHl_dT, Hl_CO2, Hl_H2O = native_state['enthalpy_partials']
        vapor_capacity, Hv_CO2, Hv_H2O = wet_vapor['enthalpy_partials']
        Cpv_T = vapor_capacity/Fv_T
        Hl_T, Hlf = native_state['enthalpy'], native_state['enthalpy']*Fl_T
        Hvf = wet_vapor['enthalpy']
        Hv_T = Hvf/Fv_T
        Cpl, Cpv = [np.nan]*3, [np.nan]*4
        Hl_MEA = Hv_N2 = Hv_O2 = np.nan
    else:
        Cpl, Cpl_T = heat_capacity(Tl, x, phase='liquid')
        Cpv, Cpv_T = heat_capacity(Tv, y, phase='vapor')
        Hl, Hl_T = enthalpy(Tl, x, phase='liquid', water_vaporization_enthalpy=model_options.get(
            'water_vaporization_enthalpy', WATER_VAPORIZATION_ENTHALPY))
        Hl_CO2, Hl_MEA, Hl_H2O = Hl
        Hv, Hv_T = enthalpy(Tv, y, phase='vapor')
        Hv_CO2, Hv_H2O, Hv_N2, Hv_O2 = Hv
        if thermal_state_mode == 'temperature':
            Hlf = Hl_T * Fl_T
            Hvf = Hv_T * Fv_T
        dHl_dT = f_dHl_dT(Tl, x)
        if fit_a_loading_heat:
            Hlf, capacity, Hl_CO2, Hl_H2O = liquid.loading_calorics(Tl, P, Fl, native_state)
            dHl_dT = capacity / Fl_T
            Hl_T = Hlf / Fl_T
        if 'vle_calorics' in model_options:
            Hlf, capacity, Hl_CO2, Hl_H2O = model_options['vle_calorics'].properties(Tl, tuple(Fl), P)
            dHl_dT = capacity / Fl_T
            Hl_T = Hlf / Fl_T

    P_sat_H2O = np.nan if engine_water else vapor_pressure(Tl)

    # endregion

    # endregion

    # region -- Transport Properties

    # region --- Viscosity
    mul_mix, mul_H2O = viscosity(Tl, x, w_MEA, w_H2O, phase='liquid')
    muv_mix, muv = viscosity(Tv, y, w_MEA, w_H2O, phase='vapor')
    # endregion

    # region --- Diffusivity
    Dl_CO2, Dl_MEA, Dl_ion = diffusivity(Tl, x, P, mul_mix, rho_mol_l, phase='liquid')
    Dv_CO2, Dv_H2O, Dv_N2, Dv_O2, Dv_T = diffusivity(Tv, y, P, mul_mix, rho_mol_l, phase='vapor')
    # endregion

    # region --- Thermal Conductivity
    kt_vap = thermal_conductivity(Tv, y, muv)
    # endregion

    # endregion

    # endregion

    # region - Thermodynamics

    if not reactive:
        Cl_true, x_true = chemical_equilibrium_with_model(
            Fl.copy(), Tl, model=chemical_equilibrium_model, P=P, diagnostics=solver_diagnostics)

    Cl = [x[i] * rho_mol_l for i in range(len(x))]
    Cv = [y[i] * rho_mol_v for i in range(len(y))]

    if not reactive:
        Cl_true = [x_true[i] * rho_mol_l for i in range(len(x_true))]

    # endregion

    # region -- Vapor-Liquid Equilibrium

    if reactive:
        if model_options.get('co2_vapor_basis') == 'wet_pcsaft':
            fv_CO2 = wet_co2_fugacity(Tv, P, tuple(y))
        else:
            vapor_x = neutral_vapor_composition(y)
            vapor_fugacity, vapor_derivatives = neutral_vapor_state(
                float(Tv), float(P), tuple(vapor_x), liquid.dataset, liquid.kij_scale)
            fv_CO2 = vapor_fugacity * y[0] / vapor_x[0]
        fl_CO2 = (enrtl_state.fugacity_CO2_Pa if enrtl and channels != 'speciation'
                  else float(native_state['fugacities_pa'][0]))
        if engine_water:
            fl_H2O, fv_H2O = native_state['fugacities_pa'][2], wet_vapor['fugacities'][1]
        else:
            fl_H2O, fv_H2O = float(x_true[2])*P_sat_H2O, y[1]*P
        # Frozen bulk activity coefficient: f_i = H_bulk*C_i, not df/dC.
        # Use free molecular CO2, not total absorbed carbon or the E-only divisor.
        H_CO2_mix = fl_CO2 / Cl_true[0]
        CO2, H2O = [fv_CO2-fl_CO2, H_CO2_mix], [fv_H2O-fl_H2O, P_sat_H2O]
    else:
      fl_CO2, fv_CO2, fl_H2O, fv_H2O, CO2, H2O = fugacity(
        x,
        y,
        x_true,
        Cl_true,
        Tl,
        Tv,
        alpha,
        H_CO2_mix,
        P,
        P_sat_H2O,
        thermo_model=thermo_model,
        epcsaft_fugacity_blend=epcsaft_fugacity_blend,
        diagnostics=solver_diagnostics,
        guard_invalid_states=guard_invalid_states,
    )

    # endregion

    # endregion

    # region - Transport

    # region -- Hydraulic Variables

    # region --- Velocity
    ul, uv = velocity(rho_mol_l, rho_mol_v, A, Fl_T, Fv_T, diagnostics=solver_diagnostics)
    # endregion

    # region --- Interfacial Area
    a_e, a_eA = interfacial_area(rho_mass_l, sigma, ul, A, packing, diagnostics=solver_diagnostics)
    # endregion

    # region --- Holdup
    h_L, h_V = holdup(ul, mul_mix, rho_mass_l, packing, diagnostics=solver_diagnostics)
    # endregion

    # region --- Flooding Fraction
    fl_frac = flooding_fraction(rho_mass_l, rho_mass_v, mul_mix, mul_H2O, Fl_T, Fv_T, uv, packing, diagnostics=solver_diagnostics)
    # endregion

    if gas_velocity_area_exponent != 0.0 and gas_velocity_area_reference_m_s is not None:
        area_factor = _gas_velocity_area_factor(
            uv,
            float(gas_velocity_area_reference_m_s),
            gas_velocity_area_exponent,
            gas_velocity_area_bounds,
        )
        a_e *= area_factor
        a_eA *= area_factor
    else:
        area_factor = 1.0

    # endregion

    # region -- Transfer Coefficients
    # region --- Mass Transfer Coefficients

    kl_CO2, kv_CO2, kv_H2O, kv_T, const = mass_transfer_coeff(
        h_L,
        h_V,
        rho_mass_l,
        rho_mass_v,
        mul_mix,
        muv_mix,
        Dl_CO2,
        Dv_CO2,
        Dv_H2O,
        Dv_T,
        A,
        Tv,
        ul,
        uv,
        packing,
        diagnostics=solver_diagnostics,
    )
    # endregion

    # region --- Heat Transfer Coefficient
    UT = heat_transfer_coeff(P, kv_CO2, kt_vap, Cpv_T, rho_mol_v, Dv_CO2, a_eA, diagnostics=solver_diagnostics)  # J/(s*K*m) or W/(K*m)
    # endregion
    # endregion

    # region -- Pressure Drop

    ΔP_H = pressure_drop(h_L, rho_mass_l, rho_mass_v, mul_mix, muv_mix, A, ul, uv, packing, diagnostics=solver_diagnostics)

    # endregion

    if co2_mass_transfer_model == 'enhancement_factor':
        E, Psi, Psi_H, enhance_factor = enhancement_factor(
            Tl, Cl_true, y[0], P, H_CO2_mix, kl_CO2, kv_CO2,
            Dl_CO2, Dl_MEA, Dl_ion, E_type=model_options.get('enhancement_type', 'explicit'),
            diagnostics=solver_diagnostics, eta_psi=eta_psi,
        )
        Nv_CO2, Nv_H2O, Nl_CO2, Nl_H2O = molar_flux(
            fl_CO2, fv_CO2, fl_H2O, fv_H2O, kv_CO2, kv_H2O, a_eA, Psi_H,
        )
    elif co2_mass_transfer_model == 'reactive_film_linearization':
        Nv_CO2, Nl_CO2 = _reactive_film_linearized_fluxes(
            zi, fv_CO2, a_eA, model_options.get('reactive_film_linearization')
        )
        Nv_H2O = -kv_H2O * a_eA * (fv_H2O - fl_H2O)
        Nl_H2O = -Nv_H2O
        E = Psi = Psi_H = float('nan')
        enhance_factor = (
            float('nan'), Cl_true[1], Dl_CO2, kl_CO2,
            float('nan'), E, Psi_H, Psi, eta_psi,
        )
    else:
        raise ValueError(f"Unknown co2_mass_transfer_model: {co2_mass_transfer_model!r}")
    if co2_flux_mode == 'absorption_only':
        Nv_CO2 = _smooth_absorption_only_vapor_flux(Nv_CO2)
        Nl_CO2 = -Nv_CO2
    Nv_CO2 *= mass_transfer_factor
    Nv_H2O *= mass_transfer_factor
    Nl_CO2 *= mass_transfer_factor
    Nl_H2O *= mass_transfer_factor

    # endregion

    # region --- Enthalpy Flux

    Hv_flux, Hl_flux, qv, ql, Hv_trn, Hl_trn, Hv_CO2_trn, Hv_H2O_trn, Hl_CO2_trn, Hl_H2O_trn = enthalpy_flux(Nl_CO2, Hv_CO2 if engine_energy else Hl_CO2,
        Nl_H2O, Hv_H2O if engine_energy else Hl_H2O, Nv_CO2, Hv_CO2, Nv_H2O, Hv_H2O, UT * heat_transfer_factor, a_eA, Tv, Tl)

    # endregion

    # endregion

    # endregion

    # region - Balance Equations

    # region -- Mass Balance
    dFl_CO2_dz = -Nl_CO2 + 1e-10  # mol/(s*m)
    dFl_H2O_dz = -Nl_H2O + 1e-10  # mol/(s*m)

    dFv_CO2_dz = Nv_CO2 + 1e-10  # mol/(s*m)
    dFv_H2O_dz = Nv_H2O + 1e-10  # mol/(s*m)
    # endregion

    # region -- Energy Balance
    # Positive liquid-flow magnitude travels opposite the axial coordinate.
    dHlf_dz = -Hl_flux
    dHvf_dz = Hv_flux


    dHv_dT = Cpv_T

    # Differentiate sum(F_i*h_i(T)), including each actual flow derivative.
    dTl_dz, dTv_dz = temperature_gradients(
        H, dHlf_dz, dHvf_dz, Hl_CO2, Hl_H2O, Hv_CO2, Hv_H2O,
        dFl_CO2_dz, dFl_H2O_dz, dFv_CO2_dz, dFv_H2O_dz, Fl_T, Fv_T, dHl_dT, dHv_dT)

    # endregion

    # region -- Momentum Balance
    dP_dz = 0  # Pa/m
    # endregion

    # endregion

    # region - Run Output

    if run_type == 'simulating':
        # Combine Differentials and Scale
        if thermal_state_mode == 'temperature':
            diffeqs_scaled = np.array([
                dFl_CO2_dz / scales[0] * H,
                dFl_H2O_dz / scales[1] * H,
                dFv_CO2_dz / scales[2] * H,
                dFv_H2O_dz / scales[3] * H,
                dTl_dz / scales[4],
                dTv_dz / scales[5],
                dP_dz / scales[6] * H,
            ])
        else:
            diffeqs = np.array([dFl_CO2_dz, dFl_H2O_dz, dFv_CO2_dz, dFv_H2O_dz, dHlf_dz, dHvf_dz, dP_dz])
            # eq_scales = np.array([1, 1, 50, 50, 200000, 200000, P])
            diffeqs_scaled = diffeqs / scales * H
        if jacobian is not None:
            return jacobian(Y_scaled, diffeqs_scaled, native_state, vapor_fugacity, vapor_derivatives, wet_vapor)
        return diffeqs_scaled

    elif run_type == 'saving':
        Fl_true = [Cl_true[i] * ul * A for i in range(len(Cl_true))]
        if reactive:
            # One N per MEA-bearing species; empirical hydraulic density is a
            # different basis from the EOS true-species molar density.
            Fl_true = x_true * (Fl_MEA / sum(x_true[[1, 3, 4]]))
        Fl_true_report = list(Fl_true[:6])
        Cl_true_report = list(Cl_true[:6])
        x_true_report = list(x_true[:6])

        Fl_CO2, Fl_MEA, Fl_H2O = Fl
        Fl_CO2_true, Fl_MEA_true, Fl_H2O_true, Fl_MEAH_true, Fl_MEACOO_true, Fl_HCO3_true = Fl_true_report
        Fv_CO2, Fv_H2O, Fv_N2, Fv_O2 = Fv
        Cl_CO2, Cl_MEA, Cl_H2O = Cl
        Cl_CO2_true, Cl_MEA_true, Cl_H2O_true, Cl_MEAH_true, Cl_MEACOO_true, Cl_HCO3_true = Cl_true_report
        x_CO2, x_MEA, x_H2O = x
        x_CO2_true, x_MEA_true, x_H2O_true, x_MEAH_true, x_MEACOO_true, x_HCO3_true = x_true_report
        y_CO2, y_H2O, y_N2, y_O2 = y
        Cv_CO2, Cv_H2O, Cv_N2, Cv_O2 = Cv
        DF_CO2, H_CO2_mix = CO2
        DF_H2O, Psat_H2O = H2O
        k2, Cl_MEA_true, Dl_CO2, kl_CO2, Ha, E, Psi_H, Psi, eta_psi = enhance_factor
        Cpl_CO2, Cpl_MEA, Cpl_H2O = Cpl
        Cpv_CO2, Cpv_H2O, Cpv_N2, Cpv_O2 = Cpv
        V_l, V_CO2, V_MEA, V_H2O = volume
        if not engine_energy:
            Hl_CO2 = Hl_CO2 + 1e-5
        Clp, Cvp, eps, a_p, A, Lp, d_h = const
        muv_CO2, muv_H2O, muv_N2, muv_O2 = muv

        output_dict = {
            'Fl': [Fl_CO2, Fl_MEA, Fl_H2O, Fl_T,
                   Fl_CO2_true, Fl_MEA_true, Fl_H2O_true, Fl_MEAH_true, Fl_MEACOO_true, Fl_HCO3_true],
            'Fv': [Fv_CO2, Fv_H2O, Fv_N2, Fv_O2, Fv_T],
            'Cl': [Cl_CO2, Cl_MEA, Cl_H2O,
                   Cl_CO2_true, Cl_MEA_true, Cl_H2O_true, Cl_MEAH_true, Cl_MEACOO_true, Cl_HCO3_true],
            'Cv': [Cv_CO2, Cv_H2O, Cv_N2, Cv_O2],
            'x': [x_CO2, x_MEA, x_H2O,
                  x_CO2_true, x_MEA_true, x_H2O_true, x_MEAH_true, x_MEACOO_true, x_HCO3_true],
            'y': [y_CO2, y_H2O, y_N2, y_O2],
            'T': [Tl, Tv],
            'Hl': [Tl, Hl_CO2, Hl_MEA, Hl_H2O, Hl_T, Fl_T, Hlf, Hl_CO2_trn, Hl_H2O_trn, Hl_trn, ql, Hl_flux, dHlf_dz, dTl_dz, dHl_dT],
            'Hv': [Tv, Hv_CO2, Hv_H2O, Hv_N2, Hv_O2, Hv_T, Fv_T, Hvf, Hv_CO2_trn, Hv_H2O_trn, Hv_trn, qv, Hv_flux, dHvf_dz, dTv_dz, dHv_dT],
            'CO2': [Nl_CO2, Nv_CO2, kv_CO2, a_eA, DF_CO2, fv_CO2, fl_CO2, Psi, H_CO2_mix],
            'H2O': [Nl_H2O, Nv_H2O, kv_H2O, a_eA, DF_H2O, fv_H2O, fl_H2O, Psat_H2O],
            'enhance_factor': [k2, Cl_MEA_true, Dl_CO2, kl_CO2, Ha, E, Psi, Psi_H, eta_psi],
            'transport': [kl_CO2, kv_CO2, kv_H2O, ul, uv, h_L, h_V, a_e, UT, P,
                          Clp, Cvp, eps, a_p, A, Lp, d_h],
            'Prop_l': [rho_mol_l, rho_mass_l, V_l, V_CO2, V_MEA, V_H2O, mul_mix, sigma, Dl_CO2, Dl_MEA,
                       Dl_ion, Cpl_CO2,
                       Cpl_MEA, Cpl_H2O],
            'Prop_v': [rho_mol_v, rho_mass_v, muv_CO2, muv_H2O, muv_N2, muv_O2, muv_mix, Dv_CO2, Dv_H2O,
                       Cpv_CO2, Cpv_H2O, Cpv_N2, Cpv_O2, kt_vap],
        }
        if wet_vapor is not None:
            output_dict['vapor_fugacity'] = list(wet_vapor['fugacities'])
        if reactive:
            for key, values in [('Fl', Fl_true), ('Cl', Cl_true), ('x', x_true)]:
                output_dict[key].extend(values[6:])
            output_dict['reactive_density'] = [float(sum(Cl_true))]

        if zi == 0 and column_names:
            locals_dict = locals().items()
            keys_dict = {}
            for k, v in output_dict.items():
                key_list = []
                for vi in v:
                    for k2, v2 in locals_dict:
                        if isinstance(v2, float):
                            if vi == v2:
                                key_list.append(k2)
                                continue
                keys_dict[k] = key_list
            keys_dict['enhance_factor'] = ['k2', 'Cl_MEA_true', 'Dl_CO2', 'kl_CO2', 'Ha', 'E', 'Psi', 'Psi_H', 'eta_psi']
            # Equal conservative fluxes must not alias names through value matching.
            keys_dict['Hl'] = ['Tl', 'Hl_CO2', 'Hl_MEA', 'Hl_H2O', 'Hl_T', 'Fl_T', 'Hlf',
                               'Hl_CO2_trn', 'Hl_H2O_trn', 'Hl_trn', 'ql', 'Hl_flux',
                               'dHlf_dz', 'dTl_dz', 'dHl_dT']
            keys_dict['Hv'] = ['Tv', 'Hv_CO2', 'Hv_H2O', 'Hv_N2', 'Hv_O2', 'Hv_T', 'Fv_T', 'Hvf',
                               'Hv_CO2_trn', 'Hv_H2O_trn', 'Hv_trn', 'qv', 'Hv_flux',
                               'dHvf_dz', 'dTv_dz', 'dHv_dT']
            keys_dict['transport'] = [
                'kl_CO2',
                'kv_CO2',
                'kv_H2O',
                'ul',
                'uv',
                'h_L',
                'h_V',
                'a_e',
                'UT',
                'P',
                'Clp',
                'Cvp',
                'eps',
                'a_p',
                'A',
                'Lp',
                'd_h',
            ]
            if engine_density or engine_energy:
                keys_dict['Prop_l'] = ['rho_mol_l', 'rho_mass_l', 'V_l', 'V_CO2', 'V_MEA', 'V_H2O',
                                      'mul_mix', 'sigma', 'Dl_CO2', 'Dl_MEA', 'Dl_ion',
                                      'Cpl_CO2', 'Cpl_MEA', 'Cpl_H2O']
                keys_dict['Prop_v'] = ['rho_mol_v', 'rho_mass_v', 'muv_CO2', 'muv_H2O', 'muv_N2', 'muv_O2',
                                      'muv_mix', 'Dv_CO2', 'Dv_H2O', 'Cpv_CO2', 'Cpv_H2O', 'Cpv_N2', 'Cpv_O2', 'kt_vap']
            if engine_water:
                keys_dict['H2O'] = ['Nl_H2O', 'Nv_H2O', 'kv_H2O', 'a_eA', 'DF_H2O', 'fv_H2O', 'fl_H2O', 'P_sat_H2O']
            if wet_vapor is not None:
                keys_dict['vapor_fugacity'] = ['f_CO2_Pa', 'f_H2O_Pa', 'f_N2_Pa', 'f_O2_Pa']
            if reactive:
                # Column labels retain their published spelling for both species sets.
                species = ['CO2', 'MEA', 'H2O', 'MEAH', 'MEACOO', 'HCO3', 'CO3', 'H3O', 'OH'][:len(x_true)]
                for key in ['Fl', 'Cl', 'x']:
                    keys_dict[key] = [f'{key}_{s}' for s in species[:3]]
                    if key == 'Fl':
                        keys_dict[key].append('Fl_T')
                    keys_dict[key].extend(f'{key}_{s}_true' for s in species)
                keys_dict['reactive_density'] = ['rho_true_mol_m3']
        else:
            keys_dict = None
        return output_dict, keys_dict
    else:
        raise ValueError('Choose correct run type')
    # endregion


def _temperatures_in_bounds(Tl, Tv, bounds):
    low, high = bounds
    return (
        np.isfinite(Tl)
        and np.isfinite(Tv)
        and low <= float(Tl) <= high
        and low <= float(Tv) <= high
    )


def temperature_gradients(height, liquid_energy, vapor_energy, hl_co2, hl_water,
                          hv_co2, hv_water, dl_co2, dl_water, dv_co2, dv_water,
                          liquid_flow, vapor_flow, liquid_dhdt, vapor_dhdt):
    """Full phase-enthalpy chain rule in the normalized axial coordinate."""
    return (height*(liquid_energy-hl_co2*dl_co2-hl_water*dl_water)/(liquid_flow*liquid_dhdt),
            height*(vapor_energy-hv_co2*dv_co2-hv_water*dv_water)/(vapor_flow*vapor_dhdt))


def _smooth_absorption_only_vapor_flux(nv_co2):
    # Vapor z-direction flux is negative for CO2 absorption.  This smooth cap
    # removes the desorption branch without introducing a hard kink at zero.
    smoothing = 1.0e-10
    x = -float(nv_co2) / smoothing
    return -smoothing * np.logaddexp(0.0, x)


def _gas_velocity_area_factor(uv, reference_m_s, exponent, bounds):
    if reference_m_s <= 0.0:
        raise ValueError("gas_velocity_area_reference_m_s must be positive")
    low, high = bounds
    factor = (float(uv) / reference_m_s) ** exponent
    return float(np.clip(factor, low, high))


def _reactive_film_linearized_fluxes(zi, vapor_fugacity_pa, interfacial_area_m2_per_m, profile):
    """Apply an outer-iteration film conductance and bulk fugacity profile."""
    if profile is None:
        raise ValueError("reactive_film_linearization is required")
    positions, conductance, bulk_fugacity = (
        np.asarray(values, dtype=float) for values in profile
    )
    if (
        positions.ndim != 1
        or conductance.shape != positions.shape
        or bulk_fugacity.shape != positions.shape
        or positions.size < 2
        or np.any(~np.isfinite(positions))
        or np.any(~np.isfinite(conductance))
        or np.any(conductance <= 0.0)
        or np.any(~np.isfinite(bulk_fugacity))
        or np.any(bulk_fugacity < 0.0)
        or np.any(np.diff(positions) <= 0.0)
        or positions[0] != 0.0
        or positions[-1] != 1.0
    ):
        raise ValueError(
            "reactive_film_linearization must contain valid equal-length arrays on [0, 1]"
        )
    local_conductance = float(np.interp(float(zi), positions, conductance))
    local_bulk_fugacity = float(np.interp(float(zi), positions, bulk_fugacity))
    liquid_flux_mol_per_s_m = (
        float(interfacial_area_m2_per_m)
        * local_conductance
        * (float(vapor_fugacity_pa) - local_bulk_fugacity)
    )
    return -liquid_flux_mol_per_s_m, liquid_flux_mol_per_s_m
