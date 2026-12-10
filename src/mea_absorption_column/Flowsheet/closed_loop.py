"""Simultaneous absorber–stripper recycle, fixed capture and duty optimization."""

from pathlib import Path

import casadi as ca
import numpy as np
from scipy.optimize import brentq, least_squares

from ..column import _co2_direction_accepted, _conserved_grid
from ..config.Constants import MWs_l
from ..economics.heat_exchangers import FilmFluid, HXStreams, condenser_zones
from ..Properties.Thermophysical_Properties import surface_tension
from ..Properties.Transport_Properties import viscosity
from ..Properties.vapor_transport import vapor_conductivity, vapor_viscosity
from ..Thermodynamics.casadi_reactive import ActionCallback
from ..Thermodynamics.reactive_bundle import BULK_VAPOR, engine_liquid, engine_pure_water_liquid, engine_vapor
from ..Transport.Liquid_Heat import loaded_mea_conductivity
from .stripper import CO2_KG_MOL, PACKING, STRIPPER_AREA, Equations, PackedColumn, Stripper, TOLERANCE, charge_defect
from .units import (
    BLOWER_SUCTION_K, BLOWER_SUCTION_PA, COMMERCIAL_ENERGY_SCALE, COMMERCIAL_PRESSURE_SCALE,
    COMMERCIAL_TEMPERATURE_MIN, FLASH_FLOW_SCALES, RICH_BUBBLE_MARGIN, VAPOR_FRACTION_MIN,
    INTERCOOLER_DRAW_MIN, INTERCOOLER_RETURN_MIN,
    CONDENSER_TEMPERATURE, TEMPERATURE_CEILING, TEMPERATURE_MAX, TEMPERATURE_MIN, bubble_seed,
    blower_balance, exchanger_enthalpies, flash_rows, liquid_flow, makeup_trim_rows, phase_at, rich_hx_pressure,
    rich_pump_work, vapor_composition, vapor_fugacity_gap,
)

B31B_TRAIN_COUNT = 4
MIN_WETTING_M_S = 5.56e-4
MIN_REYNOLDS_L = 5.01
MAX_LOW_REYNOLDS_L = 4.99


def b31b_reference_inputs(transport_inputs, *, loading=.25):
    """Per-train NETL B31B reference at mea-flowsheet@4474496, with Issue #121 Ar closure.

    The caller supplies the adopted MEA diffusivity and speciation branch policy.
    Liquid flow is a seed for fixed-capture sizing at 30 wt% unloaded MEA.
    """
    if not 0. < loading < .5:
        raise ValueError("The B31B seed requires lean loading between zero and the nominal rich loading of 0.5")
    gas = (37116.4 / B31B_TRAIN_COUNT) * np.array([.04226, .05480, .77864, .12430])
    mea = .9 * gas[0] / (.5 - loading)
    return dict(vapor_feed_mol_s=gas, liquid_feed_mol_s=[loading * mea, mea, mea * MWs_l[1] / MWs_l[2] * .7 / .3],
                height_m=20., area_m2=np.pi * 12.**2 / 4, packing=PACKING,
                stripper_height_m=12., stripper_area_m2=np.pi * 4.**2 / 4,
                liquid_temperature_k=313.15, vapor_temperature_k=313.15, bottom_pressure_pa=105e3,
                energy_scale_w=COMMERCIAL_ENERGY_SCALE, train_count=B31B_TRAIN_COUNT, commercial=True,
                species_diffusivity_model=transport_inputs["species_diffusivity_model"],
                liquid_branch_policy=transport_inputs["liquid_branch_policy"])


def declared_diffusion(record):
    def diffusion(temperature):
        return ca.vertcat(record["co2_prefactor_m2_s"] * ca.exp(
            -record["co2_activation_j_mol"] / (record["gas_constant_j_mol_k"] * temperature)),
            *record["other_species_m2_s"])
    return diffusion


def bubble_state(liquid, vapor, temperature, feed, pressure):
    """Incipient vapor mole fraction and pressure at fixed liquid temperature."""
    def residual(values):
        return np.asarray(vapor_fugacity_gap(liquid, vapor, temperature, values[1] * COMMERCIAL_PRESSURE_SCALE,
                                            feed, vapor_composition(values[0]))).ravel()

    solution = least_squares(residual, [.2, np.clip(pressure / COMMERCIAL_PRESSURE_SCALE, .005, 50.)],
                             bounds=([VAPOR_FRACTION_MIN, .005], [1. - VAPOR_FRACTION_MIN, 50.]),
                             gtol=1e-12, ftol=1e-12, xtol=1e-12)
    if max(abs(solution.fun)) > TOLERANCE:
        raise ValueError(f"Rich stream bubble pressure residual {solution.fun} at T={temperature} K")
    return float(solution.x[0]), float(COMMERCIAL_PRESSURE_SCALE * solution.x[1])


def bubble_pressure(liquid, vapor, temperature, feed, pressure):
    return bubble_state(liquid, vapor, temperature, feed, pressure)[1]


class ClosedLoop:
    """Pilot recycle or commercial recycle with one smooth flash branch per NLP.

    Commercial hydraulics audit the Reynolds regime independently in each bed.
    """

    def __init__(self, dataset, inputs, pressure, *, absorber_nodes=17, stripper_nodes=17,
                 approach=10., capture=.9, fixed_mea=None, water_ratio=None, absorber_film="enhancement_reference",
                 stripper_film="enhancement_reference", loading=.25, wall_limit_s=300., warm=None,
                 hx_mode="hot_approach", stripper_isobaric=None, commercial=None, flash_branch="two_phase",
                 flood_max=.80, enforce_re_l_min=False, enforce_stripper_re_l_min=False,
                 enforce_absorber_re_l_max=False, quadrature_points=5, mea_diffusivity_anchors=False,
                 reseed_interfaces=(), hsl_library=None, checkpoint=None, absorber_intercoolers=()):
        dataset = Path(dataset)
        self.commercial = inputs.get("commercial", False) if commercial is None else commercial
        if flash_branch not in ("liquid", "two_phase"):
            raise ValueError("Flash branch must be liquid or two_phase")
        self.flash_branch, self.flood_max = flash_branch, flood_max
        self.enforce_re_l_min = enforce_re_l_min
        self.enforce_stripper_re_l_min = enforce_re_l_min or enforce_stripper_re_l_min
        self.enforce_absorber_re_l_max = enforce_absorber_re_l_max
        if enforce_re_l_min and enforce_absorber_re_l_max:
            raise ValueError("The absorber requires exactly one Reynolds regime when constrained")
        self.temperature_min = COMMERCIAL_TEMPERATURE_MIN if self.commercial else TEMPERATURE_MIN
        isobaric = not self.commercial if stripper_isobaric is None else stripper_isobaric
        caloric = dataset / "ideal-gas-thermochemistry.json"
        self.liquid = engine_liquid(dataset, caloric, loading_policy=inputs["liquid_branch_policy"])
        self.vapor = engine_vapor(BULK_VAPOR, caloric, "absorber_vapor")
        self.water = engine_pure_water_liquid(dataset)
        self.pressure, self.approach, self.hx_mode = pressure, approach, hx_mode
        if hx_mode not in ("hot_approach", "cold_approach", "ua"):
            raise ValueError("Unsupported HX operating specification")
        self.gas = np.asarray(inputs["vapor_feed_mol_s"])
        self.tl, self.tv, self.pa = (inputs[k] for k in (
            "liquid_temperature_k", "vapor_temperature_k", "bottom_pressure_pa"))
        if self.commercial:
            self.tv, self.pa = BLOWER_SUCTION_K, BLOWER_SUCTION_PA
            if not self.temperature_min <= self.tl <= TEMPERATURE_MAX:
                raise ValueError("Commercial lean inlet is outside the caloric interval")
        self.capture, self.fixed_mea = capture, fixed_mea
        co2, mea, water = inputs["liquid_feed_mol_s"]
        self.ratio = (self.liquid.molar_masses[1] / self.liquid.molar_masses[2] * .7 / .3
                      if water_ratio is None else water_ratio)
        mea = mea if fixed_mea is None else fixed_mea
        seed_loading = loading if warm is None else warm.get("lvc_liquid", warm["lean"])[0] / warm["mea"][0]
        inlet = self.absorber_inlet(mea, seed_loading)
        diffusion = declared_diffusion(inputs["species_diffusivity_model"])
        grid, coolers = _conserved_grid(inputs["height_m"],
            {"nodes": absorber_nodes, "end_clustering": 1.}, {"metadata": inputs},
            cooler_controls=absorber_intercoolers)
        self.absorber = PackedColumn(self.liquid, self.vapor, np.asarray(inlet).ravel(),
                                     grid, inputs["area_m2"], inputs["packing"], diffusion,
                                     film=absorber_film, coolers=coolers, commercial=self.commercial,
                                     enthalpy_cooling=bool(absorber_intercoolers),
                                     quadrature_points=quadrature_points, mea_diffusivity_anchors=mea_diffusivity_anchors,
                                     top_pressure=self.pa if self.commercial else None)
        self.energy_scale = COMMERCIAL_ENERGY_SCALE if self.commercial else inputs.get("energy_scale_w", 1e5)
        from ..Thermodynamics.reactive_bundle import engine_stripper_vapor
        if warm is None:
            af = self.absorber.seed(np.asarray(inlet).ravel(), seed_loading * mea + capture * self.gas[0],
                                    self.ratio * mea, (1 - capture) * self.gas[0], self.tl + 10.)
            self.seed = dict(absorber=af, mea=[mea])
            system = Equations()
            self.add_absorber(system, seed_loading)
            absorber = system.solve(wall_limit_s, hsl_library=hsl_library, checkpoint=checkpoint)
            self.initialization = {"absorber": absorber}
            self.seed = absorber["blocks"]
        else:
            self.initialization = {}
            self.seed = warm
        m = self.seed["mea"][0]
        if "absorber" in reseed_interfaces:
            gas_temperature = warm.get("blower_outlet_temperature", [self.tv + 5.])[0]
            self.absorber.refresh_interface(warm["absorber"], self.absorber_inlet(m, loading, gas_temperature))
        bottom = self.seed["absorber"][:, 0]
        rich = np.r_[bottom[0], m, bottom[1]]
        vapor = engine_stripper_vapor(dataset)
        if warm is None:
            tr, _ = bubble_seed(self.liquid, vapor, pressure, ca.DM([seed_loading * m, m, rich[2]]),
                                temperature_min=self.temperature_min)
            rich_hot = tr - approach if hx_mode == "hot_approach" else tr - 10.
        else:
            rich_hot = warm["rich_hot"][0]
        self.stripper = Stripper(dataset, pressure, rich, rich_hot, seed_loading, diffusion, nodes=stripper_nodes,
                                 film=stripper_film, liquid=self.liquid, warm=warm,
                                 height_m=inputs.get("stripper_height_m", 12.),
                                 area_m2=inputs.get("stripper_area_m2", STRIPPER_AREA),
                                 isobaric=isobaric, commercial=self.commercial,
                                 smooth_high_re_pressure_drop=self.commercial and self.enforce_stripper_re_l_min,
                                 quadrature_points=quadrature_points, mea_diffusivity_anchors=mea_diffusivity_anchors,
                                 reseed_interface="stripper" in reseed_interfaces)
        if warm is None:
            stripper = self.stripper.solve(wall_limit_s, hsl_library=hsl_library, checkpoint=checkpoint)
            self.initialization["stripper"] = stripper
            self.seed.update(stripper["blocks"])
            lean = np.r_[self.seed["lean"][0], m, self.seed["lean"][1]]
            tr = self.seed["reboiler_temperature"][0]

            def exchange(trim):
                a, b, c, d = exchanger_enthalpies(self.liquid, pressure, ca.DM(rich), ca.DM(lean),
                                                  bottom[4], rich_hot, tr, trim)
                return float(c - d - b + a)

            trim = brentq(exchange, COMMERCIAL_TEMPERATURE_MIN, tr)
            self.seed.update(rich_hot=[rich_hot], lean_cold=[trim],
                             makeup=[self.ratio * m - lean[2]], trim_duty=[-1e5])

    def absorber_inlet(self, mea, loading, gas_temperature=None):
        return ca.vertcat(loading * mea, mea, self.ratio * mea, ca.DM(self.gas), self.tl,
                          self.tv if gas_temperature is None else gas_temperature, self.pa)

    def add_absorber(self, system, loading, *, height_m=None, area_m2=None, observables=None,
                     cooler_controls=None, cooler_seed_depression=None):
        m0 = self.seed["mea"][0]
        mea_scale = 3e3 if self.commercial else m0
        m = system.variable("mea", self.seed["mea"], mea_scale, mea_scale * 1e-6)
        gas_temperature = None
        if self.commercial:
            gas_temperature = system.variable("blower_outlet_temperature",
                self.seed.get("blower_outlet_temperature", [self.tv + 5.]), 100., self.temperature_min, TEMPERATURE_MAX)
        inlet = self.absorber_inlet(m, loading, gas_temperature)
        a = self.absorber.add(system, "absorber", inlet, self.seed["absorber"],
                              height_m=height_m, area_m2=area_m2, cooler_controls=cooler_controls,
                              cooler_seed_depression=cooler_seed_depression, observables=observables)
        if self.commercial:
            row, shaft, volume, discharge = blower_balance(self.vapor, ca.DM(self.gas), a[6, 0], gas_temperature)
            system.add(row, self.energy_scale)
            if observables is not None:
                observables.update(blower_shaft_work_w=shaft, blower_electric_work_w=shaft / .95,
                                   flue_gas_suction_volume_m3_s=volume, blower_discharge_pressure_pa=discharge,
                                   absorber_inlet_vapor_temperature_k=gas_temperature)
        if self.fixed_mea is None:
            system.add(a[2, -1] - (1 - self.capture) * self.gas[0], self.gas[0])
        else:
            system.add(m - self.fixed_mea, m0)
        return a, m

    def add_rich_letdown(self, system, rich, t_rich, absorber_bottom, p_top, rich_density, stripper_height,
                         *, rss=None, t_cold=None):
        seed = self.seed
        liquid, vapor = self.liquid, self.stripper.vapor
        p_scale = COMMERCIAL_PRESSURE_SCALE
        y_low, y_high = VAPOR_FRACTION_MIN, 1. - VAPOR_FRACTION_MIN
        y_b = system.variable("rich_bubble_fraction", seed.get("rich_bubble_fraction", [.4]), 1., y_low, y_high)
        p_b = system.variable("rich_bubble_pressure", seed.get("rich_bubble_pressure", [250e3]), p_scale, 1e3, 1e7)
        p_r = system.variable("rich_hx_pressure", seed.get("rich_hx_pressure", [350e3]), p_scale, 1e3, 1e7)
        system.add(vapor_fugacity_gap(liquid, vapor, t_rich, p_b, rich, vapor_composition(y_b)), 1.)
        system.add(p_r - rich_hx_pressure(p_b, absorber_bottom, p_top, rich_density, stripper_height), p_scale)
        rough_rich = seed["absorber"][:2, 0]
        t_f = system.variable("flash_temperature", seed.get("flash_temperature", [seed["rich_hot"][0] - 2.]),
                              100., self.temperature_min, TEMPERATURE_MAX)
        y_f = system.variable("flash_vapor_fraction", seed.get("flash_vapor_fraction", [.5]), 1., y_low, y_high)
        beta_bounds = (0., 1.) if self.flash_branch == "two_phase" else (-np.inf, np.inf)
        gap_bounds = (-np.inf, np.inf) if self.flash_branch == "two_phase" else (0., np.inf)
        beta = system.variable("flash_beta", seed.get("flash_beta", [.005 if self.flash_branch == "two_phase" else 0.]),
                               1., *beta_bounds)
        gap = system.variable("flash_gap", seed.get("flash_gap", [0.]), 1., *gap_bounds)
        liquid_pair = system.variable("flash_liquid", seed.get("flash_liquid", rough_rich),
                                      FLASH_FLOW_SCALES, np.array(FLASH_FLOW_SCALES) * 1e-6)
        hot = rich if rss is None else (1. - rss) * rich
        bypass = None if rss is None else rss * rich
        rich_h = phase_at(liquid, t_rich, p_r, rich)[-1]
        bypass_h = 0. if rss is None else rss * phase_at(liquid, t_cold, p_r, rich)[-1]
        rows, vapor_flow, vapor_h = flash_rows(
            liquid, vapor, p_top, hot, rich_h if rss is None else (1. - rss) * rich_h,
            t_f, y_f, beta, gap, liquid_pair, branch=self.flash_branch)
        for row, scale in zip(rows, (FLASH_FLOW_SCALES, 1., self.energy_scale, 1.), strict=True):
            system.add(row, scale)
        references = dict(rich_hx_pa=p_r, rich_bubble_pressure_pa=p_b, rich_hx_bubble_pressure_margin_pa=p_r - p_b,
                          flash_temperature_k=t_f, flash_beta=beta, flash_gap=gap, flash_vapor_flow_mol_s=vapor_flow,
                          flash_liquid_flow_mol_s=liquid_flow(liquid_pair, hot[1]))
        return (liquid_pair, t_f, vapor_flow, vapor_h, bypass, bypass_h), references

    def _reynolds_bounds(self, bed):
        enforce_minimum = self.enforce_stripper_re_l_min if bed == "stripper" else self.enforce_re_l_min
        if enforce_minimum:
            return MIN_REYNOLDS_L, np.inf
        if bed == "absorber" and self.enforce_absorber_re_l_max:
            return -np.inf, MAX_LOW_REYNOLDS_L
        return -np.inf, np.inf

    def add_hydraulic_limits(self, system, observables):
        for prefix in ("absorber", "stripper"):
            if self.flood_max is not None:
                key = f"{prefix}_flooding_fraction"
                system.add(observables[key], 1., lbg=-np.inf, ubg=self.flood_max, name=key)
            key = f"{prefix}_velocity_l_m_s"
            system.add(observables[key], 1e-3, lbg=MIN_WETTING_M_S, ubg=np.inf, name=key)
            lower, upper = self._reynolds_bounds(prefix)
            if np.isfinite(lower) or np.isfinite(upper):
                key = f"{prefix}_reynolds_l"
                system.add(observables[key], 5., lbg=lower, ubg=upper, name=key)

    def _hydraulic_certificate(self, audits):
        branches, reynolds_accepted = {}, {}
        hydraulic_ok = True
        for name, audit in audits.items():
            re = audit["reynolds_l"]
            branches[name] = "low" if max(re) < 5. else "high" if min(re) >= 5. else "crosses_5"
            lower, upper = self._reynolds_bounds(name)
            reynolds_accepted[name] = bool(np.all((lower <= re) & (re <= upper)))
            hydraulic_ok &= reynolds_accepted[name]
            hydraulic_ok &= (self.flood_max is None or max(audit["flooding_fraction"]) <= self.flood_max + TOLERANCE)
            hydraulic_ok &= min(audit["velocity_l_m_s"]) >= MIN_WETTING_M_S - 1e-3 * TOLERANCE
        return branches, reynolds_accepted, bool(hydraulic_ok)

    def build(self, system, loading, *, pressure=None, approach=None, absorber_geometry=None,
              stripper_geometry=None, trim_inlet_temperature=False, reboiler_temperature_max=TEMPERATURE_MAX,
              compression=None, cooler_controls=None, cooler_seed_depression=None, rss=None, lvc=None,
              lvc_pressure=None, lvc_seed=None, dynamic_hx_u=False, kettle_degradation=False):
        """Assemble the recycle and return symbolic, per-train observables in SI units.

        Each optional geometry is (height_m, diameter_m). Pressure and approach
        use the same operating specifications as the fixed-geometry solve.
        Commercial mode supplies suction volume, rich HX pressure, mixed
        overhead temperature, and mixed trim inlet temperature for costing.
        Pilot callers can opt in to the trim inlet temperature diagnostic.
        """
        pressure = self.pressure if pressure is None else pressure
        approach = self.approach if approach is None else approach
        ha, area_a = (None, None) if absorber_geometry is None else (
            absorber_geometry[0], np.pi * absorber_geometry[1] ** 2 / 4)
        hs, area_s = (None, None) if stripper_geometry is None else (
            stripper_geometry[0], np.pi * stripper_geometry[1] ** 2 / 4)
        blower = {}
        a, m = self.add_absorber(system, loading, height_m=ha, area_m2=area_a, observables=blower,
                                 cooler_controls=cooler_controls, cooler_seed_depression=cooler_seed_depression)
        temperature_scale = 100. if self.commercial else 300.
        t_rich, t_lean = (system.variable(name, self.seed[name], temperature_scale, self.temperature_min, TEMPERATURE_MAX)
                          for name in ("rich_hot", "lean_cold"))
        makeup = system.variable("makeup", self.seed["makeup"],
                                 1e3 if self.commercial else max(1., abs(self.seed["makeup"][0])),
                                 lower=0. if self.commercial else -np.inf)
        trim = system.variable("trim_duty", self.seed["trim_duty"], self.energy_scale,
                               upper=0. if self.commercial else np.inf)
        bottom, top = a[:, 0], a[:, -1]
        rich_pair = bottom[:2]
        rich = liquid_flow(rich_pair, m)
        absorber_inlet = self.absorber_inlet(m, loading, blower.get("absorber_inlet_vapor_temperature_k"))
        absorber_obs = self.absorber.observables(a, absorber_inlet, area_m2=area_a)
        if cooler_controls is not None:
            for stage, (k, (draw, _)) in enumerate(zip(self.absorber.coolers, cooler_controls, strict=True), 1):
                blower[f"ic_{stage}_draw_m3_s"] = draw * absorber_obs["volume_l_m3_s"][k+1]
        flash, letdown = None, {}
        stripper_height = self.stripper.column.grid[-1] if hs is None else hs
        if self.commercial:
            def flash(p_top):
                streams, references = self.add_rich_letdown(
                    system, rich, t_rich, bottom[6], p_top, absorber_obs["density_l_kg_m3"][0], stripper_height,
                    rss=rss, t_cold=bottom[4])
                letdown.update(references)
                return streams

        stripper_obs, lvc_obs = {}, {}
        lean_vapor = None
        if lvc is not None:
            def lean_vapor(kettle, boil, tr):
                liquid, vapor, mixed_t, observations = lvc.build(
                    system, lvc_seed, pressure, lvc_pressure, m, kettle, boil, tr)
                lvc_obs.update(observations)
                return liquid, vapor, mixed_t

        kettle = {} if dynamic_hx_u or kettle_degradation else None
        lean, tr, qr, qc, prod, p_top = self.stripper.add(
            system, rich_pair, t_rich, loading, m, pressure=pressure, height_m=hs, area_m2=area_s,
            observables=stripper_obs, flash=flash, reboiler_temperature_max=reboiler_temperature_max,
            lean_vapor=lean_vapor, kettle_streams=kettle)
        lean_full = liquid_flow(lean, m)
        p_rich = letdown.get("rich_hx_pa", pressure)
        lean_hot = lvc_obs.get("lvc_lean_hot_temperature_k", tr)
        hc, hh, lh, lc = exchanger_enthalpies(self.liquid, pressure, rich, lean_full,
                                              bottom[4], t_rich, lean_hot, t_lean, rich_pressure=p_rich)
        hx_duty = hh - hc if rss is None else (1. - rss) * (hh - hc)
        if rss is None:
            system.add(lh - lc - hh + hc, self.energy_scale)
        else:
            system.add(lh - lc - hx_duty, self.energy_scale)
        hot, cold = lean_hot - t_rich, t_lean - bottom[4]
        if rss is not None or lvc is not None:
            system.add(hx_duty, self.energy_scale, lbg=0., ubg=np.inf, name="cross_hx_duty_w")
        if self.hx_mode == "hot_approach":
            system.add(hot - approach, 100., name="hx_hot_specification")
        elif self.hx_mode == "cold_approach":
            system.add(cold - approach, 100.)
        else:
            # The logarithmic mean has a continuous equal-approach limit.
            ratio = (hot - cold) / cold
            lmtd = ca.if_else(ca.fabs(ratio) < 1e-6, cold * (1. + ratio / 2.), cold * ratio / ca.log1p(ratio))
            system.add(lh - lc - approach * lmtd, self.energy_scale)
        trim_inlet = None
        if self.commercial:
            trim_inlet = system.variable("trim_inlet_temperature",
                self.seed.get("trim_inlet_temperature", self.seed["lean_cold"]), 100.,
                self.temperature_min, TEMPERATURE_MAX)
        trim_rows = makeup_trim_rows(self.liquid, self.water, absorber_inlet[:3], self.tl, top[6],
                                     lean[1], lc, makeup, trim, mixed_temperature=trim_inlet)
        system.add(trim_rows[0], FLASH_FLOW_SCALES[1] if self.commercial else self.ratio * self.seed["mea"][0])
        for row in trim_rows[1:]:
            system.add(row, self.energy_scale)
        result = {f"{name}_{key}": value for name, values in
                  (("absorber", absorber_obs), ("stripper", stripper_obs)) for key, value in values.items()}
        lean_volume = absorber_obs["volume_l_m3_s"][-1]
        lean_density = absorber_obs["density_l_kg_m3"][-1]
        if self.commercial:
            overhead = stripper_obs["overhead_mixed_temperature_k"]
            lean_state = phase_at(self.liquid, t_lean, pressure, lean_full)
            amounts = lean_state[:len(self.liquid.component_ids)]
            lean_volume = ca.sum1(amounts) / lean_state[self.liquid.output_index["molar-density"]]
            lean_density = ca.dot(amounts, ca.DM(self.liquid.molar_masses)) / lean_volume
            result.update(blower, **letdown, trim_inlet_k=trim_inlet, trim_inlet_temperature_k=trim_inlet,
                          overhead_vapor_temperature_k=overhead,
                          rich_pump_electric_work_w=absorber_obs["volume_l_m3_s"][0] * (p_rich - bottom[6]) / (.75 * .95))
            self.add_hydraulic_limits(system, result)
            for name, difference, minimum in (
                ("hx_cold_approach_k", cold, 2.), ("steam_approach_k", 424.15 - tr, 5.),
                ("trim_hot_approach_k", trim_inlet - 300.15, 2.),
                ("condenser_hot_approach_k", overhead - 300.15, 2.),
            ):
                system.add(difference, 10., lbg=minimum, ubg=np.inf, name=name)
        elif trim_inlet_temperature:
            h_trim_in = phase_at(self.liquid, self.tl, top[6], absorber_inlet[:3])[-1] - trim
            result["trim_inlet_temperature_k"] = self.trim_inlet_temperature(
                top[6], absorber_inlet[:3], h_trim_in, t_lean)
        captured = prod[0] * CO2_KG_MOL
        if compression is not None:
            from .compression import SUCTION_BOUNDS_PA

            suction_seed = self.seed["stripper"][6, -1]
            suction = system.variable("compressor_suction", suction_seed, COMMERCIAL_PRESSURE_SCALE,
                                      *SUCTION_BOUNDS_PA)
            system.add(suction - p_top, COMMERCIAL_PRESSURE_SCALE, name="compressor_suction_pressure")
            result.update(compression.build(system, suction, prod, suction_seed, self.seed["product"]))
        result.update(
            q_reb_gj_per_t=qr / (captured * 1e6), reboiler_duty_w=qr, condenser_duty_w=qc,
            trim_duty_w=trim, hx_duty_w=hx_duty, captured_co2_kg_s=captured,
            dry_co2_mol_s=prod[0], lean_mea_kg_s=m * self.liquid.molar_masses[1],
            absorber_height_m=self.absorber.grid[-1] if ha is None else ha,
            absorber_area_m2=self.absorber.area if area_a is None else area_a,
            stripper_height_m=stripper_height,
            stripper_area_m2=self.stripper.column.area if area_s is None else area_s,
            reboiler_pressure_pa=pressure, stripper_top_pressure_pa=p_top,
            absorber_bottom_pressure_pa=bottom[6], absorber_top_pressure_pa=top[6],
            reboiler_temperature_k=tr, rich_absorber_temperature_k=bottom[4],
            rich_hot_temperature_k=t_rich, lean_cold_temperature_k=t_lean,
            lean_inlet_temperature_k=self.tl, condenser_temperature_k=CONDENSER_TEMPERATURE,
            stripper_top_vapor_temperature_k=stripper_obs["vapor_temperature_k"][-1],
            hot_end_approach_k=hot, cold_end_approach_k=cold,
            rich_flow_mol_s=rich, lean_flow_mol_s=absorber_inlet[:3], product_flow_mol_s=prod,
            flue_gas_flow_mol_s=ca.DM(self.gas), makeup_flow_mol_s=makeup,
            rich_volume_m3_s=absorber_obs["volume_l_m3_s"][0],
            absorber_offgas_kg_s=ca.dot(ca.vertcat(top[2:4], ca.DM(self.gas[2:])), ca.DM(self.vapor.molar_masses)),
            lean_volume_m3_s=lean_volume,
            flue_gas_volume_m3_s=blower.get("flue_gas_suction_volume_m3_s", absorber_obs["volume_v_m3_s"][0]),
            rich_density_kg_m3=absorber_obs["density_l_kg_m3"][0],
            lean_density_kg_m3=lean_density,
        )
        if rss is not None:
            result["rss_fraction"] = rss
        if kettle_degradation:
            result["kettle_co2_loading"] = kettle["liquid"][0] / m
        if dynamic_hx_u:
            result["hx_streams"] = self._hx_streams(
                rich if rss is None else (1. - rss) * rich, (bottom[4] + t_rich) / 2, p_rich,
                lean_full, (lean_hot + t_lean) / 2, pressure,
                absorber_inlet[:3], (trim_inlet + self.tl) / 2, top[6],
                kettle, tr, overhead, p_top, prod,
            )
        result.update(lvc_obs)
        return result

    def _hx_streams(self, rich, t_rich, p_rich, lean, t_lean, pressure, trim, t_trim, p_trim,
                    kettle, t_kettle, overhead, p_top, product):
        vapor = self.stripper.vapor

        def capacity(phase):
            h = phase._q.SolvedStateObservable(phase._q.SolvedStateObservableKind.SystemEnthalpy)
            return ActionCallback(f"{phase.name}_hx_cp", phase, (h,), along=(0,))

        liquid_cp, vapor_cp = self._hx_callbacks = tuple(capacity(phase) for phase in (self.liquid, vapor))
        liquid_mw = ca.DM(self.liquid.molar_masses[:3])
        vapor_mw = ca.DM(vapor.molar_masses)

        def solvent(t, p, flow):
            masses = flow * liquid_mw
            mass_total = ca.sum1(masses)
            x, w = flow / ca.sum1(flow), masses / mass_total
            mu, _ = viscosity(t, x, w[1], w[2])
            k = loaded_mea_conductivity(t, w[1] / (w[1] + w[2]), x[0] / x[1])
            return FilmFluid(mass_total, liquid_cp(ca.vertcat(t, p, flow))[0] / mass_total, mu, k)

        def wet_vapor(t, p, flow):
            mass = ca.dot(flow, vapor_mw)
            y = flow / ca.sum1(flow)
            mu, pure = vapor_viscosity(t, y, None, None)
            return FilmFluid(mass, vapor_cp(ca.vertcat(t, p, flow))[0] / mass,
                             mu, vapor_conductivity(t, y, pure))

        liquid = kettle["liquid"]
        x = liquid / ca.sum1(liquid)
        liquid_mass = liquid * liquid_mw
        sigma = surface_tension(t_kettle, x, liquid_mass[1], liquid_mass[2])
        state = self.liquid.state_values(ca.vertcat(t_kettle, pressure, liquid))
        rho_l = ca.sum1(liquid_mass) / ca.sum1(state[:self.liquid.amount_count]) * state[-1]
        boil = kettle["vapor"]
        rho_v = ca.dot(boil, vapor_mw) / ca.sum1(boil) * vapor.state_values(ca.vertcat(t_kettle, pressure, boil))[-1]
        return HXStreams(solvent(t_rich, p_rich, rich), solvent(t_lean, pressure, lean),
                         solvent(t_trim, p_trim, trim), solvent(t_kettle, pressure, liquid),
                         rho_l, rho_v, sigma, condenser_zones(
                             overhead, CONDENSER_TEMPERATURE, p_top, product, kettle["reflux"], vapor_mw, wet_vapor,
                             lambda t, p, flow: phase_at(vapor, t, p, flow)[-1],
                             lambda t, p, flow: phase_at(self.stripper.condensate, t, p, flow)[-1]))

    def trim_inlet_temperature(self, pressure, flow, enthalpy, initial):
        # Invert native liquid enthalpy without increasing the primary NLP size.
        # The logistic coordinate keeps every property call within its T bounds.
        coordinate = ca.MX.sym("temperature_coordinate")
        data = ca.MX.sym("trim_inlet_data", 5)
        span = TEMPERATURE_MAX - TEMPERATURE_MIN
        def temperature(s):
            return TEMPERATURE_MIN + span / (1. + ca.exp(-s))

        row = (phase_at(self.liquid, temperature(coordinate), data[0], data[1:4])[-1]
               - data[4]) / self.energy_scale
        residual = ca.Function("trim_inlet_energy", [coordinate, data], [row])
        invert = ca.rootfinder("trim_inlet_temperature", "newton", residual, {"abstol": 1e-10})
        # A column can sit at a hard T bound, so keep the initial logit finite.
        fraction = (initial - TEMPERATURE_MIN) / span
        fraction = ca.fmin(1. - 1e-4, ca.fmax(1e-4, fraction))
        seed = ca.log(fraction / (1. - fraction))
        return temperature(invert(seed, ca.vertcat(pressure, flow, enthalpy)))

    def solve(self, loading=None, *, wall_limit_s=300., objective_scale=1.):
        if not np.isfinite(objective_scale) or objective_scale <= 0.:
            raise ValueError("Objective scale must be finite positive")
        system = Equations()
        optimum = loading is None
        if optimum:
            alpha_seed = self.seed["lean"][0] / self.seed["mea"][0]
            loading = system.variable("loading", [alpha_seed], 1., .14, .38)
        observables = self.build(system, loading, trim_inlet_temperature=True)
        objective = objective_scale * observables["q_reb_gj_per_t"] if optimum else 0.
        result = system.solve(wall_limit_s, objective, warm=self.seed, observables=observables,
                              expected_dof=int(optimum), audit_kkt=self.commercial)
        if optimum:
            result["objective_scale"] = objective_scale
            dual = result["scaled_kkt_stationarity_inf"]
            result["duty_kkt_stationarity_inf"] = dual / objective_scale if dual is not None else None
        result["initialization"] = self.initialization
        try:
            result.update(self.certificate(result["blocks"]))
            if "observables" in result:
                result["observables"]["rich_hx_bubble_pressure_margin_pa"] = result["rich_hx_bubble_pressure_margin_pa"]
        except (ValueError, RuntimeError) as error:
            result.update(plant_accepted=False, certificate_error=str(error))
        return result

    def certificate(self, blocks, *, pressure=None, absorber_geometry=None, stripper_geometry=None,
                    compression=None, cooler_controls=None, rss=None, lvc=None):
        pressure = self.pressure if pressure is None else pressure
        a = blocks["absorber"]
        m, t_rich, t_lean, makeup, trim, qr, qc, tr = [
            blocks[name][0] for name in ("mea", "rich_hot", "lean_cold", "makeup", "trim_duty",
                                       "reboiler_duty", "condenser_duty", "reboiler_temperature")]
        bottom, top = a[:, 0], a[:, -1]
        rich = np.r_[bottom[0], m, bottom[1]]
        clean = np.r_[top[2:4], self.gas[2:]]
        product = blocks["product"]
        lean = blocks["lean"]
        rich_pressure = blocks["rich_hx_pressure"][0] if self.commercial else pressure
        heated = rich if rss is None else (1. - rss) * rich
        bypass = None if rss is None else rss * rich
        h_bypass = 0. if rss is None else rss * float(phase_at(self.liquid, bottom[4], rich_pressure, ca.DM(rich))[-1])
        vapor_return, lvc_audit, return_h, lvc_work = None, None, 0., 0.
        lean_hot = tr
        if lvc is not None:
            lvc_audit = lvc.certificate(blocks, pressure, m, TOLERANCE, bubble_pressure, charge_defect)
            vapor_return = blocks["lvc_vapor_flow"]
            return_h = lvc_audit["discharge_enthalpy_w"]
            lvc_work = lvc_audit["shaft_work_w"] + lvc_audit["boost_work_w"]
            lean = blocks["lvc_liquid"]
            lean_hot = lvc_audit["lean_hx_inlet_temperature_k"]
        battery = self.stripper.certificate(
            blocks, heated, t_rich, pressure=pressure, rich_pressure=rich_pressure,
            bypass=bypass, bypass_enthalpy=h_bypass, vapor_return=vapor_return, return_enthalpy=return_h,
        )
        pump = float(rich_pump_work(self.liquid, bottom[4], bottom[6], rich_pressure, ca.DM(rich)))
        jumps = [float(
            phase_at(self.liquid, a[4, k], a[6, k], ca.DM([a[0, k], m, a[1, k]]))[-1]
            - phase_at(self.liquid, a[4, k + 1], a[6, k + 1], ca.DM([a[0, k + 1], m, a[1, k + 1]]))[-1]
        ) for k in self.absorber.coolers]
        cooling = sum(jumps)
        cooler_records = []
        if cooler_controls is not None:
            for k, (draw, returned), jump in zip(self.absorber.coolers, cooler_controls, jumps, strict=True):
                inlet_k, p = a[4, k+1], a[6, k+1]
                flow = ca.DM([a[0, k+1], m, a[1, k+1]])
                duty = float(draw * (phase_at(self.liquid, returned, p, flow)[-1]
                                     - phase_at(self.liquid, inlet_k, p, flow)[-1]))
                cooler_records.append(dict(inlet_k=float(inlet_k), return_k=float(returned), draw_fraction=float(draw),
                                           duty_w=duty, enthalpy_jump_w=jump, jump_defect_w=jump - duty))
            cooling = sum(record["duty_w"] for record in cooler_records)
        gas_h = float(phase_at(self.vapor, self.tv, self.pa, ca.DM(self.gas))[-1])
        clean_h = float(phase_at(self.vapor, top[5], top[6], ca.DM(clean))[-1])
        product_h = float(phase_at(self.stripper.vapor, CONDENSER_TEMPERATURE,
                                   blocks["stripper"][6, -1], ca.DM(product))[-1])
        makeup_h = makeup * float(phase_at(self.water, CONDENSER_TEMPERATURE, top[6], 1.)[-1])
        shaft = (float(blower_balance(self.vapor, ca.DM(self.gas), bottom[6],
                                    blocks["blower_outlet_temperature"][0])[1]) if self.commercial else 0.)
        energy = gas_h + makeup_h + qr + qc + trim + cooling + pump + shaft + lvc_work - clean_h - product_h
        compression_audit = {}
        if compression is not None:
            from .compression import SUCTION_BOUNDS_PA

            p_top = blocks["stripper"][6, -1]
            suction = blocks["compressor_suction"][0]
            compression_audit = compression.certificate(suction, product, blocks)
            train = compression_audit["compression_certificate"]
            train["suction_pressure_residual_pa"] = float(suction - p_top)
            train["stripper_pressure_drop_pa"] = float(pressure - p_top)
            compression_audit["compression_accepted"] &= (
                SUCTION_BOUNDS_PA[0] < p_top < SUCTION_BOUNDS_PA[1]
                and abs(suction - p_top) <= COMMERCIAL_PRESSURE_SCALE * TOLERANCE)
            energy += product_h + train["net_utility_input_w"] - train["outlet_enthalpy_w"]
            product = train["boundary_out_mol_s"]
        component_defects = (self.gas + np.r_[0., makeup, 0., 0.] - clean - np.r_[product, 0., 0.]) / self.gas
        material = float(np.max(abs(component_defects)))
        charge = max(self.absorber.charge_defect(a, m), battery["battery_charge_defect"])
        pinch = t_lean - bottom[4]
        margin = min(battery["battery_temperature_margin_k"], TEMPERATURE_CEILING - max(np.max(a[4:6]), t_lean))
        bubble_margin = rich_pressure - bubble_pressure(self.liquid, self.stripper.vapor, t_rich, rich, rich_pressure)
        result = dict(**battery, **compression_audit,
                    plant_energy_residual_w=float(energy), plant_relative_material_error=material,
                    plant_charge_defect=float(charge), plant_temperature_margin_k=float(margin),
                    rich_pump_work_w=pump, intercooler_duty_w=float(cooling),
                    rich_hot_bubble_pressure_defect_pa=-bubble_margin, rich_hx_bubble_pressure_margin_pa=bubble_margin,
                    cold_end_approach_k=float(pinch), hot_end_approach_k=float(lean_hot-t_rich),
                    loading_lean=float(lean[0] / m), loading_rich=float(rich[0] / m),
                    capture_fraction=float(1. - clean[0] / self.gas[0]),
                    plant_accepted=bool(battery["battery_accepted"] and compression_audit.get("compression_accepted", True)
                                        and _co2_direction_accepted(a, "absorber")
                                        and margin >= 0 and abs(energy) <= min(1., 1e-4 * qr)
                                        and material <= TOLERANCE and charge <= TOLERANCE
                                        and pinch >= (2. - 10. * TOLERANCE if self.commercial else 1.)))
        if self.commercial:
            result["plant_component_relative_residuals"] = dict(
                mea=0., **dict(zip(("co2", "water", "nitrogen", "oxygen"), component_defects, strict=True)),
            )
            commercial = self.commercial_certificate(blocks, rich, rich_pressure, pressure, bubble_margin,
                                                      absorber_geometry, stripper_geometry, rss=rss, bypass_h=h_bypass)
            result.update(commercial)
            result["plant_charge_defect"] = max(result["plant_charge_defect"], commercial["flash_charge_defect"])
            result["plant_accepted"] &= commercial["commercial_accepted"]
        if rss is not None or lvc is not None:
            hc, hh, lh, lc = map(float, exchanger_enthalpies(
                self.liquid, pressure, ca.DM(rich), liquid_flow(lean, m), bottom[4], t_rich, lean_hot, t_lean,
                rich_pressure=rich_pressure,
            ))
            hx_duty = (hh - hc) * (1. if rss is None else 1. - rss)
            hx_defect = lh - lc - hx_duty
            trim_defects = makeup_trim_rows(
                self.liquid, self.water, self.absorber_inlet(m, lean[0] / m)[:3], self.tl, top[6], lean[1], lc,
                makeup, trim, mixed_temperature=blocks["trim_inlet_temperature"][0],
            )
            energy_tolerance = min(1., 1e-4 * qr)
            result.update(hx_energy_residual_w=hx_defect,
                          trim_energy_residuals_w=[float(value) for value in trim_defects[1:]],
                          trim_relative_material_error=abs(float(trim_defects[0])) / (self.ratio * m))
            result["plant_accepted"] &= (
                hx_duty > 0. and lean_hot - t_rich >= 3. - 100. * TOLERANCE and pinch >= 2. - 100. * TOLERANCE
                and max(abs(hx_defect), *map(abs, result["trim_energy_residuals_w"])) <= energy_tolerance
                and result["trim_relative_material_error"] <= TOLERANCE and qc <= 0. and trim <= 0.
            )
        if lvc_audit is not None:
            result["lvc_certificate"] = lvc_audit
            result["plant_charge_defect"] = max(result["plant_charge_defect"], lvc_audit["charge_defect"])
            result["plant_accepted"] &= lvc_audit["accepted"]
        if cooler_records:
            result["absorber_intercoolers"] = cooler_records
            result["plant_accepted"] &= all(
                r["duty_w"] <= min(1., 1e-4 * qr)
                and abs(r["jump_defect_w"]) <= min(1., 1e-4 * qr)
                and INTERCOOLER_RETURN_MIN <= r["return_k"] <= r["inlet_k"] + 10 * TOLERANCE
                and INTERCOOLER_DRAW_MIN <= r["draw_fraction"] <= 1.
                for r in cooler_records
            )
        return result

    def commercial_certificate(self, blocks, rich, rich_pressure, pressure, bubble_margin,
                               absorber_geometry, stripper_geometry, *, rss=None, bypass_h=0.):
        liquid, vapor, condensate = self.liquid, self.stripper.vapor, self.stripper.condensate
        a, s = blocks["absorber"], blocks["stripper"]
        scalar = lambda name: float(blocks[name][0])
        p_top, mea = s[6, -1], rich[1]
        bypass = np.zeros(3) if rss is None else rss * rich
        heated = rich if rss is None else (1. - rss) * rich
        t_hot, t_flash = scalar("rich_hot"), scalar("flash_temperature")
        beta, y_flash = scalar("flash_beta"), scalar("flash_vapor_fraction")
        flashed_liquid = np.r_[blocks["flash_liquid"][0], heated[1], blocks["flash_liquid"][1]]
        flashed_vapor = (0. if self.flash_branch == "liquid" else beta) * sum(heated[[0, 2]]) * np.array(
            [y_flash, 1. - y_flash])
        reflux, product = blocks["reflux"], blocks["product"]

        def enthalpy(phase, t, p, flow):
            return float(phase_at(phase, t, p, ca.DM(flow))[-1])

        h_rich = enthalpy(liquid, t_hot, rich_pressure, heated)
        h_f = enthalpy(liquid, t_flash, p_top, flashed_liquid)
        h_v = sum(flashed_vapor) * enthalpy(vapor, t_flash, p_top, [y_flash, 1. - y_flash])
        h_reflux = enthalpy(condensate, CONDENSER_TEMPERATURE, p_top, reflux)
        h_overhead = enthalpy(vapor, s[5, -1], p_top, s[2:4, -1]) + h_v
        mixed_flow = s[2:4, -1] + flashed_vapor
        mixed_liquid = np.r_[s[0, -1], mea, s[1, -1]]
        material = {
            "flash": max(abs((flashed_liquid + np.r_[flashed_vapor[0], 0., flashed_vapor[1]] - heated) / heated)),
            "reflux_mixer": max(abs((mixed_liquid - flashed_liquid - bypass - np.r_[reflux[0], 0., reflux[1]]) / rich)),
            "condenser": max(abs((product + reflux - mixed_flow) / mixed_flow)),
        }
        energy = {
            "flash": h_f + h_v - h_rich,
            "reflux_mixer": enthalpy(liquid, s[4, -1], p_top, mixed_liquid) - h_f - h_reflux - bypass_h,
            "condenser": (enthalpy(vapor, CONDENSER_TEMPERATURE, p_top, product)
                          + h_reflux - h_overhead - scalar("condenser_duty")),
            "overhead_mixer": (enthalpy(vapor, scalar("overhead_mixed_temperature"), p_top, mixed_flow) - h_overhead),
        }
        charge = charge_defect(liquid, t_flash, p_top, flashed_liquid)
        mixer_charge = charge_defect(liquid, s[4, -1], p_top, mixed_liquid)
        condenser_charge = charge_defect(condensate, CONDENSER_TEMPERATURE, p_top, reflux)
        _, flash_bubble_pa = bubble_state(liquid, vapor, t_flash, flashed_liquid, p_top)
        pressure_tolerance = COMMERCIAL_PRESSURE_SCALE * TOLERANCE
        phase_ok = (flash_bubble_pa <= p_top + pressure_tolerance if self.flash_branch == "liquid"
                    else abs(flash_bubble_pa - p_top) <= pressure_tolerance)
        hx_path_margin = min(bubble_margin, *(rich_pressure - bubble_pressure(liquid, vapor, t, rich, rich_pressure)
                              for t in np.linspace(a[4, 0], t_hot, 5)[:-1]))
        rss_audit = {}
        if rss is not None and rss > 0.:
            bypass_t = brentq(lambda t: enthalpy(liquid, t, p_top, rich) - bypass_h / rss,
                              self.temperature_min, TEMPERATURE_MAX)
            bypass_margin = p_top - bubble_pressure(liquid, vapor, bypass_t, rich, p_top)
            mixed_margin = p_top - bubble_pressure(liquid, vapor, s[4, -1], mixed_liquid, p_top)
            charge = max(charge, charge_defect(liquid, bypass_t, p_top, rich))
            phase_ok &= min(bypass_margin, mixed_margin) > 0
            rss_audit.update(rss_fraction=rss, rss_bypass_temperature_k=bypass_t,
                             rss_bypass_bubble_margin_pa=bypass_margin, rss_mixer_bubble_margin_pa=mixed_margin)
        inlet_a = self.absorber_inlet(mea, blocks.get("lvc_liquid", blocks["lean"])[0] / mea,
                                      scalar("blower_outlet_temperature"))
        boil = blocks["boil"] + blocks.get("lvc_vapor_flow", 0.)
        mixed_vapor = blocks.get("lvc_mixed_temperature", blocks["reboiler_temperature"])[0]
        inlet_s = np.r_[mixed_liquid, boil, scalar("mixer_temperature"), mixed_vapor, pressure]
        audits = {}
        for name, column, profile, inlet, geometry in (
            ("absorber", self.absorber, a, inlet_a, absorber_geometry),
            ("stripper", self.stripper.column, s, inlet_s, stripper_geometry),
        ):
            area = None if geometry is None else np.pi * geometry[1]**2 / 4
            audits[name] = column.hydraulic_audit(profile, inlet, area)
        branch, reynolds_accepted, hydraulic_ok = self._hydraulic_certificate(audits)
        temperature_values = np.r_[a[4:6].ravel(), s[4:6].ravel(), t_hot, t_flash,
                                   *(scalar(name) for name in ("lean_cold", "trim_inlet_temperature",
                                       "overhead_mixed_temperature", "reboiler_temperature", "mixer_temperature",
                                       "blower_outlet_temperature"))]
        return dict(
            **rss_audit,
            **{f"{name}_relative_material_error": float(error) for name, error in material.items()},
            **{f"{name}_energy_residual_w": float(error) for name, error in energy.items()},
            flash_charge_defect=charge, reflux_mixer_charge_defect=mixer_charge,
            condenser_charge_defect=condenser_charge, flash_branch=self.flash_branch,
            flash_bubble_pressure_pa=flash_bubble_pa, rich_hx_path_min_pressure_margin_pa=hx_path_margin,
            re_l_branch=branch, hydraulic_audit=audits, flood_max=self.flood_max,
            re_l_min_enforced=self.enforce_re_l_min, flash_vapor_fraction=float(sum(flashed_vapor) / sum(rich)),
            stripper_re_l_min_enforced=self.enforce_stripper_re_l_min,
            absorber_re_l_max_enforced=self.enforce_absorber_re_l_max,
            reynolds_regime_accepted=reynolds_accepted,
            commercial_temperature_range_k=(float(min(temperature_values)), float(max(temperature_values))),
            commercial_accepted=bool(
                phase_ok and max(material.values()) <= TOLERANCE
                and max(charge, mixer_charge, condenser_charge) <= TOLERANCE
                and max(map(abs, energy.values())) <= min(1., 1e-4 * scalar("reboiler_duty"))
                and bubble_margin >= RICH_BUBBLE_MARGIN - pressure_tolerance and hx_path_margin > 0.
                and min(temperature_values) >= self.temperature_min
                and max(temperature_values) <= TEMPERATURE_MAX and hydraulic_ok
            ),
        )
