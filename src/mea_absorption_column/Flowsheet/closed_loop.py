"""Simultaneous absorber–stripper recycle, fixed capture and duty optimization."""

from pathlib import Path

import casadi as ca
import numpy as np
from scipy.optimize import brentq, root

from ..column import _co2_direction_accepted, _conserved_grid
from ..Thermodynamics.reactive_bundle import BULK_VAPOR, engine_liquid, engine_pure_water_liquid, engine_vapor
from .stripper import CO2_KG_MOL, Equations, PackedColumn, Stripper, TOLERANCE
from .units import (
    CONDENSER_TEMPERATURE, TEMPERATURE_CEILING, TEMPERATURE_MAX, TEMPERATURE_MIN, bubble_seed,
    exchanger_enthalpies, liquid_flow, makeup_trim_rows, phase_at, rich_pump_work,
)


def declared_diffusion(record):
    def diffusion(temperature):
        return ca.vertcat(record["co2_prefactor_m2_s"] * ca.exp(
            -record["co2_activation_j_mol"] / (record["gas_constant_j_mol_k"] * temperature)),
            *record["other_species_m2_s"])
    return diffusion


def bubble_pressure(liquid, vapor, temperature, feed, pressure):
    """Incipient binary vapor pressure at fixed T and analytical liquid feed."""
    def residual(values):
        y = 1. / (1. + np.exp(-values[0]))
        p = pressure * np.exp(values[1])
        lf = np.asarray(liquid.fugacities([temperature, p, *feed])).ravel()
        vf = np.asarray(vapor.fugacities([temperature, p, y, 1. - y])).ravel()
        return np.log(vf / lf)

    solution = root(residual, [-2., 0.], tol=1e-9)
    if max(abs(solution.fun)) > TOLERANCE:
        raise ValueError(f"Rich stream bubble pressure residual {solution.fun} at T={temperature} K")
    return float(pressure * np.exp(solution.x[1]))


class ClosedLoop:
    def __init__(self, dataset, inputs, pressure, *, absorber_nodes=17, stripper_nodes=17,
                 approach=10., capture=.9, fixed_mea=None, water_ratio=None, absorber_film="enhancement_reference",
                 stripper_film="enhancement_reference", loading=.25, wall_limit_s=300., warm=None,
                 hx_mode="hot_approach"):
        dataset = Path(dataset)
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
        self.capture, self.fixed_mea = capture, fixed_mea
        co2, mea, water = inputs["liquid_feed_mol_s"]
        self.ratio = (self.liquid.molar_masses[1] / self.liquid.molar_masses[2] * .7 / .3
                      if water_ratio is None else water_ratio)
        mea = mea if fixed_mea is None else fixed_mea
        seed_loading = loading if warm is None else warm["lean"][0] / warm["mea"][0]
        inlet = self.absorber_inlet(mea, seed_loading)
        diffusion = declared_diffusion(inputs["species_diffusivity_model"])
        grid, coolers = _conserved_grid(inputs["height_m"],
            {"nodes": absorber_nodes, "end_clustering": 1.}, {"metadata": inputs})
        self.absorber = PackedColumn(self.liquid, self.vapor, np.asarray(inlet).ravel(),
                                     grid, inputs["area_m2"], inputs["packing"], diffusion,
                                     film=absorber_film, coolers=coolers)
        self.energy_scale = 1e5
        from ..Thermodynamics.reactive_bundle import engine_stripper_vapor
        if warm is None:
            af = self.absorber.seed(np.asarray(inlet).ravel(), seed_loading * mea + capture * self.gas[0],
                                    self.ratio * mea, (1 - capture) * self.gas[0], self.tl + 10.)
            self.seed = dict(absorber=af, mea=[mea])
            system = Equations()
            self.add_absorber(system, seed_loading)
            absorber = system.solve(wall_limit_s)
            self.initialization = {"absorber": absorber}
            self.seed = absorber["blocks"]
        else:
            self.initialization = {}
            self.seed = warm
        m = self.seed["mea"][0]
        bottom = self.seed["absorber"][:, 0]
        rich = np.r_[bottom[0], m, bottom[1]]
        vapor = engine_stripper_vapor(dataset)
        if warm is None:
            tr, _ = bubble_seed(self.liquid, vapor, pressure, ca.DM([seed_loading * m, m, rich[2]]))
            rich_hot = tr - approach if hx_mode == "hot_approach" else tr - 10.
        else:
            rich_hot = warm["rich_hot"][0]
        self.stripper = Stripper(dataset, pressure, rich, rich_hot, seed_loading, diffusion, nodes=stripper_nodes,
                                 film=stripper_film, liquid=self.liquid, warm=warm)
        if warm is None:
            stripper = self.stripper.solve(wall_limit_s)
            self.initialization["stripper"] = stripper
            self.seed.update(stripper["blocks"])
            lean = np.r_[self.seed["lean"][0], m, self.seed["lean"][1]]
            tr = self.seed["reboiler_temperature"][0]

            def exchange(trim):
                a, b, c, d = exchanger_enthalpies(self.liquid, pressure, ca.DM(rich), ca.DM(lean),
                                                  bottom[4], rich_hot, tr, trim)
                return float(c - d - b + a)

            trim = brentq(exchange, TEMPERATURE_MIN + 5, tr)
            self.seed.update(rich_hot=[rich_hot], lean_cold=[trim],
                             makeup=[self.ratio * m - lean[2]], trim_duty=[-1e5])

    def absorber_inlet(self, mea, loading):
        return ca.vertcat(loading * mea, mea, self.ratio * mea, ca.DM(self.gas), self.tl, self.tv, self.pa)

    def add_absorber(self, system, loading):
        m0 = self.seed["mea"][0]
        m = system.variable("mea", self.seed["mea"], m0, m0 * 1e-6)
        a = self.absorber.add(system, "absorber", self.absorber_inlet(m, loading), self.seed["absorber"])
        if self.fixed_mea is None:
            system.add(a[2, -1] - (1 - self.capture) * self.gas[0], self.gas[0])
        else:
            system.add(m - self.fixed_mea, m0)
        return a, m

    def solve(self, loading=None, *, wall_limit_s=300., objective_scale=1.):
        system = Equations()
        optimum = loading is None
        if optimum:
            alpha_seed = self.seed["lean"][0] / self.seed["mea"][0]
            loading = system.variable("loading", [alpha_seed], 1., .14, .38)
        a, m = self.add_absorber(system, loading)
        t_rich, t_lean = (system.variable(name, self.seed[name], 300., TEMPERATURE_MIN, TEMPERATURE_MAX)
                          for name in ("rich_hot", "lean_cold"))
        makeup = system.variable("makeup", self.seed["makeup"], max(1., abs(self.seed["makeup"][0])))
        trim = system.variable("trim_duty", self.seed["trim_duty"], self.energy_scale)
        bottom, top = a[:, 0], a[:, -1]
        rich_pair = bottom[:2]
        lean, tr, qr, _, prod, _ = self.stripper.add(system, rich_pair, t_rich, loading, m)
        rich, lean_full = liquid_flow(rich_pair, m), liquid_flow(lean, m)
        hc, hh, lh, lc = exchanger_enthalpies(self.liquid, self.pressure, rich, lean_full,
                                              bottom[4], t_rich, tr, t_lean)
        system.add(lh - lc - hh + hc, self.energy_scale)
        if self.hx_mode == "hot_approach":
            system.add(tr - t_rich - self.approach, 100.)
        elif self.hx_mode == "cold_approach":
            system.add(t_lean - bottom[4] - self.approach, 100.)
        else:
            hot, cold = tr - t_rich, t_lean - bottom[4]
            # The logarithmic mean has a continuous equal-approach limit.
            ratio = (hot - cold) / cold
            lmtd = ca.if_else(ca.fabs(ratio) < 1e-6, cold * (1. + ratio / 2.), cold * ratio / ca.log1p(ratio))
            system.add(lh - lc - self.approach * lmtd, self.energy_scale)
        makeup_row, trim_row = makeup_trim_rows(
            self.liquid, self.water, self.absorber_inlet(m, loading)[:3], self.tl, top[6], lean[1], lc, makeup, trim)
        system.add(makeup_row, self.ratio * self.seed["mea"][0])
        system.add(trim_row, self.energy_scale)
        duty = qr / (prod[0] * CO2_KG_MOL * 1e6)
        if not np.isfinite(objective_scale) or objective_scale <= 0.:
            raise ValueError("Objective scale must be finite positive")
        result = system.solve(wall_limit_s, objective_scale * duty if optimum else 0., warm=self.seed)
        if optimum:
            result["objective_scale"] = objective_scale
            dual = result["scaled_kkt_stationarity_inf"]
            result["duty_kkt_stationarity_inf"] = dual / objective_scale if dual is not None else None
        result["initialization"] = self.initialization
        try:
            result.update(self.certificate(result["blocks"]))
        except (ValueError, RuntimeError) as error:
            result.update(plant_accepted=False, certificate_error=str(error))
        return result

    def certificate(self, blocks):
        a = blocks["absorber"]
        m, t_rich, t_lean, makeup, trim, qr, qc, tr = [
            blocks[name][0] for name in ("mea", "rich_hot", "lean_cold", "makeup", "trim_duty",
                                       "reboiler_duty", "condenser_duty", "reboiler_temperature")]
        bottom, top = a[:, 0], a[:, -1]
        rich = np.r_[bottom[0], m, bottom[1]]
        clean = np.r_[top[2:4], self.gas[2:]]
        product = blocks["product"]
        lean = blocks["lean"]
        battery = self.stripper.certificate(blocks, rich, t_rich)
        pump = float(rich_pump_work(self.liquid, bottom[4], bottom[6], self.pressure, ca.DM(rich)))
        cooling = sum(float(
            phase_at(self.liquid, a[4, k], a[6, k], ca.DM([a[0, k], m, a[1, k]]))[-1]
            - phase_at(self.liquid, a[4, k + 1], a[6, k + 1], ca.DM([a[0, k + 1], m, a[1, k + 1]]))[-1]
        ) for k in self.absorber.coolers)
        gas_h = float(phase_at(self.vapor, self.tv, self.pa, ca.DM(self.gas))[-1])
        clean_h = float(phase_at(self.vapor, top[5], top[6], ca.DM(clean))[-1])
        product_h = float(phase_at(self.stripper.vapor, CONDENSER_TEMPERATURE,
                                   blocks["stripper"][6, -1], ca.DM(product))[-1])
        makeup_h = makeup * float(phase_at(self.water, CONDENSER_TEMPERATURE, top[6], 1.)[-1])
        energy = gas_h + makeup_h + qr + qc + trim + cooling + pump - clean_h - product_h
        material = float(np.max(abs((self.gas + np.r_[0., makeup, 0., 0.]
                                    - clean - np.r_[product, 0., 0.]) / self.gas)))
        charge = max(self.absorber.charge_defect(a, m), battery["battery_charge_defect"])
        pinch = t_lean - bottom[4]
        margin = min(battery["battery_temperature_margin_k"], TEMPERATURE_CEILING - max(np.max(a[4:6]), t_lean))
        return dict(**battery, plant_energy_residual_w=float(energy), plant_relative_material_error=material,
                    plant_charge_defect=float(charge), plant_temperature_margin_k=float(margin),
                    rich_pump_work_w=pump, intercooler_duty_w=float(cooling),
                    rich_hot_bubble_pressure_defect_pa=bubble_pressure(self.liquid, self.stripper.vapor,
                                                                       t_rich, rich, self.pressure) - self.pressure,
                    cold_end_approach_k=float(pinch), hot_end_approach_k=float(tr-t_rich),
                    loading_lean=float(lean[0] / m), loading_rich=float(rich[0] / m),
                    capture_fraction=float(1. - clean[0] / self.gas[0]),
                    plant_accepted=bool(battery["battery_accepted"] and _co2_direction_accepted(a, "absorber")
                                        and margin >= 0 and abs(energy) <= min(1., 1e-4 * qr)
                                        and material <= TOLERANCE and charge <= TOLERANCE and pinch >= 1.))
