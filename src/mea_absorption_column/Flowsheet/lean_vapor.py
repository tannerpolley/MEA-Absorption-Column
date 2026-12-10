"""Adiabatic lean flash and single-stage vapor return on the stripper property datum."""

import casadi as ca
import numpy as np
from scipy.optimize import brentq, least_squares

from .compression import ISENTROPIC_EFFICIENCY, MAX_DISCHARGE_K
from .units import (
    COMMERCIAL_ENERGY_SCALE, COMMERCIAL_PRESSURE_SCALE, FLASH_FLOW_SCALES,
    TEMPERATURE_MAX, VAPOR_FRACTION_MIN, bubble_seed, flash_rows, liquid_flow, phase_at,
    vapor_composition, vapor_fugacity_gap,
)

PRESSURE_BOUNDS_PA = (100e3, 219e3)
MIN_PRESSURE_DROP_PA = 1e3
MAX_PRESSURE_RATIO = 2.
MIN_FLASH_BETA = 1e-6
MIN_TEMPERATURE_K = 330.
MIN_SHAFT_WORK_W = 1.
MIN_DRUM_VELOCITY_M_S = 1e-3
MIN_DRUM_DIAMETER_M = 1e-2
MIN_DRUM_VOLUME_M3 = 1e-2
SOUDERS_BROWN_M_S = .101
PUMP_EFFICIENCY = .75
WORK_SCALE_W = 1e5


def _caloric(callback, t, p, flow):
    return ca.sum1(flow) * callback(ca.vertcat(t, p, flow))


def drum_rows(velocity, diameter, volume, rho_l, rho_v, v_l, v_v):
    return (
        velocity**2 * rho_v - SOUDERS_BROWN_M_S**2 * (rho_l - rho_v),
        np.pi * velocity * diameter**2 - 4 * v_v,
        volume - 3 * np.pi * diameter**3 / 4 - 180 * v_l,
    )


class LeanVaporCompression:
    def __init__(self, liquid, vapor):
        self.liquid, self.vapor = liquid, vapor
        self.caloric = vapor.caloric_callback("lvc_caloric")

    @staticmethod
    def _volume_density(phase, temperature, pressure, flow):
        state = phase.state_values(ca.vertcat(temperature, pressure, flow))
        amounts = state[:phase.amount_count] if phase.amount_count else flow
        volume = ca.sum1(amounts) / state[phase.output_index["molar-density"]]
        return volume, ca.dot(amounts, ca.DM(phase.molar_masses)) / volume

    def evaluate(self, pressure, mea, lean, boil, tr, p, t, y, beta, pair, ts, tout, tm, th):
        liquid, vapor = self.liquid, self.vapor
        kettle = liquid_flow(lean, mea)
        flashed = liquid_flow(pair, mea)
        kettle_h = phase_at(liquid, tr, pressure, kettle)[-1]
        rows, flow, flash_h = flash_rows(liquid, vapor, p, kettle, kettle_h, t, y, beta, 0., pair, branch="active")
        suction = _caloric(self.caloric, t, p, flow)
        ideal = _caloric(self.caloric, ts, pressure, flow)
        discharge = _caloric(self.caloric, tout, pressure, flow)
        work = discharge[0] - flash_h
        v_l, rho_l = self._volume_density(liquid, t, p, flashed)
        v_v, rho_v = self._volume_density(vapor, t, p, flow)
        boost = v_l * (pressure - p) / PUMP_EFFICIENCY
        bottom = boil + flow
        bottom_h = phase_at(vapor, tm, pressure, bottom)[-1]
        boil_h = phase_at(vapor, tr, pressure, boil)[-1]
        flash_liquid_h = phase_at(liquid, t, p, flashed)[-1]
        hot_h = phase_at(liquid, th, pressure, flashed)[-1]
        return dict(
            flash_rows=rows, vapor_flow=flow, discharge_enthalpy=discharge[0],
            bottom_flow=bottom, work=work, boost=boost, v_l=v_l, rho_l=rho_l, v_v=v_v, rho_v=rho_v,
            entropy=ideal[1] - suction[1], efficiency=ISENTROPIC_EFFICIENCY * work - (ideal[0] - flash_h),
            bottom_energy=bottom_h - boil_h - discharge[0],
            boost_energy=hot_h - flash_liquid_h - boost,
        )

    def seed(self, pressure, flash_pressure, warm):
        m = warm["mea"][0]
        lean, boil = warm["lean"], ca.DM(warm["boil"])
        kettle = liquid_flow(lean, m)
        tr, _ = bubble_seed(self.liquid, self.vapor, pressure, kettle, temperature_min=MIN_TEMPERATURE_K)
        t0, composition = bubble_seed(self.liquid, self.vapor, flash_pressure, kettle,
                                      temperature_min=MIN_TEMPERATURE_K)
        kettle_h = phase_at(self.liquid, tr, pressure, kettle)[-1]
        pair_total = float(ca.sum1(kettle[[0, 2]]))

        def flash(values):
            t, y, beta = values
            pair = ca.DM(lean) - pair_total * beta * vapor_composition(y)
            rows, flow, h = flash_rows(self.liquid, self.vapor, flash_pressure, kettle, kettle_h,
                                      t, y, beta, 0., pair, branch="active")
            return rows, flow, h, pair

        def residual(values):
            rows, _, _, _ = flash(values)
            return np.asarray(ca.vertcat(rows[1], rows[2] / WORK_SCALE_W)).ravel()

        maximum_beta = min(.05, lean[0] / pair_total, lean[1] / pair_total) * .9
        split = least_squares(residual, [t0, composition[0], min(.001, maximum_beta / 2)],
                             bounds=([MIN_TEMPERATURE_K, VAPOR_FRACTION_MIN, MIN_FLASH_BETA],
                                     [tr, 1. - VAPOR_FRACTION_MIN, maximum_beta]),
                             xtol=1e-12, ftol=1e-12, gtol=1e-12)
        if max(abs(split.fun)) > 1e-7:
            raise ValueError(f"Shallow lean flash seed residual {split.fun} at {flash_pressure:g} Pa")
        t, y, beta = split.x
        _, flow, flash_h, pair = flash(split.x)
        suction = _caloric(self.caloric, t, flash_pressure, flow)
        outlet = lambda temperature: _caloric(self.caloric, temperature, pressure, flow)
        ts = brentq(lambda temperature: float(outlet(temperature)[1] - suction[1]), t, MAX_DISCHARGE_K)
        work = float((outlet(ts)[0] - flash_h) / ISENTROPIC_EFFICIENCY)
        tout = brentq(lambda temperature: float(outlet(temperature)[0] - flash_h - work), ts, MAX_DISCHARGE_K)
        mixed_h = phase_at(self.vapor, tr, pressure, boil)[-1] + flash_h + work
        tm = brentq(lambda temperature: float(phase_at(self.vapor, temperature, pressure, flow + boil)[-1]
                                             - mixed_h), MIN_TEMPERATURE_K, TEMPERATURE_MAX)
        flashed = liquid_flow(pair, m)
        v_l, rho_l = self._volume_density(self.liquid, t, flash_pressure, flashed)
        v_v, rho_v = self._volume_density(self.vapor, t, flash_pressure, flow)
        hot_h = phase_at(self.liquid, t, flash_pressure, flashed)[-1] + v_l * (pressure - flash_pressure) / PUMP_EFFICIENCY
        th = brentq(lambda temperature: float(phase_at(self.liquid, temperature, pressure, flashed)[-1]
                                             - hot_h), MIN_TEMPERATURE_K, tr)
        velocity = SOUDERS_BROWN_M_S * np.sqrt(float((rho_l - rho_v) / rho_v))
        diameter = np.sqrt(4 * float(v_v) / (np.pi * velocity))
        volume = 3 * np.pi * diameter**3 / 4 + 180 * float(v_l)
        return dict(
            lvc_flash_pressure=[flash_pressure], lvc_flash_temperature=[t], lvc_vapor_fraction=[y], lvc_beta=[beta],
            lvc_liquid=np.asarray(pair).ravel(), lvc_vapor_flow=np.asarray(flow).ravel(),
            lvc_isentropic_temperature=[ts], lvc_discharge_temperature=[tout], lvc_mixed_temperature=[tm],
            lvc_lean_hot_temperature=[th], lvc_work=[work], lvc_drum_velocity=[velocity],
            lvc_drum_diameter=[diameter], lvc_drum_volume=[volume],
        )

    def build(self, system, seed, pressure, flash_pressure, mea, lean, boil, tr):
        def scalar(name, scale, low, high=np.inf):
            return system.variable(f"lvc_{name}", seed[f"lvc_{name}"], scale, low, high)

        t = scalar("flash_temperature", 100., MIN_TEMPERATURE_K, TEMPERATURE_MAX)
        y = scalar("vapor_fraction", 1., VAPOR_FRACTION_MIN, 1. - VAPOR_FRACTION_MIN)
        beta = scalar("beta", .001, MIN_FLASH_BETA, 1. - MIN_FLASH_BETA)
        pair = system.variable("lvc_liquid", seed["lvc_liquid"], FLASH_FLOW_SCALES,
                               np.asarray(FLASH_FLOW_SCALES) * 1e-6)
        # With the total flow and both composition factors positive, neither vapor component can vanish.
        flow = system.variable("lvc_vapor_flow", seed["lvc_vapor_flow"], (10., 50.), (1e-10, 1e-10))
        ts = scalar("isentropic_temperature", 100., MIN_TEMPERATURE_K, MAX_DISCHARGE_K)
        tout = scalar("discharge_temperature", 100., MIN_TEMPERATURE_K, MAX_DISCHARGE_K)
        tm = scalar("mixed_temperature", 100., MIN_TEMPERATURE_K, TEMPERATURE_MAX)
        th = scalar("lean_hot_temperature", 100., MIN_TEMPERATURE_K, TEMPERATURE_MAX)
        work = scalar("work", WORK_SCALE_W, MIN_SHAFT_WORK_W)
        velocity = scalar("drum_velocity", 1., MIN_DRUM_VELOCITY_M_S)
        diameter = scalar("drum_diameter", 1., MIN_DRUM_DIAMETER_M)
        volume = scalar("drum_volume", 100., MIN_DRUM_VOLUME_M3)
        state = self.evaluate(pressure, mea, lean, boil, tr, flash_pressure, t, y, beta, pair, ts, tout, tm, th)
        for row, scale, name in zip(state["flash_rows"], (FLASH_FLOW_SCALES, 1., COMMERCIAL_ENERGY_SCALE),
                                    ("material", "vle", "energy"), strict=True):
            system.add(row, scale, name=f"lvc_flash_{name}")
        system.add(flow - state["vapor_flow"], [10., 50.], name="lvc_vapor_component_flows")
        for key, scale in (("entropy", WORK_SCALE_W / TEMPERATURE_MAX), ("efficiency", WORK_SCALE_W),
                           ("bottom_energy", WORK_SCALE_W), ("boost_energy", WORK_SCALE_W)):
            system.add(state[key], scale, name=f"lvc_{key}")
        system.add(work - state["work"], WORK_SCALE_W, name="lvc_shaft_work")
        for row, scale, name in zip(
            drum_rows(velocity, diameter, volume, state["rho_l"], state["rho_v"], state["v_l"], state["v_v"]),
            (10., 1., 100.), ("velocity", "diameter", "volume"), strict=True,
        ):
            system.add(row, scale, name=f"lvc_drum_{name}_balance")
        system.add(pressure - flash_pressure, COMMERCIAL_PRESSURE_SCALE,
                   lbg=MIN_PRESSURE_DROP_PA, ubg=np.inf, name="lvc_pressure_gap_pa")
        system.add(pressure - MAX_PRESSURE_RATIO * flash_pressure, COMMERCIAL_PRESSURE_SCALE,
                   lbg=-np.inf, ubg=0., name="lvc_pressure_ratio_limit")
        return pair, boil + flow, tm, dict(
            lvc_lean_hot_temperature_k=th, lvc_flash_pressure_pa=flash_pressure, lvc_flash_temperature_k=t,
            lvc_isentropic_temperature_k=ts, lvc_discharge_temperature_k=tout, lvc_mixed_temperature_k=tm,
            lvc_shaft_work_w=work, lvc_boost_work_w=state["boost"], lvc_liquid_volume_m3_s=state["v_l"],
            lvc_suction_volume_m3_s=state["v_v"], lvc_drum_volume_m3=volume,
            lvc_pressure_ratio=pressure / flash_pressure, lvc_flash_beta=beta, lvc_vapor_flow_mol_s=flow,
            kettle_loading=lean[0] / mea,
        )

    def certificate(self, blocks, pressure, mea, tolerance, bubble_pressure, charge_defect):
        liquid, vapor = self.liquid, self.vapor
        scalar = lambda name: float(blocks[name][0])
        p = scalar("lvc_flash_pressure")
        t = scalar("lvc_flash_temperature")
        ts, tout, tm, th = (scalar(f"lvc_{name}_temperature") for name in ("isentropic", "discharge", "mixed", "lean_hot"))
        tr, qr = scalar("reboiler_temperature"), scalar("reboiler_duty")
        kettle = np.r_[blocks["lean"][0], mea, blocks["lean"][1]]
        flashed = np.r_[blocks["lvc_liquid"][0], mea, blocks["lvc_liquid"][1]]
        flow = blocks["lvc_vapor_flow"]
        boil = blocks["boil"]
        bottom = blocks["stripper"][:, 0]
        y, beta, shaft = (scalar(f"lvc_{name}") for name in ("vapor_fraction", "beta", "work"))

        def h(phase, temperature, pressure_pa, feed):
            return float(phase_at(phase, temperature, pressure_pa, ca.DM(feed))[-1])

        def s(temperature, pressure_pa, feed):
            return float(_caloric(self.caloric, temperature, pressure_pa, ca.DM(feed))[1])

        kettle_h = h(liquid, tr, pressure, kettle)
        flash_h = h(liquid, t, p, flashed)
        suction_h = h(vapor, t, p, flow)
        discharge_h = h(vapor, tout, pressure, flow)
        ideal_h = h(vapor, ts, pressure, flow)
        actual_work = discharge_h - suction_h
        v_l, rho_l = map(float, self._volume_density(liquid, t, p, ca.DM(flashed)))
        v_v, rho_v = map(float, self._volume_density(vapor, t, p, ca.DM(flow)))
        boost = v_l * (pressure - p) / PUMP_EFFICIENCY
        liquid_at_feed_h = brentq(lambda temp: h(liquid, temp, p, kettle) - kettle_h, MIN_TEMPERATURE_K, TEMPERATURE_MAX)
        all_liquid_bubble = bubble_pressure(liquid, vapor, liquid_at_feed_h, kettle, p)
        hot_lean_margin = min(pressure - bubble_pressure(liquid, vapor, temp, flashed, pressure)
                              for temp in np.linspace(scalar("lean_cold"), th, 5))
        log_gap = np.asarray(vapor_fugacity_gap(liquid, vapor, t, p, ca.DM(flashed), ca.DM(flow))).ravel()
        entropy_residual = s(ts, pressure, flow) - s(t, p, flow)
        efficiency_residual = ISENTROPIC_EFFICIENCY * actual_work - (ideal_h - suction_h)
        phases = {}
        for name, temp, pressure_pa, feed in (
            ("suction", t, p, flow), ("isentropic", ts, pressure, flow), ("discharge", tout, pressure, flow),
            ("mixed", tm, pressure, flow + boil),
        ):
            phases[name] = vapor.condensation_stability((temp, pressure_pa, *feed), [.001, .999])

        energy = dict(
            lean_flash=flash_h + suction_h - kettle_h,
            kettle=kettle_h + h(vapor, tr, pressure, boil)
                   - h(liquid, bottom[4], pressure, np.r_[bottom[0], mea, bottom[1]]) - qr,
            bottom_mixer=h(vapor, tm, pressure, flow + boil) - h(vapor, tr, pressure, boil) - discharge_h,
            booster=h(liquid, th, pressure, flashed) - flash_h - boost,
            shaft_work=shaft - actual_work,
        )
        materials = dict(
            lean_flash=float(max(abs((flashed + np.r_[flow[0], 0., flow[1]] - kettle) / kettle))),
            vapor_split=float(max(abs((flow - beta * sum(kettle[[0, 2]]) * np.array([y, 1. - y])) / flow))),
            kettle=float(max(abs((kettle[[0, 2]] + boil - bottom[:2]) / bottom[:2]))),
            bottom_mixer=float(max(abs((bottom[2:4] - boil - flow) / (boil + flow)))),
        )
        charge = max(charge_defect(liquid, t, p, flashed), charge_defect(liquid, th, pressure, flashed))
        drum = tuple(map(float, drum_rows(scalar("lvc_drum_velocity"), scalar("lvc_drum_diameter"),
                                         scalar("lvc_drum_volume"), rho_l, rho_v, v_l, v_v)))
        energy_tolerance = min(1., 1e-4 * qr)
        compressor_tolerance = min(1., 1e-4 * shaft)
        phases_ok = all(audit["completed"] and audit["descent"] == "no_witness" for audit in phases.values())
        accepted = (
            max(materials.values()) <= tolerance and charge <= tolerance and max(abs(log_gap)) <= tolerance
            and max(map(abs, energy.values())) <= energy_tolerance and abs(energy["shaft_work"]) <= compressor_tolerance
            and abs(efficiency_residual) <= compressor_tolerance
            and ts * abs(entropy_residual) / ISENTROPIC_EFFICIENCY <= compressor_tolerance
            and abs(bottom[5] - tm) <= 100. * tolerance
            and min(flow) > 0. and min(flashed) > 0. and rho_l > rho_v and flow[1] > flow[0]
            and MIN_FLASH_BETA <= beta and shaft >= MIN_SHAFT_WORK_W
            and PRESSURE_BOUNDS_PA[0] <= p <= PRESSURE_BOUNDS_PA[1]
            and pressure - p >= MIN_PRESSURE_DROP_PA - COMMERCIAL_PRESSURE_SCALE * tolerance
            and pressure - MAX_PRESSURE_RATIO * p <= COMMERCIAL_PRESSURE_SCALE * tolerance
            and tr > t and tr > th and all_liquid_bubble > p and hot_lean_margin > 0. and phases_ok
            and max(abs(value / scale) for value, scale in zip(drum, (10., 1., 100.), strict=True)) <= tolerance
        )
        return dict(
            accepted=bool(accepted), energy_residuals_w=energy, relative_material_errors=materials, charge_defect=charge,
            efficiency_residual_w=efficiency_residual, entropy_residual_w_k=entropy_residual,
            vapor_stability=phases, flash_log_fugacity_defects=log_gap, liquid_only_temperature_k=liquid_at_feed_h,
            liquid_only_bubble_margin_pa=all_liquid_bubble - p, lean_hx_min_pressure_margin_pa=hot_lean_margin,
            drum_sizing_residuals=drum, suction_volume_m3_s=v_v, liquid_volume_m3_s=v_l,
            suction_water_mole_fraction=flow[1] / sum(flow), shaft_work_w=actual_work, boost_work_w=boost,
            discharge_enthalpy_w=discharge_h, lean_hx_inlet_temperature_k=th, kettle_loading=kettle[0] / mea,
        )
