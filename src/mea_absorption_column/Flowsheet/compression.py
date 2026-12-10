"""Seven-stage B31B compression and dehydration on the neutral CO₂/H₂O datum."""

import casadi as ca
import numpy as np
from scipy.optimize import brentq

from ..Thermodynamics.solvent_inputs import NativeEvaluationFailure
from .units import CONDENSER_TEMPERATURE, condenser_seed, vapor_composition, vapor_fugacity_gap

SUCTION_BOUNDS_PA = (105e3, 250e3)
WET_END_PA, DRY_START_PA, DELIVERY_PA = 2.82e6, 2.69e6, 15.27e6
COOLER_TEMPERATURES = (CONDENSER_TEMPERATURE,) * 5 + (328.15, 303.15)
SUCTION_TEMPERATURES = (CONDENSER_TEMPERATURE, *COOLER_TEMPERATURES[:-1])
MAX_DISCHARGE_K = 399.5
ISENTROPIC_EFFICIENCY = .80
DRY_WATER_FRACTION = .0005
REGENERATION_J_KG = 5e6


def discharge_pressures(suction):
    return (
        *(suction * (WET_END_PA / suction) ** (i / 4) for i in range(1, 5)),
        *(DRY_START_PA * (DELIVERY_PA / DRY_START_PA) ** (i / 3) for i in range(1, 4)),
    )


def _port(temperature, pressure, flow):
    return ca.vertcat(temperature, pressure, flow)


def _dry_flow(wet):
    return ca.vertcat(wet[0], wet[0] * DRY_WATER_FRACTION / (1. - DRY_WATER_FRACTION))


def _knockout_streams(split):
    vapor_amount, liquid_amount, vapor_co2, liquid_co2 = ca.vertsplit(split)
    return (vapor_amount * vapor_composition(vapor_co2),
            liquid_amount * vapor_composition(liquid_co2))


class CompressionTrain:
    def __init__(self, vapor, liquid, water):
        self.vapor, self.liquid, self.water = vapor, liquid, water
        self.caloric = tuple(vapor.caloric_callback(f"compressor_{i}_caloric") for i in range(1, 8))
        self.water_kg_mol = water.molar_masses[0]

    def _stage(self, index, pin, pout, flow, ts, tout, split=None):
        tin, tcool = SUCTION_TEMPERATURES[index], COOLER_TEMPERATURES[index]
        hs_in = self.caloric[index](_port(tin, pin, flow))
        hs_s = self.caloric[index](_port(ts, pout, flow))
        hs_hot = self.caloric[index](_port(tout, pout, flow))
        amount = ca.sum1(flow)
        work = amount * (hs_hot[0] - hs_in[0])
        forward, drain, drain_h = flow, ca.DM.zeros(2), 0.
        cold_phase = self.liquid if index == 6 else self.vapor
        if split is not None:
            forward, drain = _knockout_streams(split)
            drain_h = split[1] * self.liquid(_port(tcool, pout, vapor_composition(split[3])))[-1]
            cold_h = split[0] * self.vapor(_port(tcool, pout, vapor_composition(split[2])))[-1]
        else:
            cold_h = cold_phase(_port(tcool, pout, forward))[-1]
        return dict(
            inlet_flow=flow, forward_flow=forward, drain_flow=drain, drain_h=drain_h, cold_h=cold_h,
            work=work, reject=amount * hs_hot[0] - cold_h - drain_h,
            isentropic_defect=amount * (hs_s[1] - hs_in[1]),
            efficiency_defect=ISENTROPIC_EFFICIENCY * work - amount * (hs_s[0] - hs_in[0]),
            entropy_rise=amount * (hs_hot[1] - hs_in[1]),
        )

    def _dryer(self, wet, dry):
        temperature = CONDENSER_TEMPERATURE
        removal = wet[1] - dry[1]
        removed_kg_s = removal * self.water_kg_mol
        regeneration = REGENERATION_J_KG * removed_kg_s
        aqueous_h = removal * self.water(_port(temperature, DRY_START_PA, 1.))[-1]
        wet_h = self.vapor(_port(temperature, WET_END_PA, wet))[-1]
        dry_h = self.vapor(_port(temperature, DRY_START_PA, dry))[-1]
        return dict(removal=removal, removed_kg_s=removed_kg_s, regeneration=regeneration,
                    aqueous_h=aqueous_h, reject=regeneration + wet_h - dry_h - aqueous_h)

    def seed(self, suction, feed):
        """Feasible temperatures and tie-line splits at a fixed condenser outlet."""
        pressures = discharge_pressures(suction)
        result = {}
        flow, pin = ca.DM(feed), suction
        for i, (pout, tin, caloric) in enumerate(zip(pressures, SUCTION_TEMPERATURES, self.caloric, strict=True)):
            name = f"compression_stage_{i + 1}"
            inlet = caloric(_port(tin, pin, flow))
            def solve_t(target, slot):
                def residual(temperature):
                    return float(caloric(_port(temperature, pout, flow))[slot] - target)
                try:
                    return brentq(residual, tin, MAX_DISCHARGE_K, xtol=1e-10)
                except (ValueError, RuntimeError) as exc:
                    raise NativeEvaluationFailure(
                        f"{name}: T bracket {tin, MAX_DISCHARGE_K} K, P={pout} Pa, flow={list(flow.full().ravel())}: {exc}"
                    ) from exc

            ts = solve_t(inlet[1], 1)
            h_s = caloric(_port(ts, pout, flow))[0]
            tout = solve_t(inlet[0] + (h_s - inlet[0]) / ISENTROPIC_EFFICIENCY, 0)
            result[f"{name}_temperature"] = np.array([ts, tout])
            if i < 4:
                forward, drain = condenser_seed(self.vapor, self.liquid, pout, flow.full().ravel())
                result[f"{name}_split"] = np.array([
                    forward.sum(), drain.sum(), forward[0] / forward.sum(), drain[0] / drain.sum(),
                ])
                flow = ca.DM(forward)
            if i == 3:
                flow = _dry_flow(flow)
            pin = DRY_START_PA if i == 3 else pout
        return result

    def _evaluate(self, suction, feed, blocks):
        """Evaluate native ports and unscaled quantities, without NLP row assembly."""
        pressures = discharge_pressures(suction)
        stages = []
        flow, pin = feed, suction
        for i, pout in enumerate(pressures):
            name = f"compression_stage_{i + 1}"
            ts, tout = ca.vertsplit(blocks[f"{name}_temperature"])
            split = blocks.get(f"{name}_split")
            stage = self._stage(i, pin, pout, flow, ts, tout, split)
            if i < 4:
                stage["fugacity_defect"] = vapor_fugacity_gap(
                    self.liquid, self.vapor, CONDENSER_TEMPERATURE, pout,
                    vapor_composition(split[3]), vapor_composition(split[2]))
            stages.append(dict(stage, pin=pin, pout=pout, ts=ts, tout=tout))
            flow = stage["forward_flow"]
            if i == 3:
                dry = _dry_flow(flow)
                dryer = self._dryer(flow, dry)
                flow = dry
            pin = DRY_START_PA if i == 3 else pout
        return stages, dryer

    @staticmethod
    def quantities(stages, dryer):
        return dict(
            shaft_work_w=sum(s["work"] for s in stages),
            intercooler_reject_w=sum(s["reject"] for s in stages[:-1]),
            aftercooler_reject_w=stages[-1]["reject"],
            teg_water_removed_kg_s=dryer["removed_kg_s"],
            teg_regeneration_w=dryer["regeneration"],
            teg_reject_w=dryer["reject"],
        )

    def build(self, system, suction, feed, suction_seed, feed_seed):
        initial = self.seed(suction_seed, feed_seed)
        nominal, nominal_dryer = self._evaluate(suction_seed, ca.DM(feed_seed), initial)
        blocks = {}
        for i, tin in enumerate(SUCTION_TEMPERATURES, 1):
            name = f"compression_stage_{i}"
            key = f"{name}_temperature"
            blocks[key] = system.variable(key, initial[key], 100., tin, MAX_DISCHARGE_K)
            if i <= 4:
                key = f"{name}_split"
                blocks[key] = system.variable(
                    key, initial[key], (400., max(1., initial[key][1]), 1., .01),
                    (1e-6, 0., .5, 1e-8), (np.inf, np.inf, 1. - 1e-8, .025),
                )
        stages, dryer = self._evaluate(suction, feed, blocks)
        for i, (stage, anchor) in enumerate(zip(stages, nominal, strict=True), 1):
            name = f"compression_stage_{i}"
            work_scale = float(anchor["work"])
            system.add(stage["isentropic_defect"], 8.314 * float(ca.sum1(anchor["inlet_flow"])),
                       name=f"{name}_entropy")
            system.add(stage["efficiency_defect"], work_scale, name=f"{name}_efficiency")
            if i <= 4:
                material = stage["forward_flow"] + stage["drain_flow"] - stage["inlet_flow"]
                system.add(material, np.asarray(anchor["inlet_flow"]), name=f"{name}_knockout_material")
                system.add(stage["fugacity_defect"], 1., name=f"{name}_knockout_fugacity")
        quantities = self.quantities(stages, dryer)
        fixed_inlet = self.quantities(nominal, nominal_dryer)
        # Each size is a bounded variable even when a trial violates the unit balances.
        for name, lower, upper in (
            ("shaft_work_w", 1e3, 1e8), ("teg_water_removed_kg_s", 1e-3 / 3600, 10.),
            ("aftercooler_reject_w", 1e3, 1e8),
            ("pipeline_co2_mol_s", 1e-3 / (3600 * self.vapor.molar_masses[0]), 1e4),
        ):
            if name == "pipeline_co2_mol_s":
                expression = stages[-1]["forward_flow"][0]
                typical = float(nominal[-1]["forward_flow"][0])
            else:
                expression, typical = quantities[name], float(fixed_inlet[name])
            size = system.variable(f"compression_{name}", typical, typical, lower, upper)
            system.add(size - expression, typical, name=f"compression_{name}_definition")
            quantities[name] = size
        quantities.update(compression_suction_pa=suction,
                          compression_stage_work_w=ca.vertcat(*(s["work"] for s in stages)),
                          compression_stage_heat_reject_w=ca.vertcat(*(s["reject"] for s in stages)),
                          compression_product_water_mol_s=stages[-1]["forward_flow"][1])
        return quantities

    def certificate(self, suction, feed, blocks):
        stages, dryer = self._evaluate(suction, ca.DM(feed), blocks)
        last = stages[-1]
        product, total_in = last["forward_flow"], ca.DM(feed)
        outgoing = product + sum(s["drain_flow"] for s in stages) + ca.vertcat(0., dryer["removal"])
        outlet_h = last["cold_h"] + sum(s["drain_h"] for s in stages) + dryer["aqueous_h"]
        quantities = {k: float(v) for k, v in self.quantities(stages, dryer).items()}
        net_in = quantities["shaft_work_w"] + quantities["teg_regeneration_w"]
        net_out = quantities["intercooler_reject_w"] + quantities["aftercooler_reject_w"] + quantities["teg_reject_w"]
        energy = float(self.vapor(_port(CONDENSER_TEMPERATURE, suction, feed))[-1] + net_in - net_out - outlet_h)
        material = float(ca.norm_inf((outgoing - total_in) / total_in))
        stage_results = []
        for i, stage in enumerate(stages):
            row = {k: np.asarray(v).ravel().tolist() if v.numel() > 1 else float(v)
                   for k, v in ((key, ca.DM(value)) for key, value in stage.items())}
            row["isentropic_work_defect_w"] = abs(row["isentropic_defect"]) * row["ts"] / ISENTROPIC_EFFICIENCY
            row["relative_material_defect"] = float(ca.norm_inf(
                (stage["forward_flow"] + stage["drain_flow"] - stage["inlet_flow"]) / stage["inlet_flow"]))
            energy_allowance = min(1., 1e-4 * row["work"])
            row["accepted"] = bool(
                row["work"] > 0. and row["reject"] > 0. and row["entropy_rise"] > 0.
                and row["isentropic_work_defect_w"] <= energy_allowance
                and abs(row["efficiency_defect"]) <= energy_allowance
                and row["relative_material_defect"] <= 1e-7
                and SUCTION_TEMPERATURES[i] <= row["ts"] <= row["tout"] <= MAX_DISCHARGE_K
                and (i >= 4 or (min(row["drain_flow"]) > 0. and max(map(abs, row["fugacity_defect"])) <= 1e-7))
            )
            stage_results.append(row)
        sizes = {k: float(blocks[f"compression_{k}"][0]) - v for k, v in (
            ("shaft_work_w", quantities["shaft_work_w"]), ("aftercooler_reject_w", quantities["aftercooler_reject_w"]),
            ("teg_water_removed_kg_s", quantities["teg_water_removed_kg_s"]),
            ("pipeline_co2_mol_s", float(product[0])),
        )} if "compression_shaft_work_w" in blocks else {}
        sizing_ok = all(abs(defect) <= (min(1., 1e-4 * quantities[key]) if key.endswith("_w")
                                        else 1e-7 * quantities.get(key, float(product[0])))
                        for key, defect in sizes.items())
        accepted = bool(SUCTION_BOUNDS_PA[0] <= suction <= SUCTION_BOUNDS_PA[1]
                        and all(s["accepted"] for s in stage_results)
                        and min(quantities.values()) > 0. and material <= 1e-7
                        and abs(energy) <= min(1., 1e-4 * net_out) and sizing_ok)
        return dict(compression_accepted=accepted, compression_stages=stage_results,
                    compression_certificate=dict(
                        quantities, energy_residual_w=energy, relative_material_error=material,
                        sizing_residuals=sizes, product_mol_s=np.asarray(product).ravel(),
                        boundary_out_mol_s=np.asarray(outgoing).ravel(), outlet_enthalpy_w=float(outlet_h),
                        net_utility_input_w=net_in - net_out, delivered_co2_fraction=float(product[0] / feed[0]),
                        dryer_aqueous_enthalpy_w=float(dryer["aqueous_h"]),
                        delivery_temperature_k=COOLER_TEMPERATURES[-1], delivery_pressure_pa=DELIVERY_PA))
