"""Evaluate the retained train against a fixed anchor and independent property references.

Run with a temporary uv overlay: --with CoolProp==7.2.0. CoolProp is used only
for this pure-CO₂ validation calculation.
"""

import argparse
from dataclasses import replace
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import root

import run
from mea_absorption_column.economics.mea_costing import capture_island_cost
from mea_absorption_column.Flowsheet.compression import (
    COOLER_TEMPERATURES, DELIVERY_PA, ISENTROPIC_EFFICIENCY, MAX_DISCHARGE_K,
    REGENERATION_J_KG, SUCTION_BOUNDS_PA, SUCTION_TEMPERATURES, CompressionTrain,
)
from mea_absorption_column.Flowsheet.economic_opt import EconomicProblem, _cost_inputs
from mea_absorption_column.Flowsheet.units import (
    CONDENSER_TEMPERATURE, condenser_tie_line, vapor_composition, vapor_fugacity_gap,
)
from mea_absorption_column.Thermodynamics.reactive_bundle import (
    engine_condenser_liquid, engine_pure_water_liquid, engine_stripper_vapor,
)
from mea_absorption_column.Thermodynamics.thermo_models import ensure_epcsaft_importable

PAPER = run.paper
DRY_STAGES = range(4, 7)
REFERENCE_SUCTION_PA = 185e3
REFERENCE_CO2_KG_H = 223_619.8061


def plant_cost(final, comp):
    spec = EconomicProblem(
        "stage3_full_7dof",
        boundary=run.CaptureIslandBoundary(include_compression_drying=True), compression_model="pressure_coupled",
    )
    source = replace(_cost_inputs(final["observables"], spec), compression=comp)
    design = final["design"]
    return float(capture_island_cost(
        source, *(design[key] for key in ("h_a_m", "d_a_m", "h_s_m", "d_s_m")),
        basis=spec.basis, boundary=spec.boundary,
    )["c_cap_usd_per_t"])


def pure_co2(train, stages):
    from CoolProp.CoolProp import PropsSI

    def prop(key, pair1, value1, pair2, value2):
        return PropsSI(key, pair1, value1, pair2, value2, "HEOS::CO2")

    def at(key, t, p):
        return prop(key, "T", t, "P", p)

    rows = []
    for i in DRY_STAGES:
        s = stages[i]
        flow = s["inlet_flow"]
        tin, tcold = SUCTION_TEMPERATURES[i], COOLER_TEMPERATURES[i]
        pin, pout, tout = (s[key] for key in ("pin", "pout", "tout"))
        h1 = at("Hmolar", tin, pin)
        h2s = prop("Hmolar", "P", pout, "Smolar", at("Smolar", tin, pin))
        work = (h2s - h1) / ISENTROPIC_EFFICIENCY
        h_cold = at("Hmolar", tcold, pout)
        phase = train.liquid if i == 6 else train.vapor
        density = float(phase([tcold, pout, *flow])[-2])
        rows.append(dict(
            stage=i + 1, mol_s=sum(flow), p_out_pa=pout, t_out_k=tout, t_cold_k=tcold,
            native_work_w=s["work"], pure_reference_work_w=sum(flow) * work,
            native_cooler_w=s["reject"], pure_reference_cooler_w=sum(flow) * (h1 + work - h_cold),
            pure_reference_hot_enthalpy_increase_j_mol=at("Hmolar", tout, pout) - h1,
            native_cold_density_mol_m3=density, pure_reference_cold_density_mol_m3=at("Dmolar", tcold, pout),
        ))
    return rows


def phase_diagnostics(train, stages, product):
    def at(phase, t, p, flow):
        state = (t, p, *flow)
        compiled, solved = phase.solve(state)
        report = phase._q.stability_test(compiled, solved)
        rho = float(phase(state)[-2])
        drho_dp = float(phase.first_actions(state, phase.state_observables[-1:], (1,))[0, 0])
        return dict(t_k=t, p_pa=p, density_mol_m3=rho, drho_dp_mol_m3_pa=drho_dp,
                    descent=report.descent, completed=report.completed, unresolved_trials=len(report.undecided))

    wet = []
    liquid_caloric = train.liquid.caloric_callback("knockout_liquid_gibbs")
    for i, stage in enumerate(stages[:4]):
        t, p = COOLER_TEMPERATURES[i], stage["pout"]
        check = at(train.vapor, t, p, stage["inlet_flow"])
        def gibbs(caloric, flow):
            h_s = caloric([t, p, *flow])
            return sum(flow) * float(h_s[0] - t * h_s[1])
        single_g = gibbs(train.caloric[i], stage["inlet_flow"])
        split_g = (gibbs(train.caloric[i], stage["forward_flow"])
                   + gibbs(liquid_caloric, stage["drain_flow"]))
        assert split_g < single_g
        wet.append(dict(check, split_minus_vapor_gibbs_w=split_g - single_g))
    dry = []
    for i in DRY_STAGES:
        s = stages[i]
        dry.extend((at(train.vapor, SUCTION_TEMPERATURES[i], s["pin"], s["inlet_flow"]),
                    at(train.vapor, s["tout"], s["pout"], s["forward_flow"])))
    dry.extend((at(train.liquid, COOLER_TEMPERATURES[-1], DELIVERY_PA, product),
                at(train.liquid, CONDENSER_TEMPERATURE, DELIVERY_PA, product),
                at(train.vapor, CONDENSER_TEMPERATURE, DELIVERY_PA, product)))
    for row in wet:
        assert row["descent"] == "resolved_descent" and row["completed"]
    for row in dry:
        assert row["descent"] == "no_witness" and row["completed"] and row["drho_dp_mol_m3_pa"] > 0.
    overlap = (
        np.asarray(train.caloric[-1]([CONDENSER_TEMPERATURE, DELIVERY_PA, *product]))
        - np.asarray(train.liquid.caloric_callback("overlap")([CONDENSER_TEMPERATURE, DELIVERY_PA, *product]))
    ).ravel()
    minimum_slopes = {}
    for phase, low, high in (
        (train.liquid, COOLER_TEMPERATURES[-1], CONDENSER_TEMPERATURE),
        (train.vapor, CONDENSER_TEMPERATURE, stages[-1]["tout"]),
    ):
        slopes = [
            phase.first_actions((t, DELIVERY_PA, *product), phase.state_observables[-1:], (1,))[0, 0]
            for t in np.linspace(low, high, 9)
        ]
        minimum_slopes[phase.kind] = float(min(slopes))
        assert minimum_slopes[phase.kind] > 0.
    return dict(wet_all_vapor=wet, dry_ports=dry, overlap_h_s_difference=overlap,
                final_cooling_path_min_drho_dp_mol_m3_pa=minimum_slopes)


def partition_check(train):
    # Spycher et al. (2003) Appendix A. Wiebe & Gaddy aqueous CO₂ at 40 °C,
    # and their CO₂-rich water fraction and aqueous CO₂ at 50 °C.
    pressure = 2.53e6
    _, liq_co2 = condenser_tie_line(train.vapor, train.liquid, pressure)
    def residual(fractions):
        vapor_co2, liquid_co2 = fractions
        return np.asarray(vapor_fugacity_gap(
            train.liquid, train.vapor, 323.15, pressure,
            vapor_composition(liquid_co2), vapor_composition(vapor_co2),
        )).ravel()

    measured_y, measured_x = .00620, .00774
    solution = root(residual, [1. - measured_y, measured_x])
    assert solution.success and np.linalg.norm(solution.fun, ord=np.inf) < 1e-10
    vapor_co2, liquid_co2 = solution.x
    return [
        dict(p_pa=pressure, t_k=313.15, native_x_co2=liq_co2, measured_x_co2=.009253),
        dict(p_pa=pressure, t_k=323.15, native_x_co2=liquid_co2, measured_x_co2=measured_x,
             native_y_water=1. - vapor_co2, measured_y_water=measured_y),
    ]


def envelope(train, co2):
    points = []
    errors = []
    for pressure in (SUCTION_BOUNDS_PA[0], 120e3, 150e3, REFERENCE_SUCTION_PA, 220e3, SUCTION_BOUNDS_PA[1]):
        y, _ = condenser_tie_line(train.vapor, train.liquid, pressure)
        feed = np.array([co2, co2 * (1. - y) / y])
        result = train.certificate(pressure, feed, train.seed(pressure, feed))
        assert result["compression_accepted"]
        stages = result["compression_stages"]
        for i, stage in enumerate(stages):
            caloric = train.caloric[i]
            observables = caloric.observables + train.vapor.state_observables[-1:]
            for t in (SUCTION_TEMPERATURES[i], MAX_DISCHARGE_K):
                u = (t, stage["pout"], *stage["inlet_flow"])
                values = train.vapor.actions(u, observables)
                gradient = train.vapor.first_actions(u, observables, (0, 1, 2, 3))
                errors.append([
                    abs(gradient[0, 0] / (t * gradient[1, 0]) - 1.),
                    abs((gradient[0, 1] - t * gradient[1, 1]) * values[2] - 1.),
                ])
        points.append(dict(
            pressure_pa=pressure, suction_mol_s=feed, peak_temperature_k=max(s["tout"] for s in stages),
            plant_shaft_mw=result["compression_certificate"]["shaft_work_w"] * 4e-6,
        ))
    assert np.all(np.diff([row["plant_shaft_mw"] for row in points]) < 0.)
    np.testing.assert_array_less(np.max(errors, axis=0), 1e-7)
    return dict(points=points, max_relative_identity_errors=np.max(errors, axis=0))


def audit(output):
    import CoolProp

    warnings.filterwarnings("ignore", category=ensure_epcsaft_importable().DomainWarning)
    evidence = {"coolprop_version": CoolProp.__version__, "reader_sha256": PAPER._sha(Path(__file__)), "models": {}}
    for model, path in run.MODELS.items():
        train = CompressionTrain(*(factory(path) for factory in (
            engine_stripper_vapor, engine_condenser_liquid, engine_pure_water_liquid,
        )))
        y, _ = condenser_tie_line(train.vapor, train.liquid, REFERENCE_SUCTION_PA)
        co2 = REFERENCE_CO2_KG_H / (4 * 3600 * .04401)
        feed = np.array([co2, co2 * (1 - y) / y])
        anchor = train.certificate(REFERENCE_SUCTION_PA, feed, train.seed(REFERENCE_SUCTION_PA, feed))
        assert anchor["compression_accepted"]
        cert = anchor["compression_certificate"]
        reference = dict(suction_pa=REFERENCE_SUCTION_PA, captured_co2_kg_h=REFERENCE_CO2_KG_H,
                         feed_mol_s_per_train=feed, water_removed_kg_h=cert["teg_water_removed_kg_s"] * 14400,
                         aftercooler_w=cert["aftercooler_reject_w"] * 4, shaft_mw=cert["shaft_work_w"] * 4e-6)
        selected = PAPER.read_json(output / model / "selected.json")
        final_id = selected["coupled"]
        model_record = dict(anchor=reference, moisture_partition=partition_check(train),
                            pressure_envelope=envelope(train, co2))
        if final_id is not None:
            final = PAPER.read_json(output / final_id / "attempt.json")
            stages = final["compression_stages"]
            obs = final["observables"]
            span = pure_co2(train, stages)
            spec = EconomicProblem("stage3_full_7dof", compression_model="pressure_coupled",
                                   boundary=run.CaptureIslandBoundary(include_compression_drying=True))
            comp = _cost_inputs(obs, spec).compression
            substitute = replace(
                comp, shaft_work_w=comp.shaft_work_w + sum(r["pure_reference_work_w"] - r["native_work_w"] for r in span),
                intercooler_reject_w=comp.intercooler_reject_w + sum(
                    r["pure_reference_cooler_w"] - r["native_cooler_w"] for r in span[:2]),
                aftercooler_reject_w=span[-1]["pure_reference_cooler_w"],
            )
            native_cost = plant_cost(final, comp)
            pressure_limit = final["compression_certificate"]["stripper_pressure_drop_pa"]
            model_record.update(
                pure_co2=span, pure_dry_substitution_cost_delta_usd_t=plant_cost(final, substitute) - native_cost,
                audited_cost_usd_t=native_cost, stripper_pressure_drop_pa=pressure_limit,
                phases=phase_diagnostics(train, stages, final["compression_certificate"]["product_mol_s"]),
                regen_cost_delta_usd_t={
                    str(duty / 1e6): plant_cost(final, replace(
                        comp, teg_regeneration_w=comp.teg_water_removed_kg_s * duty,
                        teg_reject_w=comp.teg_reject_w + comp.teg_water_removed_kg_s * (duty - REGENERATION_J_KG),
                    )) - native_cost
                    for duty in (3e6, 10e6)
                },
            )
        evidence["models"][model] = model_record
    PAPER.atomic_json(output / "property_audit.json", evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    audit(parser.parse_args().campaign)
