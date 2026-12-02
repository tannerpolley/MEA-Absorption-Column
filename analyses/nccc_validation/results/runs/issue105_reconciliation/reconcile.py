"""Reconcile Morgan et al. (2020) Table A1/A2 terminal balances for NCCC Case 7C (Issue #105)."""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

from mea_absorption_column.BVP.Methods.Casadi_Collocation import solve_conservative_collocation
from mea_absorption_column.Properties.Thermophysical_Properties import vapor_pressure
from mea_absorption_column.column import (
    _build_conserved_assembly, _case_frame, _conserved_state_bounds, _resolved_inputs, _safe,
    resolve_column_config,
)

ROOT = Path(__file__).resolve().parents[5]
OUTPUT = Path(__file__).resolve().parent
TABLE = ROOT / "src/mea_absorption_column/data/NCCC_2017_cases.csv"

sys.path.insert(0, str(ROOT / "analyses/nccc_validation/results/runs/issue105_energy"))
from probe import reduced_input  # noqa: E402


def liq_moles(m_kg_h, alpha, w_mea, ml):
    m = m_kg_h / 3600.0
    unloaded = m / (1.0 + alpha * w_mea * ml[0] / ml[1])
    n_mea = unloaded * w_mea / ml[1]
    return np.array([alpha * n_mea, n_mea, unloaded * (1.0 - w_mea) / ml[2]])


def gas_in_moles(g_kg_h, t_c, p_kpa, y_co2_dry, y_o2_dry, mv, basis="wet"):
    y_h2o = float(vapor_pressure(t_c + 273.15)) / (p_kpa * 1000.0)
    y_n2_dry = 1.0 - y_co2_dry - y_o2_dry
    if basis == "wet":
        y_wet = np.array([y_co2_dry * (1 - y_h2o), y_h2o, y_n2_dry * (1 - y_h2o), y_o2_dry * (1 - y_h2o)])
        return y_wet * ((g_kg_h / 3600.0) / (y_wet @ mv))
    y_dry = np.array([y_co2_dry, 0.0, y_n2_dry, y_o2_dry])
    n_dry = (g_kg_h / 3600.0) / (y_dry @ mv)
    return np.array([y_co2_dry * n_dry, n_dry * y_h2o / (1 - y_h2o), y_n2_dry * n_dry, y_o2_dry * n_dry])


def main():
    warnings.filterwarnings("ignore")
    with TABLE.open(newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    rows = {r["case_no"]: r for r in all_rows}

    req, seed33, _ = reduced_input("7C", 33)
    cfg = resolve_column_config(req)
    frame, _ = _case_frame(cfg)
    inputs = _resolved_inputs(cfg, frame)
    asm = _build_conserved_assembly(cfg, inputs)
    liquid, vapor = asm["liquid"], asm["vapor"]
    ml = np.array([liquid.molar_masses[liquid.component_ids.index(k)] for k in liquid.feed_ids])
    mv = np.array(vapor.molar_masses)

    def h_liq_kw(t_c, p_kpa, n):
        return float(liquid(np.r_[t_c + 273.15, p_kpa * 1000.0, n])[-1]) / 1000.0

    def h_vap_kw(t_c, p_kpa, n):
        return float(vapor(np.r_[t_c + 273.15, p_kpa * 1000.0, n])[-1]) / 1000.0

    campaign = {}
    for r in all_rows:
        c = r["case_no"]
        yci, yoi = float(r["absorber_inlet_gas_co2_mole_fraction"]), float(r["absorber_inlet_gas_o2_mole_fraction"])
        yco, yoo = float(r["absorber_outlet_gas_co2_mole_fraction"]), float(r["absorber_outlet_gas_o2_mole_fraction"])
        cap_r = float(r["absorber_capture_pct_avg"])
        cap_y = 100.0 * (1.0 - (yco / (1.0 - yco)) / (yci / (1.0 - yci)))
        cap_o2 = 100.0 * (1.0 - (yco * yoi) / (yci * yoo))
        rec = dict(cap_reported_pct=cap_r, cap_dry_co2_pct=cap_y, cap_o2_tracer_pct=cap_o2)
        if r["absorber_rich_solvent_flow_kg_h"]:
            L = float(r["absorber_lean_solvent_flow_kg_h"])
            R = float(r["absorber_rich_solvent_flow_kg_h"])
            G = float(r["absorber_flue_gas_flow_kg_h"])
            tgi, pgi = float(r["absorber_inlet_gas_temp_C"]), float(r["absorber_inlet_gas_pressure_kPa"])
            tgo, pgo = float(r["absorber_outlet_gas_temp_C"]), float(r["absorber_top_pressure_kPa"])
            fv = gas_in_moles(G, tgi, pgi, yci, yoi, mv, "wet")
            yh2o_o = float(vapor_pressure(tgo + 273.15)) / (pgo * 1000.0)
            n_dry_o = fv[2] + fv[3] + fv[0] * (1.0 - cap_r / 100.0)
            fv_o = np.array([fv[0] * (1.0 - cap_r / 100.0), n_dry_o * yh2o_o / (1.0 - yh2o_o), fv[2], fv[3]])
            exp_R = L + float((fv - fv_o) @ mv) * 3600.0
            rec.update(
                lean_flow_kg_h=L, rich_flow_kg_h=R, expected_rich_flow_kg_h=exp_R,
                rich_excess_kg_h=R - exp_R, rich_to_lean_ratio=R / L, expected_rich_to_lean_ratio=exp_R / L,
            )
        campaign[c] = rec

    one_bed = {}
    for c in ("1C", "2C", "3C", "4C", "5C", "6C", "7C"):
        r = rows[c]
        L, R = float(r["absorber_lean_solvent_flow_kg_h"]), float(r["absorber_rich_solvent_flow_kg_h"])
        al, ar = float(r["absorber_lean_loading_mol_co2_per_mol_mea"]), float(r["absorber_rich_loading_mol_co2_per_mol_mea"])
        wl, wr = float(r["absorber_lean_solvent_mea_weight_fraction"]), float(r["absorber_rich_mea_weight_fraction"])
        tl = float(r["absorber_lean_solvent_temp_C"]) if r["absorber_lean_solvent_temp_C"] else 45.0
        tr, pr_out = float(r["absorber_rich_solvent_temp_C"]), float(r["absorber_rich_solvent_pressure_outlet_kPa"])
        tri, tro = float(r["heat_exchanger_rich_solvent_inlet_temp_C"]), float(r["heat_exchanger_rich_solvent_outlet_temp_C"])
        tli, tlo = float(r["heat_exchanger_lean_solvent_inlet_temp_C"]), float(r["heat_exchanger_lean_solvent_outlet_temp_C"])
        pr_hx, pl_hx = float(r["absorber_rich_solvent_pressure_after_pump_kPa"]), float(r["stripper_lean_solvent_pressure_after_pump_kPa"])
        G = float(r["absorber_flue_gas_flow_kg_h"])
        tgi, pgi = float(r["absorber_inlet_gas_temp_C"]), float(r["absorber_inlet_gas_pressure_kPa"])
        tgo, pgo = float(r["absorber_outlet_gas_temp_C"]), float(r["absorber_top_pressure_kPa"])
        yci, yoi, yco = float(r["absorber_inlet_gas_co2_mole_fraction"]), float(r["absorber_inlet_gas_o2_mole_fraction"]), float(r["absorber_outlet_gas_co2_mole_fraction"])
        cap_r = float(r["absorber_capture_pct_avg"]) / 100.0
        cap_y = 1.0 - (yco / (1.0 - yco)) / (yci / (1.0 - yci))

        nl = liq_moles(L, al, wl, ml)
        nr_raw = liq_moles(R, ar, wr, ml)
        fv = gas_in_moles(G, tgi, pgi, yci, yoi, mv, "wet")
        yh2o_o = float(vapor_pressure(tgo + 273.15)) / (pgo * 1000.0)
        n_dry_o = fv[2] + fv[3] + fv[0] * (1.0 - cap_r)
        fv_o = np.array([fv[0] * (1.0 - cap_r), n_dry_o * yh2o_o / (1.0 - yh2o_o), fv[2], fv[3]])
        nr_rec = nl.copy()
        nr_rec[[0, 2]] += fv[:2] - fv_o[:2]

        q_lean_hx = h_liq_kw(tli, pl_hx, nl) - h_liq_kw(tlo, pl_hx, nl)
        q_rich_hx_raw = h_liq_kw(tro, pr_hx, nr_raw) - h_liq_kw(tri, pr_hx, nr_raw)
        q_rich_hx_rec = h_liq_kw(tro, pr_hx, nr_rec) - h_liq_kw(tri, pr_hx, nr_rec)

        def absorber_gap(basis="wet", cap=cap_r, rh_out=1.0, trust="L", t_out=tgo):
            fv_i = gas_in_moles(G, tgi, pgi, yci, yoi, mv, basis)
            y_w = rh_out * float(vapor_pressure(t_out + 273.15)) / (pgo * 1000.0)
            nd_o = fv_i[2] + fv_i[3] + fv_i[0] * (1.0 - cap)
            fv_out = np.array([fv_i[0] * (1.0 - cap), nd_o * y_w / (1.0 - y_w), fv_i[2], fv_i[3]])
            if trust == "L":
                nl_i = liq_moles(L, al, wl, ml)
            else:
                dm_gas = float((fv_i - fv_out) @ mv) * 3600.0
                nl_i = liq_moles(R - dm_gas, al, wl, ml)
            nr_o = nl_i.copy()
            nr_o[[0, 2]] += fv_i[:2] - fv_out[:2]
            q = (h_liq_kw(tr, pr_out, nr_o) + h_vap_kw(t_out, pgo, fv_out)) - (h_liq_kw(tl, pgi, nl_i) + h_vap_kw(tgi, pgi, fv_i))
            return dict(q_gap_kw=q, dh2o_gas_kg_h=float((fv_out[1] - fv_i[1]) * ml[2] * 3600.0), lean_mass_kg_h=float((nl_i @ ml) * 3600.0), rich_mass_kg_h=float((nr_o @ ml) * 3600.0))

        entry = dict(
            mea_rich_to_lean_ratio=float(nr_raw[1] / nl[1]),
            hx_q_lean_kw=q_lean_hx,
            hx_q_rich_raw_kw=q_rich_hx_raw,
            hx_raw_diff_kw=q_rich_hx_raw - q_lean_hx,
            hx_q_rich_rec_kw=q_rich_hx_rec,
            hx_rec_diff_kw=q_rich_hx_rec - q_lean_hx,
            hx_rec_loss_pct=100.0 * (q_lean_hx - q_rich_hx_rec) / q_lean_hx,
            absorber_wet_capR=absorber_gap("wet", cap_r, 1.0, "L"),
            absorber_wet_capY=absorber_gap("wet", cap_y, 1.0, "L"),
            absorber_dry_capR=absorber_gap("dry", cap_r, 1.0, "L"),
            absorber_rh0_capR=absorber_gap("wet", cap_r, 1e-4, "L"),
            absorber_trustR=absorber_gap("wet", cap_r, 1.0, "R"),
        )
        if c == "7C":
            entry["variants_7C"] = {
                "sat_at_44_7C_lean_in": absorber_gap("wet", cap_r, 1.0, "L", 44.7),
                "sat_at_46_8C_model_out": absorber_gap("wet", cap_r, 1.0, "L", 46.8),
                "rh50_at_41_9C": absorber_gap("wet", cap_r, 0.5, "L", 41.9),
            }
        one_bed[c] = entry

    # Sensitivity probe: 7C at 33 nodes trusting the rich solvent flowmeter (L = 6013 kg/h)
    scale_L = one_bed["7C"]["absorber_trustR"]["lean_mass_kg_h"] / 5414.0
    params = list(inputs["parameters"])
    params[0] = (np.asarray(params[0], dtype=float) * scale_L).tolist()
    inputs_r = {**inputs, "parameters": params}
    asm_r = _build_conserved_assembly(cfg, inputs_r)
    grid = asm_r["coordinate"]
    old_grid = seed33["native_profile"]["grid"]
    initial = np.array([np.interp(grid, old_grid, row) for row in seed33["native_profile"]["state_matrix"][:12]])
    initial[0] *= scale_L
    initial[1] *= scale_L
    lower, upper = _conserved_state_bounds(seed33["scaling"]["policy"])
    scale = {k: np.asarray(seed33["scaling"][k]) for k in ("state_scale", "balance_scale", "algebraic_scale", "boundary_scale")}
    settings = req["numerics"]["solver_settings"]
    res = solve_conservative_collocation(
        asm_r["node"], asm_r["boundary"], grid, initial, lower, upper, **scale,
        scheme="trapezoidal", tolerance=settings["tolerance"], max_iterations=settings["max_iterations"],
    )
    prof = np.asarray(res["profile"])
    base_prof = np.asarray(seed33["native_profile"]["state_matrix"])
    taps_z = np.array([0.0, 1.2, 2.4, 3.6, 4.8])
    reported_c = np.array([54.9, 51.4, 54.7, 58.2, 51.2])
    tl_taps_c = np.interp(taps_z, grid, prof[4]) - 273.15
    base_taps_c = np.interp(taps_z, old_grid, base_prof[4]) - 273.15
    probe_trustR = dict(
        lean_flow_kg_h=one_bed["7C"]["absorber_trustR"]["lean_mass_kg_h"],
        scale_factor=scale_L,
        status=res["status"],
        scaled_residual_inf=float(res["scaled_residual_inf"]),
        capture_pct=float(100.0 * (1.0 - prof[2, -1] / prof[2, 0])),
        baseline_capture_pct=float(100.0 * (1.0 - base_prof[2, -1] / base_prof[2, 0])),
        outlet_rich_c=float(prof[4, 0] - 273.15),
        outlet_gas_c=float(prof[5, -1] - 273.15),
        tap_z_m=taps_z.tolist(),
        reported_taps_c=reported_c.tolist(),
        tl_taps_c=tl_taps_c.tolist(),
        tap_errors_k=(tl_taps_c - reported_c).tolist(),
        delta_vs_baseline_k=(tl_taps_c - base_taps_c).tolist(),
    )

    payload = dict(campaign=campaign, one_bed=one_bed, probe_7C_trustR_n33=probe_trustR)
    (OUTPUT / "reconciliation.json").write_text(json.dumps(_safe(payload), indent=2) + "\n")
    print("Wrote", OUTPUT / "reconciliation.json")
    print("7C HX raw diff:", round(one_bed["7C"]["hx_raw_diff_kw"], 2), "kW; rec diff:", round(one_bed["7C"]["hx_rec_diff_kw"], 2), "kW")
    print("7C trustR probe:", probe_trustR["status"], f"cap={probe_trustR['capture_pct']:.2f}%", "tap_err=", [round(x, 2) for x in probe_trustR["tap_errors_k"]])


if __name__ == "__main__":
    main()
