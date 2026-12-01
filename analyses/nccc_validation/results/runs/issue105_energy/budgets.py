"""Recompute terminal balances and evaluate vapor and liquid driving forces."""
import csv
import json

import numpy as np

from mea_absorption_column.Properties.Thermophysical_Properties import vapor_pressure
from mea_absorption_column.Thermodynamics.casadi_reactive import build_caloric_flow_function
from mea_absorption_column.column import _build_conserved_assembly, _case_frame, _resolved_inputs, _safe, resolve_column_config

from probe import OUTPUT, SEVEN_CASE, read, reduced_input

RUNS = OUTPUT.parent
MESH = RUNS / "issue103_mesh"
STUDY = RUNS / "issue109_twelve_state"
TABLE = "src/mea_absorption_column/data/NCCC_2017_cases.csv"
TAPS = "analyses/nccc_validation/figures/reactive_parallel/inputs/morgan2020_table_c2.csv"


def rows(path, key):
    with open(path, newline="") as stream:
        return {row[key]: row for row in csv.DictReader(stream)}


def measures(row, fl, fv, ml, mv):
    def at(name):
        return float(row[f"absorber_{name}"])

    rich_mass = at("rich_solvent_flow_kg_h") / 3600
    alpha = at("rich_loading_mol_co2_per_mol_mea")
    w = at("rich_mea_weight_fraction")
    unloaded = rich_mass / (1 + alpha * w * ml[0] / ml[1])
    mea = unloaded * w / ml[1]
    rich = np.array([alpha * mea, mea, unloaded * (1 - w) / ml[2]])
    gas_t, gas_p = at("outlet_gas_temp_C") + 273.15, at("top_pressure_kPa") * 1000
    tail_co2, tail_o2 = at("outlet_gas_co2_mole_fraction"), at("outlet_gas_o2_mole_fraction")
    dry = np.array([tail_co2, 0., 1 - tail_co2 - tail_o2, tail_o2]) * (fv[2] + fv[3]) / (1 - tail_co2)
    dry_n2 = dry * fv[2] / dry[2]
    dry_o2 = dry * fv[3] / dry[3]
    dry_capture = np.r_[fv[0] * (1 - at("capture_pct_avg") / 100), 0, fv[2:]]
    saturate = float(vapor_pressure(gas_t)) / gas_p
    result = dict(rich=rich, rich_t=at("rich_solvent_temp_C") + 273.15,
                  rich_p=at("rich_solvent_pressure_outlet_kPa") * 1000,
                  outlet_gas_t=gas_t, outlet_gas_p=gas_p, outlet_water_fraction_assumed=saturate,
                  outlet_humidity_basis="saturation assumed at measured gas outlet T/P", lean_loading=at("lean_loading_mol_co2_per_mol_mea"),
                  minimum_gap_co2_water_mol_s=rich[[0, 2]] - fl[[0, 2]] - fv[:2],
                  reported_rich_mass_kg_h=rich_mass * 3600,
                  reported_capture_pct=at("capture_pct_avg"), capture_pct_std=at("capture_pct_std"))
    for name, gas in (("inerts", dry), ("nitrogen", dry_n2), ("oxygen", dry_o2), ("capture", dry_capture)):
        gas[1] = gas.sum() * saturate / (1 - saturate)
        result[name] = dict(gas=gas, gap_mol_s=rich[[0, 2]] + gas[:2] - fl[[0, 2]] - fv[:2],
                            mea_gap_mol_s=rich[1] - fl[1], inert_gap_mol_s=gas[2:] - fv[2:],
                            mass_gap_kg_h=3600 * ((rich-fl) @ ml + (gas-fv) @ mv))
    return result


def archive(artifact, run, taps, reported):
    grid = np.asarray(run["native_profile"]["grid"])
    profile = np.asarray(run["native_profile"]["state_matrix"])
    b = np.asarray(run["physical_certification"]["conserved"])
    h = grid[-1]
    taps_z = (1 - taps) * h
    xfer = b[[0, 1, 4], 0] - b[[0, 1, 4], -1]
    in_vapor, out_vapor = b[[2, 3, 5], :][:, [0, -1]].T
    peak = int(np.argmax(b[3]))
    peak_t = int(np.argmax(profile[4]))
    gap = (b[[0, 1, 4], 0] + out_vapor) - (b[[0, 1, 4], -1] + in_vapor)
    temperatures = np.array([np.interp(taps_z, grid, row) for row in profile[4:6]])
    return dict(artifact=str(artifact), attempt_id=run["attempt_id"], residual=run["result"]["scaled_residual_inf"],
                nodes=grid.size, height_m=h, tap_m=taps_z, tap_k=temperatures,
                tap_error_k=temperatures-reported, capture_pct=100 * (1 - b[2, -1] / b[2, 0]),
                outlet_k=profile[[4, 5], [0, -1]], peak_liquid_k=profile[4, peak_t],
                peak_liquid_z_m=grid[peak_t], water_peak_z_m=grid[peak],
                vapor_water_evaporated_to_peak_mol_s=b[3, peak]-b[3, 0],
                vapor_water_condensed_from_peak_mol_s=b[3, peak]-b[3, -1],
                liquid_in=b[[0, 1, 4], -1], liquid_out=b[[0, 1, 4], 0], vapor_in=in_vapor, vapor_out=out_vapor,
                model_liquid_out_minus_in=xfer, model_gap_co2_water_enthalpy=gap,
                net_enthalpy_range_w=np.ptp(b[5]-b[4]))


def phase_details(request, attempt, only_driving_force=False):
    config = resolve_column_config(request)
    frame, _ = _case_frame(config)
    inputs = _resolved_inputs(config, frame)
    assembly = _build_conserved_assembly(config, inputs)
    liquid, vapor = assembly["liquid"], assembly["vapor"]
    fl, fv = inputs["parameters"][:2]
    native = attempt["native_profile"]
    grid, states = np.asarray(native["grid"]), np.asarray(native["state_matrix"]).T
    balance = assembly["balance"]
    caloric = build_caloric_flow_function(vapor)
    f_co2_l, f_co2_v, f_water_l, f_water_v, q_sens, q_water, q_co2, cp_l = ([] for _ in range(8))
    for u in states:
        _, s, _, l, v, _ = balance(u[:8], u[8:11])
        f_co2_l.append(float(l[-4]))
        f_co2_v.append(float(v[-4]))
        f_water_l.append(float(l[-3]))
        f_water_v.append(float(v[-3]))
        if only_driving_force:
            continue
        l_in = np.r_[u[4], u[6], u[0], fl[1], u[1]]
        v_in = np.r_[u[5], u[6], u[2], u[3], *fv[2:]]
        vapor_partial = np.asarray(caloric(v_in)[-1]).ravel()
        obs = liquid.state_observables[:len(liquid.state_observables)-3] + (liquid.enthalpy,)
        y = liquid.actions(l_in, obs)
        liquid_partial = []
        for feed in (liquid.roles["co2"], liquid.roles["water"]):
            dy = liquid.actions(l_in, obs, (2 + liquid.feed_index[feed],))
            liquid_partial.append(dy[:-1].sum() * y[-1] + y[:-1].sum() * dy[-1])
        flux = -np.asarray(s).ravel()[2:4]
        q_co2.append(flux[0] * (vapor_partial[0] - liquid_partial[0]))
        q_water.append(flux[1] * (vapor_partial[1] - liquid_partial[1]))
        q_sens.append(float(-s[5]) - flux @ vapor_partial)
        cp_l.append(liquid.enthalpy_temperature_derivative(l_in))
    f_co2_l, f_co2_v = np.array(f_co2_l), np.array(f_co2_v)
    delta = f_co2_v - f_co2_l
    relative = delta / f_co2_v
    at = int(np.argmin(delta))
    rel_at = int(np.argmin(relative))
    result = dict(z_m=grid, f_co2_liquid_pa=f_co2_l, f_co2_vapor_pa=f_co2_v,
                  bulk_co2_gap_pa=delta, bulk_co2_gap_fraction=relative, min_bulk_gap_pa=delta[at],
                  min_bulk_gap_z_m=grid[at], min_gap_fraction=relative[rel_at], min_gap_fraction_z_m=grid[rel_at],
                  span_below_10pct_same_sign_m=np.sum(np.diff(grid)[(abs(relative[:-1]) < .10) & (abs(relative[1:]) < .10)]),
                  f_water_liquid_pa=f_water_l, f_water_vapor_pa=f_water_v)
    if not only_driving_force:
        peak = int(np.argmax(states[:, 3]))
        result.update(q_w_per_m=dict(sensible=q_sens, water_phase_change=q_water, co2_absorption=q_co2),
                      liquid_cp_w_per_k=cp_l, water_peak_z_m=grid[peak])
        result["heat_w"] = {name: dict(below_water_peak=np.trapezoid(q[:peak+1], grid[:peak+1]),
                                      above_water_peak=np.trapezoid(q[peak:], grid[peak:]),
                                      total=np.trapezoid(q, grid)) for name, q in result["q_w_per_m"].items()}
    return assembly, result


def main():
    observations = rows(TABLE, "case_no")
    transcribed = rows(TAPS, "case_id")
    out = {}
    for case, record in transcribed.items():
        taps = np.array([float(k.split("_")[1]) for k in record if k.startswith("position_")])[::-1]
        reported = np.array([float(record[k]) + 273.15 for k in record if k.startswith("position_")])[::-1]
        species_path = SEVEN_CASE / case / "species_n65_m96/attempt.json.gz"
        species = read(species_path)
        reduced_path = MESH / f"finite_rate_{case.lower()}_trapezoidal_65/attempt.json"
        reduced = read(reduced_path)
        request, _, _ = reduced_input(case, 65)
        assembly, driving = phase_details(request, species, only_driving_force=case != "7C")
        fl, fv, tl, tv, _, _, _, p, _ = species["resolved_inputs"]["parameters"]
        fl, fv = np.array(fl), np.array(fv)
        liquid, vapor = (assembly[k] for k in ("liquid", "vapor"))
        ml = np.array([liquid.molar_masses[liquid.component_ids.index(k)] for k in liquid.feed_ids])
        mv = np.array(vapor.molar_masses)
        h_in_l = float(liquid(np.r_[tl, p, fl])[-1])
        h_in_v = float(vapor(np.r_[tv, p, fv])[-1])
        try:
            data = measures(observations[case], fl, fv, ml, mv)
        except ValueError as error:
            data = {"missing_observation": str(error)}
        if "rich" in data:
            h_out_l = float(liquid(np.r_[data["rich_t"], data["rich_p"], data["rich"]])[-1])
            for name in ("inerts", "nitrogen", "oxygen", "capture"):
                item = data[name]
                h_out_v = float(vapor(np.r_[data["outlet_gas_t"], data["outlet_gas_p"], item["gas"]])[-1])
                item["enthalpy_w"] = dict(liquid_in=h_in_l, vapor_in=h_in_v, liquid_out=h_out_l, vapor_out=h_out_v,
                                           gap=h_out_l + h_out_v - h_in_l - h_in_v)
            if case == "7C":
                # Reconcile on measured capture and outlet temperatures, fixed inlet MEA,
                # and assumed outlet saturation. This conditional balance has no species gap.
                vg = data["capture"]["gas"]
                rl = fl.copy()
                rl[[0, 2]] += fv[:2] - vg[:2]
                h_out_l_rec = float(liquid(np.r_[data["rich_t"], data["rich_p"], rl])[-1])
                data["reconciled"] = dict(rich=rl, gas=vg, rich_mass_kg_h=3600 * (rl @ ml),
                                          liquid_enthalpy_out_w=h_out_l_rec,
                                          gap_w=h_out_l_rec + data["capture"]["enthalpy_w"]["vapor_out"] - h_in_l - h_in_v,
                                          rich_loading=rl[0]/rl[1], rich_unloaded_mea_fraction=rl[1]*ml[1]/(rl[1:]@ml[1:]))
        species_record = archive(species_path, species, taps, reported)
        reduced_record = archive(reduced_path, reduced, taps, reported)
        if case == "7C":
            _, reduced_driving = phase_details(request, reduced, only_driving_force=True)
            out["reduced_7C_driving"] = reduced_driving
            fine_species_path = SEVEN_CASE / case / "species_n129_m96/attempt.json.gz"
            fine_reduced_path = MESH / "finite_rate_7c_trapezoidal_129/attempt.json"
            upwind_path = RUNS / "chapter3_mea_20261128/twelve_state/epcsaft_henry/7C_n129/attempt.json"
            for name, path in (("species_n129", fine_species_path), ("reduced_n129", fine_reduced_path), ("upwind_n129", upwind_path)):
                out[name] = archive(path, read(path), taps, reported)
            for name in ("humidity", "gas_basis"):
                path = STUDY / name / case / "n129/attempt.json"
                out[name] = archive(path, read(path), taps, reported)
        out[case] = dict(measured=data, driving=driving, source_x=taps, reported_taps_k=reported,
                         mass_liquid_to_gas=fl @ ml / (fv @ mv), liquid_inlet_loading=fl[0]/fl[1],
                         species=species_record, reduced=reduced_record, liquid_inlet_mol_s=fl, vapor_inlet_mol_s=fv)
        print(case, round(driving["min_bulk_gap_pa"], 1), np.round(species_record["tap_error_k"][0], 2), flush=True)
    (OUTPUT / "budgets.json").write_text(json.dumps(_safe(out), indent=2) + "\n")


if __name__ == "__main__":
    main()
