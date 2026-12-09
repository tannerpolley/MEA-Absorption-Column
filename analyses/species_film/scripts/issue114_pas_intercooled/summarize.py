"""Check accepted attempts and evaluate CO₂ fugacity on their saved states."""
import argparse
import csv
from pathlib import Path

import numpy as np

from mea_absorption_column.column import _prepare_conserved_column_in_process
from mea_absorption_column.config.column import resolve_column_config

from run import CASES, OUTPUT, RATES, SLICE, fit_a_seed, read, write

DATA = Path("src/mea_absorption_column/data")
ARMS = ("fit_a_reduced", "fit_a_species", "pas_reduced", "pas_fixed", "pas_refit")
FILM = ("scaled_charge", "scaled_current_inf", "scaled_element_flux_defect_inf", "scaled_omitted_balance_inf")
COMMON_INPUTS = ("parameters", "physical_input_sha256", "conserved_policy", "feed_ids", "raw_input")


def csv_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def observations():
    year2014 = {row["case_no"]: row for row in csv_rows(DATA / "NCCC_2014_cases.csv")}
    a = next(row for row in csv_rows(DATA / "NCCC_2017_cases.csv") if row["case_no"] == "3A")
    result = {}
    for case in CASES:
        if case == "3A":
            result[case] = {
                "measured_capture_pct": float(a["absorber_capture_pct_avg"]),
                "alternate_measured_capture_pct": float(a["summary_table_capture_pct"]),
                "capture_std_pp": float(a["absorber_capture_pct_std"]),
                "measured_rich_loading": float(a["absorber_rich_loading_mol_co2_per_mol_mea"]),
            }
        else:
            row = year2014[case.split("-")[0]]
            result[case] = {
                "measured_capture_pct": float(row["capture_gas_side_pct"]),
                "alternate_measured_capture_pct": float(row["capture_liquid_side_pct"]),
                "measured_rich_loading": float(row["stripper_rich_loading_mol_co2_per_mol_mea"]),
            }
    taps = [row for row in csv_rows(SLICE / "3A-taps.csv") if row["label"] == "3A_17"]
    t_obs = np.array([float(a[f"absorber_temperature_profile_C_{i:02}"]) for i in range(1, 13)])
    np.testing.assert_array_equal(t_obs, [float(row["observed_degC"]) for row in taps])
    return result, (np.array([float(row["relative_depth"]) for row in taps]), t_obs + 273.15)


def metrics(path, a, arm):
    r, c = a.get("result") or {}, a["physical_certification"]
    numerics = a["config"]["numerics"]["solver_settings"]
    row = dict(arm=arm, attempt=str(path), numerical_acceptance=a["numerical_acceptance"],
               physical_acceptance=a["physical_acceptance"], execution=a["execution"]["status"],
               solver_status=r.get("status"), iterations=r.get("iterations"),
               runtime_s=a["execution"].get("runtime_s"),
               engine_liquid_linear_solver=r.get("engine_liquid_linear_solver") or
               r.get("engine_cost", {}).get("liquid", {}).get("linear_solver"),
               failure=(a.get("failure") or {}).get("message"), solver_failure=r.get("failure"),
               nodes_per_bed=numerics["nodes"], film_cells=numerics.get("film_cells"),
               dugas_multiplier=numerics.get("film_rate_multiplier"),
               scaled_column_residual_inf=r.get("scaled_residual_inf"),
               scaled_column_certificate_inf=max(c.get("scaled_residual_inf", {}).values(), default=None),
               global_energy_defect_W=c.get("global_energy_residual_W"),
               max_cooler_blend_error_K=c.get("cooler_temperature_max_error_K"),
               jacobian_wall_s=(r.get("solver_statistics") or {}).get("t_wall_nlp_jac_g"))
    if capture := c.get("capture"):
        row["capture_pct"] = capture["percent"]
    if a["native_profile"].get("available") and "resolved_inputs" in a:
        row["rich_loading"] = a["native_profile"]["state_matrix"][0][0] / a["resolved_inputs"]["parameters"][0][1]
    coolers = sorted(c.get("coolers", []), key=lambda cooler: -cooler["elevation_m"])
    if len(coolers) == 2:
        row.update(upper_duty_kW=coolers[0]["Q_W"] / 1e3, lower_duty_kW=coolers[1]["Q_W"] / 1e3)
    if f := c.get("species_film"):
        row.update({f"film_{key}": float(np.abs(f[key]).max()) for key in FILM})
        row["film_certificate_accepted"] = f["accepted"]
    row["checks_pass"] = bool(
        row["numerical_acceptance"] == row["physical_acceptance"] == "accepted" and
        abs(row["scaled_column_residual_inf"]) <= 1e-7 and
        abs(row["global_energy_defect_W"]) < 0.01 and abs(row["max_cooler_blend_error_K"]) < 1e-5 and
        (arm not in RATES or (row.get("film_certificate_accepted") is True and
                            all(row[f"film_{key}"] <= 1e-6 for key in FILM)))
    )
    return row


def phase_probe(request_path, attempt):
    config = resolve_column_config(read(request_path))
    assembly = _prepare_conserved_column_in_process(config)["assembly"]
    assert list(assembly["coordinate"]) == attempt["native_profile"]["grid"]
    phases = ("liquid", "vapor")
    i_liquid, i_vapor = (assembly[key].output_index["fugacity:carbon-dioxide"] for key in phases)

    def evaluate(state):
        liquid, vapor = assembly["balance"](state[:8], state[8:11])[3:5]
        return float(liquid[i_liquid]), float(vapor[i_vapor])

    return evaluate, assembly["liquid"]


def profiles(case, arm, a, evaluate, observed_taps):
    native = a["native_profile"]
    grid, states = np.asarray(native["grid"]), np.asarray(native["state_matrix"][:12])
    assert grid[0] == 0 and grid[-1] == 18 and states.shape == (12, 51)
    axial = []
    for node, (z, u) in enumerate(zip(grid, states.T, strict=True)):
        liquid, gas = evaluate(u)
        assert np.isfinite([liquid, gas]).all() and min(liquid, gas) > 0
        axial.append(dict(case=case, arm=arm, node=node, bed_from_bottom=node // 17 + 1,
                          z_m=float(z), gas_CO2_fugacity_Pa=gas, bulk_liquid_CO2_fugacity_Pa=liquid,
                          gas_minus_bulk_Pa=gas-liquid, CO2_flux_mol_m2_s=float(u[8]),
                          liquid_temperature_K=float(u[4]), gas_temperature_K=float(u[5])))
    taps, stats = [], {}
    if case == "3A":
        depths, observed = observed_taps
        z = grid[-1] * (1 - depths)
        liquid, gas = [np.interp(z, grid, phase) for phase in states[4:6]]
        for i, values in enumerate(zip(depths, z, observed, liquid, gas, strict=True), 1):
            taps.append(dict(arm=arm, tap=i, **dict(zip(
                ("relative_depth", "z_m", "measured_K", "liquid_K", "gas_K"), map(float, values), strict=True))))
        stats.update(liquid_tap_RMSE_K=float(np.sqrt(np.mean((liquid-observed)**2))),
                     gas_tap_RMSE_K=float(np.sqrt(np.mean((gas-observed)**2))))
    minimum = min(axial, key=lambda row: row["gas_minus_bulk_Pa"])
    bottom = axial[0]
    stats.update(bottom_driving_force_Pa=bottom["gas_minus_bulk_Pa"],
                 bottom_gas_fugacity_Pa=bottom["gas_CO2_fugacity_Pa"],
                 bottom_liquid_fugacity_Pa=bottom["bulk_liquid_CO2_fugacity_Pa"],
                 minimum_driving_force_Pa=minimum["gas_minus_bulk_Pa"], minimum_driving_force_z_m=minimum["z_m"])
    if arm == "fit_a_reduced" and case in ("K6", "K6-corrected"):
        control = csv_rows(SLICE / f"{case}_17-driving-force.csv")
        for key in ("gas_CO2_fugacity_Pa", "bulk_liquid_CO2_fugacity_Pa", "gas_minus_bulk_Pa"):
            np.testing.assert_allclose([row[key] for row in axial], [float(row[key]) for row in control],
                                       rtol=0, atol=0.01)
    return axial, taps, stats


def case_attempts(root, case):
    by_arm = {"fit_a_reduced": [fit_a_seed(case)]}
    if case == "K6":
        by_arm["fit_a_species"] = [SLICE / "attempts/K6_17_species/attempt.json.gz"]
    for arm in ARMS[1:]:
        if arm in by_arm:
            continue
        by_arm[arm] = sorted((root / "attempts" / case).glob(f"{arm}*/attempt.json*"))
    return by_arm


def summarize(root):
    measured, measured_taps = observations()
    rows, all_taps, all_axial, contrasts, fixed_state = [], [], [], [], []
    for case in CASES:
        comparison = {}
        fit = read(fit_a_seed(case))
        probes, bottom_states = {}, {}
        for arm, paths in case_attempts(root, case).items():
            if not paths:
                rows.append(dict(case=case, arm=arm, checks_pass=False, execution="missing", **measured[case]))
            for path in paths:
                attempt = read(path)
                row = {"case": case, **metrics(path, attempt, arm), **measured[case]}
                rows.append(row)
                if "capture_pct" in row:
                    row.update(capture_error_pp=row["capture_pct"] - row["measured_capture_pct"],
                               alternate_capture_error_pp=row["capture_pct"] - row["alternate_measured_capture_pct"])
                if not row["checks_pass"] or row["nodes_per_bed"] != 17:
                    continue
                assert arm not in comparison, (case, arm)
                for key in COMMON_INPUTS:
                    assert attempt["resolved_inputs"][key] == fit["resolved_inputs"][key], (case, arm, key)
                assert attempt["engine"]["actual_sha256"] == fit["engine"]["actual_sha256"]
                assert attempt["native_profile"]["grid"] == fit["native_profile"]["grid"]
                model = arm.split("_")[0]
                if model not in probes:
                    request = (SLICE / "inputs" / f"{case}_17.request.json" if model == "fit"
                               else path.parent.with_suffix(".request.json"))
                    probes[model] = phase_probe(request, attempt)
                evaluate, phase = probes[model]
                axial, taps, stats = profiles(case, arm, attempt, evaluate, measured_taps)
                if row["engine_liquid_linear_solver"] is None:
                    native = phase._accepted[1]
                    row["engine_liquid_linear_solver"] = native.linear_solver
                    row["linear_solver_provenance"] = "matched bulk-liquid re-evaluation"
                all_axial.extend(axial)
                all_taps.extend(taps)
                row.update(stats)
                comparison[arm] = row
                bottom_states[arm] = np.asarray(attempt["native_profile"]["state_matrix"][:12])[:, 0]
        for effect, before, after in (
            ("Fit A reduced to species film", "fit_a_reduced", "fit_a_species"),
            ("PAS reduced to species film at 0.5902", "pas_reduced", "pas_fixed"),
            ("Fit A to PAS at 0.5902", "fit_a_species", "pas_fixed"),
            ("PAS 0.5902 to 0.6430", "pas_fixed", "pas_refit"),
        ):
            if {before, after} <= comparison.keys():
                fields = ("capture_pct", "rich_loading", "bottom_driving_force_Pa")
                contrasts.append(dict(case=case, effect=effect, **{
                    f"change_{k}": comparison[after][k] - comparison[before][k] for k in fields}))
        if {"fit_a_species", "pas_fixed"} <= comparison.keys():
            fit_state = bottom_states["fit_a_species"]
            pas_liquid_at_fit_state, _ = probes["pas"][0](fit_state)
            fit_liquid = comparison["fit_a_species"]["bottom_liquid_fugacity_Pa"]
            pas_liquid = comparison["pas_fixed"]["bottom_liquid_fugacity_Pa"]
            fixed_state.append(dict(
                case=case, fit_a_fugacity_at_fit_a_state_Pa=fit_liquid,
                pas_fugacity_at_fit_a_state_Pa=pas_liquid_at_fit_state,
                pas_fugacity_at_pas_state_Pa=pas_liquid,
                fixed_state_thermodynamic_change_Pa=pas_liquid_at_fit_state-fit_liquid,
                pas_state_change_Pa=pas_liquid-pas_liquid_at_fit_state,
                fit_a_bottom_liquid_temperature_K=float(fit_state[4]),
                pas_bottom_liquid_temperature_K=float(bottom_states["pas_fixed"][4])))
    write_csv(root / "summary.csv", rows)
    write_csv(root / "3A_taps.csv", all_taps)
    write_csv(root / "driving_force.csv", all_axial)
    write(root / "summary.json", {"attempts": rows, "matched_contrasts": contrasts,
                                   "fixed_rate_bottom_state_comparison": fixed_state})
    accepted = sum(row["checks_pass"] and row["nodes_per_bed"] == 17 for row in rows)
    print(f"{accepted}/{len(CASES) * len(ARMS)} required comparisons passed")
    return accepted == len(CASES) * len(ARMS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    raise SystemExit(0 if summarize(parser.parse_args().output) else 1)
