"""Compare the retained trapezoidal values with the upwind values cited in the article."""

import csv
import json
import math
from pathlib import Path

from run_studies import ANALYSES, ENHANCEMENT, MESH, RUN, baseline_request, read
from summarize_studies import LEAD, NODES

N2O = "finite_rate"
MANIFOLD = "manifold"
ENH = "enhancement"
FILMS = (LEAD, N2O, MANIFOLD, ENH)
LATEX = Path("docs/scientific/latex")
RESULTS = LATEX / "sections/results.tex"
CONCLUSION = LATEX / "sections/conclusion.tex"
ABSTRACT = LATEX / "main.tex"
METHODS = LATEX / "sections/methods.tex"
MODEL = LATEX / "sections/model_framework.tex"
DESIGN = ANALYSES / "absorber_optimization/results/runs/issue109_twelve_state"


def numbers(summary, directory):
    films = summary["films"]
    errors = {film: [r["signed_error_pp"][-1] for r in cases] for film, cases in films.items()}
    methods = summary["axial_nodes"]
    start, end = [methods.index(n) for n in NODES]
    changes = {
        film: [r["capture_pct"][end] - r["capture_pct"][start] for r in cases]
        for film, cases in films.items()
    }
    mae = summary["mean_absolute_error_1C_to_7C_pp"]
    taps = read(directory / "tap_temperatures.json")["all_taps"]
    with (directory / "tap_temperatures.csv").open(newline="") as stream:
        tap_rows = list(csv.DictReader(stream))
    lead_liquid = f"{LEAD}_liquid_K"
    lead_vapor = f"{LEAD}_vapor_K"
    errors_7c = [float(r[lead_liquid]) - float(r["reported_K"]) for r in tap_rows if r["case_id"] == "7C"]
    errors_others = [float(r[lead_liquid]) - float(r["reported_K"]) for r in tap_rows if r["case_id"] != "7C"]
    taps_7c = [r for r in tap_rows if r["case_id"] == "7C" and float(r["Position"]) >= .2]
    calc_7c = [float(r[lead_liquid]) for r in taps_7c]
    obs_7c = [float(r["reported_K"]) for r in taps_7c]
    variants = [f"{film}_{phase}_K" for film in FILMS[:3] for phase in ("liquid", "vapor")]
    rmse = lambda values: math.sqrt(math.fsum(x ** 2 for x in values) / len(values))
    return {
        "mae": {film: mae[film][-1] for film in FILMS},
        "largest_henry_mae_gap": max(abs(a - b) for a, b in zip(mae[LEAD], mae[N2O], strict=True)),
        "lead_capture_error_1c_to_4c": [min(errors[LEAD][:4]), max(errors[LEAD][:4])],
        "lead_capture_error_5c": errors[LEAD][4],
        "lead_capture_error_6c": errors[LEAD][5],
        "case_6c_all_film_errors": [min(errors[f][5] for f in FILMS), max(errors[f][5] for f in FILMS)],
        "henry_capture_difference": [
            func(a - b for a, b in zip(errors[LEAD], errors[N2O], strict=True)) for func in (min, max)
        ],
        "n2o_capture_error_6c": errors[N2O][5],
        "n2o_capture_error_3c": errors[N2O][2],
        "n2o_capture_error_4c": errors[N2O][3],
        "max_lead_mesh_change_1c_to_6c": max(map(abs, changes[LEAD][:6])),
        "case_7c_lead_capture_by_mesh": films[LEAD][-1]["capture_pct"],
        "case_7c_lead_mesh_change": changes[LEAD][-1],
        "case_7c_other_film_mesh_changes": [min(changes[f][-1] for f in FILMS[1:]), max(changes[f][-1] for f in FILMS[1:])],
        "case_7c_lead_error": errors[LEAD][-1],
        "lead_mae_mesh_change": mae[LEAD][-1] - mae[LEAD][-2],
        "n2o_mae_mesh_change": mae[N2O][-1] - mae[N2O][-2],
        "lead_temperature_rmse": [taps[key]["rmse_K"] for key in (lead_liquid, lead_vapor)],
        "lead_temperature_mean_error": [taps[key]["bias_K"] for key in (lead_liquid, lead_vapor)],
        "max_finite_rate_manifold_rmse_spread": max(
            max(taps[key]["rmse_K"] for key in variants[i::2]) - min(taps[key]["rmse_K"] for key in variants[i::2])
            for i in range(2)
        ),
        "max_finite_rate_manifold_bias_spread": max(
            max(taps[key]["bias_K"] for key in variants[i::2]) - min(taps[key]["bias_K"] for key in variants[i::2])
            for i in range(2)
        ),
        "enhancement_minus_lead_rmse": [
            taps[f"{ENH}_{phase}_K"]["rmse_K"] - taps[f"{LEAD}_{phase}_K"]["rmse_K"] for phase in ("liquid", "vapor")
        ],
        "case_7c_liquid_rmse": rmse(errors_7c),
        "other_case_liquid_rmse": rmse(errors_others),
        "case_7c_reported_tap_range": [min(obs_7c), max(obs_7c)],
        "case_7c_liquid_tap_range": [min(calc_7c), max(calc_7c)],
        "case_7c_upper_liquid_error_range": [
            func(a - b for a, b in zip(calc_7c, obs_7c, strict=True)) for func in (min, max)
        ],
        "requested_film_case_mesh_results": sum(len(cases) * len(methods) for cases in films.values()),
        "runtime_range_129": [
            func(r["runs"][-1]["seconds"] for rows in films.values() for r in rows) for func in (min, max)
        ],
        "lead_capture_error_3c": errors[LEAD][2],
        "lead_mesh_change_3c": changes[LEAD][2],
        "lead_max_error_1c_to_4c": max(map(abs, errors[LEAD][:4])),
        "manifold_case_3c_reference_flow_capture": films[MANIFOLD][2]["capture_pct"],
    }


def main():
    original = read(ENHANCEMENT / "summary.json")
    updated = read(RUN / "summary.json")
    if any(run is None for cases in updated["films"].values() for row in cases for run in row["runs"]):
        raise SystemExit("The article comparison requires every film and case at 65 and 129 nodes")
    old, new = numbers(original, ENHANCEMENT), numbers(updated, RUN)
    rows = []

    def append(locator, quantity, unit, old_value, new_value):
        rows.append(dict(article_location=str(locator), quantity=quantity, unit=unit,
                         upwind=json.dumps(old_value), trapezoidal=json.dumps(new_value)))

    mappings = (
        (f"{RESULTS}:4", "mae", "pp"),
        (f"{RESULTS}:7", "largest_henry_mae_gap", "pp"),
        (f"{RESULTS}:12", "lead_capture_error_1c_to_4c", "pp"),
        (f"{RESULTS}:13", "lead_capture_error_5c", "pp"),
        (f"{RESULTS}:13", "lead_capture_error_6c", "pp"),
        (f"{RESULTS}:14", "case_6c_all_film_errors", "pp"),
        (f"{RESULTS}:15", "henry_capture_difference", "pp"),
        (f"{RESULTS}:16", "n2o_capture_error_6c", "pp"),
        (f"{RESULTS}:16", "n2o_capture_error_3c", "pp"),
        (f"{RESULTS}:16", "n2o_capture_error_4c", "pp"),
        (f"{RESULTS}:19", "max_lead_mesh_change_1c_to_6c", "pp"),
        (f"{RESULTS}:21", "case_7c_lead_capture_by_mesh", "%"),
        (f"{RESULTS}:21", "case_7c_lead_mesh_change", "pp"),
        (f"{RESULTS}:21", "case_7c_other_film_mesh_changes", "pp"),
        (f"{RESULTS}:22", "case_7c_lead_error", "pp"),
        (f"{RESULTS}:23", "lead_mae_mesh_change", "pp"),
        (f"{RESULTS}:23", "n2o_mae_mesh_change", "pp"),
        (f"{RESULTS}:26", "lead_temperature_rmse", "K"),
        (f"{RESULTS}:26", "lead_temperature_mean_error", "K"),
        (f"{RESULTS}:27", "max_finite_rate_manifold_rmse_spread", "K"),
        (f"{RESULTS}:27", "max_finite_rate_manifold_bias_spread", "K"),
        (f"{RESULTS}:27", "enhancement_minus_lead_rmse", "K"),
        (f"{RESULTS}:29", "case_7c_liquid_rmse", "K"),
        (f"{RESULTS}:29", "other_case_liquid_rmse", "K"),
        (f"{RESULTS}:30", "case_7c_liquid_tap_range", "K"),
        (f"{RESULTS}:30", "case_7c_reported_tap_range", "K"),
        (f"{RESULTS}:30", "case_7c_upper_liquid_error_range", "K"),
        (f"{RESULTS}:40", "requested_film_case_mesh_results", "solutions"),
        (f"{RESULTS}:40", "runtime_range_129", "s"),
        (f"{RESULTS}:77", "lead_capture_error_3c", "pp"),
        (f"{RESULTS}:184", "lead_max_error_1c_to_4c", "pp"),
        (f"{RESULTS}:185", "lead_capture_error_3c", "pp"),
        (f"{RESULTS}:185", "lead_mesh_change_3c", "pp"),
        (f"{RESULTS}:192", "manifold_case_3c_reference_flow_capture", "%"),
        (f"{CONCLUSION}:9", "mae", "pp"),
        (f"{CONCLUSION}:11", "case_7c_upper_liquid_error_range", "K"),
        (f"{CONCLUSION}:11", "case_7c_lead_mesh_change", "pp"),
        (f"{ABSTRACT}:96", "mae", "pp"),
        (f"{ABSTRACT}:97", "case_7c_upper_liquid_error_range", "K"),
        (f"{ABSTRACT}:97", "case_7c_lead_mesh_change", "pp"),
    )
    for locator, key, unit in mappings:
        previous = [148, 585] if key == "runtime_range_129" else old[key]
        append(locator, key, unit, previous, new[key])

    mesh = read(MESH / "summary.json")
    ladder = mesh["design_3c_minimum_solvent_pct_of_reference"]
    recorded_optimum = [v - 100 for v in ladder["values"]]
    optimum = [read(DESIGN / f"optimum_{n}.json") for n in NODES]
    new_optimum = [100 * (item["minimum_liquid_flow_kg_s"] / item["baseline_liquid_flow_kg_s"] - 1) for item in optimum]
    for locator in (f"{RESULTS}:191", f"{CONCLUSION}:24"):
        append(locator, "minimum_solvent_flow_change_from_reference_by_mesh", "% of reference", recorded_optimum, new_optimum)
    append(f"{RESULTS}:191", "minimum_solvent_flow_mesh_change", "pp of reference",
           recorded_optimum[-1] - recorded_optimum[-2], new_optimum[-1] - new_optimum[-2])
    append(f"{RESULTS}:22", "case_7c_lead_conditional_Richardson_limit", "%",
           original["films"][LEAD][-1]["conditional_richardson_capture_pct"], None)
    append(f"{RESULTS}:22", "case_7c_lead_observed_order", "order",
           original["films"][LEAD][-1]["observed_order"], None)
    append(f"{RESULTS}:6", "meshes_used_for_article_comparison", "nodes", original["axial_nodes"], updated["axial_nodes"])
    append(f"{RESULTS}:14", "case_6c_observed_capture", "%", 60.2, 60.2)
    append(f"{RESULTS}:22", "case_7c_observed_capture", "%", 76.4, 76.4)
    append(f"{RESULTS}:26", "total_temperature_taps", "taps", 35, 35)
    append(f"{RESULTS}:29", "temperature_taps_excluding_7c", "taps", 30, 30)
    append(f"{RESULTS}:30", "upper_case_7c_taps_z_over_h", "fraction", [.2, .4, .6, .8], [.2, .4, .6, .8])
    append(f"{RESULTS}:41", "nine_species_vapor_enthalpy_comparison_temperatures", "K", [313.15, 353.15], None)
    append(f"{RESULTS}:41", "nine_species_vapor_enthalpy_comparison_tolerance", "J/mol", 3., None)
    append(f"{RESULTS}:190", "minimum_solvent_capture_target", "%", 90., 90.)
    append(f"{METHODS}:40", "scaled_numerical_stopping_tolerance", "dimensionless", 1e-7, 1e-7)
    append(f"{METHODS}:40", "solver_iteration_limit", "iterations", 60, 60)
    append(f"{METHODS}:41", "meshes_used_for_article_comparison", "nodes", original["axial_nodes"], updated["axial_nodes"])
    append(f"{METHODS}:43", "wall_limits_for_new_campaign_requests_by_mesh", "s",
           [3600, 3600, 3600, 7200], [300, 450, 650, 950])
    append(f"{METHODS}:44", "matched_mesh_nodes", "nodes", list(NODES), list(NODES))
    append(f"{MODEL}:478", "film_quadrature", "points", 9, 9)
    append(f"{MODEL}:484", "vapor_co2_dispersion_energy", "K", 173.44, 173.44)
    append(f"{MODEL}:484", "vapor_co2_water_binary_coefficient", "dimensionless", .01326, .01326)
    base = read(baseline_request("epcsaft_henry", "3C")["case"]["physical_input_file"])
    dry_ids = (0, 2, 3)
    wet_case_dry_mass = math.fsum(
        base["physical_inputs"]["vapor_feed_mol_s"][i] * base["vapor_molar_masses_kg_mol"][i]
        for i in dry_ids
    )
    dry_case_feed = read(RUN / "gas_basis/3C/case.json")
    declared_dry_mass = math.fsum(
        dry_case_feed["physical_inputs"]["vapor_feed_mol_s"][i] * dry_case_feed["vapor_molar_masses_kg_mol"][i]
        for i in dry_ids
    )
    append(f"{MODEL}:483", "wet_reading_relative_to_reported_dry_mass", "%",
           -5., 100 * (wet_case_dry_mass / declared_dry_mass - 1))
    refined_3c = updated["films"][LEAD][2]["runs"][-1]
    append(f"{RESULTS}:156", "case_3c_hatta_range_finite_rate", "dimensionless",
           [258, 649], refined_3c["hatta_range"])
    append(f"{LATEX / 'tables/transport_applicability.tex'}:12", "case_3c_peak_liquid_temperature", "K",
           349.58, refined_3c["peak_liquid_K"])
    temperature_probes = [
        row for row in read(RUN / "responses.json")["operating"] if row["quantity"] == "liquid_temperature"
    ]
    append(f"{RESULTS}:187", "case_3c_inlet_temperature_probe_capture_response", "pp",
           [.21, -.16], [row["response"]["capture_pct"]["at_129"] if row["response"] else None for row in temperature_probes])

    for film in FILMS:
        for i, (previous, current) in enumerate(zip(original["films"][film], updated["films"][film], strict=True), 14):
            append(f"{LATEX / 'tables/twelve_state_capture.tex'}:{i}", f"{current['case']}_{film}_capture_129", "%",
                   previous["capture_pct"][-1], current["capture_pct"][-1])
        for line, nodes in enumerate(original["axial_nodes"], 23):
            old_mae = original["mean_absolute_error_1C_to_7C_pp"][film][line - 23]
            new_mae = None
            if nodes in updated["axial_nodes"]:
                new_mae = updated["mean_absolute_error_1C_to_7C_pp"][film][updated["axial_nodes"].index(nodes)]
            append(f"{LATEX / 'tables/twelve_state_capture.tex'}:{line}", f"{film}_capture_MAE_{nodes}", "pp", old_mae, new_mae)
        old_taps, new_taps = (read(directory / "tap_temperatures.json")["all_taps"] for directory in (ENHANCEMENT, RUN))
        for line, phase in ((29, "liquid"), (30, "vapor")):
            key = f"{film}_{phase}_K"
            append(f"{LATEX / 'tables/twelve_state_capture.tex'}:{line}", f"{film}_{phase}_tap_RMSE", "K",
                   old_taps[key]["rmse_K"], new_taps[key]["rmse_K"])

    with (RUN / "article_number_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
