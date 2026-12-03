"""Reduce the returned profiles and certificates, including failed attempts."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from run_study import DATA, STUDY, read, write

TAP_R = np.array([.07, .13, .20, .27, .47, .53, .60, .73, .80, .87, .93, 1.])
TAP_C = np.array([68.8, 63.1, 51.8, 53.4, 46.9, 46.5, 46.3, 45.2, 45.4, 45.1, 45.5, 46.5])
REFERENCE_3C = STUDY.parent / "issue19_slice_a_starts_srp_lg7/attempts/3C-default/attempt.json"


def attempt_files():
    return sorted((STUDY / "attempts").glob("*/attempt.json*"))


def load(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return json.load(handle)
    return read(path)


def profile(attempt):
    native = attempt["native_profile"]
    return np.asarray(native["grid"]), np.asarray(native["state_matrix"])


def taps(attempt, fractions):
    grid, states = profile(attempt)
    return np.array([np.interp(fractions*grid[-1], grid, row) for row in states[4:6]])


def metrics(label, a):
    r, c = a.get("result") or {}, a.get("physical_certification") or {}
    row = {"label": label, "nodes_per_bed": a["config"]["numerics"]["solver_settings"]["nodes"],
           "film": a["config"]["model"]["film_model"], "execution": a["execution"]["status"],
           "numerical": a["numerical_acceptance"], "physical": a["physical_acceptance"],
           "status": r.get("status"), "runtime_s": a["execution"].get("runtime_s"),
           "iterations": r.get("iterations"), "scaled_residual": r.get("scaled_residual_inf"),
           "scaled_certificate_max": max(c.get("scaled_residual_inf", {}).values(), default=None),
           "max_cooler_error_K": c.get("cooler_temperature_max_error_K"),
           "global_energy_residual_W": c.get("global_energy_residual_W"),
           "capture_pct": (c.get("capture") or {}).get("percent"),
           "failure": (a.get("failure") or {}).get("message")}
    if a["native_profile"].get("available"):
        _, u = profile(a)
        lfeed = a["resolved_inputs"]["parameters"][0]
        row["rich_loading"] = float(u[0, 0]/lfeed[1])
        for i, cooler in enumerate(c.get("coolers", []), 1):
            row[f"Q_{i}_W"] = cooler["Q_W"]
        if label.startswith("3A"):
            liquid, gas = np.sqrt(np.mean((taps(a, 1-TAP_R)-273.15-TAP_C)**2, axis=1))
            row.update(liquid_tap_RMSE_K=liquid, gas_tap_RMSE_K=gas)
        if film := c.get("species_film"):
            row.update(film_certificate_max=max(max(film[k]) for k in
                       ("scaled_omitted_balance_inf", "scaled_charge", "scaled_current_inf", "scaled_element_flux_defect_inf")),
                       film_certificate_accepted=film["accepted"], engine_linear_solver=r.get("engine_liquid_linear_solver"))
    return row


def compare(first, second, fractions):
    return {"capture_diff_pp": second["physical_certification"]["capture"]["percent"] -
                               first["physical_certification"]["capture"]["percent"],
            "max_tap_diff_K": float(np.abs(taps(second, fractions) - taps(first, fractions)).max())}


def summarize():
    rows, certificates = [], {}
    for path in attempt_files():
        label = path.parent.name
        a = load(path)
        rows.append(metrics(label, a))
        if a.get("physical_acceptance") == "accepted":
            # Only the two temperatures, CO2 flows and grid are needed across jobs.
            z, u = profile(a)
            certificates[label] = {"native_profile": {"grid": z, "state_matrix": u[:6]},
                                   "physical_certification": {k: a["physical_certification"].get(k) for k in ("capture", "coolers")}}
    for log in sorted((STUDY / "attempts").glob("*-preflight.log")):
        label = log.name.removesuffix("-preflight.log")
        request = read(STUDY / "inputs" / f"{label}.request.json")
        rows.append({"label": label+"-preflight", "nodes_per_bed": request["numerics"]["solver_settings"]["nodes"],
                     "film": request["model"]["film_model"], "execution": "configuration_refused",
                     "numerical": "not_evaluated", "physical": "not_evaluated",
                     "failure": log.read_text().strip().splitlines()[-1]})
    with (DATA / "NCCC_2014_cases.csv").open() as handle:
        data2014 = {r["case_no"]: r for r in csv.DictReader(handle)}
    with (DATA / "NCCC_2017_cases.csv").open() as handle:
        data3a = next(r for r in csv.DictReader(handle) if r["case_no"] == "3A")
    for row in rows:
        if row.get("capture_pct") is None:
            continue
        case = row["label"][:2]
        if case in ("K6", "K9"):
            for side in ("gas", "liquid"):
                measured = float(data2014[case][f"capture_{side}_side_pct"])
                row[f"{side}_measured_pct"] = measured
                row[f"{side}_capture_diff_pp"] = row["capture_pct"] - measured
        if case == "3A":
            for name, key in (("A1", "absorber_capture_pct_avg"), ("table4", "summary_table_capture_pct")):
                measured = float(data3a[key])
                row[f"{name}_measured_pct"] = measured
                row[f"{name}_capture_diff_pp"] = row["capture_pct"] - measured
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (STUDY / "attempts.csv").open("w") as handle:
        writer = csv.DictWriter(handle, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with Path("analyses/species_film/results/runs/seven_case/temperature_taps.csv").open() as handle:
        z3 = np.array(sorted({float(r["z_over_H"]) for r in csv.DictReader(handle) if r["case"] == "3C"}))
    controls = {}
    for film in ("", "_species"):
        single, split = "3C_33"+film, "3C-split_17"+film
        if {single, split} <= certificates.keys():
            a, b = certificates[single], certificates[split]
            result = compare(a, b, z3)
            result.update(Q_W=b["physical_certification"]["coolers"][0]["Q_W"],
                          identical_union_grid=np.array_equal(profile(a)[0], np.unique(profile(b)[0])))
            result["passed"] = (bool(result["identical_union_grid"]) and abs(result["capture_diff_pp"]) <= .01
                                and result["max_tap_diff_K"] <= .01 and abs(result["Q_W"]) < 1e-6)
            controls["species_film" if film else "finite_rate_film"] = result
    zero_drift = {}
    if "3C-default_33" in certificates:
        a, b = read(REFERENCE_3C), load(STUDY / "attempts/3C-default_33/attempt.json")
        zero_drift = compare(a, b, z3)
        zero_drift["full_profile_scaled_inf"] = float(np.max(np.abs(profile(a)[1]-profile(b)[1]) /
                                                             np.array(a["scaling"]["state_scale"])[:, None]))
    refinements = {}
    for name in ("K6", "K9", "3A", "3A-hot"):
        for n, m in ((17, 33), (33, 65)):
            a, b = f"{name}_{n}", f"{name}_{m}"
            if {a, b} <= certificates.keys():
                coarse, fine = certificates[a], certificates[b]
                differences = compare(coarse, fine, 1-TAP_R)
                z0, u0 = profile(coarse)
                z1, u1 = profile(fine)
                # Include both sides of the cooler when comparing shared nodes.
                sampled = np.concatenate([v[:, ::2] for v in np.split(u1, 3, axis=1)], axis=1)
                differences["max_shared_node_temperature_diff_K"] = float(np.abs(sampled[4:6] - u0[4:6]).max())
                refinements[f"{a}_to_{m}"] = differences
    with (STUDY / "3A-taps.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("label", "relative_depth", "z_m", "observed_degC", "liquid_degC", "gas_degC"))
        for label, a in certificates.items():
            if label.startswith("3A"):
                pred = taps(a, 1-TAP_R)-273.15
                writer.writerows(zip([label]*12, TAP_R, (1-TAP_R)*18, TAP_C, *pred, strict=True))
    write(STUDY / "summary.json", {"attempts": rows, "zero_draw": controls, "uncooled_3C": zero_drift,
                                    "mesh_refinement": refinements, "3C_tap_fraction_above_bottom": z3.tolist(),
                                    "input_basis": {
                                        "2014": "Akula SI S17 wet total mass and component mass fractions, S18 cooler data. "
                                                "Constant capped cooler-to-measured-rich flow ratios. IC1 upper unless swapped.",
                                        "2017_3A": "Morgan Table A1, 110.1 kPa inlet; assumed dry CO2/O2, saturated wet gas, "
                                                   "full draws and specified common return temperature.",
                                        "temperature_taps": "Morgan Table C1 relative depths, z=H(1-r). "
                                                            "Same axial locations used as 2014 mesh comparison stations."}})


if __name__ == "__main__":
    summarize()
