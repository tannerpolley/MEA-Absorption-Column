"""Compile the two closures, provenance and checks from retained attempts."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
from run import (
    AKULA,
    CASES,
    FIT,
    INPUT,
    MORGAN,
    STUDY,
    THERMO,
    digest,
    read,
    rows,
    write,
)

from mea_absorption_column.column import _prepare_conserved_column_in_process
from mea_absorption_column.config.column import resolve_column_config

SEVEN = Path("analyses/species_film/results/runs/seven_case")
SLICE = Path("analyses/bvp_solution_methods/results/runs/issue19_slice_b_intercooled")
PAS = Path("analyses/species_film/results/runs/issue114_pas_intercooled")
IC = ("K4", "K6", "K6-corrected", "K9", "3A")
ALL = (*[f"{i}C" for i in range(1, 8)], *CASES[:4], *IC)
FILMS = ("finite_rate_film", "species_film")
ARMS = dict(zip(FILMS, ("fit_a_reduced", "fit_a_species"), strict=True))
MORGAN14 = MORGAN.with_name("NCCC_2014_cases.csv")
TABLE_A1 = INPUT / "morgan2020_table_a1_2bed.csv"
TABLE_C3 = INPUT / "morgan2020_table_c3_2bed_taps.csv"
PDF = {
    "Morgan 2020": {
        "key": "HX2358GV",
        "sha256": "f0ac09b3978962b0a3eab52ef062ac942811192c982b201caaae499e1aaf2232",
    },
    "Akula 2021 SI": {
        "key": "L5R92KNP",
        "sha256": "b16c4b90b9dd247bf885aa2ed6e10c1ac724f8e90b65030f53138ae780ccd3cb",
    },
    "Morgan 2018": {
        "key": "HCDWUYJZ",
        "sha256": "bf9cfa2877c31a1ed8346951e149b6af7fc7e8413e3f62fde22a76e6c31b5ddb",
    },
}
FILM_DEFECTS = (
    "scaled_charge",
    "scaled_current_inf",
    "scaled_element_flux_defect_inf",
    "scaled_omitted_balance_inf",
)
A1_KEYS = (
    "case_no",
    "absorber_lean_solvent_flow_kg_h",
    "absorber_flue_gas_flow_kg_h",
    "absorber_lean_solvent_temp_C",
    "absorber_inlet_gas_temp_C",
    "absorber_top_pressure_kPa",
    "absorber_inlet_gas_pressure_kPa",
    "absorber_lean_loading_mol_co2_per_mol_mea",
    "absorber_lean_solvent_mea_weight_fraction",
    "absorber_inlet_gas_co2_mole_fraction",
    "absorber_inlet_gas_o2_mole_fraction",
    "absorber_rich_solvent_flow_kg_h",
    "absorber_rich_solvent_temp_C",
    "absorber_outlet_gas_temp_C",
    "absorber_rich_solvent_pressure_outlet_kPa",
    "absorber_rich_loading_mol_co2_per_mol_mea",
    "absorber_rich_mea_weight_fraction",
    "absorber_outlet_gas_co2_mole_fraction",
    "absorber_outlet_gas_o2_mole_fraction",
    "absorber_beds",
    "intercoolers",
    "absorber_capture_pct_avg",
    "absorber_capture_pct_std",
)


def load(path):
    if path.is_file():
        return read(path)
    with gzip.open(f"{path}.gz", "rt") as file:
        return json.load(file)


def archive_path(path):
    return path if path.is_file() else path.with_suffix(".json.gz")


def table(name, data):
    assert data, name
    keys = list(dict.fromkeys(key for row in data for key in row))
    with (STUDY / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def sources():
    m17 = {row["case_no"]: row for row in rows(MORGAN)}
    m14 = {row["case_no"]: row for row in rows(MORGAN14)}
    for row in rows(TABLE_A1):
        for col, key in zip(row, A1_KEYS, strict=True):
            actual, expected = m17[row["case"]][key], row[col]
            assert actual == expected or float(actual) == float(expected), (
                row["case"],
                col,
            )
    c2 = rows(SEVEN / "temperature_taps.csv")
    c3 = rows(TABLE_C3)
    c1 = rows(PAS / "3A_taps.csv")
    measurements, taps = {}, {}
    for case in ALL:
        plant = case.split("-")[0]
        if case.startswith("K"):
            entry = m14[plant]
            measurements[case] = {
                "measured_capture_pct": float(entry["capture_gas_side_pct"]),
                "liquid_side_capture_pct": float(entry["capture_liquid_side_pct"]),
                "measured_rich_loading": float(
                    entry["stripper_rich_loading_mol_co2_per_mol_mea"]
                ),
            }
            taps[case] = []
        else:
            entry = m17[case]
            measurements[case] = {
                "measured_capture_pct": float(entry["absorber_capture_pct_avg"]),
                "capture_sd_pp": float(entry["absorber_capture_pct_std"]),
                "measured_rich_loading": float(
                    entry["absorber_rich_loading_mol_co2_per_mol_mea"]
                ),
            }
            if case.endswith("C"):
                taps[case] = [
                    (1 - float(r["z_over_H"]), float(r["observed_K"]))
                    for r in c2
                    if r["case"] == case
                    and r["film"] == "species_film"
                    and r["axial_nodes"] == "65"
                ]
            elif case.endswith("D"):
                taps[case] = [
                    (float(r["position_from_top"]), 273.15 + float(r["temperature_C"]))
                    for r in c3
                    if r["case"] == case
                ]
            else:
                taps[case] = [
                    (float(r["relative_depth"]), float(r["measured_K"]))
                    for r in c1
                    if r["arm"] == "fit_a_species"
                ]
    assert sum(map(len, taps.values())) == 79
    assert all(len(taps[c]) == 8 for c in CASES[:4])
    return measurements, taps


def profile(attempt):
    native = attempt["native_profile"]
    grid, states = np.asarray(native["grid"]), np.asarray(native["state_matrix"][:12])
    assert states.shape == (12, len(grid)) and np.isfinite(states).all()
    assert np.isfinite(grid).all() and np.all(np.diff(grid) >= 0)
    return grid, states


def temperature_at(attempt, relative_depth):
    grid, states = profile(attempt)
    z = grid[-1] * (1 - np.asarray(relative_depth))
    # A tap exactly on an intercooler would require an explicit bed-side mapping.
    assert not set(z).intersection(grid[:-1][np.diff(grid) == 0])
    return z, np.stack([np.interp(z, grid, phase) for phase in states[4:6]])


def capture_percent(attempt):
    gas_co2 = attempt["native_profile"]["state_matrix"][2]
    capture = 100 * (1 - gas_co2[-1] / gas_co2[0])
    certificate = attempt["physical_certification"]["capture"]
    assert certificate["accepted"] and 0 <= capture <= 100
    if "percent" in certificate:
        np.testing.assert_allclose(
            capture, certificate["percent"], rtol=0.0, atol=1e-10
        )
    return capture


def attempt_path(case, label):
    work = STUDY / "attempts" / case
    seeded = work / f"{label}_seeded" / "result/attempt.json"
    if (
        archive_path(seeded).is_file()
        and load(seeded)["physical_acceptance"] == "accepted"
    ):
        return seeded
    direct = work / label / "result/attempt.json"
    if case == "K4" and label == "species_33":
        projected = work / "species_33_projected/result/attempt.json"
        if (
            archive_path(projected).is_file()
            and load(projected)["physical_acceptance"] == "accepted"
            and load(direct)["physical_acceptance"] != "accepted"
        ):
            return projected
    return direct


def mesh_check(case, film, taps):
    nodes = 17 if case == "K4" else 65
    fine_nodes = 2 * nodes - 1
    prefix = "reduced" if film == FILMS[0] else "species"
    coarse, fine = [
        load(attempt_path(case, f"{prefix}_{n}")) for n in (nodes, fine_nodes)
    ]
    identity = {
        "case": case,
        "film": film,
        "coarse_nodes": nodes,
        "fine_nodes": fine_nodes,
        "coarse_numerical_status": coarse["numerical_acceptance"],
        "fine_numerical_status": fine["numerical_acceptance"],
    }
    for attempt in (coarse, fine):
        if (
            attempt["numerical_acceptance"] != "accepted"
            or attempt["physical_acceptance"] != "accepted"
        ):
            if film == FILMS[1]:
                return {
                    **identity,
                    "mesh_limit_met": None,
                    "temperature_check_locations": "Unavailable without two accepted species solutions",
                }
            raise ValueError(
                f"{case}: reduced mesh comparison requires two accepted attempts"
            )
    delta = capture_percent(fine) - capture_percent(coarse)
    if taps[case]:
        depth, _ = zip(*taps[case], strict=True)
        z0, coarse_t = temperature_at(coarse, depth)
        _, fine_t = temperature_at(fine, depth)
        temp_diff = np.abs(fine_t - coarse_t)
        location = "observed taps"
    else:
        # Grid nesting preserves both sides of each cooler when matched by bed.
        z0, u0 = profile(coarse)
        z1, u1 = profile(fine)
        np.testing.assert_allclose(
            z0, z1.reshape(3, fine_nodes)[:, ::2].ravel(), rtol=0.0, atol=1e-12
        )
        temp_diff = np.abs(
            u0[4:6] - u1[4:6].reshape(2, 3, fine_nodes)[:, :, ::2].reshape(2, -1)
        )
        location = "common bed nodes (no observed taps)"
    return {
        **identity,
        "capture_delta_pp": delta,
        "liquid_max_delta_K": float(temp_diff[0].max()),
        "vapor_max_delta_K": float(temp_diff[1].max()),
        "liquid_max_delta_z_m": float(z0[np.argmax(temp_diff[0])]),
        "vapor_max_delta_z_m": float(z0[np.argmax(temp_diff[1])]),
        "temperature_check_locations": location,
        "mesh_limit_met": bool(abs(delta) <= 0.01 and temp_diff.max() <= 0.1),
    }


def selected_results(mesh):
    selected = {}
    for row in rows(SEVEN / "capture.csv"):
        film = {"finite_rate_epcsaft_henry": FILMS[0], "species_film": FILMS[1]}.get(
            row["film"]
        )
        if film and row["axial_nodes"] == "65":
            path = Path(row["source"].removesuffix(".gz"))
            # The species request owns the equivalent relocated case input.
            request = SEVEN / row["case"] / "species_n65_m96.request.json"
            selected[row["case"], film] = (path, request)
    for row in rows(PAS / "summary.csv"):
        if row["arm"] in ARMS.values():
            film = next(film for film in ARMS if ARMS[film] == row["arm"])
            path = Path(row["attempt"].removesuffix(".gz"))
            selected[row["case"], film] = (path, None)
    mesh_by_case = {r["case"]: r for r in mesh if r["film"] == FILMS[0]}
    for case in CASES:
        nodes = 17 if case == "K4" else 65
        if case in mesh_by_case and not mesh_by_case[case]["mesh_limit_met"]:
            nodes = mesh_by_case[case]["fine_nodes"]
        for film, prefix in zip(FILMS, ("reduced", "species"), strict=True):
            path = attempt_path(case, f"{prefix}_{nodes}")
            selected[case, film] = (path, path.parents[1] / "request.json")
    assert selected.keys() == {(case, film) for case in ALL for film in FILMS}
    return selected


def certificates(a):
    c, r = a.get("physical_certification") or {}, a.get("result")
    if not c.get("accepted") or not r:
        return {}
    film = c.get("species_film", {})
    if a["config"]["model"]["film_model"] == FILMS[1]:
        assert film, "Species attempt has no film conservation certificate"
    stats = r["solver_statistics"]
    linear = r.get("engine_liquid_linear_solver") or r.get("engine_cost", {}).get(
        "liquid", {}
    ).get("linear_solver")
    energy = c.get("global_energy_residual_W", c["original_residuals"]["energy"][-1])
    blend = c.get("cooler_temperature_max_error_K")
    checks = dict(
        solver_status=r["status"],
        numerical_acceptance=a["numerical_acceptance"],
        physical_acceptance=a["physical_acceptance"],
        scaled_column_inf=r["scaled_residual_inf"],
        scaled_physical_inf=max(c["scaled_residual_inf"].values()),
        global_energy_defect_W=energy,
        max_co2_drift_mol_s=float(
            np.max(np.abs(c["original_residuals"]["material"][0]))
        ),
        max_water_drift_mol_s=float(
            np.max(np.abs(c["original_residuals"]["material"][1]))
        ),
        cooler_blend_max_K=blend,
        engine_linear_solver=linear,
        solve_wall_s=a["execution"]["runtime_s"],
        ipopt_wall_s=stats.get("t_wall_total"),
        ipopt_cpu_s=stats.get("t_proc_total"),
        ipopt_jacobian_cpu_s=stats.get("t_proc_nlp_jac_g"),
        iterations=r["iterations"],
        **{
            key: float(np.max(np.abs(film[key]))) for key in FILM_DEFECTS if key in film
        },
    )
    checks["discrete_checks_pass"] = bool(
        r["status"] == "Solve_Succeeded"
        and a["numerical_acceptance"] == a["physical_acceptance"] == "accepted"
        and checks["scaled_column_inf"] <= 1e-7
        and checks["scaled_physical_inf"] <= 1e-7
        and abs(energy) <= 0.01
        and abs(blend or 0.0) <= 1e-5
        and (
            not film
            or film["accepted"]
            and all(checks[key] <= 1e-6 for key in FILM_DEFECTS)
        )
    )
    return checks


def compile_attempts(solvers=None):
    ledger = []
    solvers = {} if solvers is None else solvers
    for case in CASES:
        work = STUDY / "attempts" / case
        for data_path in sorted(
            (work / "preflight").glob("*/bracket.json"), key=lambda p: p.stat().st_mtime
        ):
            stderr = data_path.with_name("stderr.log")
            data = read(data_path) if data_path.stat().st_size else {}
            records = data.get("evaluations", [])
            residuals = [r["co2_flux_residual_mol_m2_s"] for r in records]
            conductances = [
                r["conductance_minus_diffusivity_times_tangent"] for r in records
            ]
            passed = (
                len(residuals) == 2
                and None not in residuals
                and residuals[0] * residuals[1] < 0
            )
            signature = ""
            if not passed:
                if stderr.stat().st_size:
                    signature = stderr.read_text().strip().splitlines()[-1]
                elif None in residuals:
                    signature = "Nonpositive conductance minus tangent at endpoint"
                else:
                    signature = "Feed residuals did not bracket zero"
            upper = float(data_path.parent.name.split("_")[1])
            rationale = {
                1.0: "Check design bracket.",
                1.5: "Test a wider bracket for a root above the upper endpoint.",
                2.0: "K4 residual was still negative and the conductance margin was positive at 1.5.",
                0.7: "Test whether the root is below the invalid upper endpoint.",
                0.5: "Test a tighter upper bound inside the valid conductance range.",
            }
            ledger.append(
                {
                    "case": case,
                    "label": data_path.parent.name,
                    "stage": "interface preflight",
                    "status": "bracketed" if passed else "not bracketed",
                    "diagnostic": signature,
                    "hypothesis": rationale[upper],
                    "endpoint_flux_residuals": str(residuals),
                    "endpoint_conductance_margins": str(conductances),
                    "evidence": str(data_path),
                    "log": str(stderr),
                }
            )
        previous = STUDY / "previous_attempts" / case
        for request in sorted(
            [*work.glob("*/request.json"), *previous.glob("*/request.json")],
            key=lambda p: p.stat().st_mtime,
        ):
            label = request.parent.name
            path = request.parent / "result/attempt.json"
            log = request.with_name("run.log")
            archive = archive_path(path)
            if not archive.is_file():
                ledger.append(
                    {
                        "case": case,
                        "label": label,
                        "stage": "column",
                        "status": "no result",
                        "evidence": str(request),
                        "log": str(log),
                    }
                )
                continue
            attempt = load(path)
            cert = certificates(attempt)
            failure = attempt.get("failure") or {}
            interrupted = (failure.get("transport") or {}).get("returncode") == -15
            if not cert:
                result = attempt.get("result") or {}
                physical = attempt.get("physical_certification") or {}
                cert = {
                    "numerical_acceptance": attempt["numerical_acceptance"],
                    "physical_acceptance": attempt["physical_acceptance"],
                    "solve_wall_s": attempt["execution"].get("runtime_s"),
                    "solver_status": result.get("status"),
                    "scaled_column_inf": result.get("scaled_residual_inf"),
                    "scaled_physical_inf": max(
                        physical.get("scaled_residual_inf", {}).values(), default=None
                    ),
                    "trial_capture_pct": physical.get("capture", {}).get("percent"),
                }
            if solvers and cert.get("discrete_checks_pass"):
                solver = solvers.get(path)
                if not solver and not cert["engine_linear_solver"]:
                    grid, states = profile(attempt)
                    _, solver = evaluate_bulk(request, grid, states, attempt)
                cert["bulk_reevaluation_linear_solver"] = solver
                assert (cert["engine_linear_solver"] or solver) == "ma57", archive
            ledger.append(
                dict(
                    case=case,
                    label=label,
                    stage="column",
                    status="accepted"
                    if cert.get("discrete_checks_pass")
                    else "interrupted"
                    if interrupted
                    else "rejected"
                    if attempt["numerical_acceptance"] == "rejected"
                    else attempt["execution"]["status"],
                    diagnostic="Stopped during global solve when the alternative was available"
                    if interrupted
                    else failure.get("message"),
                    evidence=str(archive),
                    hypothesis=(
                        "Coarse same-case grid to provide a better resolved initializer"
                        if label.endswith("_start")
                        else "Warm start from the accepted coarse same-case profile"
                        if label.endswith("_seeded")
                        else "Resolve the largest initial CO₂ continuity defects at fixed bulk state"
                        if label.endswith("_projected")
                        else None
                    ),
                    log=str(log),
                    **cert,
                )
            )
    table("attempts.csv", ledger)
    return ledger


def evaluate_bulk(request_path, grid, states, a):
    request = read(request_path)
    if request_path.is_relative_to(SEVEN):
        case = request_path.parent.name
        request["dependencies"].update(
            thermodynamics_input=str(THERMO),
            transport_input=str(FIT / f"{case}.transport.json"),
        )
    # The reduced assembly exposes the same bulk phase actions without building
    # the species-film equations. Evaluate the retained states only.
    request["model"] = {
        "film_model": "finite_rate_film",
        "henry_basis": "epcsaft_free_co2",
    }
    request.pop("initialization", None)
    for key in ("film_cells", "film_rate_multiplier", "film_mobility_power"):
        request["numerics"]["solver_settings"].pop(key, None)
    prepared = _prepare_conserved_column_in_process(resolve_column_config(request))
    assembly = prepared["assembly"]
    np.testing.assert_allclose(assembly["coordinate"], grid, rtol=0, atol=1e-12)
    i_liquid, i_vapor = (
        assembly[key].output_index["fugacity:carbon-dioxide"]
        for key in ("liquid", "vapor")
    )
    for solved, declared in zip(
        a["resolved_inputs"]["parameters"][:4],
        prepared["resolved_inputs"]["parameters"][:4],
        strict=True,
    ):
        np.testing.assert_allclose(solved, declared, rtol=0.0, atol=1e-12)
    drive = []
    for u in states.T:
        liquid, vapor = assembly["balance"](u[:8], u[8:11])[3:5]
        fugacity_liquid, fugacity_gas = float(liquid[i_liquid]), float(vapor[i_vapor])
        assert min(fugacity_liquid, fugacity_gas) > 0.0
        drive.append(fugacity_gas - fugacity_liquid)
    assert np.isfinite(drive).all()
    return drive, assembly["liquid"]._accepted[1].linear_solver


def compile_profiles(case, film, a, request, retained_drive):
    grid, states = profile(a)
    lea_mea = a["resolved_inputs"]["parameters"][0][1]
    nodes = a["config"]["numerics"]["solver_settings"]["nodes"]
    drive, solver = retained_drive, None
    if request is not None:
        drive, solver = evaluate_bulk(request, grid, states, a)
    else:
        np.testing.assert_allclose(
            [float(item["z_m"]) for item in drive], grid, rtol=0, atol=1e-12
        )
        drive = [float(item["gas_minus_bulk_Pa"]) for item in drive]
    data = []
    for i, (z, u, delta) in enumerate(zip(grid, states.T, drive, strict=True)):
        bed = i // nodes + 1 if case in IC else 1 + int(grid[-1] > 6 and z > 6)
        data.append(
            {
                "case": case,
                "film": film,
                "node": i,
                "bed_from_bottom": bed,
                "z_m": float(z),
                "z_over_H": float(z / grid[-1]),
                "liquid_K": float(u[4]),
                "vapor_K": float(u[5]),
                "apparent_loading": float(u[0] / lea_mea),
                "co2_flux_mol_m2_s": float(u[8]),
                "gas_minus_bulk_Pa": delta,
            }
        )
    return data, solver


def regime_for(case):
    return (
        "3-bed intercooled"
        if case in IC
        else ("2-bed uncooled" if case.endswith("D") else "1-bed uncooled")
    )


def compile_taps(case, film, a, observations):
    if not observations:
        return []
    depth, observed = map(np.asarray, zip(*observations, strict=True))
    z, (liquid, vapor) = temperature_at(a, depth)
    return [
        {
            "case": case,
            "film": film,
            "position_from_top": r,
            "z_m": h,
            "observed_K": t,
            "liquid_K": l,
            "vapor_K": v,
            "liquid_error_K": l - t,
            "vapor_error_K": v - t,
        }
        for r, h, t, l, v in zip(depth, z, observed, liquid, vapor, strict=True)
    ]


def inventory_row(case, measurements, a):
    p = a["resolved_inputs"]
    fl, fv, tl, tv, _, height, area, pressure, packing = p["parameters"][:9]
    m17 = not case.startswith("K")
    source = "Morgan 2020" if m17 else "Akula 2021 SI"
    sicase = {
        "K4": "K4_case3",
        "K6": "K6_case5",
        "K6-corrected": "K6_case5",
        "K9": "K9_case7",
    }.get(case)
    if sicase:
        si_path = AKULA if case == "K4" else SLICE / "inputs/akula_S17_S18.csv"
        observed = {r["quantity"]: float(r[sicase]) for r in rows(si_path)}
        declared_feed = {
            "lean_kg_h": observed["lean_flow"],
            "gas_kg_h": observed["wet_gas_flow"],
            "reported_rich_kg_h": observed["rich_flow"],
            "unloaded_mea_mass_fraction": observed["lean_MEA_mass_fraction_unloaded"],
            "wet_gas_mass_fractions": str(
                [
                    observed[f"wet_gas_{s}_mass_fraction"]
                    for s in ("CO2", "H2O", "N2", "O2")
                ]
            ),
            "upper_cooler_kg_h": observed["IC1_flow"],
            "lower_cooler_kg_h": observed["IC2_flow"],
        }
    else:
        row = next(r for r in rows(MORGAN) if r["case_no"] == case)
        declared_feed = {
            "lean_kg_h": float(row["absorber_lean_solvent_flow_kg_h"]),
            "gas_kg_h": float(row["absorber_flue_gas_flow_kg_h"]),
            "reported_rich_kg_h": float(row["absorber_rich_solvent_flow_kg_h"]),
            "unloaded_mea_mass_fraction": float(
                row["absorber_lean_solvent_mea_weight_fraction"]
            ),
            "dry_co2_mole_fraction": float(row["absorber_inlet_gas_co2_mole_fraction"]),
            "dry_o2_mole_fraction": float(row["absorber_inlet_gas_o2_mole_fraction"]),
            "reported_top_pressure_kPa": float(row["absorber_top_pressure_kPa"]),
        }
    return dict(
        case=case,
        regime=regime_for(case),
        plant_case=case.split("-")[0],
        source=source,
        source_zotero_key=PDF[source]["key"],
        source_pdf_sha256=PDF[source]["sha256"],
        source_tables=(
            "A1, C" + ("1" if case == "3A" else "3" if case.endswith("D") else "2")
        )
        if m17
        else "S17, S18",
        capture_source="Morgan 2020 A1"
        if m17
        else "Morgan 2018 Table 1 gas and retained liquid closure",
        capture_source_pdf_sha256=PDF["Morgan 2020" if m17 else "Morgan 2018"][
            "sha256"
        ],
        feed_convention="reported gas as wet mass, dry CO2/O2 with saturated inlet"
        if m17
        else "S17 wet mass fractions normalized",
        cooler_convention="assumed full draws, 40 °C returns"
        if case == "3A"
        else ("S18 cap draw/observed rich flow at one" if not m17 else "uncooled"),
        lean_temperature_imputed=case in {"1C", "2C", "3C", "3D"},
        lean_K=tl,
        gas_K=tv,
        bottom_pressure_Pa=pressure,
        height_m=height,
        area_m2=area,
        beds=int(height / 6),
        intercoolers=2 if case in IC else 0,
        lean_loading=fl[0] / fl[1],
        liquid_mol_s=str(fl),
        vapor_mol_s=str(fv),
        packing=str(packing),
        physical_input_sha256=p["physical_input_sha256"],
        upper_draw=(a["physical_certification"].get("coolers") or [{}])[0].get("phi"),
        upper_return_K=(a["physical_certification"].get("coolers") or [{}])[0].get(
            "T_return_K"
        ),
        lower_draw=(a["physical_certification"].get("coolers") or [{}])[-1].get("phi"),
        lower_return_K=(a["physical_certification"].get("coolers") or [{}])[-1].get(
            "T_return_K"
        ),
        **declared_feed,
        **measurements,
    )


def rmse(values):
    return math.sqrt(float(np.mean(np.square(values))))


def aggregate(summary, taps):
    data = []
    unresolved = {
        row["case"] for row in summary if row["prediction_status"] != "accepted"
    }
    for regime in dict.fromkeys(row["regime"] for row in summary):
        for film in FILMS:
            cases = [
                r
                for r in summary
                if r["regime"] == regime
                and r["film"] == film
                and r["case"] != "K6-corrected"
                and r["case"] not in unresolved
            ]
            observations = [
                r
                for r in taps
                if r["film"] == film and r["case"] in {c["case"] for c in cases}
            ]
            data.append(
                {
                    "regime": regime,
                    "film": film,
                    "distinct_plant_cases": len(cases),
                    "taps": len(observations),
                    "capture_bias_pp": float(
                        np.mean([r["capture_error_pp"] for r in cases])
                    ),
                    "capture_mae_pp": float(
                        np.mean([abs(r["capture_error_pp"]) for r in cases])
                    ),
                    "loading_bias": float(
                        np.mean([r["rich_loading_error"] for r in cases])
                    ),
                    "loading_mae": float(
                        np.mean([abs(r["rich_loading_error"]) for r in cases])
                    ),
                    "liquid_tap_rmse_K": rmse(
                        [r["liquid_error_K"] for r in observations]
                    ),
                    "vapor_tap_rmse_K": rmse(
                        [r["vapor_error_K"] for r in observations]
                    ),
                    "liquid_tap_bias_K": float(
                        np.mean([r["liquid_error_K"] for r in observations])
                    ),
                    "vapor_tap_bias_K": float(
                        np.mean([r["vapor_error_K"] for r in observations])
                    ),
                }
            )
    return data


def compile_study(allow_unresolved_k4=False):
    measurements, observations = sources()
    mesh = []
    for case in ("2D", "K4"):
        mesh.append(mesh_check(case, FILMS[0], observations))
        if not mesh[-1]["mesh_limit_met"]:
            mesh.append(mesh_check(case, FILMS[1], observations))
    selected = selected_results(mesh)
    raw_drive = rows(PAS / "driving_force.csv")
    pas = {(r["case"], r["arm"]): r for r in rows(PAS / "summary.csv")}
    pinned = read("integration/epcsaft_contract.json")["final_identity"]
    summary, taps, axial, inventory, checks, provenance = [], [], [], [], [], []
    solvers = {}
    for case in ALL:
        common_inputs = None
        for film in FILMS:
            path, request = selected[case, film]
            a = load(path)
            cert = certificates(a)
            if not cert.get("discrete_checks_pass"):
                other_path = (
                    STUDY / "attempts/K4/species_33_projected/result/attempt.json"
                )
                pending = a["execution"]["status"] == "prepared" or (
                    archive_path(other_path).is_file()
                    and load(other_path)["execution"]["status"] == "prepared"
                )
                assert (
                    allow_unresolved_k4
                    and case == "K4"
                    and film == FILMS[1]
                ), (case, film, cert)
                summary.append(
                    {
                        "case": case,
                        "regime": regime_for(case),
                        "film": film,
                        "evidence": "new",
                        "prediction_status": "pending" if pending else "no accepted result",
                        "nodes": a["config"]["numerics"]["solver_settings"]["nodes"],
                        "tap_count": 0,
                        **measurements[case],
                    }
                )
                continue
            inputs = a["resolved_inputs"]["parameters"]
            if common_inputs is None:
                common_inputs = inputs
                inventory.append(inventory_row(case, measurements[case], a))
            else:
                for left, right in zip(common_inputs, inputs, strict=True):
                    np.testing.assert_allclose(
                        left, right, rtol=0, atol=1e-12, err_msg=case
                    )
            native_rows, bulk_solver = compile_profiles(
                case,
                film,
                a,
                request,
                [r for r in raw_drive if r["case"] == case and r["arm"] == ARMS[film]],
            )
            a_path = archive_path(path)
            if case in IC and case != "K4":
                bulk_solver = pas[case, ARMS[film]]["engine_liquid_linear_solver"]
            if case in CASES:
                assert a["engine"]["commit"] == pinned["engine_commit"]
                assert a["engine"]["actual_sha256"] == pinned["wheel_sha256"]
                assert (cert["engine_linear_solver"] or bulk_solver) == "ma57", (
                    case,
                    film,
                    cert,
                    bulk_solver,
                )
                solvers[path] = bulk_solver
            checks.append(
                dict(
                    case=case,
                    film=film,
                    nodes=a["config"]["numerics"]["solver_settings"]["nodes"],
                    engine_commit=a["engine"]["commit"],
                    engine_wheel_sha256=a["engine"]["actual_sha256"],
                    bulk_reevaluation_linear_solver=bulk_solver,
                    **cert,
                )
            )
            if case in IC and case != "K4":
                original_request = SLICE / "inputs" / f"{case}_17.request.json"
                if film == FILMS[1]:
                    original_request = (
                        SLICE / "inputs/K6_17_species.request.json"
                        if case == "K6"
                        else PAS / "attempts" / case / "fit_a_species.request.json"
                    )
            else:
                original_request = (
                    request if case in CASES or film == FILMS[1] else None
                )
            provenance.append(
                {
                    "case": case,
                    "film": film,
                    "attempt": str(a_path),
                    "attempt_sha256": digest(a_path),
                    "request": str(original_request) if original_request else None,
                    "bulk_request": str(request) if request else None,
                    "run_source_commit": a["source_identity"]["commit"],
                    "run_source_dirty": a["source_identity"]["dirty"],
                    "config_sha256": a["config_sha256"],
                    "thermodynamics": a["resolved_inputs"]["solvent_identity"],
                    "engine_commit": a["engine"]["commit"],
                    "engine_wheel_sha256": a["engine"]["actual_sha256"],
                }
            )
            matched = compile_taps(case, film, a, observations[case])
            taps.extend(matched)
            axial.extend(native_rows)
            c = a["physical_certification"]
            capture = capture_percent(a)
            rich = native_rows[0]["apparent_loading"]
            duties = sorted(c.get("coolers", []), key=lambda k: -k["elevation_m"])
            summary.append(
                dict(
                    case=case,
                    regime=regime_for(case),
                    film=film,
                    evidence="new" if case in CASES else "retained",
                    prediction_status="accepted",
                    nodes=a["config"]["numerics"]["solver_settings"]["nodes"],
                    **measurements[case],
                    capture_pct=capture,
                    capture_error_pp=capture
                    - measurements[case]["measured_capture_pct"],
                    liquid_side_capture_error_pp=(
                        capture - measurements[case]["liquid_side_capture_pct"]
                    )
                    if case.startswith("K")
                    else None,
                    rich_loading=rich,
                    rich_loading_error=rich
                    - measurements[case]["measured_rich_loading"],
                    upper_duty_kW=duties[0]["Q_W"] / 1000 if duties else None,
                    lower_duty_kW=duties[-1]["Q_W"] / 1000 if duties else None,
                    tap_count=len(matched),
                    liquid_tap_rmse_K=rmse([r["liquid_error_K"] for r in matched])
                    if matched
                    else None,
                    vapor_tap_rmse_K=rmse([r["vapor_error_K"] for r in matched])
                    if matched
                    else None,
                    liquid_tap_bias_K=float(
                        np.mean([r["liquid_error_K"] for r in matched])
                    )
                    if matched
                    else None,
                    vapor_tap_bias_K=float(
                        np.mean([r["vapor_error_K"] for r in matched])
                    )
                    if matched
                    else None,
                    peak_liquid_K=max(r["liquid_K"] for r in native_rows),
                    peak_vapor_K=max(r["vapor_K"] for r in native_rows),
                    bottom_bulk_drive_Pa=native_rows[0]["gas_minus_bulk_Pa"],
                    minimum_bulk_drive_Pa=min(
                        r["gas_minus_bulk_Pa"] for r in native_rows
                    ),
                    minimum_bulk_drive_z_m=min(
                        native_rows, key=lambda r: r["gas_minus_bulk_Pa"]
                    )["z_m"],
                )
            )
    assert len(summary) == 32 and len(taps) == 158
    ledger = compile_attempts(solvers)
    for entry in ledger:
        if entry["stage"] == "column" and entry["status"] == "accepted":
            path = Path(entry["evidence"].removesuffix(".gz"))
            if path not in solvers:
                settings = read(path.parents[1] / "request.json")
                checks.append(
                    {
                        "case": entry["case"],
                        "film": settings["model"]["film_model"],
                        "nodes": settings["numerics"]["solver_settings"]["nodes"],
                        "selection": "coarse initializer"
                        if entry["label"].endswith("_start")
                        else "mesh support",
                        **{
                            key: value
                            for key, value in entry.items()
                            if key
                            not in {"case", "label", "stage", "status", "diagnostic"}
                        },
                    }
                )
    regimes = aggregate(summary, taps)
    for name, data in (
        ("case_inventory_and_inputs.csv", inventory),
        ("capture_and_loading_summary.csv", summary),
        ("summary.csv", [r for r in summary if r["film"] == "species_film"]),
        ("temperature_taps.csv", taps),
        ("axial_profiles.csv", axial),
        ("regime_summary.csv", regimes),
        (
            "refinement_and_certificates.csv",
            [dict(record="certificate", **r) for r in checks]
            + [dict(record="mesh", **r) for r in mesh],
        ),
    ):
        table(name, data)
    write(
        STUDY / "summary.json",
        {
            "cases": summary,
            "regimes": regimes,
            "refinement": mesh,
            "certificates": checks,
        },
    )
    write(
        STUDY / "provenance.json",
        {
            "issue": "https://github.com/tannerpolley/MEA-Absorption-Column/issues/117#issuecomment-7424860898",
            "sources": PDF,
            "retained_csvs": {
                str(p): digest(p)
                for p in (
                    MORGAN,
                    MORGAN14,
                    TABLE_A1,
                    TABLE_C3,
                    AKULA,
                    SEVEN / "capture.csv",
                    SEVEN / "temperature_taps.csv",
                    PAS / "summary.csv",
                    PAS / "driving_force.csv",
                    PAS / "3A_taps.csv",
                    SLICE / "inputs/akula_S17_S18.csv",
                    FIT.parent.parent / "parity.csv",
                )
            },
            "fit_a_thermodynamic_input": {
                "path": str(THERMO),
                "sha256": digest(THERMO),
            },
            "selected_attempts": provenance,
            "new_run_outer_solver": {
                "ipopt": "3.14.11",
                "linear_solver": "MUMPS 5.4.1",
            },
            "new_run_engine_phase_solver": {
                "accepted_species_film_solves": "MA57",
                "accepted_reduced_film_solves": "Phase solver unrecorded in the eight original solves",
                "matched_reduced_bulk_state_reevaluation": "MA57",
                "evidence": "attempts.csv (engine_linear_solver and bulk_reevaluation_linear_solver)",
            },
            "k4_alternate_initialization": {
                str(path): digest(path)
                for path in (
                    STUDY / "k4_seed_retry.py",
                    STUDY / "attempts/K4/species_33_projected/local_projection.json",
                )
                if path.is_file()
            },
            "hsl": "HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", choices=("2D", "K4"))
    parser.add_argument(
        "--allow-unresolved-k4",
        action="store_true",
        help="Retain a status-only K4 species row after both fine attempts end without acceptance.",
    )
    parser.add_argument(
        "--attempts",
        action="store_true",
        help="Write the ledger before a completed synthesis.",
    )
    args = parser.parse_args()
    if args.attempts:
        compile_attempts()
    elif args.mesh:
        print(mesh_check(args.mesh, FILMS[0], sources()[1]))
    else:
        compile_study(args.allow_unresolved_k4)
