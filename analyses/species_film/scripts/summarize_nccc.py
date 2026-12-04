"""Compare the species-resolved NCCC predictions with measurements and #109."""
import csv
import gzip
import json
import re
from functools import cache
from pathlib import Path

import numpy as np

from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER

from column_nccc import CASES, RUN, read, write

ISSUE_109 = Path("analyses/nccc_validation/results/runs/issue109_twelve_state")
FILMS = ("enhancement", "manifold", "finite_rate_epcsaft_henry", "species_film")
PHASES = ("liquid", "vapor")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def attempt_file(path):
    archive = path.with_suffix(".json.gz")
    return path if path.exists() else archive


def read_attempt(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return read(path)


def solve_record(path):
    data = read_attempt(path)
    result = data.get("result") or {}
    certificate = data.get("physical_certification") or {}
    timing = data["execution"]
    initialization = data.get("initialization") or {}
    stats = result.get("solver_statistics") or {}
    return {
        "path": str(path), "attempt_id": data["attempt_id"], "execution": timing,
        "failure": data["failure"], "numerical": data["numerical_acceptance"],
        "physical": data["physical_acceptance"], "status": result.get("status"),
        "scaled_residual_inf": result.get("scaled_residual_inf"),
        "capture_pct": certificate.get("capture", {}).get("percent"),
        "iterations": result.get("iterations"),
        "preparation_s": initialization.get("preparation_s"),
        "film_initialization_s": initialization.get("film_initialization_s"),
        "derivatives_s": stats.get("t_wall_nlp_jac_g"),
        "constraint_evaluation_s": stats.get("t_wall_nlp_g"),
        "native_calls": data["native_calls"],
        "linear_solver": result.get("engine_liquid_linear_solver"),
        "film_defects": {name: max(values) for name, values in certificate.get("species_film", {}).items()
                         if name.startswith("scaled_")},
    }


@cache
def profile(path):
    attempt = read_attempt(path)
    n = attempt["native_profile"]
    grid = np.array(n["grid"])
    return grid / grid[-1], np.array(n["state_matrix"])[[4, 5, 8, 9, 10]]


def interpolate(path, points):
    grid, columns = profile(path)
    return [np.interp(points, grid, column) for column in columns]


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors))))



def axial_diagnosis(case, species, points, capture_change):
    """Locate the largest coarse-cell change in cumulative vapor CO₂ uptake."""
    native = [read_attempt(Path(species[(case, n, 0)]["path"]))["native_profile"] for n in (33, 65)]
    coarse_z, fine_z = (np.asarray(r["grid"]) for r in native)
    np.testing.assert_array_equal(coarse_z, fine_z[::2])
    coarse_co2, fine_co2 = (np.asarray(r["state_matrix"][2]) for r in native)
    cumulative_change = ((coarse_co2 - fine_co2[::2]) - (coarse_co2[0] - fine_co2[0])) * 100 / coarse_co2[0]
    cell_changes = np.diff(cumulative_change)
    worst = int(np.argmax(np.abs(cell_changes)))
    result = dict(case=case, coarse_to_fine_capture_change_pp=capture_change,
                  largest_cell_uptake_change_pp=float(cell_changes[worst]),
                  cell_lower_z_over_H=float(coarse_z[worst] / coarse_z[-1]),
                  cell_upper_z_over_H=float(coarse_z[worst + 1] / coarse_z[-1]))
    if fine := species.get((case, 129, 0)):
        nominal = species[(case, 65, 0)]
        a, b = [np.array(interpolate(Path(row["path"]), points)) for row in (nominal, fine)]
        tl, tv = map(float, np.max(np.abs(a[:2] - b[:2]), axis=1))
        change = fine["capture_pct"] - nominal["capture_pct"]
        result.update(capture_at_129_pct=fine["capture_pct"], capture_129_minus_65_pp=change,
                      max_abs_liquid_tap_change_K=tl, max_abs_vapor_tap_change_K=tv,
                      capture_limit_met=abs(change) < .01, tap_limit_met=max(tl, tv) < .1,
                      source=fine["path"])
    return result

def summary(root):
    captures = csv_rows(ISSUE_109 / "capture_comparison.csv")
    baseline = {(r["case"], r["film"], int(r["axial_nodes"])): r for r in captures
                if r["film"] in FILMS}
    measurements = {r["case"]: float(r["observed_capture_pct"]) for r in captures}
    comparisons, taps, fluxes, meshes, costs, sensitivities, attempts = [], [], [], [], [], [], []
    species = {}
    diagnosis = []
    for case in CASES:
        for request in sorted((root / case).glob("*.request.json")):
            stem = request.name.removesuffix(".request.json")
            path = attempt_file(request.parent / stem / "attempt.json")
            if not path.exists():
                continue
            log = request.parent / f"{stem}.log"
            match = re.search(r"^CPU seconds: (\S+)", log.read_text(), re.M)
            if not match:
                continue
            record = solve_record(path)
            record.update(request=str(request), log=str(log), cpu_s=float(match[1]) if match else None)
            attempts.append(record)
            if stem.startswith("species_n"):
                settings = read(request)["numerics"]["solver_settings"]
                key = case, settings["nodes"], settings["film_mobility_power"]
                record["film_rate_multiplier"] = settings["film_rate_multiplier"]
                assert record["film_rate_multiplier"] == FIT_A_FILM_RATE_MULTIPLIER, request
                if record["numerical"] == record["physical"] == "accepted":
                    assert key not in species, key
                    species[key] = record

    tap_sources = {65: "tap_temperatures_n65.csv", 129: "tap_temperatures.csv"}
    for nodes, filename in tap_sources.items():
        for row in csv_rows(ISSUE_109 / filename):
            case, z, observed = row["case_id"], float(row["Position"]), float(row["reported_K"])
            for film in FILMS[:-1]:
                taps.append(dict(case=case, film=film, axial_nodes=nodes, z_over_H=z, observed_K=observed,
                                 **{f"{phase}_K": float(row[f"{film}_{phase}_K"]) for phase in PHASES}))
            if nodes == 65:
                for species_nodes in (33, 65):
                    record = species.get((case, species_nodes, 0))
                    if record:
                        liquid, vapor, *_ = interpolate(Path(record["path"]), z)
                        taps.append(dict(case=case, film="species_film", axial_nodes=species_nodes,
                                         z_over_H=z, observed_K=observed, liquid_K=liquid, vapor_K=vapor))

    for case in CASES:
        for film in FILMS:
            grids = (33, 65) if film == "species_film" else (65, 129)
            for n in grids:
                if film == "species_film":
                    record = species.get((case, n, 0))
                    if record is None:
                        continue
                    path, capture = Path(record["path"]), record["capture_pct"]
                else:
                    row = baseline[(case, film, n)]
                    path, capture = Path(row["attempt_path"]), float(row["trapezoidal_capture_pct"])
                comparisons.append(dict(case=case, film=film, axial_nodes=n, measured_pct=measurements[case],
                                        capture_pct=capture, error_pp=capture - measurements[case], source=str(path)))
                z, values = profile(path)
                for j in range(n):
                    fluxes.append(dict(case=case, film=film, axial_nodes=n, z_over_H=z[j],
                                       liquid_K=values[0, j], vapor_K=values[1, j],
                                       co2_flux_mol_m2_s=values[2, j], water_flux_mol_m2_s=values[3, j],
                                       energy_flux_W_m2=values[4, j], source=str(path)))

        pair = [species.get((case, n, 0)) for n in (33, 65)]
        if all(pair):
            points = [r["z_over_H"] for r in taps if r["case"] == case and r["film"] == "species_film"
                      and r["axial_nodes"] == 65]
            t33, t65 = [np.array(interpolate(Path(row["path"]), points)) for row in pair]
            capture_change = pair[1]["capture_pct"] - pair[0]["capture_pct"]
            tl, tv = map(float, np.max(np.abs(t65[:2] - t33[:2]), axis=1))
            meshes.append(dict(case=case, capture_65_minus_33_pp=capture_change,
                               max_abs_liquid_tap_change_K=tl, max_abs_vapor_tap_change_K=tv,
                               species_minus_reduced_at_65_pp=pair[1]["capture_pct"] - float(
                                   baseline[(case, "finite_rate_epcsaft_henry", 65)]["trapezoidal_capture_pct"]),
                               capture_limit_met=abs(capture_change) < .01, tap_limit_met=max(tl, tv) < .1))
            if abs(capture_change) >= .01 or max(tl, tv) >= .1:
                diagnosis.append(axial_diagnosis(case, species, points, capture_change))

        for n in (33, 65):
            record = species.get((case, n, 0))
            if record is None:
                continue
            request = read(Path(record["request"]))
            seed = Path(request["initialization"]["values"]["retained_profile"])
            reduced = read(seed)
            sr, rr = record["execution"]["runtime_s"], reduced["execution"]["runtime_s"]
            # Count the recorded wall times along the full reduced-seed chain.
            # Worktree-local paths in #103 have equivalents in this checkout.
            ancestor_s = 0.
            ancestors = []
            while True:
                if relocation := reduced.get("seed_relocation"):
                    reduced = read(Path(relocation["archived_attempt"]))
                parent = reduced["config"]["initialization"]["values"].get("retained_profile")
                if not parent:
                    break
                parent = Path(parent)
                if parent.is_absolute():
                    parent = parent.relative_to(reduced["source_identity"]["repository_root"])
                reduced = read(parent)
                ancestors.append(str(parent))
                ancestor_s += reduced["execution"]["runtime_s"]
            costs.append(dict(case=case, axial_nodes=n, species_s=sr, reduced_last_solve_s=rr,
                              reduced_required_ancestors_s=ancestor_s,
                              species_end_to_end_s=sr + rr + ancestor_s, reduced_end_to_end_s=rr + ancestor_s,
                              end_to_end_ratio=1 + sr / (rr + ancestor_s), ratio_using_last_reduced_solve=1 + sr / rr,
                              seed=str(seed), reduced_ancestors=" | ".join(ancestors)))

        if case in ("3C", "7C"):
            for power in (-1, 0, 1):
                record = species.get((case, 33, power))
                if not record:
                    continue
                points = [row["z_over_H"] for row in taps if row["case"] == case and row["film"] == "species_film"
                          and row["axial_nodes"] == 33]
                liquid, vapor, *_ = interpolate(Path(record["path"]), points)
                sensitivities.append(dict(case=case, axial_nodes=33, mobility_power=power,
                                          capture_pct=record["capture_pct"],
                                          z_over_H=points, liquid_tap_K=list(liquid), vapor_tap_K=list(vapor),
                                          source=record["path"]))

    selected = []
    for film in FILMS:
        for n in ((33, 65) if film == "species_film" else (65, 129)):
            errors = [r["error_pp"] for r in comparisons if r["film"] == film and r["axial_nodes"] == n]
            t = [r for r in taps if r["film"] == film and r["axial_nodes"] == n]
            if errors:
                selected.append(dict(film=film, axial_nodes=n, cases=len(errors),
                                     capture_mae_pp=float(np.mean(np.abs(errors))), capture_bias_pp=float(np.mean(errors)),
                                     liquid_rmse_K=rmse([r["liquid_K"] - r["observed_K"] for r in t]),
                                     vapor_rmse_K=rmse([r["vapor_K"] - r["observed_K"] for r in t]),
                                     taps=len(t)))
    for name, rows in (("capture", comparisons), ("temperature_taps", taps), ("axial_profiles", fluxes),
                       ("axial_refinement", meshes), ("cost", costs)):
        if rows:
            write_csv(root / f"{name}.csv", rows)
    upper_7c = [
        dict(**r, liquid_error_K=r["liquid_K"] - r["observed_K"])
        for r in taps if r["case"] == "7C" and r["z_over_H"] > 0
        and r["axial_nodes"] == (65 if r["film"] == "species_film" else 129)
    ]
    write(root / "summary.json", dict(upper_7c=upper_7c, frozen_rate_multiplier=FIT_A_FILM_RATE_MULTIPLIER, metrics=selected, mesh=meshes, cost=costs,
                                     axial_refinement_diagnosis=diagnosis,
                                     mobility=sensitivities, attempts=attempts,
                                     campaign_cpu_hours=sum(r["cpu_s"] or 0. for r in attempts) / 3600))


if __name__ == "__main__":
    summary(RUN)
