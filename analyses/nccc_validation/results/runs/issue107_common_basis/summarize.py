"""Verify input identity and summarize retained NCCC predictions."""

from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER

import argparse
import csv
from math import sqrt
from pathlib import Path
import statistics

import numpy as np

from run_study import CASES, RUN, SPECIES, NINE_STAGES, VAPOR, digest, nodes, read, wet_request, write

PREVIOUS = RUN.parent / "issue109_twelve_state"
FEED_FIELDS = ("F_G_CO2", "F_G_H2O", "F_G_N2", "F_G_O2", "F_L_MEA", "F_L_H2O", "F_L_CO2", "T_G_in", "T_L_in", "P_in")
CONTRASTS = (
    ("inlet_pressure", "original", "inlet_pressure"),
    ("common_dry_feed", "inlet_pressure", "dry_old"),
    ("dry_to_wet", "dry_old", "wet_old"),
    ("vapor_parameters_wet", "wet_old", "wet_new"),
    ("closure_wet", "wet_new", "species_wet"),
    ("original_gap", "original", "species_wet"),
    ("vapor_parameters_dry", "dry_old", "dry_new"),
    ("closure_dry", "dry_new", "species_dry"),
    ("dry_to_wet_nine_new", "dry_new", "wet_new"),
    ("dry_to_wet_species", "species_dry", "species_wet"),
    ("film_wet", "reduced_wet", "species_wet"),
    ("film_dry", "reduced_dry", "species_dry"),
)


def require(condition, context):
    if not condition:
        raise ValueError(context)


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def vector(resolved):
    liquid, gas, tl, tg, _, _, _, pressure, _ = resolved["parameters"]
    ids = resolved.get("feed_ids")
    if ids:
        require(ids == {"liquid": ["carbon-dioxide", "monoethanolamine", "water"],
                        "vapor": ["carbon-dioxide", "water", "nitrogen", "oxygen"]}, ids)
    return dict(zip(FEED_FIELDS, (*gas, liquid[1], liquid[2], liquid[0], tg, tl, pressure), strict=True))


def nine_result(path):
    attempt_path = path.with_name(path.name.replace(".request.json", ".attempt.json.gz"))
    if not attempt_path.is_file():
        return None
    request = read(path)
    attempt = read(attempt_path)
    require(digest(path) == attempt["request_sha256"], path)
    vapor = Path(request["settings"]["bulk_vapor_parameters"])
    require(digest(vapor) == attempt["vapor_parameters_sha256"] == request["vapor_parameters_sha256"], path)
    result, profiles = attempt["result"], attempt["profiles"]
    last_first = lambda column: column[-1] - column[0]
    mass = {s: last_first(profiles["Fl"][f"Fl_{s}"]) - last_first(profiles["Fv"][f"Fv_{s}"])
            for s in ("CO2", "H2O")}
    energy = last_first(profiles["Hl"]["Hlf"]) - last_first(profiles["Hv"]["Hvf"])
    native = attempt["native_profile"]
    pressure = np.asarray(native["_native_state_scaled"])[6] * native["_native_state_layout"]["state_scale"][6]
    temperature = profiles["T"]
    return {
        "source": str(attempt_path), "source_sha256": digest(attempt_path), "accepted": attempt["status"] == "accepted",
        "status": result["message"], "feed": vector(request["resolved_inputs"]), "vapor_sha256": digest(vapor),
        "capture_pct": result["capture_pct"], "input_nodes": request["settings"]["mesh_points"],
        "final_nodes": result["final_mesh_nodes"], "wall_s": request["execution"]["wall_limit_s"],
        "runtime_s": result["runtime_s"], "scaled_residual": result["max_rms_residual"],
        "boundary_residual": result["max_scaled_boundary_residual"], "pressure_drop_Pa": pressure[0] - pressure[-1],
        "terminal_CO2_defect_mol_s": mass["CO2"], "terminal_H2O_defect_mol_s": mass["H2O"],
        "terminal_energy_defect_W": energy, "physical_certificate": None,
        "grid": temperature["Position"], "liquid": temperature["Tl"], "vapor": temperature["Tv"],
    }


def twelve_result(path, request_path, case, *, archived=False, species=True):
    if not path.is_file():
        return None
    attempt = read(path)
    execution = attempt["execution"]
    if execution["status"] == "prepared":
        return None
    result = attempt.get("result") or {}
    certificate = attempt.get("physical_certification") or {}
    profile = attempt.get("native_profile") or {}
    config = attempt["config"]
    settings = config["numerics"]["solver_settings"]
    require(settings["nodes"] == nodes(case), path)
    if species:
        require((settings["film_cells"], settings["film_rate_multiplier"], settings["film_mobility_power"]) ==
                (96, FIT_A_FILM_RATE_MULTIPLIER, 0), path)
    require(config["numerics"]["method"] == "trapezoidal", path)
    root = Path(attempt["source_identity"]["repository_root"])
    hashes = {str(Path(p).relative_to(root)): sha for p, sha in config["dependencies"]["input_hashes"].items()}
    gas_reference = str(Path(config["dependencies"]["references"][0]).relative_to(root))
    require(gas_reference == str(VAPOR["new"]) and hashes[gas_reference] == digest(VAPOR["new"]), path)
    if archived:
        for reference, sha in hashes.items():
            require(digest(Path(reference)) == sha, (path, reference))
        declared = read(request_path)
        physical_path = Path(declared["case"]["physical_input_file"])
        require(str(physical_path) == str(Path(config["case"]["physical_input_file"]).relative_to(root)), path)
        require(attempt["resolved_inputs"]["source_lineage"]["physical_input_file_sha256"] == digest(physical_path), path)
        require(attempt["engine"]["actual_sha256"] == read(Path("integration/epcsaft_contract.json"))["final_identity"]["wheel_sha256"], path)
    failure = attempt.get("failure") or {}
    capture = certificate.get("capture")
    grid, state = np.asarray(profile.get("grid", [])), np.asarray(profile.get("state_matrix", []))
    accepted = attempt["numerical_acceptance"] == attempt["physical_acceptance"] == "accepted"
    offsets = state.ndim == 2
    return {
        "source": str(path), "source_sha256": digest(path), "accepted": accepted,
        "status": result.get("status", failure.get("message", execution["status"])),
        "feed": vector(attempt["resolved_inputs"]) if "resolved_inputs" in attempt else None,
        "vapor_sha256": hashes[gas_reference],
        # The retained 6C and 7C reduced seeds record terminal flows without a percentage.
        "capture_pct": 100 * (1 - capture["outlet_vapor_co2_mol_s"] / capture["inlet_vapor_co2_mol_s"]) if capture else None,
        "input_nodes": settings["nodes"], "final_nodes": settings["nodes"],
        "wall_s": config["execution"]["wall_limit_s"], "runtime_s": execution.get("runtime_s"),
        "scaled_residual": result.get("scaled_residual_inf"),
        "boundary_residual": certificate.get("scaled_residual_inf", {}).get("boundary"),
        "pressure_drop_Pa": state[6, 0] - state[6, -1] if offsets else None,
        "terminal_CO2_defect_mol_s": (state[0, -1] - state[0, 0]) - (state[2, -1] - state[2, 0]) if offsets else None,
        "terminal_H2O_defect_mol_s": (state[1, -1] - state[1, 0]) - (state[3, -1] - state[3, 0]) if offsets else None,
        "terminal_energy_defect_W": None, "physical_certificate": certificate.get("accepted"),
        "grid": grid / grid[-1] if offsets else [], "liquid": state[4] if offsets else [], "vapor": state[5] if offsets else [],
    }


def rmse(values):
    return sqrt(statistics.mean(value * value for value in values))


def build_tables(output):
    observed = records(PREVIOUS / "tap_temperatures_n65.csv")
    retained = records(PREVIOUS / "capture_comparison.csv")
    attempts, parity, captures, taps, capture_deltas, tap_deltas = [], [], [], [], [], []
    for case in CASES:
        measured_capture, = {float(row["observed_capture_pct"]) for row in retained if row["case"] == case}
        observations = [(float(row["Position"]), float(row["reported_K"])) for row in observed if row["case_id"] == case]
        require(len(observations) == 5, (case, observations))
        entries = {stage: nine_result(output / "nine" / case / f"{stage}.request.json")
                   for stage in NINE_STAGES}
        wet_dir = SPECIES / case / f"species_n{nodes(case)}_m96"
        dry_dir = output / "dry" / case
        entries.update(
            species_wet=twelve_result(wet_dir / "attempt.json.gz", wet_request(case), case, archived=True),
            reduced_wet=twelve_result(Path(read(wet_request(case))["initialization"]["values"]["retained_profile"]),
                                      wet_request(case), case, archived=True, species=False),
            species_dry=twelve_result(dry_dir / "species" / "attempt.json.gz", dry_dir / "species.request.json", case),
            reduced_dry=twelve_result(dry_dir / "reduced" / "attempt.json", dry_dir / "reduced.request.json", case,
                                      species=False),
        )
        for stage, result in entries.items():
            if result is None:
                continue
            attempts.append({"case": case, "stage": stage, **{key: value for key, value in result.items()
                             if key not in ("grid", "liquid", "vapor", "feed")}})
            capture = result["capture_pct"]
            if not result["accepted"]:
                continue
            captures.append(dict(case=case, stage=stage, observed_pct=measured_capture,
                                 predicted_pct=capture, error_pp=capture - measured_capture))
            locations, measured = zip(*observations, strict=True)
            liquid, vapor = (np.interp(locations, result["grid"], result[phase]) for phase in ("liquid", "vapor"))
            taps.extend(dict(case=case, stage=stage, z_over_H=z, observed_K=truth, liquid_K=tl, vapor_K=tg)
                        for z, truth, tl, tg in zip(locations, measured, liquid, vapor, strict=True))

        for basis in ("wet", "dry"):
            nine, twelve = entries[f"{basis}_new"], entries[f"species_{basis}"]
            if nine is None or twelve is None or twelve["feed"] is None:
                continue
            require(nine["feed"] == twelve["feed"], (case, basis, nine["feed"], twelve["feed"]))
            require(nine["vapor_sha256"] == twelve["vapor_sha256"], (case, basis))
            reduced = entries[f"reduced_{basis}"]
            if reduced and reduced["feed"]:
                require(reduced["feed"] == twelve["feed"] and reduced["vapor_sha256"] == twelve["vapor_sha256"],
                        (case, basis, reduced["source"]))
            parity.append({"case": case, "basis": basis, "exact_feed_parity": True, "exact_vapor_parity": True,
                           **nine["feed"], "vapor_sha256": nine["vapor_sha256"],
                           "nine_source": nine["source"], "twelve_source": twelve["source"]})

        for name, start, end in CONTRASTS:
            selected = {row["stage"]: row for row in captures if row["case"] == case and row["stage"] in (start, end)}
            if len(selected) != 2:
                continue
            a, b = selected[start], selected[end]
            capture_deltas.append(dict(case=case, contrast=name, start=start, end=end,
                                       capture_delta_pp=b["predicted_pct"] - a["predicted_pct"],
                                       absolute_error_delta_pp=abs(b["error_pp"]) - abs(a["error_pp"])))
            from_taps, to_taps = ([row for row in taps if row["case"] == case and row["stage"] == stage]
                                  for stage in (start, end))
            for a, b in zip(from_taps, to_taps, strict=True):
                require(a["z_over_H"] == b["z_over_H"], (case, name, a, b))
                tap_deltas.append(dict(case=case, contrast=name, z_over_H=a["z_over_H"],
                                       liquid_delta_K=b["liquid_K"] - a["liquid_K"],
                                       vapor_delta_K=b["vapor_K"] - a["vapor_K"]))

    metrics, delta_metrics = [], []
    for stage in (*NINE_STAGES, "species_wet", "species_dry", "reduced_wet", "reduced_dry"):
        matching = [row for row in captures if row["stage"] == stage]
        temperatures = [row for row in taps if row["stage"] == stage]
        if matching:
            metrics.append(dict(stage=stage, cases=len(matching), taps=len(temperatures),
                                capture_mae_pp=statistics.mean(abs(row["error_pp"]) for row in matching),
                                **{f"{phase}_tap_rmse_K": rmse(row[f"{phase}_K"] - row["observed_K"]
                                                               for row in temperatures) for phase in ("liquid", "vapor")}))
    for contrast, _, _ in CONTRASTS:
        matching = [row for row in capture_deltas if row["contrast"] == contrast]
        temperatures = [row for row in tap_deltas if row["contrast"] == contrast]
        if matching:
            delta_metrics.append(dict(contrast=contrast, cases=len(matching), taps=len(temperatures),
                                      capture_mean_abs_delta_pp=statistics.mean(abs(x["capture_delta_pp"]) for x in matching),
                                      capture_max_abs_delta_pp=max(abs(x["capture_delta_pp"]) for x in matching),
                                      **{f"{phase}_tap_rms_delta_K": rmse(row[f"{phase}_delta_K"] for row in temperatures)
                                         for phase in ("liquid", "vapor")}))
    return dict(attempts=attempts, parity=parity, captures=captures, taps=taps, capture_deltas=capture_deltas,
                tap_deltas=tap_deltas, metrics=metrics, delta_metrics=delta_metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    tables = build_tables(args.output)
    for name, rows in tables.items():
        if rows:
            table(args.output / f"{name}.csv", rows)
    if args.require_complete:
        require(len(tables["parity"]) == 2 * len(CASES), "Missing matched input checks")
        require(all(row["cases"] == len(CASES) for row in tables["metrics"]), "Missing accepted comparisons")
        require(len(tables["delta_metrics"]) == len(CONTRASTS), "Missing decomposition contrasts")
        require(all(row["cases"] == len(CASES) for row in tables["delta_metrics"]), "Incomplete decomposition")
    print("Accepted cases by stage:", {row["stage"]: row["cases"] for row in tables["metrics"]})
    print("Exact feed and bulk vapor parameter matches:", len(tables["parity"]))


if __name__ == "__main__":
    main()
