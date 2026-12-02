"""Build matched Dugas and Case 3C tables from retained calculations."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from run import FIT_A, PAS_DUGAS, REFERENCE, RUN, check_rows, digest, load, relative, write
from calibrate_dugas import HOLDOUT, TRAIN, read_lines, slope_error, statistics
from wetted_wall import settings


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def defects(records):
    results = [solve for record in records for solve in record["solves"]]
    return {"solve_count": len(results),
            "missed_residual_limit": sum(not solve["accepted"] for solve in results),
            **{f"max_{key}": float(np.max([solve[key] for solve in results])) for key in (
                "residual_inf", "omitted_balance_scaled", "charge_scaled", "current_scaled",
                "element_flux_defect_scaled")}}


def dugas():
    rows = settings()
    results, predictions, summaries = [], [], {}
    for label, directory in (("fit_a", FIT_A), ("pas", PAS_DUGAS)):
        profile = load(directory / "profile.json")
        if profile["train_groups"] != TRAIN or profile["holdout_groups"] != HOLDOUT:
            raise ValueError("Unexpected Dugas train/holdout split")
        summaries[label] = {k: v for k, v in profile.items()
                            if k not in ("relative_slope_error_at_profile_samples", "group_best_multipliers")}
        profile_records, frozen_records = [], []
        for group in range(8):
            profile_path = directory / f"profile_{group}.jsonl"
            bounded_path = directory / f"bounded_{group}.jsonl"
            samples = read_lines(profile_path)
            frozen, = read_lines(bounded_path)
            base_samples = read_lines(FIT_A / profile_path.name)
            if [r["multiplier"] for r in samples] != [r["multiplier"] for r in base_samples]:
                raise ValueError(f"Unmatched rate grid for group {group}")
            if frozen["multiplier"] != profile["bounded_multiplier"]:
                raise ValueError(f"Frozen predictions do not use the recorded rate for group {group}")
            for record in [frozen, *samples]:
                check_rows(record, rows[6 * group:6 * (group + 1)])
            profile_records.extend(samples)
            frozen_records.append(frozen)
            stats = statistics(frozen)
            model_bulk_p = stats.pop("fit_a_equilibrium_fugacity_pa")
            best = profile["group_best_multipliers"][str(group)]
            slope_at_best = profile["relative_slope_error_at_profile_samples"][str(group)]
            split = "train" if group in TRAIN else "holdout"
            results.append({"dataset": label, "group": group, "split": split,
                            "frozen_multiplier": frozen["multiplier"],
                            "group_best_multiplier": best["multiplier"],
                            "group_best_matches_slope": best["matched_slope_within_profile"],
                            "group_best_sample_relative_slope_error": next(
                                (err for rate, err in slope_at_best.items()
                                 if float(rate) == best["multiplier"]), None),
                            "relative_slope_error": slope_error(stats),
                            "bulk_zero_flux_pa": model_bulk_p,
                            "bulk_zero_flux_relative_error": model_bulk_p / stats["measured_equilibrium_pa"] - 1,
                            **stats})
            for row in frozen["rows"]:
                data, pred = row["flux_mol_m2_s"], row["predicted_flux_mol_m2_s"]
                predictions.append({"dataset": label, "group": group, "split": split,
                                    "multiplier": frozen["multiplier"], **row,
                                    "flux_error_mol_m2_s": pred - data,
                                    "relative_flux_error": (pred - data) / abs(data) if data else None,
                                    "all_solves_accepted": frozen["all_solves_accepted"]})
        summaries[label]["profile_solve_defects"] = defects(profile_records)
        summaries[label]["frozen_solve_defects"] = defects(frozen_records)
        summaries[label]["profile_sha256"] = digest(directory / "profile.json")
        summaries[label]["frozen_rows_sha256"] = {i: digest(directory / f"bounded_{i}.jsonl") for i in range(8)}
    write(RUN / "dugas_summary.json", summaries)
    write_csv(RUN / "dugas_groups.csv", results)
    write_csv(RUN / "dugas_predictions.csv", predictions)


def retained_attempt(path):
    if path.exists():
        return load(path)
    with gzip.open(path.with_suffix(".json.gz"), "rt") as stream:
        return json.load(stream)


def column():
    reference = load(REFERENCE / "summary.json")
    receipt = load(RUN / "provenance.json")
    baseline = REFERENCE / "species_n33_m96/attempt.json"
    paths = {"fit_a_retained": baseline} | {
        name: RUN / "column" / name / "attempt.json"
        for name in ("pas_reduced", "fit_a", "pas_refit", "pas_fixed")
    }
    base = load(baseline)
    base_inputs = base["resolved_inputs"]
    base_hashes = {Path(p).parts[-2:]: h for p, h in base_inputs["solvent_identity"].items()}
    base_settings = base["config"]["numerics"]["solver_settings"]
    measured = reference["measured_capture_percent"]
    rows = []
    for label, path in paths.items():
        if not (path.exists() or path.with_suffix(".json.gz").exists()):
            continue
        attempt = retained_attempt(path)
        result = attempt.get("result") or {}
        certification = attempt.get("physical_certification") or {}
        capture = (certification.get("capture") or {}).get("percent")
        checks = certification.get("species_film") or {}
        config = attempt["config"]
        numerics = config["numerics"]["solver_settings"]
        inputs = attempt["resolved_inputs"]
        key = "pas" if label.startswith("pas") else "fit_a"
        files = receipt[f"{key}_sha256"]
        allowed_sets = [files]
        if key == "pas" and "archived_run_pas_sha256" in receipt:
            allowed_sets.append(receipt["archived_run_pas_sha256"])
        dataset = Path(receipt[f"{key}_dataset"]).name
        hashes = {Path(p).parts[-2:]: h for p, h in inputs["solvent_identity"].items()}
        if (attempt["engine"]["actual_sha256"] != receipt["wheel_sha256"]
                or inputs["physical_input_sha256"] != base_inputs["physical_input_sha256"]
                or not any(all(hashes.get((dataset, k)) == checksum for k, checksum in candidate.items())
                           for candidate in allowed_sets)):
            raise ValueError(f"Wheel, dataset or Case 3C input mismatch in {label}")
        ignored = {("three_c_fit_a", "transport.json"), ("inputs", "thermodynamics.json"),
                   *((Path(receipt["fit_a_dataset"]).name, name) for name in files)}
        if any(hashes.get(k) != h for k, h in base_hashes.items() if k not in ignored):
            raise ValueError(f"Gas or property input mismatch in {label}")
        if label != "pas_reduced" and any(numerics[k] != v for k, v in base_settings.items()
                                           if k != "film_rate_multiplier"):
            raise ValueError(f"Non-rate setting differs from the matched column run in {label}")
        rows.append({"case": label, "axial_nodes": numerics["nodes"], "film_cells": numerics.get("film_cells"),
                     "multiplier": numerics.get("film_rate_multiplier"), "capture_percent": capture,
                     "error_vs_measured_pp": capture - measured if capture is not None else None,
                     "delta_vs_retained_fit_a_pp": capture - base["physical_certification"]["capture"]["percent"]
                     if capture is not None else None, "runtime_s": attempt["execution"].get("runtime_s"),
                     "numerical_acceptance": attempt["numerical_acceptance"],
                     "physical_acceptance": attempt["physical_acceptance"],
                     "linear_solver": result.get("engine_liquid_linear_solver"),
                     "scaled_residual_inf": result.get("scaled_residual_inf"),
                     "max_film_omitted_balance": max(checks.get("scaled_omitted_balance_inf", []), default=None),
                     "max_film_element_flux_defect": max(checks.get("scaled_element_flux_defect_inf", []), default=None),
                     "max_film_charge": max(checks.get("scaled_charge", []), default=None),
                     "max_film_current": max(checks.get("scaled_current_inf", []), default=None),
                     "failure": (attempt.get("failure") or {}).get("message"),
                     "attempt": relative(path if path.exists() else path.with_suffix(".json.gz")),
                     })
    write_csv(RUN / "case_3c.csv", rows)


if __name__ == "__main__":
    dugas()
    column()
