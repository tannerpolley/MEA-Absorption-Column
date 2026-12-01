"""Summarize matched column runs and retain their exact numerical records."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from benchmark import CASES, MESHES, SCRATCH, read, write

IPOPT_ROW = re.compile(r"^\s*([\w ]+?)\.+:\s*(\S+) \(sys:\s*(\S+) wall:\s*(\S+)\)$")
ACTION_GROUPS = ("film_actions", "liquid_actions", "vapor_actions")
LINEAR_ROWS = ("LinearSystemSymbolicFactorization", "LinearSystemFactorization", "LinearSystemBackSolve")


def retain_arrays(run_dir, log, scratch):
    """Save each distinct exact candidate, diagnostics and seed used, once."""
    attempt_path = scratch / log.stem / "column" / "attempt.json"
    if not attempt_path.exists():
        return
    attempt = read(attempt_path)
    fields = ("initial_profile", "initialization", "native_profile", "physical_certification",
              "diagnostics", "resolved_inputs", "scaling", "result")
    bundle = {key: attempt.get(key) for key in fields}
    if bundle["result"]:
        bundle["result"].pop("solver_statistics", None)
    if bundle["initialization"]:
        bundle["initialization"] = {key: value for key, value in bundle["initialization"].items()
                                    if not key.endswith("_s")}
    content = json.dumps(bundle, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    sha = hashlib.sha256(content).hexdigest()
    destination = run_dir / "numerical" / f"{sha}.json.gz"
    destination.parent.mkdir(exist_ok=True)
    if not destination.exists():
        destination.write_bytes(gzip.compress(content, compresslevel=6, mtime=0))
    return {
        "numerical_record": str(destination.relative_to(run_dir)),
        "numerical_record_sha256": sha,
        "attempt_id": attempt["attempt_id"],
        "resolved_config": attempt["config"],
        "source_identity": attempt["source_identity"],
    }


def costs(measurement):
    casadi = measurement["casadi_statistics"]
    if not casadi:
        return {}
    solver_timing, = measurement["column_ipopt"]
    before = solver_timing["native_before"]
    after = solver_timing["native_after"]
    native_wall = {action: after[action]["wall_s"] - before[action]["wall_s"] for action in after}
    engine_wall = sum(native_wall.get(action, 0) for action in ACTION_GROUPS)
    ipopt = {}
    for line in measurement["worker_stdout"].splitlines():
        match = IPOPT_ROW.fullmatch(line)
        if match:
            name, user, system, wall = match.groups()
            ipopt[name] = {"user_s": float(user), "system_s": float(system), "wall_s": float(wall)}
    linear = sum(ipopt[name]["wall_s"] for name in LINEAR_ROWS)
    functions = sum(value for name, value in casadi.items()
                    if name.startswith("t_wall_nlp_") or name == "t_wall_callback_fun")
    return {
        "column_ipopt_wall_s": solver_timing["wall_s"],
        "column_ipopt_cpu_s": solver_timing["cpu_s"],
        "engine_callback_wall_s": engine_wall,
        "film_engine_callback_wall_s": native_wall.get("film_actions", 0),
        "nested_liquid_solve_wall_s": native_wall["liquid_solve"],
        "casadi_residual_inclusive_wall_s": casadi["t_wall_nlp_g"],
        "casadi_jacobian_inclusive_wall_s": casadi["t_wall_nlp_jac_g"],
        "casadi_functions_excluding_counted_callbacks_wall_s": functions - engine_wall,
        "linear_factor_and_solve_wall_s": linear,
        "augmented_system_wall_s": ipopt["StdAugSystemSolverMultiSolve"]["wall_s"],
        "hessian_evaluations": sum(
            int(line.split("=")[1]) for line in measurement["worker_stdout"].splitlines()
            if line.startswith("Number of Lagrangian Hessian evaluations")),
    }


def table(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def measurements(run_dir):
    scratch = SCRATCH / run_dir.name
    rows = []
    for log in sorted(run_dir.glob("[37]C-*.json")):
        record = read(log)
        measurement = record.get("measurement") or {}
        load = [sample["load_average"][0] for sample in record["load_samples"]]
        rows.append({
            **{key: record[key] for key in ("case", "nodes", "film", "repetition", "retry", "status", "load_accepted")},
            "capture_percent": (measurement.get("capture") or {}).get("percent"),
            "retained_capture_percent": record["retained_capture_percent"],
            "capture_error_pp": record.get("capture_error_pp"),
            "wall_s": measurement.get("wall_s"), "cpu_s": measurement.get("cpu_s"),
            "iterations": measurement.get("iterations"), "load_1m_before": load[0], "load_1m_max": max(load),
            "source": log.name,
            **(costs(measurement) if measurement else {}),
        })
        if "numerical_record" not in record:
            retained = retain_arrays(run_dir, log, scratch)
            if retained:
                record.update(retained)
                write(log, record)
    return rows


def summarize(rows):
    samples = defaultdict(list)
    for row in rows:
        if row["status"] == "accepted" and row["load_accepted"] and row["film"] != "profile":
            samples[row["case"], row["nodes"], row["film"]].append(row)
    pairs = []
    for case in CASES:
        for nodes in MESHES:
            groups = {}
            for film in ("reduced", "species", "seed"):
                runs = samples[case, nodes, film]
                if not runs:
                    continue
                groups[film] = {"n": len(runs)}
                for key in runs[0]:
                    if key.endswith("_s") or key in ("iterations", "hessian_evaluations"):
                        values = [row[key] for row in runs]
                        groups[film][key] = {"median": median(values), "min": min(values), "max": max(values)}
            pair = {"case": case, "nodes": nodes, **groups}
            if "reduced" in groups and "species" in groups:
                pair["species_to_reduced_replay_ratio"] = groups["species"]["wall_s"]["median"] / groups["reduced"]["wall_s"]["median"]
            if "seed" in groups and "species" in groups:
                seed = groups["seed"]["wall_s"]["median"]
                species = groups["species"]["wall_s"]["median"]
                pair["species_solve_to_reduced_seed_ratio"] = species / seed
                pair["seed_plus_species_to_reduced_seed_ratio"] = (seed + species) / seed
            pairs.append(pair)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    rows = measurements(args.run_dir)
    table(args.run_dir / "measurements.csv", rows)
    write(args.run_dir / "summary.json", summarize(rows))


if __name__ == "__main__":
    main()
