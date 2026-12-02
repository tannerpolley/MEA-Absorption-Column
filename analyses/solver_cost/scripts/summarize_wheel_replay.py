"""Compare retained #21 Engine replays on their shared case and mesh basis."""
import argparse
import csv
import hashlib
from pathlib import Path

from benchmark import CAPTURE_TOLERANCE_PP, LIMIT, read
from summarize import table
from summarize_quick_wins import RUN_NAME, TAP_SOURCE, compare


def load_attempts(output):
    for path in sorted(output.glob("*/*/*.json")):
        if RUN_NAME.fullmatch(path.name):
            record = read(path)
            yield path, record


def measurement_row(output, path, record):
    stage = path.parent.parent.name
    m = record.get("measurement") or {}
    stats = m.get("casadi_statistics") or {}
    failure = m.get("failure") or {}
    load = [sample["load_average"] for sample in record["load_samples"]]
    return {
        "case": record["case"], "nodes": record["nodes"], "wheel": stage,
        "film": record["film"], "retry": record["retry"], "status": record["status"],
        "numerical_acceptance": m.get("numerical_acceptance"), "physical_acceptance": m.get("physical_acceptance"),
        "wall_s": m.get("wall_s"), "cpu_s": m.get("cpu_s"), "ipopt_iterations": m.get("iterations"),
        "ipopt_status": stats.get("return_status"), "scaled_residual_inf": m.get("scaled_residual_inf"),
        "capture_percent": (m.get("capture") or {}).get("percent"),
        "linear_solver": m.get("engine_liquid_linear_solver"),
        "column_linear_solver": "mumps" if "linear solver MUMPS" in (m.get("worker_stdout") or "") else None,
        "launch_load_1m": load[0][0], "launch_load_5m": load[0][1], "launch_load_15m": load[0][2],
        "peak_load_1m": max(sample[0] for sample in load), "load_limit_1m": record.get("load_limit_1m", LIMIT),
        "load_accepted": record["load_accepted"],
        "jacobian_wall_s": stats.get("t_wall_nlp_jac_g"),
        "film_action_wall_s": sum(s["native_after"].get("film_actions", {}).get("wall_s", 0)
                                  - s["native_before"].get("film_actions", {}).get("wall_s", 0)
                                  for s in m["column_ipopt"]) if m.get("column_ipopt") else None,
        "failure_phase": failure.get("phase"), "failure": failure.get("message") or record.get("launcher_output"),
        "attempt": str(path.relative_to(output)),
    }


def physical_dependencies(record):
    dependencies = record["resolved_config"]["dependencies"].copy()
    original_root = Path(record["source_identity"]["repository_root"])
    hashes = dependencies["input_hashes"].copy()
    for key in ("thermodynamics_input", "transport_input"):
        path = Path(dependencies[key])
        expected = hashes.pop(str(original_root / path))
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input declaration changed after the run: {path}")
        dependencies[key] = read(path)
    dependencies["input_hashes"] = hashes
    engine = dependencies["thermodynamics_input"]["engine"]
    for key in ("engine_commit", "wheel_sha256", "release_tag"):
        del engine[key]
    for key in ("thermodynamic_input", "thermodynamic_input_sha256"):
        del dependencies["transport_input"][key]
    return dependencies


def parity_rows(species):
    with TAP_SOURCE.open() as handle:
        taps = {(row["case"], float(row["z_over_H"])) for row in csv.DictReader(handle)
                if row["film"] == "species_film"}
    for number in range(1, 8):
        case = f"{number}C"
        pair = {wheel: species.get((wheel, case)) for wheel in ("baseline", "candidate")}
        row = {"case": case}
        profiles = {}
        for wheel, entry in pair.items():
            if entry is None:
                row[f"{wheel}_status"] = "missing"
                continue
            path, record, measurement = entry
            for key in ("status", "wall_s", "cpu_s", "ipopt_iterations", "scaled_residual_inf", "capture_percent",
                        "linear_solver", "launch_load_1m", "peak_load_1m", "jacobian_wall_s", "film_action_wall_s"):
                row[f"{wheel}_{key}"] = measurement[key]
            if "numerical_record" in record:
                attempt = read(path.parent / record["numerical_record"])
                if (attempt.get("native_profile") or {}).get("available") and attempt.get("physical_certification"):
                    profiles[wheel] = attempt
        if len(profiles) == 2:
            before, after = (pair[wheel][1] for wheel in ("baseline", "candidate"))
            same_basis = all(before["resolved_config"][key] == after["resolved_config"][key]
                             for key in ("case", "model", "numerics"))
            same_basis = (same_basis and physical_dependencies(before) == physical_dependencies(after)
                          and profiles["baseline"]["resolved_inputs"]["physical_input_sha256"]
                          == profiles["candidate"]["resolved_inputs"]["physical_input_sha256"])
            details = compare(profiles["baseline"], profiles["candidate"], sorted(z for label, z in taps if label == case))
            baseline_capture, candidate_capture = (row[f"{wheel}_capture_percent"] for wheel in pair)
            delta = candidate_capture - baseline_capture if None not in (baseline_capture, candidate_capture) else None
            row.update(details, capture_delta_pp=delta, same_input_basis=same_basis,
                       initial_profile_exact=profiles["baseline"]["initial_profile"] == profiles["candidate"]["initial_profile"])
            row["parity_pass"] = (
                all(row[f"{wheel}_status"] == "accepted" and row[f"{wheel}_linear_solver"] == "ma57" for wheel in pair)
                and same_basis and details["grid_exact"] and delta is not None and abs(delta) <= CAPTURE_TOLERANCE_PP
                and max(details["liquid_tap_max_abs_K"], details["vapor_tap_max_abs_K"]) <= 0.01
            )
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    rows, species = [], {}
    for path, record in load_attempts(output):
        row = measurement_row(output, path, record)
        rows.append(row)
        if row["film"] == "species" and record.get("measurement"):
            species.setdefault((row["wheel"], row["case"]), (path, record, row))
    table(output / "measurements.csv", rows)
    table(output / "parity.csv", list(parity_rows(species)))


if __name__ == "__main__":
    main()
