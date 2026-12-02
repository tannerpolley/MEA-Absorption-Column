"""Replay matched species solves and feed-initialized Fit A workflows for #21."""
import argparse
from pathlib import Path
from statistics import median

from benchmark import RETAINED, SCRATCH, inputs, read, write
from quick_wins import relocate_species_seed, residual_and_jacobian, timed
from summarize import table
from summarize_quick_wins import samples


def report(output):
    rows = list(samples(output))
    matched = {}
    for row in rows:
        path = output / row["source"]
        record = read(path)
        if "liquid_tap_max_abs_K" in row:
            row["replay_pass"] = (row["capture_pass"] and row["grid_exact"] and row["conservation_accepted"]
                                  and max(row["liquid_tap_max_abs_K"], row["vapor_tap_max_abs_K"]) <= 0.01)
            if row["stage"].startswith("matched-"):
                result = read(path.parent / record["numerical_record"])
                matched[row["stage"], row["repetition"]] = result["native_profile"]
        measurement = record.get("measurement") or {}
        row["engine_liquid_linear_solver"] = measurement.get("engine_liquid_linear_solver")
        row["column_linear_solver"] = "mumps" if "linear solver MUMPS" in (measurement.get("worker_stdout") or "") else None
    table(output / "measurements.csv", rows)

    timing = {}
    for stage in ("matched-before", "matched-after"):
        selected = [row for row in rows if row["stage"] == stage and row.get("replay_pass")]
        if selected:
            timing[stage] = {"n": len(selected)}
            for field in ("wall_s", "cpu_s", "iterations", "launch_load_1m", "peak_load_1m"):
                values = [row[field] for row in selected]
                timing[stage][field] = {"median": median(values), "range": [min(values), max(values)]}
    pairs = {str(repeat): matched["matched-before", repeat] == matched["matched-after", repeat]
             for stage, repeat in matched if stage == "matched-before" and ("matched-after", repeat) in matched}
    write(output / "summary.json", {"matched_timing": timing, "matched_native_profiles_equal": pairs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("matched", "jacobian", "fresh", "report"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--case", choices=[f"{i}C" for i in range(1, 8)], default="3C")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.mode == "report":
        report(output)
        return
    scratch = SCRATCH / output.parent.name / output.name
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)

    case, repeat = args.case, args.repeat
    nodes = 65 if case in ("6C", "7C") else 33
    species, reference = inputs(case, nodes, "species")
    if args.mode == "fresh":
        reduced, _ = inputs(case, nodes, "seed")
        reduced["initialization"]["values"].pop("retained_profile", None)
        if case == "3C":
            reduced_reference = RETAINED / "transport_basis" / f"reduced_n{nodes}" / "attempt.json"
        else:
            retained = "reduced_n65_seed.json" if nodes == 65 else "reduced_n33/attempt.json"
            reduced_reference = RETAINED / "seven_case" / case / retained
        seed, record = timed(output, scratch, repeat, case, nodes, "seed", reduced, reduced_reference)
        measure = record.get("measurement") or {}
        if measure.get("numerical_acceptance") != "accepted" or measure.get("physical_acceptance") != "accepted":
            return
        species["initialization"]["values"]["retained_profile"] = str(seed.resolve())
    else:
        relocate_species_seed(species, scratch / f"{case}-{nodes}-reduced-seed.json")

    if args.mode == "jacobian":
        path = output / "residual_jacobian.json"
        write(path, residual_and_jacobian(species))
    else:
        timed(output, scratch, repeat, case, nodes, "species", species, reference)


if __name__ == "__main__":
    main()
