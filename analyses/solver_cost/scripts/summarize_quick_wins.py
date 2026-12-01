"""Compare the timed replays against the retained capture and temperatures."""
import argparse
import csv
from pathlib import Path
import re
from statistics import median

import numpy as np

from benchmark import read, write
from summarize import table

TAP_SOURCE = Path("analyses/species_film/results/runs/seven_case/temperature_taps.csv")
RUN_NAME = re.compile(r"\dC-\d+-\d+-(seed|reduced|species)-\d+\.json")


def compare(reference, result, positions):
    def temperatures(profile):
        grid = np.asarray(profile["grid"])
        return np.vstack([np.interp(positions, grid / grid[-1], temp)
                          for temp in profile["state_matrix"][4:6]])

    before, after = reference["native_profile"], result["native_profile"]
    old_taps, new_taps = temperatures(before), temperatures(after)
    delta = np.abs(old_taps - new_taps)
    certificate = result["physical_certification"]
    film = certificate.get("species_film", {})
    return {
        "state_matrix_exact": before["state_matrix"] == after["state_matrix"],
        "grid_exact": before["grid"] == after["grid"],
        "liquid_tap_max_abs_K": float(delta[0].max()),
        "vapor_tap_max_abs_K": float(delta[1].max()),
        "tap_printed_equal": bool(np.array_equal(np.round(old_taps, 2), np.round(new_taps, 2))),
        "conservation_accepted": certificate["accepted"],
        "column_scaled_residual_inf": max(certificate["scaled_residual_inf"].values()),
        "film_scaled_defect_inf": max((max(values) for key, values in film.items() if key.startswith("scaled_")),
                                      default=None),
    }


def samples(output):
    with TAP_SOURCE.open() as handle:
        tap_locations = {(row["case"], float(row["z_over_H"])) for row in csv.DictReader(handle)
                         if row["film"] == "species_film"}
    for path in sorted(output.glob("*/*.json")):
        if not RUN_NAME.fullmatch(path.name):
            continue
        record = read(path)
        sample = {key: record[key] for key in ("case", "nodes", "film", "repetition", "retry", "status", "load_accepted")}
        sample.update(stage=path.parent.name, source=str(path.relative_to(output)),
                      launch_load_1m=record["load_samples"][0]["load_average"][0],
                      peak_load_1m=max(s["load_average"][0] for s in record["load_samples"]))
        outcome = record.get("measurement")
        if outcome:
            cache = outcome["film_pressure_state_cache"] or {}
            sample.update(wall_s=outcome["wall_s"], cpu_s=outcome["cpu_s"], iterations=outcome["iterations"],
                          capture_error_pp=record["capture_error_pp"], capture_pass=record["capture_pass"],
                          failure=(outcome["failure"] or {}).get("message"),
                          max_child_rss_kib=outcome["max_child_rss_kib"],
                          misses=cache.get("misses"), cache_capacity=cache.get("maxsize"))
            if "numerical_record" in record and outcome["numerical_acceptance"] == outcome["physical_acceptance"] == "accepted":
                reference = read(Path(record["retained_attempt"]))
                result = read(path.parent / record["numerical_record"])
                positions = sorted(z for case, z in tap_locations if case == record["case"])
                retained = record["retained_capture_percent"]
                sample.update(capture_printed_equal=round(retained, 2) == round(retained + record["capture_error_pp"], 2),
                              **compare(reference, result, positions))
        yield sample


def summarize(rows):
    groups = {}
    for row in rows:
        if row["launch_load_1m"] < 8 and "wall_s" in row:
            groups.setdefault((row["stage"], row["film"]), {}).setdefault(row["repetition"], row)
    stats = {}
    for (stage, film), group in groups.items():
        times = [row["wall_s"] for row in group.values()]
        stats[f"{stage}/{film}"] = {
            "n": len(times), "wall_s": times, "median_wall_s": median(times),
            "range_wall_s": [min(times), max(times)], "cpu_s": [row["cpu_s"] for row in group.values()],
            "statuses": sorted(set(row["status"] for row in group.values())),
        }
    for stage in ("fresh", "budget-control", "coarse"):
        seeds, species = [groups.get((stage, film), {}) for film in ("seed", "species")]
        times = [seeds[i]["wall_s"] + species[i]["wall_s"] for i in sorted(seeds.keys() & species.keys())
                 if seeds[i]["status"] == species[i]["status"] == "accepted"]
        if times:
            stats[f"{stage}/workflow"] = {
                "n": len(times), "wall_s": times, "median_wall_s": median(times),
                "range_wall_s": [min(times), max(times)],
            }
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(samples(args.output))
    table(args.output / "measurements.csv", rows)
    write(args.output / "summary.json", summarize(rows))
