"""Replay matched intercooled cases from the repository root."""

from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil

from mea_absorption_column import run_column

STUDY = Path("analyses/species_film/results/runs/issue114_pas_intercooled")
OUTPUT = Path(".pse-runs/species_film/issue114_pas_intercooled")
SLICE = Path("analyses/bvp_solution_methods/results/runs/issue19_slice_b_intercooled")
PART2 = STUDY.with_name("issue114_pas_nccc_7case")
PAS = PART2 / "inputs/pas_thermodynamics.json"
CASES = ("K6", "K6-corrected", "K9", "3A")
RATES = {"fit_a_species": FIT_A_FILM_RATE_MULTIPLIER, "pas_fixed": FIT_A_FILM_RATE_MULTIPLIER, "pas_refit": 0.6430}


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as handle:
        return json.load(handle)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def declare(output):
    pas = read(PAS)
    assert digest(PAS) == read(PART2 / "inputs/3C.pas_transport.json")["thermodynamic_input_sha256"]
    for key in ("parameters", "reactions", "calorics", "gas_parameters"):
        source = pas[key]
        assert digest(Path(source["repository_path"])) == source["sha256"], key
    for case in CASES:
        transport = read(SLICE / "inputs" / f"{case}.transport.json")
        path = SLICE / "inputs" / f"{case}.case.json"
        assert transport["case"] == {"repository_path": str(path), "sha256": digest(path)}, case
        transport.update(thermodynamic_input=os.path.relpath(PAS, output / "inputs"),
                         thermodynamic_input_sha256=digest(PAS))
        write(output / "inputs" / f"{case}.pas_transport.json", transport)


def fit_a_seed(case):
    return SLICE / "attempts" / f"{case}_17" / "attempt.json"


def solve(output, case, arm, seed=None):
    target = output / "attempts" / case / arm
    species = arm in RATES
    request = read(SLICE / "inputs" / f"{case}_17.request.json")
    request["numerics"]["solver_settings"]["liquid_density_source"] = "solved_state"
    request["execution"].update(output_dir=str(target), process_isolation=True, threads=1,
                                wall_limit_s=1500 if species else 1200)
    if arm.startswith("pas"):
        request["dependencies"] = {"thermodynamics_input": str(PAS),
                                   "transport_input": str(output / "inputs" / f"{case}.pas_transport.json")}
    if species:
        request["model"] = {"film_model": "species_film"}
        request["numerics"]["solver_settings"].update(
            film_cells=96, film_rate_multiplier=RATES[arm], film_mobility_power=0)
    if seed is not None:
        request["initialization"] = {"values": {"retained_profile": str(seed)}}
    request_path = target.with_suffix(".request.json")
    log_path = target.with_suffix(".log")
    if request_path.exists() or target.exists():
        raise FileExistsError(target)
    write(request_path, request)
    print(f"{case} {target.name}: starting", flush=True)
    try:
        result = run_column(request)
    except Exception as exc:
        log_path.write_text(f"{type(exc).__name__}: {exc}\n")
        raise
    status = " ".join(result[k] for k in ("numerical_acceptance", "physical_acceptance"))
    capture = (result["physical_certification"].get("capture") or {}).get("percent")
    failure = (result.get("failure") or {}).get("message")
    message = f"{case} {target.name}: {status}, capture={capture}, failure={failure}"
    log_path.write_text(message + "\n")
    attempt = target / "attempt.json"
    if species and attempt.is_file():
        with attempt.open("rb") as source, attempt.with_suffix(".json.gz").open("xb") as packed:
            with gzip.GzipFile(fileobj=packed, mode="wb", compresslevel=6, mtime=0) as dest:
                shutil.copyfileobj(source, dest)
        attempt.unlink()
    print(message, flush=True)
    return attempt if status == "accepted accepted" else None


def campaign(output, case):
    seed = solve(output, case, "pas_reduced")
    if case != "K6":
        solve(output, case, "fit_a_species", fit_a_seed(case))
    if seed:
        solve(output, case, "pas_fixed", seed)
        solve(output, case, "pas_refit", seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    if (args.output / "attempts").exists():
        parser.error("Use a fresh output directory")
    declare(args.output)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(campaign, args.output, case) for case in CASES]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
