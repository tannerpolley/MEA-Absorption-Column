"""Replay #114 Parts 2 and 3 with standalone PAS prime and retained P0 controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path

from mea_absorption_column import run_column
from mea_absorption_column.Thermodynamics.reactive_bundle import PAS_PRIME

RUN = Path(__file__).resolve().parent.relative_to(Path.cwd())
ONE_BED = tuple(f"{i}C" for i in range(1, 8))
INTERCOOLED = ("K6", "K6-corrected", "K9", "3A")
CASES = ONE_BED + INTERCOOLED
PART2 = RUN.with_name("issue114_pas_nccc_7case")
PART3 = RUN.with_name("issue114_pas_intercooled")
INPUT = RUN / "inputs/pas_prime_thermodynamics.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return json.load(stream)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def template_dir(case):
    if case in INTERCOOLED:
        return PART3 / "attempts" / case
    nodes = 65 if case in ("6C", "7C") else 33
    return PART2 / case / f"n{nodes}"


def prepare():
    receipt = read(PAS_PRIME / "provenance.json")
    declaration = read(PART2 / "inputs/pas_thermodynamics.json")
    declaration["status"] = "Qualified standalone MEA PAS prime candidate for stripper and process modeling"
    declaration["qualification"]["assessment"] = "Amine-Thermodynamics #450, commit 07f9480d6, through 393.15 K"
    for field, name in (("parameters", "parameters.json"), ("reactions", "engine-reactions.json"),
                        ("calorics", "ideal-gas-thermochemistry.json")):
        path = PAS_PRIME / name
        checksum = digest(path)
        assert checksum == receipt["pas_prime_sha256"][name]
        declaration[field] = {"repository_path": str(path.relative_to(Path.cwd())), "sha256": checksum}
        declaration["engine"]["reactive_inputs_sha256"][name] = checksum
    write(INPUT, declaration)

    for case in CASES:
        reference = read(template_dir(case) / "pas_fixed.request.json")
        transport = read(Path(reference["dependencies"]["transport_input"]))
        entry = transport["case"]
        assert digest(Path(entry["repository_path"])) == entry["sha256"]
        transport.update(thermodynamic_input=INPUT.name, thermodynamic_input_sha256=digest(INPUT))
        write(INPUT.parent / f"{case}.transport.json", transport)


def attempt(case, arm, seed=None, rate=None):
    target = RUN / "columns" / case / arm
    request = read(template_dir(case) / f"pas_{arm}.request.json")
    settings = request["numerics"]["solver_settings"]
    request["dependencies"].update(thermodynamics_input=str(INPUT),
                                   transport_input=str(INPUT.parent / f"{case}.transport.json"))
    request["execution"].update(output_dir=str(target), wall_limit_s=600 if settings["nodes"] == 33 else 900)
    if seed:
        request["initialization"]["values"]["retained_profile"] = str(seed)
        settings["film_rate_multiplier"] = rate
    write(target.with_suffix(".request.json"), request)
    with target.with_suffix(".log").open("x") as log:
        try:
            result = run_column(request)
        except Exception as exc:
            log.write(f"{type(exc).__name__}: {exc}\n")
            print(case, arm, "exception", exc, flush=True)
            return None
        status = {key: result[key] for key in ("execution", "numerical_acceptance", "physical_acceptance", "failure")}
        log.write(json.dumps(status, indent=2) + "\n")
    print(case, arm, status, flush=True)
    if result["numerical_acceptance"] == result["physical_acceptance"] == "accepted":
        return target / "attempt.json"
    return None


def campaign(case, rates):
    seed = attempt(case, "reduced")
    if seed is not None:
        for arm, rate in rates.items():
            attempt(case, arm, seed, rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    assert Path(os.environ["EPCSAFT_HSL_LIBRARY"]).is_file()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert os.environ[key] == "1", key
    profile = read(RUN / "dugas/profile.json")
    if not INPUT.exists():
        prepare()
    rates = {"fixed": 0.5902, "refit": profile["bounded_multiplier"]}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(campaign, case, rates) for case in args.cases]
        for job in jobs:
            job.result()
