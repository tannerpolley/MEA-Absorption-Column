"""Replay the #21 Fit A controls and vary PAS thermodynamics and rate."""

from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from mea_absorption_column.column import run_column

RUN = Path(__file__).resolve().parent.relative_to(Path.cwd())
ARCHIVE = RUN.with_name("issue114_pas_dugas")
REFERENCE = Path("analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate")
CASES = tuple(f"{i}C" for i in range(1, 8))
RATES = {"fit_a": FIT_A_FILM_RATE_MULTIPLIER, "pas_refit": 0.6430, "pas_fixed": FIT_A_FILM_RATE_MULTIPLIER}
BINDING_KEYS = {"thermodynamic_input", "thermodynamic_input_sha256"}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transport_physics(declaration):
    return {k: v for k, v in declaration.items() if k not in BINDING_KEYS}


def declare(output):
    thermo = read(ARCHIVE / "pas_thermodynamics.json")
    for key in ("parameters", "reactions", "calorics", "gas_parameters"):
        entry = thermo[key]
        assert digest(Path(entry["repository_path"])) == entry["sha256"], key
        if key != "gas_parameters":
            assert thermo["engine"]["reactive_inputs_sha256"][Path(entry["repository_path"]).name] == entry["sha256"]
    identity = read(Path("integration/epcsaft_contract.json"))["final_identity"]
    assert identity["engine_commit"] == "38fba6d496b64f932c3235359f86fc4ffa7393cf"
    for key in ("engine_commit", "wheel_sha256", "wheel_filename", "release_tag"):
        thermo["engine"][key] = identity[key]
    thermo_path = output / "pas_thermodynamics.json"
    write(thermo_path, thermo)

    archived_transport = read(ARCHIVE / "pas_transport.json")
    fit_a_3c = read(REFERENCE / "inputs/3C.transport.json")
    assert transport_physics(archived_transport) == transport_physics(fit_a_3c)
    for case in CASES:
        # Each case carries its own feeds, solver branch anchor and solvent mass fraction.
        pas = read(REFERENCE / "inputs" / f"{case}.transport.json")
        assert digest(Path(pas["case"]["repository_path"])) == pas["case"]["sha256"], case
        pas.update(thermodynamic_input=thermo_path.name, thermodynamic_input_sha256=digest(thermo_path))
        write(output / f"{case}.pas_transport.json", pas)


def nodes_for(case):
    return 65 if case in ("6C", "7C") else 33


def reference_record(case, stage):
    return REFERENCE / case / f"{case}-{nodes_for(case)}-1-{stage}-1.json"


def solve(directory, name, template):
    target = directory / name
    request = deepcopy(template)
    nodes = request["numerics"]["solver_settings"]["nodes"]
    wall = 600 if nodes == 33 else 1200
    request["execution"].update(output_dir=str(target), wall_limit_s=wall, threads=1, process_isolation=True)
    with target.with_suffix(".log").open("x") as log:
        write(target.with_suffix(".request.json"), request)
        try:
            result = run_column(request)
        except Exception as exc:
            log.write(f"{type(exc).__name__}: {exc}\n")
            raise
        status = {key: result[key] for key in ("execution", "numerical_acceptance", "physical_acceptance", "failure")}
        log.write(json.dumps(status, indent=2) + "\n")
    print(f"{directory.parent.name}/{directory.name}/{name}", status, flush=True)
    return (target / "attempt.json"
            if result["numerical_acceptance"] == result["physical_acceptance"] == "accepted" else None)


def campaign(output, case, nodes, arms):
    directory = output / case / f"n{nodes}"
    reduced = read(reference_record(case, "seed"))["request"]
    species = read(reference_record(case, "species"))["request"]
    for request in (reduced, species):
        request["numerics"]["solver_settings"]["nodes"] = nodes
    for group in ("fit_a", "pas"):
        selected = [arm for arm in arms if arm.startswith(group)]
        if not selected:
            continue
        if group == "pas":
            dependencies = {"thermodynamics_input": str(output / "inputs/pas_thermodynamics.json"),
                            "transport_input": str(output / "inputs" / f"{case}.pas_transport.json")}
            reduced["dependencies"] = species["dependencies"] = dependencies
        seed = solve(directory, f"{group}_reduced", reduced)
        if seed is None:
            print(f"{case} n{nodes}: {', '.join(selected)} blocked by {group} seed", flush=True)
            continue
        species["initialization"]["values"]["retained_profile"] = str(seed)
        for arm in selected:
            species["numerics"]["solver_settings"]["film_rate_multiplier"] = RATES[arm]
            solve(directory, arm, species)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if any(args.output.glob("*/*/*.request.json")):
        parser.error("Use a fresh output directory to replay the campaign")
    declare(args.output / "inputs")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(campaign, args.output, case, nodes_for(case), RATES)
                for case in ("7C", "6C", "3C", "1C", "2C", "4C", "5C")]
        jobs.append(pool.submit(campaign, args.output, "3C", 65, ("pas_refit",)))
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
