"""Replay the seven #21 Fit A species solves on the installed, pinned Engine."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import os
from pathlib import Path
import platform

from benchmark import LIMIT, RETAINED, SCRATCH, inputs, read, write
from quick_wins import timed


def replay(case, output, scratch, load_limit, declarations):
    nodes = 65 if case in ("6C", "7C") else 33
    directory = output / case
    directory.mkdir(exist_ok=True)
    scratch = scratch / case
    reduced, seed_reference = inputs(case, nodes, "seed")
    reduced["initialization"]["values"].pop("retained_profile", None)
    if case == "3C":
        seed_reference = RETAINED / "transport_basis/reduced_n33/attempt.json"
    species, species_reference = inputs(case, nodes, "species")
    # Hold the existing campaign's per-case wall limit fixed across both stages and wheels.
    wall_limit = species["execution"]["wall_limit_s"]
    for request in (reduced, species):
        request["execution"].update(wall_limit_s=wall_limit, process_isolation=True)
    if declarations is not None:
        source, thermo, digest = declarations
        for request in (reduced, species):
            if Path(request["dependencies"]["thermodynamics_input"]) != source:
                raise ValueError(f"{case} does not use the common Fit A declaration")
        transport_source = reduced["dependencies"]["transport_input"]
        if species["dependencies"]["transport_input"] != transport_source:
            raise ValueError(f"{case} seed and species transport declarations differ")
        transport = read(Path(transport_source))
        transport.update(thermodynamic_input=thermo.name, thermodynamic_input_sha256=digest)
        transport_path = thermo.with_name(f"{case}.transport.json")
        write(transport_path, transport)
        for request in (reduced, species):
            request["dependencies"].update(thermodynamics_input=os.path.relpath(thermo),
                                           transport_input=os.path.relpath(transport_path))

    seed, record = timed(directory, scratch, 1, case, nodes, "seed", reduced, seed_reference, load_limit=load_limit)
    outcome = record.get("measurement") or {}
    if outcome.get("numerical_acceptance") != "accepted" or outcome.get("physical_acceptance") != "accepted":
        print(f"{case}: species stage blocked by seed outcome {record['status']}", flush=True)
        return
    species["initialization"]["values"]["retained_profile"] = str(seed.resolve())
    timed(directory, scratch, 1, case, nodes, "species", species, species_reference, load_limit=load_limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("route", choices=("scalar", "batched"))
    parser.add_argument("--cases", nargs="+", choices=[f"{i}C" for i in range(1, 8)])
    parser.add_argument("--load-limit", type=float, default=LIMIT, help="Maximum one-minute load at worker launch")
    args = parser.parse_args()
    if not math.isfinite(args.load_limit) or args.load_limit <= 0:
        parser.error("--load-limit must be finite and positive")

    from mea_absorption_column.Thermodynamics.film_phase import epcsaft

    wheel, digest = epcsaft.provenance()
    identity = read(Path("integration/epcsaft_contract.json"))["final_identity"]
    batched = hasattr(epcsaft.Mixture, "pressure_first_actions")
    if digest != identity["wheel_sha256"] or batched != (args.route == "batched"):
        raise SystemExit(f"Unexpected wheel or pressure route: {wheel}, {digest}, batched={batched}")

    output = args.output.resolve()
    scratch = SCRATCH / output.parent.name / output.name
    output.mkdir(parents=True, exist_ok=True)
    write(output / "machine.json", {
        "engine_commit": identity["engine_commit"], "wheel_sha256": digest,
        "pressure_route": args.route, "platform": platform.platform(),
        "cpu_model": next(row.split(":", 1)[1].strip() for row in Path("/proc/cpuinfo").read_text().splitlines()
                          if row.startswith("model name")),
        "affinity": sorted(os.sched_getaffinity(0)), "workers": 3,
    })
    cases = args.cases or [f"{i}C" for i in (7, 6, 1, 2, 3, 4, 5)]
    declarations = None
    if batched:
        request, _ = inputs("3C", 33, "species")
        source = Path(request["dependencies"]["thermodynamics_input"])
        thermo = read(source)
        # The parameter, reaction, caloric and gas records retain their Fit A hashes.
        for key in ("engine_commit", "wheel_sha256", "release_tag"):
            thermo["engine"][key] = identity[key]
        path = output / "inputs" / "thermodynamics.json"
        path.parent.mkdir(exist_ok=True)
        write(path, thermo)
        declarations = source, path, hashlib.sha256(path.read_bytes()).hexdigest()
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(replay, case, output, scratch, args.load_limit, declarations) for case in dict.fromkeys(cases)]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
