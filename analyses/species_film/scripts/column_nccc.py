"""Prepare and execute the seven-case fit-A species-film campaign."""
import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from mea_absorption_column.column import _case_frame, _column_grid, _resolved_inputs, _safe, run_column
from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER, resolve_column_config

from film_cases import ROOT

RUN = Path("analyses/species_film/results/runs/seven_case")
REFERENCE = Path("analyses/nccc_validation/results/runs/issue103_mesh")
TRANSPORT_BASIS = RUN.with_name("transport_basis")
CASES = tuple(f"{n}C" for n in range(1, 8))
THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def previous_attempt(case, nodes):
    return REFERENCE / f"finite_rate_{case.lower()}_trapezoidal_{nodes}" / "attempt.json"


def relocate_seed(request, source, target):
    """Relocate the archived seed, checking the physical inputs before use."""
    attempt = read(source)
    config = resolve_column_config(request)
    previous = attempt["config"]
    current = config.as_dict()
    assert previous["numerics"] == current["numerics"], source
    assert {"mea_diffusivity_anchors": False, **previous["model"]} == {
        "mea_diffusivity_anchors": False, **current["model"]
    }, source
    assert attempt["engine"]["actual_sha256"] == config.engine.sha256, source
    assert attempt["engine"]["expected_commit"] == config.engine.commit, source
    assert attempt["numerical_acceptance"] == attempt["physical_acceptance"] == "accepted", source
    assert attempt["physical_certification"]["accepted"], source

    # The archived worktree no longer exists. The #95 edit to the property file
    # changed the correlation enthalpy only; this formulation uses native enthalpy.
    previous_root = Path(attempt["source_identity"]["repository_root"])
    archived_hashes = {str(Path(p).relative_to(previous_root)): sha
                       for p, sha in previous["dependencies"]["input_hashes"].items()}
    current_hashes = {str(Path(p).relative_to(ROOT)): sha
                      for p, sha in current["dependencies"]["input_hashes"].items()}
    thermo_source = "src/mea_absorption_column/Properties/Thermophysical_Properties.py"
    assert archived_hashes.pop(thermo_source) == "861ab559654d572fe0fad7f628f6dfaedeec624cff1559395e08023a1c04c8f3"
    assert current_hashes.pop(thermo_source) == "b308550acf09d140a6348295cdad7d7653551877c92ee7cc888d94e69af2d749"
    original_transport = Path(previous["dependencies"]["transport_input"])
    assert archived_hashes.pop(str(original_transport)) == digest(original_transport), source
    current_hashes.pop(current["dependencies"]["transport_input"])
    assert archived_hashes == current_hashes, source

    inputs = _safe(_resolved_inputs(config, _case_frame(config)[0]))
    for key in ("case_id", "parameters", "raw_input", "conserved_policy", "physical_input_sha256", "feed_ids"):
        assert attempt["resolved_inputs"][key] == inputs[key], (source, key)
    grid = attempt["native_profile"]["grid"]
    settings = current["numerics"]["solver_settings"]
    assert np.array_equal(grid, _column_grid(grid[-1], settings["nodes"], settings["end_clustering"])), source

    attempt["seed_relocation"] = {
        "archived_attempt": str(source), "archived_attempt_sha256": digest(source),
        "archived_config_sha256": attempt["config_sha256"],
        "archived_transport_input": previous["dependencies"]["transport_input"],
        "property_source_change": "#95 correlation enthalpy, unused by the native-enthalpy formulation",
    }
    attempt["config"] = current
    attempt["config_sha256"] = config.resolved_config_sha256
    attempt["resolved_inputs"] = inputs
    attempt["source_identity"]["repository_root"] = str(ROOT)
    write(target, attempt)


def prepare(output):
    for case in CASES:
        directory = output / case
        directory.mkdir(parents=True, exist_ok=True)
        if case == "3C":
            for name in ("species_n33_m96", "species_n65_m96", "species_n33_m96_ions_lower",
                         "species_n33_m96_ions_upper"):
                request = read(TRANSPORT_BASIS / f"{name}.request.json")
                request["numerics"]["solver_settings"]["film_rate_multiplier"] = FIT_A_FILM_RATE_MULTIPLIER
                request["execution"].update(output_dir=str(directory / name), wall_limit_s=1000)
                write(directory / f"{name}.request.json", request)
            continue

        request = read(REFERENCE / f"finite_rate_{case.lower()}_trapezoidal_65_request.json")
        deps = request["dependencies"]
        original_transport = Path(deps["transport_input"])
        transport = read(original_transport)
        assert (original_transport.parent / transport["thermodynamic_input"]).resolve() == Path(deps["thermodynamics_input"]).resolve()
        transport["thermodynamic_input"] = os.path.relpath(deps["thermodynamics_input"], directory)
        for closure in transport["property_laws"].values():
            provenance = closure.get("source", {})
            path = provenance.get("repository_path")
            if path:
                provenance["sha256"] = digest(Path(path))
        updated_transport = directory / "transport.json"
        write(updated_transport, transport)
        deps["transport_input"] = str(updated_transport)
        seed = directory / "reduced_n65_seed.json"
        request["initialization"] = {"values": {}}
        request["execution"].update(output_dir=str(directory / "reduced_n65"), wall_limit_s=450)
        relocate_seed(request, previous_attempt(case, 65), seed)
        reduced = read(REFERENCE / f"finite_rate_{case.lower()}_trapezoidal_65_request.json")
        reduced["dependencies"] = deps
        reduced["numerics"]["solver_settings"]["nodes"] = 33
        reduced["initialization"] = {"values": {"retained_profile": str(seed)}}
        reduced["execution"].update(output_dir=str(directory / "reduced_n33"), wall_limit_s=450)
        write(directory / "reduced_n33.request.json", reduced)

        powers = (-1, 0, 1) if case == "7C" else (0,)
        for nodes, mobility in [(33, power) for power in powers] + [(65, 0)]:
            seed_path = directory / "reduced_n33" / "attempt.json" if nodes == 33 else seed
            name = f"species_n{nodes}_m96" + {0: "", -1: "_ions_lower", 1: "_ions_upper"}[mobility]
            request["model"] = {"film_model": "species_film"}
            request["initialization"] = {"values": {"retained_profile": str(seed_path)}}
            request["numerics"]["solver_settings"].update(
                nodes=nodes, film_cells=96, film_rate_multiplier=FIT_A_FILM_RATE_MULTIPLIER, film_mobility_power=mobility,
            )
            request["execution"].update(output_dir=str(directory / name), wall_limit_s=1000)
            write(directory / f"{name}.request.json", request)



def prepare_refinement(directory):
    """Check a material 33-to-65 capture change on the next axial grid."""
    case = directory.name
    request = read(directory / "species_n65_m96.request.json")
    request["numerics"]["solver_settings"]["nodes"] = 129
    seed = directory / "reduced_n129_seed.json"
    reduced = read(REFERENCE / f"finite_rate_{case.lower()}_trapezoidal_129_request.json")
    reduced["dependencies"] = request["dependencies"]
    reduced["initialization"] = {"values": {}}
    reduced["execution"]["output_dir"] = str(directory / "reduced_n129")
    relocate_seed(reduced, previous_attempt(case, 129), seed)
    request["initialization"]["values"]["retained_profile"] = str(seed)
    request["execution"].update(output_dir=str(directory / "species_n129_m96"), wall_limit_s=1500)
    write(directory / "species_n129_m96.request.json", request)

def solve(path):
    try:
        result = run_column(read(path))
        print({key: result[key] for key in ("execution", "failure", "numerical_acceptance",
                                            "physical_acceptance")}, flush=True)
    finally:
        usage = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        print("CPU seconds:", sum(item.ru_utime + item.ru_stime for item in usage), flush=True)


def run_request(path):
    log = path.with_name(path.name.removesuffix(".request.json") + ".log")
    with log.open("x") as stream:
        subprocess.run([sys.executable, __file__, "solve", str(path)],
                       stdout=stream, stderr=subprocess.STDOUT, env={**os.environ, **THREADS}, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "refine", "solve", "run"))
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.paths[0])
    elif args.action == "refine":
        for directory in args.paths:
            prepare_refinement(directory)
    elif args.action == "solve":
        solve(args.paths[0])
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(run_request, args.paths):
                pass


if __name__ == "__main__":
    main()
