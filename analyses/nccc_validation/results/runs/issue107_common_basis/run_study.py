"""Run the common-feed NCCC comparison from the repository root."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from mea_absorption_column.column import _resolved_inputs, _safe
from mea_absorption_column.config.column import resolve_column_config
from mea_absorption_column.misc.Convert_Data import convert_data
from mea_absorption_column.Run_Model import HENRY_SEED_WATER_VAPORIZATION_ENTHALPY, run_model
from mea_absorption_column.Thermodynamics.reactive_bundle import BULK_VAPOR, FIT_A, reactive_property_sources

RUN = Path(__file__).resolve().parent.relative_to(Path.cwd())
SPECIES = Path("analyses/species_film/results/runs/seven_case")
MESH = RUN.parent / "issue103_mesh"
CASES = tuple(f"{n}C" for n in range(1, 8))
THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1")
MASS_INPUTS = Path("src/mea_absorption_column/data/NCCC_2017_model_inputs_mass.csv")
VAPOR = {"old": BULK_VAPOR.relative_to(Path.cwd()), "new": BULK_VAPOR.with_name("parameters.json").relative_to(Path.cwd())}
NINE_STAGES = ("original", "inlet_pressure", "dry_old", "wet_old", "wet_new", "dry_new")


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def nodes(case):
    return 33 if case in CASES[:5] else 65


def wet_request(case):
    return SPECIES / case / f"species_n{nodes(case)}_m96.request.json"


def dry_case(case):
    payload = read(Path(read(wet_request(case))["case"]["physical_input_file"]))
    physical = payload["physical_inputs"]
    wet = physical["vapor_feed_mol_s"]
    masses = payload["vapor_molar_masses_kg_mol"]
    dry_mass = fsum(wet[i] * masses[i] for i in (0, 2, 3))
    factor = payload["model_input_row"]["G"] / dry_mass
    dry = [flow * factor for flow in wet]
    physical["vapor_feed_mol_s"] = dry
    physical["gas_mass_flow_basis"] = "reported_dry_mass; paper moisture basis unspecified"
    payload["initial_bulk_state"][2:4] = dry[:2]
    payload["assumptions"] = [
        text for text in payload["assumptions"] if not text.startswith("Reported gasmass interpreted")
    ] + [physical["gas_mass_flow_basis"]]
    return payload


def prepare_twelve(case, output):
    directory = output / "dry" / case
    wet = read(wet_request(case))
    reduced = read(MESH / f"finite_rate_{case.lower()}_trapezoidal_65_request.json")
    physical_path = directory / "case.json"
    write(physical_path, dry_case(case))
    transport = read(Path(wet["dependencies"]["transport_input"]))
    thermo = Path(wet["dependencies"]["thermodynamics_input"])
    transport["case"] = {"repository_path": str(physical_path), "sha256": digest(physical_path)}
    transport["thermodynamic_input"] = os.path.relpath(thermo, directory)
    transport["thermodynamic_input_sha256"] = digest(thermo)
    for law in transport["property_laws"].values():
        source = law.get("source", {})
        if "repository_path" in source:
            source["sha256"] = digest(Path(source["repository_path"]))
    transport["execution_policy"].update({
        key: read(physical_path)[key] for key in ("initial_bulk_state", "initial_interface_bracket")
    })
    transport_path = directory / "transport.json"
    write(transport_path, transport)
    # A column solution is reusable only for the identical feed, so each dry feed starts on 17 nodes and is refined.
    for request, label, count, limit in ((deepcopy(reduced), "reduced_n17", 17, 360), (reduced, "reduced", nodes(case), 360),
                                         (wet, "species", nodes(case), 1000)):
        request["case"].update(physical_input_file=str(physical_path), gas_flow_basis="reported_dry_mass",
                               vapor_composition_mode="dry_saturated")
        request["dependencies"] = {"thermodynamics_input": str(thermo), "transport_input": str(transport_path)}
        request["numerics"]["solver_settings"].update(nodes=count, end_clustering=1.0)
        request["execution"] = {"output_dir": str(directory / label), "threads": 1, "wall_limit_s": limit}
        seed = {"reduced": "reduced_n17", "species": "reduced"}.get(label)
        request["initialization"] = {"values": {"retained_profile": str(directory / seed / "attempt.json")} if seed else {}}
        write(directory / f"{label}.request.json", request)


def run_request(path):
    log = path.with_name(path.name.replace(".request.json", ".log"))
    request = read(path)
    limit = request["execution"]["wall_limit_s"]
    with log.open("x") as stream:
        execution = subprocess.run(
            ["timeout", "--kill-after=5s", f"{limit + 15}s", sys.executable, __file__, "solve", str(path)],
            env={**os.environ, **THREADS}, stdout=stream, stderr=subprocess.STDOUT,
        )
    if path.name == "species.request.json" and execution.returncode == 0:
        subprocess.run(["gzip", "-n", str(path.parent / "species" / "attempt.json")], check=True)
    print(path, execution.returncode, flush=True)
    return execution.returncode


def solved(path):
    """A retained accepted attempt is never recomputed or rewritten."""
    stem = path.name.removesuffix(".request.json")
    nine_path, twelve_path = path.with_name(f"{stem}.attempt.json.gz"), path.parent / stem / "attempt.json"
    if nine_path.is_file():
        return read(nine_path)["status"] == "accepted"
    if stem == "species":  # large records are kept compressed
        twelve_path = twelve_path.with_suffix(".json.gz")
    return twelve_path.is_file() and all(
        read(twelve_path)[key] == "accepted" for key in ("numerical_acceptance", "physical_acceptance"))


def dry_twelve(case, output):
    directory = output / "dry" / case
    species = directory / "species.request.json"
    if solved(species):
        return True
    reduced = directory / "reduced.request.json"
    if solved(reduced):
        return run_request(species) == 0
    prepare_twelve(case, output)
    return all(run_request(directory / f"{stage}.request.json") == 0 for stage in ("reduced_n17", "reduced", "species"))


def nine_inputs(case, output):
    frame = pd.read_csv(MASS_INPUTS, index_col=0).loc[[case]]
    wet = read(wet_request(case))
    wet_path = Path(wet["case"]["physical_input_file"])
    dry_path = output / "dry" / case / "case.json"
    if not dry_path.is_file():
        write(dry_path, dry_case(case))
    elif read(dry_path) != dry_case(case):
        raise ValueError(f"Dry feed differs from the paired case file {dry_path}")

    def resolve(path, basis):
        config = resolve_column_config({"case": {"physical_input_file": str(path),
                                               "vapor_composition_mode": "dry_saturated",
                                               "gas_flow_basis": basis}})
        return _safe(_resolved_inputs(config, frame))

    wet = resolve(wet_path, "reported_total_wet")
    dry = resolve(dry_path, "reported_dry_mass")
    parameters, raw_input, metadata = convert_data(
        frame, 0, "mass", return_metadata=True, vapor_composition_mode="dry_saturated",
        gas_flow_basis="reported_dry_mass", inlet_humidity_source="epcsaft",
    )
    original = _safe(dict(parameters=parameters, raw_input=raw_input, metadata=metadata))
    inlet = deepcopy(original)
    inlet["parameters"][7] = inlet["raw_input"][7] = wet["parameters"][7]
    return (original, inlet, dry, wet, wet, dry)


def prepare_nine(case, output):
    directory = output / "nine" / case
    settings = {
        "mesh_points": nodes(case), "max_nodes": 1000, "tol": .01, "bc_tol": .001,
        "thermal_state_mode": "temperature", "transform_mode": "raw",
        "return_internal_profile": True, "return_profiles": True, "verbose": 2,
        "reactive_dataset": str(FIT_A.relative_to(Path.cwd())),
        **reactive_property_sources(FIT_A, {}),
    }
    for stage, resolved in zip(NINE_STAGES, nine_inputs(case, output), strict=True):
        vapor = VAPOR["new" if stage.endswith("_new") else "old"]
        path = directory / f"{stage}.request.json"
        if solved(path):
            continue
        write(path, dict(case=case, resolved_inputs=resolved, stage=stage,
                         settings={**settings, "bulk_vapor_parameters": str(vapor)},
                         vapor_parameters_sha256=digest(vapor),
                         execution={"wall_limit_s": 240, "threads": 1}))
    return directory


def solve_nine(path):
    request = read(path)
    frame = pd.read_csv(MASS_INPUTS, index_col=0).loc[[request["case"]]]
    options = {**request["settings"], "_resolved_inputs": request["resolved_inputs"]}
    vapor = Path(options["bulk_vapor_parameters"])
    if digest(vapor) != request["vapor_parameters_sha256"]:
        raise ValueError("Nine-species bulk vapor input hash differs from request")
    kwargs = dict(method="scipy-bvp", data_type="mass", return_details=True, staged_beds=False)
    seed_source = None
    seed = None
    predecessor = dict(inlet_pressure="original", dry_old="inlet_pressure", wet_old="dry_old",
                       wet_new="wet_old", dry_new="dry_old").get(request["stage"])
    if predecessor:
        previous = path.with_name(f"{predecessor}.attempt.json.gz")
        if previous.is_file():
            prior = read(previous)
            if prior["status"] == "accepted":
                profile = prior["native_profile"]
                # Reuse the previous scaled coordinates solely as an initial
                # guess. The new boundary residual uses the requested SI feeds.
                initial = np.asarray(profile["_native_state_scaled"])
                grid = profile["_native_grid"]
                seed_source = {"path": str(previous), "sha256": digest(previous)}
    if seed_source is None:
        seed = run_model(frame, thermo_model="ideal_henry", **kwargs, solver_settings={
            **options, "tol": .5, "water_vaporization_enthalpy": HENRY_SEED_WATER_VAPORIZATION_ENTHALPY,
        })
        initial, grid = seed["_native_state_scaled"], seed["_native_grid"]
    result = run_model(frame, thermo_model="epcsaft_reactive_nine", **kwargs, solver_settings={
        **options, "jacobian_mode": "native", "reactive_reuse_states": True,
        "initial_guess_scaled": initial, "initial_guess_z": grid,
    })
    unchanged = digest(vapor) == request["vapor_parameters_sha256"]
    accepted = bool(result["success"] and unchanged)
    data = {
        "request_sha256": digest(path),
        "vapor_parameters_sha256": digest(vapor),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {str(p): digest(p) for p in sorted(Path("src/mea_absorption_column").rglob("*.py"))},
        "engine": read(Path("integration/epcsaft_contract.json"))["final_identity"],
        "status": "accepted" if accepted else "check_required",
        "result": {k: v for k, v in result.items() if not k.startswith("_")},
        "seed": None if seed is None else {k: v for k, v in seed.items() if not k.startswith("_")},
        "initial_profile": {"grid": grid, "state_scaled": initial, "retained_attempt": seed_source},
        "native_profile": {k: result[k] for k in ("_native_grid", "_native_state_scaled", "_native_state_layout")},
        "profiles": {k: result["_profiles"][k].reset_index().to_dict(orient="list") for k in ("T", "Fl", "Fv", "Hl", "Hv")},
    }
    target = path.with_name(path.name.replace(".request.json", ".attempt.json.gz"))
    with gzip.open(target, "xt") as stream:
        json.dump(_safe(data), stream, separators=(",", ":"), allow_nan=False)
    print(data["status"], result["capture_pct"], result["message"], flush=True)
    return int(not accepted)


def nine(case, output):
    directory = prepare_nine(case, output)
    paths = [directory / f"{stage}.request.json" for stage in NINE_STAGES]
    return all([solved(path) or run_request(path) == 0 for path in paths])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dry-twelve", "nine", "solve"))
    parser.add_argument("items", nargs="*")
    parser.add_argument("--output", type=Path, default=RUN)
    args = parser.parse_args()
    if args.action == "solve":
        path = Path(args.items[0])
        if "stage" in read(path):
            return solve_nine(path)
        from mea_absorption_column.column import run_column

        result = run_column(read(path))
        print({key: result.get(key) for key in ("numerical_acceptance", "physical_acceptance", "failure")}, flush=True)
        return int(any(result.get(key) != "accepted" for key in ("numerical_acceptance", "physical_acceptance")))
    campaign = nine if args.action == "nine" else dry_twelve
    with ThreadPoolExecutor(max_workers=2) as pool:
        return int(not all(list(pool.map(lambda case: campaign(case, args.output), args.items or CASES))))


if __name__ == "__main__":
    sys.exit(main())
