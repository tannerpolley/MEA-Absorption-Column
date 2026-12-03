"""Generate the Slice A declarations and run one attempt from the repository root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import traceback

import pandas as pd

from mea_absorption_column import run_column
from mea_absorption_column.config.column import resolve_column_config
from mea_absorption_column.misc.Convert_Data import convert_data


STUDY = Path(__file__).resolve().parent.relative_to(Path.cwd())
FIT_A = Path("analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/inputs")
THERMO = FIT_A / "thermodynamics.json"
SOURCE = Path("src/mea_absorption_column/data/SRP_method_cases.csv")
STARTS = {"3C-default": None, "3C-S0": (0.0, 0.0), "3C-S1": (0.50, 30.0), "3C-S2": (0.99, 0.0)}
JOBS = (*STARTS, "SRP-LG7-n33", "SRP-LG7-n65")
SRP_RETRIES = ("SRP-LG7-n33-linear", "SRP-LG7-n65-linear")
SRP_CONTINUATIONS = ("SRP-LG7-n33-continuation", "SRP-LG7-n65-continuation")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def reference(path):
    return {"repository_path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def prepare():
    directory = STUDY / "inputs"
    directory.mkdir(exist_ok=False)
    transport_path = FIT_A / "3C.transport.json"
    transport = read(transport_path)
    reference_case = read(Path(transport["case"]["repository_path"]))
    thermo = read(THERMO)
    frame = pd.read_csv(SOURCE, index_col="Run #").loc[["SRP-LG7"]]
    row = frame.iloc[0].to_dict()
    assert list(row.values())[:10] == [7, 20, .25, .3, .1, 315, 320, 109180, 1, .64]
    frame["H"] = 6.0
    converted, _, metadata = convert_data(frame, return_metadata=True, vapor_composition_mode="legacy_ratio")
    liquid, vapor, tl, tv, _, height, area, pressure, packing = converted
    tl, tv, height, area, pressure = map(float, (tl, tv, height, area, pressure))
    policy = transport["execution_policy"]
    bulk = [liquid[0], liquid[2], vapor[0], vapor[1], tl, tv, pressure, policy["initial_bulk_state"][7]]
    policy.update(id="srp_lg7_synthetic_feed_seed", initial_bulk_state=bulk)
    srp_case = directory / "SRP-LG7.case.json"
    write(srp_case, {
        "source_record": reference(SOURCE),
        "source_row": row,
        "model_input_row": {"w_MEA": row["w_MEA"], "Beds": metadata["beds"], "Intercoolers": 0},
        "assumptions": ["NCCC geometry and MellapakPlus 252Y packing", "Legacy ratio gas composition",
                        "Synthetic numerical verification case without measured capture or temperature taps"],
        "physical_inputs": {
            "case_id": "SRP-LG7", "height_m": height, "area_m2": area, "diameter_m": metadata["diameter_m"],
            "packing": packing, "liquid_feed_mol_s": liquid, "vapor_feed_mol_s": vapor,
            "liquid_feed_ids": thermo["liquid_feed_order"], "vapor_feed_ids": thermo["vapor_feed_order"],
            "liquid_temperature_k": tl, "vapor_temperature_k": tv, "bottom_pressure_pa": pressure,
            "liquid_branch_policy": policy["branch_policy"],
        },
        "initial_bulk_state": bulk, "initial_interface_bracket": policy["initial_interface_bracket"],
        "physical_residual_tolerance": policy["physical_residual_tolerance"],
        **{key: reference_case[key] for key in ("liquid_molar_masses_kg_mol", "vapor_molar_masses_kg_mol")},
    })
    srp_transport = directory / "SRP-LG7.transport.json"
    transport["case"] = reference(srp_case)
    transport["thermodynamic_input"] = os.path.relpath(THERMO, directory)
    transport["domain"]["unloaded_amine_mass_fraction"]["monoethanolamine"]["source"] = (
        "SRP_method_cases.csv SRP-LG7 unloaded-solvent MEA mass fraction"
    )
    write(srp_transport, transport)
    for label in JOBS:
        is_3c = label in STARTS
        request = {
            "preset": "twelve_state_conserved",
            "dependencies": {"thermodynamics_input": str(THERMO),
                             "transport_input": str(transport_path if is_3c else srp_transport)},
            "model": {"film_model": "finite_rate_film", "henry_basis": "epcsaft_free_co2"},
            "numerics": {"method": "trapezoidal", "solver_settings": {
                "nodes": 65 if label.endswith("n65") else 33, "quadrature_points": 9,
                "tolerance": 1e-7, "max_iterations": 60, "end_clustering": 1.0}},
            "execution": {"threads": 1, "wall_limit_s": 600 if is_3c else 1200},
        }
        if (start := STARTS.get(label)) is not None:
            request["initialization"] = {"policy": "linear_absorption", "values": {
                "capture_fraction": start[0], "temperature_bulge_k": start[1]}}
        config = resolve_column_config(request)
        assert config.engine.commit == thermo["engine"]["engine_commit"]
        write(directory / f"{label}.request.json", request)


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def prepare_srp_retries():
    """Test whether a seed with transfer and a thermal bulge avoids restoration."""
    for label in SRP_RETRIES:
        inputs = STUDY / "inputs"
        request = read(inputs / f"{label.removesuffix('-linear')}.request.json")
        request["initialization"] = {"policy": "linear_absorption", "values": {
            "capture_fraction": 0.975, "temperature_bulge_k": 36.0}}
        write(inputs / f"{label}.request.json", request)
    for label in SRP_CONTINUATIONS:
        request = read(inputs / f"{label.removesuffix('-continuation')}.request.json")
        request["numerics"]["solver_settings"].update(source_homotopy_initial_step=0.125,
                                                       source_homotopy_min_step=0.03125)
        write(inputs / f"{label}.request.json", request)


def run(label):
    directory = STUDY / "attempts"
    directory.mkdir(exist_ok=True)
    attempt_dir = directory / label
    request = read(STUDY / "inputs" / f"{label}.request.json")
    request["execution"]["output_dir"] = str(attempt_dir)
    # Keep the parent log as well as the worker stdout/stderr in attempt.json.
    with (directory / f"{label}.log").open("x", buffering=1) as log:
        print(f"Running {label} with wall limit {request['execution']['wall_limit_s']} s", file=log)
        wall, cpu = time.perf_counter(), time.process_time() + child_cpu()
        try:
            attempt = run_column(request)
            print(attempt["execution"]["status"], attempt["numerical_acceptance"], attempt["physical_acceptance"], file=log)
        except Exception:
            traceback.print_exc(file=log)
            raise
        finally:
            write(directory / f"{label}.timing.json", {"wall_s": time.perf_counter() - wall,
                                                       "cpu_s": time.process_time() + child_cpu() - cpu})


def probe_linear_solvers():
    """Query the installed solver defaults independently of column timing."""
    import casadi as ca
    from mea_absorption_column.column import _prepare_conserved_column_in_process

    solvers = {}
    for case, label in (("3C", "3C-default"), ("SRP-LG7", "SRP-LG7-n33")):
        request = read(STUDY / "inputs" / f"{label}.request.json")
        prepared = _prepare_conserved_column_in_process(resolve_column_config(request))
        liquid, _, tl, _, _, _, _, pressure, _ = prepared["resolved_inputs"]["parameters"]
        _, result = prepared["assembly"]["liquid"].solve((tl, pressure, *liquid))
        solvers[case] = result.linear_solver
    write(STUDY / "linear_solvers.json", {"engine_liquid_feed": solvers, "casadi_version": ca.__version__})

    x = ca.MX.sym("x")
    solver = ca.nlpsol("column_plugin_probe", "ipopt", {"x": x, "g": x, "f": 0}, {
        "ipopt.nlp_scaling_method": "none", "ipopt.hessian_approximation": "limited-memory",
        "ipopt.print_level": 5, "print_time": False,
    })
    solver(x0=0., lbg=1., ubg=1.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("prepare", "prepare-srp-retries", "probe-linear-solvers",
                                        *JOBS, *SRP_RETRIES, *SRP_CONTINUATIONS))
    args = parser.parse_args()
    if args.job == "prepare":
        prepare()
    elif args.job == "prepare-srp-retries":
        prepare_srp_retries()
    elif args.job == "probe-linear-solvers":
        probe_linear_solvers()
    else:
        run(args.job)
