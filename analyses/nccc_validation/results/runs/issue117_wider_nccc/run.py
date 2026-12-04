"""Execute Issue 117's five new cases from the repository root."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from mea_absorption_column import run_column
from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER
from mea_absorption_column.Thermodynamics.solvent_inputs import SolventInputs

STUDY = Path(__file__).resolve().parent.relative_to(Path.cwd())
INPUT = STUDY / "inputs"
NCCC = Path("analyses/nccc_validation")
FIT = Path("analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/inputs")
THERMO = FIT / "thermodynamics.json"
MORGAN = Path("src/mea_absorption_column/data/NCCC_2017_cases.csv")
AKULA = INPUT / "akula_S17_S18_K4.csv"
CASES = ("1D", "2D", "3D", "4D", "K4")
COARSE_STARTS = {
    "4D": ("upwind_17_start", 17, "upwind"),
    "K4": ("reduced_9_start", 9, "trapezoidal"),
}
THREADS = {
    key: "1"
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
}
BRACKET_PROBE = NCCC / "results/runs/issue109_twelve_state/interface_bracket.py"

sys.path.insert(0, str(NCCC / "scripts"))
from build_nccc_cases import build_case


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline="") as file:
        return list(csv.DictReader(file))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def case_packet(case):
    transport_path = FIT / "3C.transport.json"
    transport = read(transport_path)
    bridge = SolventInputs(THERMO.resolve(), transport_path.resolve())
    owner = read(NCCC / "inputs/joint_fit_f2/case_3c_provenance.json")
    if case == "K4":
        a = {row["quantity"]: float(row["K4_case3"]) for row in rows(AKULA)}
        # Reuse Morgan's loaded-solvent conversion and geometry. Replace the
        # gas conversion with the directly measured wet mass fractions.
        values = {
            "lean_solvent_flow_kg_h": a["lean_flow"],
            "flue_gas_flow_kg_h": a["wet_gas_flow"],
            "lean_loading_mol_co2_per_mol_mea": a["lean_loading"],
            "lean_solvent_mea_weight_fraction": a["lean_MEA_mass_fraction_unloaded"],
            "lean_solvent_temp_C": a["lean_temperature"],
            "inlet_gas_temp_C": a["gas_temperature"],
            "inlet_gas_pressure_kPa": a["pressure"],
            "top_pressure_kPa": a["pressure"],
            "inlet_gas_co2_mole_fraction": 0,
            "inlet_gas_o2_mole_fraction": 0,
            "beds": 3,
            "capture_pct_avg": 78.10,
        }
        row = {f"absorber_{key}": value for key, value in values.items()}
        packet = build_case(
            row | {"case_no": case, "campaign_year": 2014, "intercoolers": 2},
            bridge,
            owner,
        )
        physical = packet["physical_inputs"]
        masses = np.array(
            [a[f"wet_gas_{s}_mass_fraction"] for s in ("CO2", "H2O", "N2", "O2")]
        )
        gas = (
            a["wet_gas_flow"]
            / 3600
            * masses
            / masses.sum()
            / packet["vapor_molar_masses_kg_mol"]
        ).tolist()
        physical.update(
            vapor_feed_mol_s=gas,
            gas_mass_flow_basis="Akula S17 reported wet feed mass",
            humidity_assumption="Akula S17 normalized wet mass fractions",
            intercooler_draw_fractions=[
                min(1.0, a[f"IC{i}_flow"] / a["rich_flow"]) for i in (1, 2)
            ],
            intercooler_return_temperatures_k=[
                273.15 + a[f"IC{i}_return_temperature"] for i in (1, 2)
            ],
        )
        del physical["reported_top_pressure_pa"]
        packet["initial_bulk_state"][2:4] = gas[:2]
        packet["assumptions"] = [
            "Akula S17 wet feed and bottom pressure",
            "Akula S18 IC1 upper then IC2 lower, draw capped at one",
        ]
        for key in ("y_CO2", "y_O2"):
            del packet["model_input_row"][key]
        packet["source_record"] = {
            "repository_path": str(AKULA),
            "sha256": digest(AKULA),
        }
    else:
        row = next(row for row in rows(MORGAN) if row["case_no"] == case)
        packet = build_case(row, bridge, owner)
    packet["initial_interface_bracket"] = [0.0, 1.0]
    return packet, transport


def declare(case, base, packet, transport):
    case_path = base / "case.json"
    transport_path = base / "transport.json"
    write(case_path, packet)
    transport["case"] = {"repository_path": str(case_path), "sha256": digest(case_path)}
    transport["thermodynamic_input"] = os.path.relpath(THERMO, base)
    transport["execution_policy"].update(
        id=f"{case}_feed_seed",
        branch_policy=packet["physical_inputs"]["liquid_branch_policy"],
        **{
            key: packet[key]
            for key in (
                "initial_bulk_state",
                "initial_interface_bracket",
                "physical_residual_tolerance",
            )
        },
    )
    transport["domain"]["unloaded_amine_mass_fraction"]["monoethanolamine"].update(
        value=packet["model_input_row"]["w_MEA"],
        source="Case inlet on unloaded MEA plus water basis",
    )
    write(transport_path, transport)
    return case_path, transport_path


def request_for(
    base, nodes, wall, paths, seed=None, species=False, method="trapezoidal"
):
    settings = {
        "nodes": nodes,
        "tolerance": 1e-7,
        "max_iterations": 60,
        "end_clustering": 1.0,
        "liquid_density_source": "solved_state",
        "quadrature_points": 9,
    }
    model = {"film_model": "finite_rate_film", "henry_basis": "epcsaft_free_co2"}
    if species:
        settings.update(
            film_cells=96,
            film_rate_multiplier=FIT_A_FILM_RATE_MULTIPLIER,
            film_mobility_power=0,
        )
        model = {"film_model": "species_film"}
    case_path, transport_path = paths
    request = {
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": str(case_path)},
        "dependencies": {
            "thermodynamics_input": str(THERMO),
            "transport_input": str(transport_path),
        },
        "model": model,
        "numerics": {"method": method, "solver_settings": settings},
        "execution": {
            "threads": 1,
            "process_isolation": True,
            "wall_limit_s": wall,
            "output_dir": str(base / "result"),
        },
    }
    if seed is not None:
        request["initialization"] = {"values": {"retained_profile": str(seed)}}
    return request


def verify_bracket(case, work, packet, transport, nodes):
    root = work / "preflight"
    root.mkdir(exist_ok=True)
    # The very lean K4 feed has a valid conductance margin but its flux
    # residual remains negative at 1.5, so test beyond that endpoint.
    candidates = (1.0, 1.5, 2.0, 0.7, 0.5) if case == "K4" else (1.0, 1.5, 0.7, 0.5)
    for upper in candidates:
        base = root / f"upper_{upper:g}"
        packet["initial_interface_bracket"] = [0.0, upper]
        data_path = base / "bracket.json"
        if base.exists():
            paths = base / "case.json", base / "transport.json"
            if not data_path.is_file() or not data_path.stat().st_size:
                continue
        else:
            base.mkdir()
            paths = declare(case, base, packet, transport)
            request = base / "request.json"
            write(request, request_for(base, nodes, 1200, paths))
            with data_path.open("w") as output, (base / "stderr.log").open("w") as log:
                try:
                    probe = subprocess.run(
                        [
                            sys.executable,
                            str(BRACKET_PROBE),
                            str(request),
                            "0",
                            str(upper),
                        ],
                        stdout=output,
                        stderr=log,
                        timeout=120,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    log.write("Interface endpoint preflight exceeded 120 s.\n")
                    continue
            if probe.returncode:
                continue
        evaluations = read(data_path)["evaluations"]
        residuals = [item["co2_flux_residual_mol_m2_s"] for item in evaluations]
        if None not in residuals and residuals[0] * residuals[1] < 0:
            print(case, "bracket", upper, residuals, flush=True)
            return paths
    raise RuntimeError(f"{case}: no verified interface bracket; see {root}")


def solve(
    work, label, nodes, wall, paths, seed=None, species=False, method="trapezoidal"
):
    base = work / label
    base.mkdir()
    request = request_for(base, nodes, wall, paths, seed, species, method)
    write(base / "request.json", request)
    print(base, "started", flush=True)
    # A separate interpreter per attempt keeps even preparation and error traces
    # together with the request. The column API enforces the solve's wall limit.
    with (base / "run.log").open("w") as log:
        completed = subprocess.run(
            [sys.executable, __file__, "--execute", str(base / "request.json")],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    result = base / "result/attempt.json"
    if completed.returncode or not result.is_file():
        raise RuntimeError(f"{base}: see run.log")
    attempt = read(result)
    print(
        base,
        attempt["numerical_acceptance"],
        attempt["physical_acceptance"],
        flush=True,
    )
    if any(
        attempt[key] != "accepted"
        for key in ("numerical_acceptance", "physical_acceptance")
    ):
        raise RuntimeError(f"{base}: see attempt diagnostics")
    return result


def campaign(case, resume_preflight=False):
    work = STUDY / "attempts" / case
    work.mkdir(parents=True, exist_ok=resume_preflight)
    nodes = 17 if case == "K4" else 65
    packet, transport = case_packet(case)
    paths = verify_bracket(case, work, packet, transport, nodes)
    reduced = solve(work, f"reduced_{nodes}", nodes, 1200, paths)
    if case == "K4":
        solve(work, "reduced_33", 33, 1800, paths, reduced)
    solve(
        work,
        f"species_{nodes}",
        nodes,
        1800 if case == "K4" else 1200,
        paths,
        reduced,
        species=True,
    )
    if case == "2D":
        solve(work, "reduced_129", 129, 1800, paths, reduced)


def coarse_start(case, retry):
    label, coarse, method = COARSE_STARTS[case]
    work = STUDY / "attempts" / case
    nodes = 17 if case == "K4" else 65
    base = work / f"reduced_{nodes}"
    request = read(base / "request.json")
    paths = (
        Path(request["case"]["physical_input_file"]),
        Path(request["dependencies"]["transport_input"]),
    )
    if not retry:
        solve(work, label, coarse, 1200, paths, method=method)
        return
    direct = read(base / "result/attempt.json")
    if (
        direct["execution"]["status"] == "prepared"
        or direct["physical_acceptance"] == "accepted"
    ):
        raise RuntimeError(
            f"{case}: the direct attempt must have ended without acceptance before a seeded retry"
        )
    seed = work / label / "result/attempt.json"
    reduced = solve(work, f"reduced_{nodes}_seeded", nodes, 1200, paths, seed)
    if case == "K4":
        solve(work, "reduced_33", 33, 1800, paths, reduced)
    solve(
        work,
        f"species_{nodes}",
        nodes,
        1800 if case == "K4" else 1200,
        paths,
        reduced,
        species=True,
    )


def refine(case):
    from summarize import FILMS, mesh_check, sources

    mesh = mesh_check(case, FILMS[0], sources()[1])
    print(mesh, flush=True)
    if mesh["mesh_limit_met"]:
        return
    work = STUDY / "attempts" / case
    nodes, fine = mesh["coarse_nodes"], mesh["fine_nodes"]
    request = read(work / f"reduced_{nodes}" / "request.json")
    paths = (
        Path(request["case"]["physical_input_file"]),
        Path(request["dependencies"]["transport_input"]),
    )
    seed = work / f"reduced_{fine}" / "result/attempt.json"
    solve(work, f"species_{fine}", fine, 1800, paths, seed, species=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument(
        "--refine",
        choices=("2D", "K4"),
        help="Apply the species refinement trigger after the reduced spot check.",
    )
    parser.add_argument(
        "--resume-preflight",
        action="store_true",
        help="Reuse prior endpoint probes after a preflight refusal.",
    )
    parser.add_argument(
        "--coarse-start",
        choices=COARSE_STARTS,
        help="Generate a bounded coarse initializer for a slow direct solve.",
    )
    parser.add_argument(
        "--retry-from-coarse",
        choices=COARSE_STARTS,
        help="Resume an unsuccessful direct solve from its retained coarse solution.",
    )
    parser.add_argument("--execute", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.execute:
        result = run_column(read(args.execute))
        failure = result.get("failure") or {}
        detail = {
            key: failure[key] for key in ("kind", "phase", "message") if key in failure
        }
        print(
            result["numerical_acceptance"],
            result["physical_acceptance"],
            detail,
            flush=True,
        )
        return
    assert all(os.environ.get(key) == value for key, value in THREADS.items()), THREADS
    assert Path(os.environ["EPCSAFT_HSL_LIBRARY"]).is_file()
    assert (
        digest(THERMO)
        == "d02950d208055e03df4f02f2296a3155e86121673287441284a6078b5c243ce3"
    )
    if args.refine:
        refine(args.refine)
        return
    if args.coarse_start or args.retry_from_coarse:
        coarse_start(
            args.coarse_start or args.retry_from_coarse,
            retry=bool(args.retry_from_coarse),
        )
        return
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            case: pool.submit(campaign, case, args.resume_preflight)
            for case in args.cases
        }
        for case, job in jobs.items():
            try:
                job.result()
            except (OSError, RuntimeError, ValueError) as exc:
                failed.append(f"{case}: {exc}")
    if failed:
        raise SystemExit("\n".join(failed))


if __name__ == "__main__":
    main()
