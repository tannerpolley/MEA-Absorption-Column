"""Run the matched conservative trapezoidal column calculations from the repository root."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

RUN = Path(__file__).resolve().parent.relative_to(Path.cwd())
NCCC = RUN.parent
MESH = NCCC / "issue103_mesh"
UPWIND = NCCC / "chapter3_mea_20261128/twelve_state"
ENHANCEMENT = NCCC / "issue94_twelve_state"
PROPERTY_SOURCE = "src/mea_absorption_column/Properties/Thermophysical_Properties.py"
OLD_PROPERTY_SHA = "861ab559654d572fe0fad7f628f6dfaedeec624cff1559395e08023a1c04c8f3"
THREADS = {name: "1" for name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(path):
    return {"repository_path": str(path), "sha256": sha(path)}


def baseline_request(film, case):
    if film == "epcsaft_henry":
        return read(MESH / f"finite_rate_{case.lower()}_trapezoidal_65_request.json")
    if film == "enhancement":
        return read(ENHANCEMENT / f"enhancement_{case}_n129_fresh_request.json")
    if film == "finite_rate" and case in {"6C", "7C"}:
        return read(UPWIND / f"bracket_probe/{film}_{case}_n129_b0.5_request.json")
    return read(UPWIND / f"{film}_{case}_n129_request.json")


def declare(request, directory, *, case=None, thermo_path=None):
    """Retain a transport declaration for the selected case and current source hashes."""
    deps = request["dependencies"]
    declaration = read(deps["transport_input"])
    if case is not None:
        case_path = directory / "case.json"
        write(case_path, case)
        request["case"]["physical_input_file"] = str(case_path)
        declaration["case"] = reference(case_path)
        declaration["execution_policy"]["initial_interface_bracket"] = case["initial_interface_bracket"]
    thermo_path = Path(thermo_path or deps["thermodynamics_input"])
    declaration["thermodynamic_input"] = os.path.relpath(thermo_path, directory)
    declaration["thermodynamic_input_sha256"] = sha(thermo_path)
    for law in declaration["property_laws"].values():
        source = law["source"]
        if source["repository_path"] == PROPERTY_SOURCE:
            if source["sha256"] not in {OLD_PROPERTY_SHA, sha(PROPERTY_SOURCE)}:
                raise ValueError(f"Unexpected archived property source hash: {source}")
            source["sha256"] = sha(PROPERTY_SOURCE)
    declaration["hydraulic_density"] = request["numerics"]["solver_settings"]["liquid_density_source"]
    transport_path = directory / "transport.json"
    write(transport_path, declaration)
    request["dependencies"] = {
        "thermodynamics_input": str(thermo_path),
        "transport_input": str(transport_path),
    }


def reusable(attempt):
    return (attempt.get("numerical_acceptance"), attempt.get("physical_acceptance")) == ("accepted", "accepted")


def solve(request, directory, nodes, seed):
    output = directory / f"n{nodes}"
    record = output / "attempt.json"
    request_path = output.with_suffix(".request.json")
    log_path = output.with_suffix(".log")
    request["numerics"]["method"] = "trapezoidal"
    request["numerics"]["solver_settings"].update(nodes=nodes, end_clustering=1.0)
    request["initialization"] = {"values": {"retained_profile": str(seed)} if seed else {}}
    request["execution"] = {
        "output_dir": str(output), "threads": 1,
        "wall_limit_s": {17: 300, 33: 450, 65: 650, 129: 950}[nodes],
    }
    write(request_path, request)
    with log_path.open("x") as log:
        subprocess.run([
            "/usr/bin/time", "-f", "elapsed_s=%e user_s=%U system_s=%S peak_rss_kib=%M exit=%x",
            sys.executable, "-c",
            "import json,sys; from mea_absorption_column.column import run_column; "
            "a=run_column(json.load(open(sys.argv[1]))); "
            "print(a.get('numerical_acceptance'), a.get('physical_acceptance'), a.get('failure'))",
            str(request_path),
        ], stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **THREADS})
    attempt = read(record) if record.exists() else {}
    print(output, attempt.get("numerical_acceptance"), attempt.get("physical_acceptance"), flush=True)
    return record, attempt


def ladder(request, directory, nodes, *, seed=None):
    enhancement = request["model"]["film_model"] == "enhancement_reference"
    for count in nodes:
        record, attempt = solve(request, directory, count, seed)
        if enhancement:
            # Public retained-profile admission requires the full physical certificate.
            continue
        if not reusable(attempt):
            return
        seed = record


def baseline(film, case):
    request = baseline_request(film, case)
    directory = RUN / "baseline" / film / case
    declare(request, directory)
    ladder(request, directory, (65, 129) if film == "enhancement" else (17, 33, 65, 129))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=["baseline"])
    parser.add_argument("conditions", nargs="*", help="film:case")
    args = parser.parse_args()
    subprocess.run(["uptime"], check=True)
    subprocess.run(["free", "-h"], check=True)
    workers = 4 if os.getloadavg()[0] > 16 else 6
    jobs = [condition.split(":") for condition in args.conditions]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda job: baseline(*job), jobs))


if __name__ == "__main__":
    main()
