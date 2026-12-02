"""Replay the #21 matched column workload from the repository root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

STUDY = Path("analyses/solver_cost")
SCRIPT = Path(__file__).resolve()
WORKER = SCRIPT.with_name("worker.py")
RETAINED = Path("analyses/species_film/results/runs")
SCRATCH = Path(".tmp_local/issue21")
CASES = ("3C", "7C")
MESHES = (33, 65)
THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1")
LIMIT = 8.0
CAPTURE_TOLERANCE_PP = 1e-4


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return json.load(handle)
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_sample(started):
    return {"elapsed_s": time.monotonic() - started, "load_average": os.getloadavg()}


def reference_capture(path):
    capture = read(path)["physical_certification"]["capture"]
    if "percent" in capture:
        return capture["percent"], "retained certificate percent"
    inlet = capture["inlet_vapor_co2_mol_s"]
    outlet = capture["outlet_vapor_co2_mol_s"]
    return 100 * (1 - outlet / inlet), "column capture formula applied to retained certificate flows"


def inputs(case, nodes, film):
    species_path = RETAINED / "seven_case" / case / f"species_n{nodes}_m96.request.json"
    species = read(species_path)
    seed = Path(species["initialization"]["values"]["retained_profile"])
    if film in ("species", "profile"):
        return species, species_path.with_name(
            species_path.name.removesuffix(".request.json")) / "attempt.json.gz"
    if case == "3C":
        reduced = read(RETAINED / "transport_basis" / f"reduced_n{nodes}.request.json")
    else:
        directory = RETAINED / "seven_case" / case
        reduced = read(directory / "reduced_n33.request.json")
        reduced["numerics"]["solver_settings"]["nodes"] = nodes
        if nodes == 65:
            reduced["initialization"]["values"]["retained_profile"] = str(directory / "reduced_n33/attempt.json")
    if film == "reduced":
        reduced["initialization"]["values"]["retained_profile"] = str(seed)
    return reduced, seed


def worker(request_path, output, *, worker_script=WORKER):
    from mea_absorption_column.column import _run_conserved_preparation
    from mea_absorption_column.config.column import resolve_column_config

    request = read(request_path)
    request["execution"]["output_dir"] = str(output)
    usage_start = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    worker_args = [str(worker_script)]
    if request_path.stem.endswith("-profile"):
        worker_args = ["-m", "cProfile", "-o", str(output.parent / "python.pstats"), *worker_args]
    attempt = _run_conserved_preparation(resolve_column_config(request), worker_args=worker_args)
    wall = time.perf_counter() - wall_start
    cpu = time.process_time() - cpu_start
    usage_end = resource.getrusage(resource.RUSAGE_CHILDREN)
    transport = attempt.get("transport") or (attempt.get("failure") or {}).get("transport") or {}
    core_timing = []
    for line in (transport.get("stdout") or "").splitlines():
        if line.startswith("COLUMN_TIMING_JSON "):
            core_timing = json.loads(line.removeprefix("COLUMN_TIMING_JSON "))
    result = attempt.get("result") or {}
    certificate = attempt.get("physical_certification") or {}
    write(output.parent / "measurement.json", {
        "wall_s": wall,
        "cpu_s": cpu + (usage_end.ru_utime - usage_start.ru_utime) + (usage_end.ru_stime - usage_start.ru_stime),
        "max_child_rss_kib": usage_end.ru_maxrss,
        "execution": attempt["execution"],
        "failure": attempt["failure"],
        "engine": attempt.get("engine"),
        "config_sha256": attempt["config_sha256"],
        "numerical_acceptance": attempt["numerical_acceptance"],
        "physical_acceptance": attempt["physical_acceptance"],
        "capture": certificate.get("capture"),
        "certification_scaled_residual_inf": certificate.get("scaled_residual_inf"),
        "result_status": result.get("status"),
        "scaled_residual_inf": result.get("scaled_residual_inf"),
        "scaled_bound_violation_inf": result.get("scaled_bound_violation_inf"),
        "iterations": result.get("iterations"),
        "casadi_statistics": result.get("solver_statistics"),
        "native_calls": attempt.get("native_calls"),
        "column_ipopt": core_timing,
        "initialization_seconds": {key: value for key, value in (attempt.get("initialization") or {}).items()
                                   if key.endswith("_s")},
        "film_pressure_state_cache": result.get("film_pressure_state_cache"),
        "engine_liquid_linear_solver": result.get("engine_liquid_linear_solver"),
        "worker_stdout": transport.get("stdout"),
        "worker_stderr": transport.get("stderr"),
    })


def run(job, output, scratch, *, workload=None, launch_load_only=False, launcher=SCRIPT, load_limit=LIMIT):
    repetition, case, nodes, film = job
    request, reference = inputs(case, nodes, film) if workload is None else workload
    digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    retained_capture, capture_source = reference_capture(reference)
    tag = f"{case}-{nodes}-{repetition}-{film}"
    for retry in itertools.count(1):
        started = time.monotonic()
        path = output / f"{tag}-{retry}.json"
        if path.exists():
            previous = read(path)
            if previous["status"] in ("machine_busy", "interrupted"):
                if launch_load_only:
                    continue
                return previous
            previous_loads = [sample["load_average"][0] for sample in previous["load_samples"]]
            if (previous_loads[0] < load_limit if launch_load_only else max(previous_loads) <= load_limit):
                return previous
            continue
        while os.getloadavg()[0] >= load_limit and time.monotonic() - started < 90:
            time.sleep(3)
        samples = [load_sample(started)]
        record = {"case": case, "nodes": nodes, "film": film, "repetition": repetition,
                  "retry": retry, "retained_attempt": str(reference), "retained_attempt_sha256": digest,
                  "retained_capture_percent": retained_capture, "retained_capture_source": capture_source,
                  "load_samples": samples, "load_limit_1m": load_limit}
        if samples[-1]["load_average"][0] >= load_limit:
            record.update(status="machine_busy", load_accepted=False)
            write(path, record)
            return record
        target = scratch / path.stem
        target.mkdir(parents=True, exist_ok=True)
        request_path = target / f"{tag}.json"
        write(request_path, request)
        wall_start = time.monotonic()
        command = [sys.executable, str(launcher), "worker", str(request_path), str(target / "column")]
        if film == "profile":
            command = ["perf", "record", "-F", "49", "-e", "cpu-clock:u", "--call-graph",
                       "dwarf,8192", "-o", str(target / "perf.data"), "--", *command]
        with (target / "worker.log").open("w") as log:
            process = subprocess.Popen(command, env={**os.environ, **THREADS}, stdout=log,
                                       stderr=subprocess.STDOUT)
            while process.poll() is None:
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
                samples.append(load_sample(started))
        record["load_accepted"] = max(sample["load_average"][0] for sample in samples) <= load_limit
        record.update(returncode=process.returncode, process_wall_s=time.monotonic() - wall_start,
                      request=request)
        measurement_path = target / "measurement.json"
        if measurement_path.exists():
            measurement = read(measurement_path)
            capture = (measurement["capture"] or {}).get("percent")
            error = None if capture is None else capture - retained_capture
            capture_pass = error is not None and abs(error) <= CAPTURE_TOLERANCE_PP
            accepted = (capture_pass and measurement["numerical_acceptance"] == "accepted"
                        and measurement["physical_acceptance"] == "accepted")
            record.update(measurement=measurement, capture_error_pp=error, capture_pass=capture_pass,
                          status="accepted" if accepted else "failed")
        else:
            record.update(status="launcher_failed", launcher_output=(target / "worker.log").read_text())
        write(path, record)
        print(path.name, record["status"], "load max", max(s["load_average"][0] for s in samples),
              "capture error", record.get("capture_error_pp"), flush=True)
        if launch_load_only or record["load_accepted"] or record["status"] == "launcher_failed":
            return record


def campaign(output, repeats, workers):
    output.mkdir(parents=True, exist_ok=True)
    scratch = SCRATCH / output.name
    scratch.mkdir(parents=True, exist_ok=True)
    write(output / "machine.json", {
        "cpu_model": next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                          if line.startswith("model name")),
        "logical_cpus": os.cpu_count(), "affinity": sorted(os.sched_getaffinity(0)),
        "platform": platform.platform(), "python": sys.version, "thread_environment": THREADS,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "load_limit_1m": LIMIT, "load_sample_interval_s": 2, "repeats": repeats, "workers": workers,
        "capture_tolerance_pp": CAPTURE_TOLERANCE_PP,
    })
    pairs = [(case, nodes) for case in CASES for nodes in MESHES]
    jobs = [(1, "3C", 33, "profile")]
    for repetition in range(1, repeats + 1):
        # Reverse which film starts first in each pair on successive rounds.
        order = ("species", "reduced") if repetition % 2 else ("reduced", "species")
        jobs.extend((repetition, case, nodes, film) for case, nodes in pairs for film in order)
        if repetition == 1:
            jobs.extend((1, case, nodes, "seed") for case, nodes in pairs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, job, output, scratch) for job in jobs]
        for future in futures:
            if future.result()["status"] == "machine_busy":
                for pending in futures:
                    pending.cancel()
                break


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("output", type=Path)
        parser.add_argument("--repeats", type=int, default=5)
        parser.add_argument("--workers", type=int, default=3)
        args = parser.parse_args()
        campaign(args.output, args.repeats, args.workers)
