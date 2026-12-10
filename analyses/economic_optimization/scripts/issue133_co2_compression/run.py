"""Run and retain the serial B31B Issue #133 compression comparison."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from inspect import getsource
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
import traceback
from uuid import uuid4
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from analyses.economic_optimization.scripts.issue132_mixed_film_eo import run as mixed
from analyses.economic_optimization.scripts.paper2_b31b_cost_opt import run as paper

from mea_absorption_column.economics.accounts import CaptureIslandBoundary, EconomicBasis
from mea_absorption_column.Flowsheet.economic_opt import EconomicNLP, EconomicProblem, FLASH_BRANCHES, select_flash_candidate
from mea_absorption_column.Thermodynamics.thermo_models import ensure_epcsaft_importable

RUN = paper.ROOT / ".pse-runs/economic_optimization/issue133_co2_compression"
MODELS = mixed.MODELS
THREADS = mixed.THREADS
DRIVER = Path(__file__).resolve()


def source_stamp():
    return dict(
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=paper.ROOT, text=True).strip(),
        worker_sha256=sha256(getsource(worker).encode()).hexdigest(),
        driver_sha256=paper._sha(DRIVER),
    )


def worker(request_path, result_path):
    request = paper.read_json(request_path)
    stamp = dict(**source_stamp(), execution_id=request["execution_id"])
    library = os.getenv("EPCSAFT_HSL_LIBRARY")
    linear_solver = "ma57" if library else "mumps"
    # The study records advisory ranges and excursions separately from numerical refusals.
    try:
        warnings.filterwarnings("ignore", category=ensure_epcsaft_importable().DomainWarning)
        spec = request["specification"]
        problem = EconomicProblem(**{**spec, "design": tuple(spec["design"]), "nodes": tuple(spec["nodes"]),
                                    "basis": EconomicBasis(**spec["basis"]),
                                    "boundary": CaptureIslandBoundary(**spec["boundary"])})
        seed = request.get("seed")
        started = monotonic()
        def checkpoint(result):
            paper.atomic_json(result_path.with_suffix(".checkpoint.json"), {**result, **stamp})

        nlp = EconomicNLP(MODELS[request["model"]], paper.read_json(paper.TRANSPORT)["physical_inputs"],
                          problem, seed=None if seed is None else seed["result"],
                          seed_specification=None if seed is None else seed["specification"],
                          wall_limit_s=request["execution"]["ipopt_wall_limit_s"], hsl_library=library,
                          checkpoint=checkpoint)
        # IPOPT and the outer watchdog share one wall budget with graph construction.
        nlp.wall_limit_s -= monotonic() - started
        if nlp.wall_limit_s <= 0:
            raise RuntimeError("Graph assembly consumed the branch's IPOPT wall budget")
        result = nlp.solve()
        linear_solver = result["linear_solver"]
    except Exception as error:
        traceback.print_exc()
        result = dict(status=type(error).__name__, accepted=False, failure_signature=[str(error)])
    result.update(stamp, linear_solver=linear_solver)
    print(result["status"], result["failure_signature"], "linear solver", linear_solver, flush=True)
    paper.atomic_json(result_path, result)


def collect(request, candidate, returncode, failure):
    expected = {**request["source"], "execution_id": request["execution_id"]}
    if returncode == 0 and isinstance(candidate, dict) and all(candidate.get(k) == v for k, v in expected.items()):
        return candidate
    return dict(status="Uncollected_Worker_Result", accepted=False, failure_signature=[failure],
                returncode=returncode, expected_source=expected,
                linear_solver="ma57" if os.getenv("EPCSAFT_HSL_LIBRARY") else "mumps")


def attempt(output, model, name, problem, seed):
    attempt_id = f"{model}/{name}/{problem.flash_branch}"
    directory = output / attempt_id
    directory.mkdir(parents=True, exist_ok=False)
    request_path, result_path, log_path = (directory / f for f in ("request.json", "result.json", "worker.log"))
    budget = 900. if problem.nodes == (33, 33) else 600.
    request = dict(model=model, specification=asdict(problem), seed=seed, source=source_stamp(),
                   execution_id=uuid4().hex, execution=dict(wall_limit_s=budget, ipopt_wall_limit_s=.90 * budget))
    paper.atomic_json(request_path, request)
    env = {**os.environ, **dict.fromkeys(THREADS, "1")}
    started = monotonic()
    returncode = None
    with log_path.open("w", encoding="utf-8") as log:
        try:
            process = subprocess.run([sys.executable, str(DRIVER), "--worker", str(request_path), str(result_path)],
                                     stdout=log, stderr=subprocess.STDOUT, env=env, timeout=budget)
            returncode = process.returncode
            failure = f"Worker exit {returncode}; result missing or execution/source stamp differs"
        except subprocess.TimeoutExpired:
            failure = f"Worker exceeded {budget:g} s wall limit"
    elapsed = monotonic() - started
    result = collect(request, paper.read_json(result_path) if result_path.exists() else None, returncode, failure)
    result.update(attempt_id=attempt_id, flash_branch=problem.flash_branch, specification=asdict(problem),
                  branch_elapsed_s=elapsed, execution=request["execution"],
                  seed_attempt_id=None if seed is None else seed["attempt_id"])
    paper.atomic_json(directory / "attempt.json", result)
    print(attempt_id, result["status"], f"{elapsed:.1f} s", result.get("c_total_usd_per_t", result.get("c_cap_usd_per_t")),
          result["failure_signature"], flush=True)
    return result


def seed_for(result):
    if result is None:
        return None
    # Carry the physically relevant starting blocks, not previous duals or audit tables.
    payload = {k: result[k] for k in ("blocks", "flash_branch")}
    return dict(result=payload, specification=result["specification"], attempt_id=result["attempt_id"])


def historic(model, name):
    path = paper.RETAINED / "attempts"
    if name == "stage3":
        record, result = paper._incumbent(model, (path,))
    else:
        record = paper.read_case(model, name, (path,))
        result = paper.candidate(record)
    index = next(i for i, item in enumerate(record["attempts"], 1) if item is result)
    return dict(result, specification=paper.with_film_defaults(record["specification"]),
                attempt_id=f'historical/{record["case_id"]}/{index}')


def select_and_record(output, model, selected, name, results):
    """Select the winning branch, persisting all paired incipient certificates separately from raw worker files."""
    candidates = [dict(item) for item in results]
    winner = select_flash_candidate(candidates)
    selected[name] = None if winner is None else winner["attempt_id"]
    for item in candidates:
        if item.get("flash_boundary_one_sided_kkt"):
            selected.setdefault("paired_certificates", {})[item["attempt_id"]] = {
                "accepted": bool(item["accepted"]),
                "flash_boundary_one_sided_kkt": True,
                "flash_boundary_attempt_ids": dict(item["flash_boundary_attempt_ids"]),
                "flash_boundary_pairs": item["flash_boundary_pairs"],
                "failure_signature": list(item.get("failure_signature", [])),
            }
    paper.atomic_json(output / model / "selected.json", selected)
    return winner


def campaign(output, model, phase):
    def run(name, spec, seed=None, branches=FLASH_BRANCHES):
        return [attempt(output, model, name, replace(spec, flash_branch=branch), seed_for(seed))
                for branch in branches]

    if phase == "verify":
        selected = paper.read_json(output / model / "selected.json")
        selected_id = selected["coupled"]
        if selected_id is None:
            return
        best = paper.read_json(output / selected_id / "attempt.json")
        paired = selected.get("paired_certificates", {}).get(selected_id)
        if paired:
            best = {**best, **paired}
        spec = EconomicProblem(
            "stage3_full_7dof", design=paper.design(best),
            boundary=CaptureIslandBoundary(include_compression_drying=True), compression_model="pressure_coupled",
        )
        def retain(name, results):
            return select_and_record(output, model, selected, name, results)

        retain("coupled_33", run("coupled_33", replace(spec, nodes=(33, 33)), best, [best["flash_branch"]]))
        prior = best
        for pressure in (180e3, 165e3, 150e3):
            target = replace(spec, mode="fixed_kettle_pressure",
                             design=(prior["design"]["alpha_lean"], pressure, *paper.design(prior)[2:]))
            label = f"kettle_{pressure/1e3:g}"
            point = retain(label, run(label, target, prior, [prior["flash_branch"]]))
            if point is not None:
                prior = point
        return

    identity = mixed.provenance(model)
    identity.update(source_stamp())
    identity["source_sha256"] = {
        str(path.relative_to(paper.ROOT)): paper._sha(path)
        for path in (
            DRIVER, Path(paper.__file__), Path(mixed.__file__),
            *(paper.ROOT / "src/mea_absorption_column" / part for part in (
                "Flowsheet/compression.py", "Flowsheet/economic_opt.py", "Flowsheet/closed_loop.py",
                "Flowsheet/stripper.py", "Flowsheet/units.py", "Thermodynamics/casadi_reactive.py",
                "economics/mea_costing.py",
            )),
        )
    }
    paper.atomic_json(output / model / "identity.json", identity)
    selected = {}
    def choose(name, results):
        return select_and_record(output, model, selected, name, results)

    if model in paper.MODELS:
        capture = historic(model, "stage3")
        mesh_capture = historic(model, "mesh_33x33")
        for label, data in (("capture", capture), ("capture_33", mesh_capture),
                            ("historical_proxy", historic(model, "compression_drying"))):
            paper.atomic_json(output / model / f"{label}.json", data)
            selected[label] = data["attempt_id"]
    else:
        donor = historic("PAS_prime", "stage3")
        problem = EconomicProblem("stage3_full_7dof", design=paper.design(donor))
        capture = choose("capture", run("capture", problem, donor))
        if capture is None:
            return
        choose("capture_33", run("capture_33", replace(problem, design=paper.design(capture), nodes=(33, 33)),
                                  capture, [capture["flash_branch"]]))

    proxy_seed = historic(model, "compression_drying") if model in paper.MODELS else capture
    proxy = EconomicProblem("fixed_design", design=paper.design(proxy_seed),
                            boundary=CaptureIslandBoundary(include_compression_drying=True))
    choose("fixed_proxy", run("fixed_proxy", proxy, proxy_seed, [proxy_seed["flash_branch"]]))
    coupled = replace(proxy, mode="stage3_full_7dof", design=paper.design(capture), compression_model="pressure_coupled")
    choose("coupled_at_capture", run("coupled_at_capture", replace(coupled, mode="fixed_design"), capture,
                                      [capture["flash_branch"]]))
    attempts = run("incumbent", coupled, capture)
    for name, design in paper.INDEPENDENT_STARTS.items():
        attempts.extend(run(name, replace(coupled, design=design)))
    choose("coupled", attempts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=2, type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--output", type=Path, default=RUN / "campaign")
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    if any(os.environ.get(name) != "1" for name in THREADS):
        parser.error("Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1")
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src", "tests", "analyses/economic_optimization/scripts"],
                               cwd=paper.ROOT, text=True).strip():
        parser.error("Commit the exact campaign and solver sources before running")
    models = (args.model,) if args.model else MODELS
    for phase in ("core", "verify"):
        for model in models:
            campaign(args.output, model, phase)


if __name__ == "__main__":
    main()
