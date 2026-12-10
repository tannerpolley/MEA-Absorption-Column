"""Run the serial B31B fixed-split absorber intercooling comparison (Issue #134)."""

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
from analyses.economic_optimization.scripts.issue133_co2_compression import run as previous
from mea_absorption_column.economics.accounts import CaptureIslandBoundary, EconomicBasis
from mea_absorption_column.Flowsheet.economic_opt import EconomicNLP, EconomicProblem, FLASH_BRANCHES, _absorber_mesh
from mea_absorption_column.Thermodynamics.thermo_models import ensure_epcsaft_importable

paper, mixed = previous.paper, previous.mixed
RUN = paper.ROOT / ".pse-runs/economic_optimization/issue134_absorber_intercooling"
MODELS = mixed.MODELS
DRIVER = Path(__file__).resolve()


def source_stamp(driver=None):
    return dict(
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=paper.ROOT, text=True).strip(),
        worker_sha256=sha256(getsource(worker).encode()).hexdigest(),
        driver_sha256=paper._sha(DRIVER if driver is None else driver),
    )


def worker(request_path, result_path, *, driver=None):
    request = paper.read_json(request_path)
    stamp = dict(**source_stamp(driver), execution_id=request["execution_id"])
    library = os.getenv("EPCSAFT_HSL_LIBRARY")
    linear_solver = "ma57" if library else "mumps"
    mesh = None
    advisory = {"count": 0, "first": None, "last": None}
    try:
        domain_warning = ensure_epcsaft_importable().DomainWarning
        if driver is None:
            warnings.filterwarnings("ignore", category=domain_warning)
        else:
            showwarning = warnings.showwarning

            def record_warning(message, category, filename, lineno, file=None, line=None):
                if issubclass(category, domain_warning):
                    advisory["count"] += 1
                    advisory["last"] = str(message)
                    if advisory["first"] is None:
                        advisory["first"] = advisory["last"]
                else:
                    showwarning(message, category, filename, lineno, file, line)

            warnings.showwarning = record_warning
            warnings.simplefilter("always", category=domain_warning)
        spec = request["specification"]
        problem = EconomicProblem(**{**spec, "design": tuple(spec["design"]), "nodes": tuple(spec["nodes"]),
                                    "basis": EconomicBasis(**spec["basis"]),
                                    "boundary": CaptureIslandBoundary(**spec["boundary"])})
        mesh = dict(beds=problem.intercooler_stages + 1,
                    normalized_elevations=_absorber_mesh(problem.nodes[0], problem.intercooler_stages))
        seed = request["seed"]
        started = monotonic()

        def checkpoint(result):
            paper.atomic_json(result_path.with_suffix(".checkpoint.json"), {**result, **stamp, "absorber_mesh": mesh})

        nlp = EconomicNLP(MODELS[request["model"]], paper.read_json(paper.TRANSPORT)["physical_inputs"],
                          problem, seed=seed["result"], seed_specification=seed["specification"],
                          wall_limit_s=request["execution"]["ipopt_wall_limit_s"], hsl_library=library,
                          checkpoint=checkpoint)
        nlp.wall_limit_s -= monotonic() - started
        if nlp.wall_limit_s <= 0:
            raise RuntimeError("Graph assembly consumed the branch's IPOPT wall budget")
        result = nlp.solve()
        linear_solver = result["linear_solver"]
    except Exception as error:
        traceback.print_exc()
        result = dict(status=type(error).__name__, accepted=False, failure_signature=[str(error)])
    result.update(stamp, linear_solver=linear_solver, absorber_mesh=mesh)
    if driver is not None:
        result["engine_advisory_range"] = advisory
    print(result["status"], result["failure_signature"], "linear solver", linear_solver, flush=True)
    paper.atomic_json(result_path, result)


def seed_for(result):
    payload = {key: result[key] for key in ("blocks", "flash_branch", "absorber_mesh") if key in result}
    return dict(result=payload, specification=result["specification"], attempt_id=result["attempt_id"])


def attempt(output, model, name, problem, seed, *, driver=None):
    attempt_id = f"{model}/{name}/{problem.flash_branch}"
    directory = output / attempt_id
    directory.mkdir(parents=True, exist_ok=False)
    request_path, result_path, log_path = (directory / f for f in ("request.json", "result.json", "worker.log"))
    budget = 900. if problem.nodes[0] == 33 else 600.
    request = dict(model=model, specification=asdict(problem), seed=seed_for(seed), source=source_stamp(driver),
                   execution_id=uuid4().hex, execution=dict(wall_limit_s=budget, ipopt_wall_limit_s=.90 * budget))
    paper.atomic_json(request_path, request)
    started = monotonic()
    returncode = None
    with log_path.open("w", encoding="utf-8") as log:
        try:
            process = subprocess.run([sys.executable, str(DRIVER if driver is None else driver),
                                      "--worker", str(request_path), str(result_path)],
                                     stdout=log, stderr=subprocess.STDOUT, timeout=budget)
            returncode = process.returncode
            failure = f"Worker exit {returncode}; result missing or execution/source stamp differs"
        except subprocess.TimeoutExpired:
            failure = f"Worker exceeded {budget:g} s wall limit"
    elapsed = monotonic() - started
    candidate = None
    if result_path.exists():
        try:
            candidate = paper.read_json(result_path)
        except ValueError as error:
            failure += f"; invalid result JSON: {error}"
    result = previous.collect(request, candidate, returncode, failure)
    result.update(attempt_id=attempt_id, flash_branch=problem.flash_branch, specification=asdict(problem),
                  branch_elapsed_s=elapsed, execution=request["execution"], seed_attempt_id=seed["attempt_id"],
                  returncode=returncode)
    paper.atomic_json(directory / "attempt.json", result)
    print(attempt_id, result["status"], f"{elapsed:.1f} s", result.get("c_cap_usd_per_t"),
          result["failure_signature"], flush=True)
    return result


def optimum(output, model, selected, name, spec, seed):
    preferred = seed["flash_branch"]
    other = next(branch for branch in FLASH_BRANCHES if branch != preferred)
    results = [attempt(output, model, name, replace(spec, flash_branch=branch), seed)
               for branch in (preferred, other)]
    return previous.select_and_record(output, model, selected, name, results)


def core_designs(output, model, selected):
    identity = mixed.provenance(model)
    identity.update(source_stamp())
    identity["source_sha256"].update({str(path.relative_to(paper.ROOT)): paper._sha(path) for path in (
        DRIVER, Path(previous.__file__), DRIVER.with_name("summarize.py"),
        *(paper.ROOT / "src/mea_absorption_column" / part for part in (
            "BVP/Methods/Casadi_Collocation.py", "column.py", "Flowsheet/units.py", "economics/mea_costing.py",
        )),
    )})
    paper.atomic_json(output / model / "identity.json", identity)
    donor = previous.historic(model if model in paper.MODELS else "PAS_prime", "stage3")
    adiabatic = EconomicProblem("stage3_full_7dof", design=paper.design(donor))
    incumbent = optimum(output, model, selected, "adiabatic_17", adiabatic, donor)
    if incumbent is None:
        return []
    adiabatic = replace(adiabatic, design=paper.design(incumbent))
    designs = [("adiabatic", adiabatic, incumbent)]
    for stages in (1, 2):
        label = f"ic{stages}"
        spec = replace(adiabatic, intercooler_stages=stages, flash_branch=incumbent["flash_branch"])
        relaxed = replace(spec, mode="fixed_design", f_flood_max=1., cooler_seed_depression_k=0.)
        zero = attempt(output, model, f"{label}_zero_17", relaxed, incumbent)
        if not (zero.get("kkt_accepted") and zero.get("plant_accepted") and zero.get("flash_phase_stable")):
            continue
        one = attempt(output, model, f"{label}_one_17", replace(relaxed, cooler_seed_depression_k=1.), zero)
        if not (one.get("kkt_accepted") and one.get("plant_accepted") and one.get("flash_phase_stable")):
            continue
        solution = optimum(output, model, selected, f"{label}_17", spec, one)
        if solution is not None:
            designs.append((label, replace(spec, design=paper.design(solution)), solution))

    return designs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=2, type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--output", type=Path, default=RUN / "campaign")
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    if any(os.environ.get(name) != "1" for name in mixed.THREADS):
        parser.error("Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1")
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src", "tests", "analyses/economic_optimization/scripts"],
                               cwd=paper.ROOT, text=True).strip():
        parser.error("Commit the exact campaign and solver sources before running")
    models = (args.model,) if args.model else MODELS
    selections = {model: {"paired_certificates": {}} for model in models}
    designs = {model: core_designs(args.output, model, selections[model]) for model in models}
    for model, cases in designs.items():
        for label, spec, solution in cases:
            optimum(args.output, model, selections[model], f"{label}_33", replace(spec, nodes=(33, 33)), solution)


if __name__ == "__main__":
    main()
