"""Commercial B31B mixed-film reoptimization with isolated branch deadlines."""

import argparse
from hashlib import sha256
from inspect import getsource
from dataclasses import asdict, replace
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
import traceback
from uuid import uuid4

# Reuse the Paper 2 basis, retained readers, and atomic writers.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from analyses.economic_optimization.scripts.paper2_b31b_cost_opt import run as paper

from mea_absorption_column.economics.accounts import CaptureIslandBoundary, EconomicBasis
from mea_absorption_column.Flowsheet.economic_opt import (
    B31B_PREFLIGHT_DESIGN, DESIGN_BOUNDS, DESIGN_NAMES, FLASH_BRANCHES,
    EconomicNLP, EconomicProblem, select_flash_candidate,
)
from mea_absorption_column.Flowsheet.stripper import TOLERANCE
from mea_absorption_column.Thermodynamics.reactive_bundle import BULK_VAPOR, PAS_PRIME_SO
from mea_absorption_column.Thermodynamics.thermo_models import ensure_epcsaft_importable

ROOT = paper.ROOT
RUN = ROOT / ".pse-runs/economic_optimization/issue132_mixed_film_eo"
MODELS = {**paper.MODELS, "PAS_prime_SO": PAS_PRIME_SO}
DISPLAY = {"P0": "Baseline", "PAS_prime": "Full-Range", "PAS_prime_SO": "PAS′-SO"}
MIXED = dict(absorber_film="finite_rate_film", stripper_film="equilibrium_manifold")
BEDS = ("absorber", "stripper")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
HSL = "HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/"


def provenance(model):
    import casadi
    epcsaft = ensure_epcsaft_importable()
    pin = paper.read_json(ROOT / "integration/epcsaft_contract.json")["final_identity"]
    if epcsaft.provenance()[1] != pin["wheel_sha256"] or epcsaft.__version__ != pin["release_tag"][1:]:
        raise ValueError("Issue #132 requires the project's pinned release wheel")
    if model == "PAS_prime_SO":
        adoption_path = PAS_PRIME_SO / "provenance.json"
        adoption = paper.read_json(adoption_path)
        expected = adoption["reactive_inputs_sha256"]
        handoff = adoption["study"]
        if adoption["engine"]["version"] != epcsaft.__version__:
            raise ValueError("PAS′-SO was qualified on a different Engine release version")
    else:
        adoption_path = paper.PAS_PRIME / "provenance.json"
        adoption = paper.read_json(adoption_path)
        expected = adoption["upstream_p0_sha256" if model == "P0" else "pas_prime_sha256"]
        handoff = adoption["upstream_commit"]
    hashes = {name: paper._sha(MODELS[model] / name) for name in expected}
    if hashes != expected:
        raise ValueError(f"{model} bundle differs from its adopted inputs")
    flowsheet = ROOT / "src/mea_absorption_column/Flowsheet"
    sources = [Path(__file__), Path(paper.__file__), *(flowsheet / name for name in
               ("economic_opt.py", "closed_loop.py", "stripper.py"))]
    return dict(
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_sha256={str(path.relative_to(ROOT)): paper._sha(path) for path in sources},
        worker_sha256=sha256(getsource(worker).encode()).hexdigest(),
        engine_pin=pin, bundle_file_sha256=hashes, bundle_handoff=handoff,
        adoption_sha256=paper._sha(adoption_path), qualification_engine=adoption.get("engine") or {
            "engine_commit": adoption["engine_commit"], "wheel_sha256": adoption["wheel_sha256"],
        },
        transport_sha256=paper._sha(paper.TRANSPORT), bulk_vapor_sha256=paper._sha(BULK_VAPOR),
        casadi_version=casadi.__version__, threads=dict.fromkeys(THREADS, 1),
        hsl_library_sha256=paper._sha(Path(hsl)) if (hsl := os.getenv("EPCSAFT_HSL_LIBRARY")) else None,
    )


def selected_attempt(record):
    attempt_id = record.get("selected_attempt_id")
    return next((a for a in record.get("attempts", []) if a["attempt_id"] == attempt_id and a["accepted"]), None)


def select(record):
    result = select_flash_candidate(record["attempts"])
    record["selected_attempt_id"] = result["attempt_id"] if result is not None else None
    record["selected_branch"] = result["flash_branch"] if result is not None else None
    return result


def seed_payload(attempt):
    if attempt is None:
        return None
    return {"result": attempt, "specification": attempt["specification"], "attempt_id": attempt["attempt_id"]}


def continuation(record):
    return seed_payload(selected_attempt(record))


def flood_peaks(attempt):
    return {bed: attempt["re_l_branch"][bed]["all"]["flood_max"] for bed in BEDS}


def admission(record):
    """Certify the fixed mixed-film basis, with relaxed points eligible only as seeds."""
    attempt = selected_attempt(record)
    if attempt is None:
        return None
    spec = attempt["specification"]
    expected = paper._json_value(asdict(EconomicProblem(
        "preflight", **MIXED, flash_branch=attempt["flash_branch"],
        quadrature_points=spec.get("quadrature_points", 5), f_flood_max=spec["f_flood_max"],
    )))
    if paper.with_film_defaults(spec) != expected or paper.design(attempt) != B31B_PREFLIGHT_DESIGN:
        return None
    cap = spec["f_flood_max"]
    if cap not in (.8, 1.) or attempt.get("reynolds_regime_accepted") != dict.fromkeys(BEDS, True):
        return None
    peaks = flood_peaks(attempt)
    if any(not 0. <= value <= cap + TOLERANCE for value in peaks.values()):
        return None
    violations = {bed: max(0., peak - .8) for bed, peak in peaks.items()}
    if cap == 1. and max(violations.values()) <= TOLERANCE:
        return None
    return dict(admission_status="admitted_canonical" if cap == .8 else "seed_evidence",
                attempt_id=attempt["attempt_id"], flood_violation_at_0p80=violations)


def worker(request_path, result_path):
    request = paper.read_json(request_path)
    spec = request["specification"]
    problem = EconomicProblem(**{**spec, "design": tuple(spec["design"]), "nodes": tuple(spec["nodes"]),
                                "basis": EconomicBasis(**spec["basis"]),
                                "boundary": CaptureIslandBoundary(**spec["boundary"])})
    seed = request.get("seed")
    checkpoints = 0

    def checkpoint(result):
        nonlocal checkpoints
        checkpoints += 1
        paper.atomic_json(result_path.with_suffix(f".checkpoint-{checkpoints}.json"), result)

    try:
        dataset = MODELS[request["model"]]
        transport = paper.read_json(paper.TRANSPORT)["physical_inputs"]
        library = os.getenv("EPCSAFT_HSL_LIBRARY")
        limit = request["ipopt_wall_limit_s"]
        initialization = None
        if request.get("reference_absorber_start"):
            assembly_end = monotonic() + limit
            preparation = replace(problem, absorber_film="enhancement_reference")
            original = EconomicNLP(dataset, transport, preparation, wall_limit_s=limit,
                                   hsl_library=library, checkpoint=checkpoint)
            initialization = {"specification": asdict(preparation), "solves": original.loop.initialization}
            seed = {"result": {"blocks": original.loop.seed, "flash_branch": problem.flash_branch},
                    "specification": asdict(preparation)}
            checkpoint({**initialization, "blocks": original.loop.seed})
            limit = assembly_end - monotonic()
        nlp = EconomicNLP(dataset, transport, problem, seed=None if seed is None else seed["result"],
                          seed_specification=None if seed is None else seed["specification"],
                          wall_limit_s=limit, hsl_library=library, checkpoint=checkpoint)
        result = nlp.solve()
        if initialization is not None:
            result["initialization"]["reference_absorber"] = initialization
        result["worker_sha256"] = sha256(getsource(worker).encode()).hexdigest()
        result["driver_sha256"] = paper.sha256(Path(__file__))
        result["execution_id"] = request.get("execution_id")
    except (ValueError, RuntimeError) as error:
        traceback.print_exc()
        result = dict(
            status=type(error).__name__, accepted=False, failure_signature=[str(error)],
            worker_sha256=sha256(getsource(worker).encode()).hexdigest(),
            driver_sha256=paper.sha256(Path(__file__)),
            execution_id=request.get("execution_id"),
        )
    paper.atomic_json(result_path, result)


def branch_paths(output, attempt_id):
    base = output / "branches" / attempt_id
    return tuple(base.with_suffix(s) for s in (".request.json", ".result.json", ".log"))


def collect_attempt(output, problem, seed, attempt_id, status, failure, elapsed,
                    *, worker_returncode=None, expected_execution_id=None):
    _, result_path, log_path = branch_paths(output, attempt_id)
    candidate = paper.read_json(result_path) if result_path.exists() else None
    execution_matches = (
        expected_execution_id is None
        or (candidate is not None and candidate.get("execution_id") == expected_execution_id)
    )
    valid_result = (
        candidate is not None
        and status != "Branch_Wall_Deadline"
        and worker_returncode in (None, 0)
        and execution_matches
    )
    result = candidate if valid_result else {
        "status": status, "accepted": False, "failure_signature": [failure],
    }
    budget = 900. if max(problem.nodes) == 33 else 600.
    result.update(
        attempt_id=attempt_id, specification=paper._json_value(asdict(problem)), flash_branch=problem.flash_branch,
        seed_attempt_id=None if seed is None else seed["attempt_id"], branch_elapsed_s=elapsed,
        wall_limit_s=budget, ipopt_wall_limit_s=.9 * budget, log=str(log_path.relative_to(output)),
        linear_solver=result.get("linear_solver", "ma57" if os.getenv("EPCSAFT_HSL_LIBRARY") else "mumps"),
    )
    if "initialization" not in result:
        result["checkpoints"] = [paper.read_json(path) for path in sorted(result_path.parent.glob(
            f"{result_path.stem}.checkpoint-*.json"))]
    if candidate is not None and not valid_result:
        key = "post_deadline_result" if status == "Branch_Wall_Deadline" else "unmatched_worker_result"
        result[key] = candidate
    if log_path.exists():
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        if log_text:
            result["log_text"] = log_text
    print(attempt_id, problem.flash_branch, result["status"], f'{result["branch_elapsed_s"]:.2f}s',
          result.get("c_cap_usd_per_t"), result["failure_signature"], flush=True)
    return result


def branch_attempt(output, record, problem, seed):
    attempt_id = f'{record["case_id"]}/{record["generation"]}/{len(record["attempts"]) + 1}'
    request_path, result_path, log_path = branch_paths(output, attempt_id)
    request_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.unlink(missing_ok=True)
    budget = 900. if max(problem.nodes) == 33 else 600.
    spec = paper._json_value(asdict(problem))
    execution_id = uuid4().hex
    request = dict(model=record["model"], specification=spec, seed=seed, ipopt_wall_limit_s=.9 * budget,
                   reference_absorber_start=record.get("reference_absorber_start", False),
                   execution_id=execution_id)
    paper.atomic_json(request_path, request)
    started = monotonic()
    env = {**os.environ, **dict.fromkeys(THREADS, "1")}
    worker_returncode = None
    with log_path.open("w", encoding="utf-8") as log:
        try:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", str(request_path), str(result_path)],
                stdout=log, stderr=subprocess.STDOUT, env=env, timeout=budget,
            )
            worker_returncode = process.returncode
            failure = f"branch worker exit status {process.returncode}"
            status = "Branch_Worker_Failed"
        except subprocess.TimeoutExpired:
            status, failure = "Branch_Wall_Deadline", f"end-to-end branch deadline {budget:g} s"
    return collect_attempt(output, problem, seed, attempt_id, status, failure, monotonic() - started,
                           worker_returncode=worker_returncode, expected_execution_id=execution_id)


def run_or_recover_attempt(output, record, problem, seed):
    attempt_id = f'{record["case_id"]}/{record["generation"]}/{len(record["attempts"]) + 1}'
    request_path, result_path, log_path = branch_paths(output, attempt_id)
    if request_path.exists():
        # The previous controller may have stopped after the worker saved its native result.
        saved_request = paper.read_json(request_path)
        last_file = result_path if result_path.exists() else log_path
        elapsed = max(0., last_file.stat().st_mtime - request_path.stat().st_mtime) if last_file.exists() else 0.
        status, failure = "Controller_Interrupted", "controller exited before the worker returned"
        if elapsed >= (900. if max(problem.nodes) == 33 else 600.):
            status, failure = "Branch_Wall_Deadline", "end-to-end deadline during controller recovery"
        return collect_attempt(output, problem, seed, attempt_id, status, failure, elapsed,
                               expected_execution_id=saved_request.get("execution_id"))
    return branch_attempt(output, record, problem, seed)


def same_numerical_identity(previous, current, legacy_driver=None):
    # A sequencing-only driver change can reuse a solved branch on identical equations and inputs.
    driver = str(Path(__file__).resolve().relative_to(ROOT))
    if previous["source_sha256"][driver] == legacy_driver and "worker_sha256" not in previous:
        previous = {**previous, "worker_sha256": current["worker_sha256"]}

    def identity_view(value):
        return {**value, "source_sha256": {key: sha for key, sha in value["source_sha256"].items() if key != driver}}

    return identity_view(previous) == identity_view(current)


def run_case(output, model, case, starts, identity, *, first_certified=False, legacy_driver=None,
             reference_absorber_start=False):
    case_id = f"{model}_{case}"
    path = output / "attempts" / f"{case_id}.json"
    old = paper.read_json(path) if path.exists() else {}
    specs = [paper._json_value(asdict(problem)) for problem, _ in starts]
    seed_ids = [seed["attempt_id"] if seed else None for _, seed in starts]
    matches = (old and same_numerical_identity(old["provenance"], identity, legacy_driver)
               and old["starts"] == specs and old["seed_ids"] == seed_ids
               and old.get("reference_absorber_start", False) == reference_absorber_start)
    if matches and old["state"] == "complete":
        return old
    if matches and old["state"] == "running":
        record = old
        record["resumed_with_provenance"] = identity
    else:
        history = old.get("previous_runs", [])
        if old:
            history.append({k: v for k, v in old.items() if k != "previous_runs"})
        record = dict(case_id=case_id, case=case, model=model, generation=len(history) + 1, state="running",
                      provenance=identity, attempts=[], previous_runs=history, starts=specs, seed_ids=seed_ids,
                      reference_absorber_start=reference_absorber_start)
        paper.atomic_json(path, record)
    for problem, seed in starts[len(record["attempts"]):]:
        if first_certified and select(record) is not None:
            break
        result = run_or_recover_attempt(output, record, problem, seed)
        record["attempts"].append(result)
        paper.atomic_json(path, record)
    select(record)
    pending = [a for a in record["attempts"] if a.get("flash_incipience") and a["kkt_accepted"]
               and a["plant_accepted"] and not a.get("flash_boundary_one_sided_kkt")]
    if (pending and len(starts) == 2 and (not first_certified or selected_attempt(record) is None)
            and not any(a.get("flash_boundary_one_sided_kkt") for a in record["attempts"])):
        probe = min(pending, key=lambda attempt: attempt["objective"])
        opposite = next(problem for problem, _ in starts if problem.flash_branch != probe["flash_branch"])
        if opposite.dof:
            opposite = replace(opposite, design=paper.design(probe))
        record["attempts"].append(run_or_recover_attempt(output, record, opposite, seed_payload(probe)))
        select(record)
    if case.startswith("preflight_mixed"):
        record["admission"] = admission(record)
        for attempt in record["attempts"]:
            if "re_l_branch" in attempt and all(bed in attempt["re_l_branch"] for bed in BEDS):
                attempt["flood_violation_at_0p80"] = {
                    bed: max(0., peak - .8) for bed, peak in flood_peaks(attempt).items()
                }
    record.update(state="complete", finished_at=datetime.now(timezone.utc).isoformat())
    paper.atomic_json(path, record)
    return record


def historical(model, case):
    record = paper.read_case(model, case, (paper.RETAINED / "attempts",))
    attempt = paper.candidate(record)
    index = next(i for i, entry in enumerate(record["attempts"], 1) if entry is attempt)
    return seed_payload(dict(attempt, specification=paper.with_film_defaults(record["specification"]),
                             attempt_id=f'paper2/{record["case_id"]}/{record.get("generation", 1)}/{index}'))


def starts_for(problem, seed=None):
    return [(replace(problem, flash_branch=branch), seed) for branch in FLASH_BRANCHES]


def flood_obstruction(attempt, cap):
    return any(
        attempt.get("re_l_branch", {}).get(bed, {}).get("all", {}).get("flood_max", 0.) > cap + TOLERANCE
        for bed in BEDS
    ) or any(row["name"].endswith("_flooding_fraction") for row in attempt.get("active_constraints", [])
             if row["name"] is not None)


def stripper_water_bound(attempt):
    return any(row["name"] == "stripper" and row["side"] == "lower" and row["index"] % 12 == 3
               for row in attempt.get("active_bounds", []))


def fixed_preflight(output, model, reference, identity, precursor, legacy_driver):
    spec = EconomicProblem("preflight", **MIXED)
    canonical = run_case(output, model, "preflight_mixed_q5_cap80", starts_for(spec, reference), identity,
                         first_certified=True, legacy_driver=legacy_driver)
    first = canonical
    if (canonical["admission"] is None and precursor is not None
            and any(stripper_water_bound(a) for a in canonical["attempts"])):
        # A returned water-balance defect at near-dry gas motivates the wet, certified mixed-film seed.
        first = run_case(output, model, "preflight_mixed_q5_cap80_wet_seed", starts_for(spec, precursor),
                         identity, first_certified=True, legacy_driver=legacy_driver)
    if first["admission"] is None and any(flood_obstruction(a, .8) for a in first["attempts"]):
        spec = replace(spec, f_flood_max=1.)
        first = run_case(output, model, "preflight_mixed_q5_cap100", starts_for(spec, precursor or reference),
                         identity, first_certified=True, legacy_driver=legacy_driver)
    chosen = selected_attempt(first)
    if chosen is not None:
        branch = chosen["flash_branch"]
        seed = seed_payload(chosen)
        second = run_case(output, model, f'preflight_mixed_q9_cap{round(spec.f_flood_max * 100)}',
                          [(replace(spec, quadrature_points=9, flash_branch=branch), seed)], identity,
                          legacy_driver=legacy_driver)
        if second["admission"] is not None:
            return first, second
    else:
        spec = replace(spec, f_flood_max=.8)
        seed = precursor or reference
        second = run_case(output, model, "preflight_mixed_q9_cap80", starts_for(replace(spec, quadrature_points=9), seed),
                          identity, first_certified=True, legacy_driver=legacy_driver)
    if second["admission"] is None and spec.f_flood_max == .8 and any(
        flood_obstruction(a, .8) for a in second["attempts"]
    ):
        relaxed = replace(spec, f_flood_max=1., quadrature_points=9)
        second = run_case(output, model, "preflight_mixed_q9_cap100", starts_for(relaxed, seed), identity,
                          first_certified=True, legacy_driver=legacy_driver)
    return first, second


def quadrature_pair(first, second):
    a, b = selected_attempt(first), selected_attempt(second)
    if a is None or b is None:
        return {"passed": False, "reason": "matched certificate missing"}
    spec_a, spec_b = (paper.cost_basis(attempt["specification"]) for attempt in (a, b))
    spec_a["quadrature_points"] = 9
    if spec_a != spec_b or a["flash_branch"] != b["flash_branch"] or a["design"] != b["design"]:
        return {"passed": False, "reason": "matched geometry, phase and commercial certificate missing"}
    delta = {key: b[key] - a[key] for key in ("capture_fraction", "q_reb_gj_per_t", "c_cap_usd_per_t")}
    same_hydraulics = all(
        (flood_peaks(a)[bed] <= .8 + TOLERANCE) == (flood_peaks(b)[bed] <= .8 + TOLERANCE)
        and a["reynolds_regime_accepted"][bed] == b["reynolds_regime_accepted"][bed] for bed in BEDS
    )
    passed = (same_hydraulics and abs(delta["capture_fraction"]) <= TOLERANCE
              and abs(delta["q_reb_gj_per_t"]) < .001 and abs(delta["c_cap_usd_per_t"]) < .01)
    return dict(passed=passed, delta=delta, same_hydraulics=same_hydraulics,
                flood_q5=flood_peaks(a), flood_q9=flood_peaks(b), attempt_ids=[a["attempt_id"], b["attempt_id"]])


def branch_seed(records, branch, fallback):
    # Start with each exact selected attempt, retaining other certified branch candidates.
    attempts = [a for record in records for a in record["attempts"] if a["flash_branch"] == branch]
    certified = [a for a in attempts if a["accepted"]]
    if certified:
        return seed_payload(min(certified, key=lambda a: a["objective"]))
    precursor = next((a for a in reversed(attempts) if a.get("plant_accepted") and "design" in a), None)
    return seed_payload(precursor) if precursor else fallback


def stage3(output, model, prefix, preflight, identity):
    seed = continuation(preflight)
    spec = preflight["admission"] if prefix == "mixed" else None
    source = seed["result"]
    initial = list(paper.design(source))
    if spec is not None and spec["admission_status"] == "seed_evidence":
        for i, bed in zip((4, 6), BEDS, strict=True):
            peak = flood_peaks(source)[bed]
            initial[i] = min(DESIGN_BOUNDS[i][1], initial[i] * max(1., (peak / .8)**.5))
    kwargs = {key: seed["specification"][key] for key in (*MIXED, "quadrature_points", "mea_diffusivity_anchors")}
    problem = EconomicProblem("stage3_full_7dof", design=tuple(initial), **kwargs)
    primary = run_case(output, model, prefix + "_stage3", [
        (replace(problem, flash_branch=branch),
         branch_seed([preflight], branch, seed) if spec is None or spec["admission_status"] == "admitted_canonical" else seed)
        for branch in FLASH_BRANCHES
    ], identity)
    coarse = [primary]
    obstructed = [a for a in primary["attempts"] if not a["accepted"]
                  and "re_l_branch" in a and any(b in a["re_l_branch"]
                  and a["re_l_branch"][b]["all"]["flood_max"] > .8 + TOLERANCE for b in BEDS)
                  and a.get("scaled_residual_inf", 0.) > TOLERANCE]
    if prefix == "mixed" and obstructed:
        bridge = run_case(output, model, prefix + "_bridge", [
            (replace(problem, flash_branch=branch, f_flood_max=.9), seed)
            for branch in dict.fromkeys(a["flash_branch"] for a in obstructed)
        ], identity)
        retries = [(replace(problem, design=paper.design(a), flash_branch=a["flash_branch"]), seed_payload(a))
                   for a in bridge["attempts"] if a["accepted"]]
        if retries:
            coarse.append(run_case(output, model, prefix + "_stage3_after_bridge", retries, identity))
    if prefix == "mixed":
        for tag, guess in paper.INDEPENDENT_STARTS.items():
            coarse.append(run_case(output, model, prefix + "_" + tag, starts_for(replace(problem, design=guess)), identity))
        if model == "PAS_prime_SO" and needs_so_high_recovery(coarse[-1]):
            coarse.append(recover_so_high(output))
    winners = [a for record in coarse if (a := selected_attempt(record)) is not None]
    incumbent = seed_payload(min(winners, key=lambda a: a["objective"])) if winners else seed
    mesh_starts = []
    for branch in FLASH_BRANCHES:
        seed = branch_seed(coarse, branch, incumbent)
        mesh_starts.append((replace(problem, design=paper.design(seed["result"]), nodes=(33, 33), flash_branch=branch), seed))
    run_case(output, model, prefix + "_mesh_33x33", mesh_starts, identity)


def campaign(output, phase, legacy_driver=None):
    identities = {model: provenance(model) for model in MODELS}
    preflights = {}
    references = {}
    precursor = None
    for model, identity in identities.items():
        retained_model = "PAS_prime" if model == "PAS_prime_SO" else model
        reference = historical(retained_model, "preflight")
        # Replay the reference fixed geometry with the current wheel, including PAS′-SO.
        record = run_case(output, model, "preflight_reference",
                          [(EconomicProblem("preflight"), reference)], identity, legacy_driver=legacy_driver)
        if selected_attempt(record) is None:
            print(f"{model}: reference preflight did not certify", flush=True)
            continue
        references[model] = record
        preflights[model] = fixed_preflight(output, model, continuation(record), identity, precursor, legacy_driver)
        preflight = preflights[model][0]
        if preflight["admission"]:
            precursor = continuation(preflight)
    quadrature = {
        model: quadrature_pair(*preflights[model]) if model in preflights and preflights[model][1]
        else {"passed": False, "reason": "matched certificate missing"} for model in MODELS
    }
    points = 5 if all(evidence["passed"] for evidence in quadrature.values()) else 9
    paper.atomic_json(output / "campaign.json", dict(quadrature=quadrature, quadrature_points=points, identities=identities))
    if phase == "preflight":
        return
    for model, identity in identities.items():
        if model in preflights:
            p5, p9 = preflights[model]
            admitted = p5 if points == 5 else p9
            if admitted and admitted["admission"]:
                stage3(output, model, "mixed", admitted, identity)
        if model == "PAS_prime_SO" and model in references:
            stage3(output, model, "reference", references[model], identity)



def needs_so_high_recovery(source):
    if source is None or source["state"] != "complete" or selected_attempt(source) is not None:
        return False
    flashing = next((a for a in source["attempts"] if a["flash_branch"] == "flashing"), {})
    checkpoints = flashing.get("checkpoints", [])
    return (flashing.get("status") == "Branch_Wall_Deadline" and bool(checkpoints)
            and checkpoints[0].get("scaled_residual_inf", 0.) > TOLERANCE
            and "Finite-rate film G - D m must be positive" in flashing.get("log_text", ""))


def recover_so_high(output):
    model = "PAS_prime_SO"
    source = paper.read_case(model, "mixed_stage3_start_high", (output / "attempts",))
    if not needs_so_high_recovery(source):
        raise ValueError("The retained high start must show a finite-rate absorber initialization defect")
    campaign_evidence = paper.read_json(output / "campaign.json")
    problem = EconomicProblem("stage3_full_7dof", design=paper.INDEPENDENT_STARTS["stage3_start_high"],
                              quadrature_points=campaign_evidence["quadrature_points"], **MIXED)
    return run_case(output, model, "mixed_stage3_start_high_reference_init", [(problem, None)],
                    provenance(model), reference_absorber_start=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--phase", choices=("preflight", "all", "recover-so-high"), default="all")
    parser.add_argument("--reuse-sequencing-driver", help="Exact previous driver hash, when only sequencing changed.")
    parser.add_argument("--worker", nargs=2, type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
    elif args.phase == "recover-so-high":
        recover_so_high(args.output.resolve())
    else:
        campaign(args.output.resolve(), args.phase, args.reuse_sequencing_driver)


if __name__ == "__main__":
    main()
