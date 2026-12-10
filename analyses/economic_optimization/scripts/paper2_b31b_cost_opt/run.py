"""Run one single-threaded model/slice shard of the Paper 2 B31B campaign.

Run both models' preflight slices before Stages 1–4. The optional
preflight_diagnostic slice audits flooding at the original fixed geometry.
Run it before preflight to link its evidence in the admission record.
"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
import traceback

import numpy as np
from mea_absorption_column.Flowsheet.economic_opt import (
    B31B_PREFLIGHT_DESIGN, B31B_REV1_INITIAL_DESIGN, DESIGN_NAMES, FLASH_BRANCHES, HARDWARE_NAMES,
    EconomicNLP, EconomicProblem, select_flash_candidate,
)
from mea_absorption_column.Thermodynamics.reactive_bundle import BULK_VAPOR, PAS_PRIME
from mea_absorption_column.Thermodynamics.thermo_models import ensure_epcsaft_importable

ROOT = Path(__file__).resolve().parents[4]
RETAINED = ROOT / "analyses/economic_optimization/results/runs/paper2_b31b_cost_opt"
ENGINE_CONTRACT = ROOT / "analyses/economic_optimization/inputs/paper2_b31b_cost_opt/epcsaft_contract.json"
RUN = ROOT / ".pse-runs/economic_optimization/paper2_b31b_cost_opt"
TRANSPORT = ROOT / ("analyses/nccc_validation/results/runs/chapter3_mea_20261128/"
                    "twelve_state/epcsaft_henry/case_3c_b0.9.json")
REPLAY = ROOT / "tests/fixtures/idaes_b31b_cost_replay.json"
P0 = ROOT / "analyses/species_film/results/runs/issue120_pas_prime_absorber/inputs/P0"
MODELS = {"P0": P0, "PAS_prime": PAS_PRIME}
STAGE3 = ("stage3", "stage3_start_low", "stage3_start_high")
SLICES = {
    "preflight": ("preflight",),
    "stage1_2": ("stage1_thermal", "stage2_fixed_geom_econ"),
    "stage3": STAGE3[:1],
    "stage3_multistart": STAGE3[1:],
    "stage3_regret": ("stage3_transfer_regret",),
    "stage4_tariffs": ("steam_3", "steam_10", "fcf_0p10", "fcf_0p13", "mea_0p5", "mea_3p0"),
    "stage4_limits": ("t_reb_383p15", "t_reb_388p15", "flood_0p70"),
    "stage4_boundary": ("compression_drying",),
    "stage4_mesh": ("mesh_33x33",),
    "stage4_film": ("film_33x33",),
}
CAMPAIGN_CASES = tuple(case for group in SLICES.values() for case in group)
SLICES.update(
    stage4_extra=("fcf_0p055", "t_reb_391p15", "wash_and_pretreatment"),
    preflight_diagnostic=("preflight_diagnostic",),
    stage3_start_low=("stage3_start_low",),
    stage3_start_high=("stage3_start_high",),
)
TARIFFS = {
    "steam_3": ("steam_usd_gj", 3.), "steam_10": ("steam_usd_gj", 10.),
    "fcf_0p055": ("fcf", .055), "fcf_0p10": ("fcf", .10), "fcf_0p13": ("fcf", .13),
    "mea_0p5": ("mea_kg_t_co2", .5), "mea_3p0": ("mea_kg_t_co2", 3.),
}
LIMITS = {
    "t_reb_383p15": ("t_reb_max_k", 383.15), "t_reb_388p15": ("t_reb_max_k", 388.15),
    "t_reb_391p15": ("t_reb_max_k", 391.15), "flood_0p70": ("f_flood_max", .70),
}
BOUNDARIES = {
    "compression_drying": "include_compression_drying",
    "wash_and_pretreatment": "include_wash_and_pretreatment",
}
INDEPENDENT_STARTS = {
    "stage3_start_low": (.20, 125e3, 7., 24., 14., 15., 5.5),
    "stage3_start_high": (.30, 175e3, 18., 16., 12., 9., 4.5),
}


@dataclass(frozen=True)
class Start:
    problem: EconomicProblem
    seed: dict | None = None
    seed_id: str | None = None
    source_hardware_id: str | None = None
    transfer_reference: dict | None = None
    admission: dict | None = None
    comparison_reference: dict | None = None


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite": str(value)}
    return value


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(_json_value(value), out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def design(result):
    return tuple(result["design"][name] for name in DESIGN_NAMES)


def hardware(result):
    return {**{name: result["design"][name] for name in HARDWARE_NAMES[:-1]}, "hx_area_m2": result["hx_area_m2"]}


def with_film_defaults(specification):
    return {"quadrature_points": 5, "mea_diffusivity_anchors": False, "compression_model": "fixed_proxy",
            "rss": False, "lvc": False, "rss_fixed_fraction": None, "lvc_fixed_pressure_pa": None,
            "lvc_compressor_cost_multiplier": 1.,
            **{name: getattr(EconomicProblem, name) for name in (
                "intercooler_stages", "cooler_seed_depression_k",
                "dynamic_hx_u", "hx_geometry", "degradation_model", "kettle_residence_min",
                "oxidative_mea_kg_t", "degradation_rate_multiplier",
            )},
            **specification}


def cost_basis(specification):
    specification = with_film_defaults(specification)
    keys = ("nodes", "basis", "boundary", "t_reb_max_k", "f_flood_max", "absorber_film", "stripper_film",
            "quadrature_points", "mea_diffusivity_anchors")
    return _json_value({key: specification[key] for key in keys})


def result_reference(record, result, generation=None):
    resolved = generation if generation is not None else record.get("generation") or (len(record.get("previous_runs", [])) + 1)
    reference = dict(case_id=record["case_id"], generation=resolved,
                     finished_at=record.get("finished_at"), selected_branch=result["flash_branch"])
    if "artifact_modified_at" in record:
        reference["artifact_modified_at"] = record["artifact_modified_at"]
    return reference


def candidate(case):
    selected = case.get("selected_branch")
    return next((r for r in reversed(case.get("attempts", [])) if r["flash_branch"] == selected and r["accepted"]), None)


def read_case(model, case, paths):
    for directory in paths:
        path = directory / f"{model}_{case}.json"
        if path.is_file():
            with path.open(encoding="utf-8") as source:
                record = json.load(source)
                if not record.get("finished_at"):
                    modified = os.fstat(source.fileno()).st_mtime
                    record["artifact_modified_at"] = datetime.fromtimestamp(modified, timezone.utc).isoformat()
            if (record.get("case_id"), record.get("model"), record.get("case")) == (path.stem, model, case):
                return record
    return None


def _required(model, case, paths):
    record = read_case(model, case, paths)
    result = candidate(record or {})
    if result is None:
        raise ValueError(f"Requires an accepted {model}_{case} result")
    return result, record["case_id"]


def canonical_generations(case):
    specified = [
        (generation, run)
        for generation, run in enumerate([*case.get("previous_runs", []), case], start=1)
        if "specification" in run
    ]
    if not specified:
        return []
    current_basis = cost_basis(specified[-1][1]["specification"])
    return [
        (generation, {**run, "generation": generation})
        for generation, run in specified
        if run.get("state") == "complete" and run.get("retry_tag") is None
        and cost_basis(run["specification"]) == current_basis
    ]


def stage3_candidates(cases):
    entries = []
    for case in cases:
        for _, view in canonical_generations(case):
            for result in view.get("attempts", []):
                if result.get("accepted"):
                    entries.append((view, result))
    return sorted(
        entries,
        key=lambda pair: (pair[1]["c_cap_usd_per_t"], pair[0]["case_id"], pair[0]["generation"],
                          pair[1]["flash_branch"] != pair[0].get("selected_branch"), pair[1]["flash_branch"]),
    )


def _incumbent(model, paths):
    cases = [read_case(model, name, paths) for name in STAGE3]
    if any(case is None or not canonical_generations(case) for case in cases):
        raise ValueError(f"Requires all three completed {model} Stage 3 starts")
    choices = stage3_candidates(cases)
    if not choices:
        raise ValueError(f"No accepted Stage 3 result for {model}")
    return choices[0]


def _with_seed(problem, seed, seed_id, source_hardware_id=None):
    return Start(replace(problem, flash_branch=seed["flash_branch"]), seed, seed_id, source_hardware_id)


def _admitted_preflights(paths):
    preflights = {}
    spec = _json_value(asdict(EconomicProblem("preflight")))
    del spec["flash_branch"]
    admitted_design = dict(zip(DESIGN_NAMES, B31B_PREFLIGHT_DESIGN, strict=True))
    for model in MODELS:
        record = read_case(model, "preflight", paths) or {}
        result = candidate(record)
        if record.get("state") != "complete" or result is None:
            raise ValueError(f"Requires an accepted {model}_preflight result")
        recorded = {key: value for key, value in record.get("specification", {}).items() if key != "flash_branch"}
        if with_film_defaults(recorded) != spec or result.get("design") != admitted_design:
            raise ValueError(f"{model}_preflight differs from the common fixed B31B admission design or basis")
        regimes = result.get("reynolds_regime_accepted")
        branches = result.get("re_l_branch")
        if regimes != {"absorber": True, "stripper": True} or not isinstance(branches, dict) or not {"absorber", "stripper"} <= set(branches):
            raise ValueError(f"{model}_preflight lacks the revised Reynolds-regime certificate")
        selection = record.get("geometry_selection") or {}
        violations = selection.get("diagnostic_flood_violations") or []
        has_positive_violation = any(
            float(entry.get("absorber", 0.) or 0.) > 0. or float(entry.get("stripper", 0.) or 0.) > 0.
            for entry in violations if isinstance(entry, dict)
        )
        if selection.get("diagnostic_state") != "complete" or not has_positive_violation:
            raise ValueError(f"{model}_preflight lacks a linked positive flood violation for the geometry adjustment")
        preflights[model] = record, result
    return preflights


def plan_case(model, case, paths, *, diagnostic_retry=False, explicit_seed=False):
    if case == "preflight":
        return Start(EconomicProblem(case))
    if case == "preflight_diagnostic":
        return Start(EconomicProblem(case, design=B31B_REV1_INITIAL_DESIGN))
    preflights = _admitted_preflights(paths)
    admission = {name: result_reference(*pair) for name, pair in preflights.items()}
    if case in INDEPENDENT_STARTS:
        if explicit_seed and not diagnostic_retry:
            raise ValueError("Independent Stage 3 starts require a cold seed. Use --retry-tag for a separate diagnostic.")
        return Start(EconomicProblem("stage3_full_7dof", design=INDEPENDENT_STARTS[case]), admission=admission)
    previous = {"stage1_thermal": "preflight", "stage2_fixed_geom_econ": "stage1_thermal", "stage3": "stage2_fixed_geom_econ"}
    if case in previous:
        if case == "stage1_thermal":
            record, seed = preflights[model]
            seed_id = record["case_id"]
        elif explicit_seed:
            seed, seed_id = {}, None
        else:
            seed, seed_id = _required(model, previous[case], paths)
        mode = "stage3_full_7dof" if case == "stage3" else case
        initial = B31B_PREFLIGHT_DESIGN
        if "design" in seed:
            initial = design(seed) if case == "stage3" else (*design(seed)[:3], *initial[3:])
        problem = EconomicProblem(mode, design=initial)
        start = _with_seed(problem, seed, seed_id) if seed_id else Start(problem)
        return replace(start, admission=admission)
    if case == "film_33x33":
        mesh_record = read_case(model, "mesh_33x33", paths)
        seed = candidate(mesh_record or {})
        if seed is None:
            raise ValueError(f"Requires an accepted {model}_mesh_33x33 result")
        seed_id = mesh_record["case_id"]
        problem = EconomicProblem("stage4_fixed_design_film", design=design(seed), hx_area_m2=seed["hx_area_m2"],
                                  nodes=(33, 33), absorber_film="finite_rate_film", stripper_film="equilibrium_manifold")
        return replace(_with_seed(problem, seed, seed_id, seed_id), admission=admission,
                       comparison_reference=result_reference(mesh_record, seed))

    incumbent, seed = _incumbent(model, paths)
    seed_id = incumbent["case_id"]
    if case == "stage3_transfer_regret":
        donor = next(other for other in MODELS if other != model)
        donor_record, source = _incumbent(donor, paths)
        source_id = donor_record["case_id"]
        transferred_design = (*design(seed)[:2], *design(source)[2:])
        problem = EconomicProblem(case, design=transferred_design, hx_area_m2=source["hx_area_m2"])
        transfer_reference = dict(
            frozen_at=datetime.now(timezone.utc).isoformat(),
            donor=dict(**result_reference(donor_record, source), hardware=hardware(source),
                       cost_basis=cost_basis(donor_record["specification"])),
            receiver=dict(**result_reference(incumbent, seed), c_cap_usd_per_t=seed["c_cap_usd_per_t"],
                          cost_basis=cost_basis(incumbent["specification"])),
        )
        return replace(_with_seed(problem, seed, seed_id, source_id),
                       transfer_reference=transfer_reference, admission=admission)

    problem = EconomicProblem("stage4_sensitivity", design=design(seed))
    if case in TARIFFS:
        key, value = TARIFFS[case]
        problem = replace(problem, basis=replace(problem.basis, **{key: value}))
    elif case in LIMITS:
        key, value = LIMITS[case]
        problem = replace(problem, **{key: value})
    elif case in BOUNDARIES:
        kwargs = {}
        if case == "wash_and_pretreatment":
            replay = read_json(REPLAY)["inputs"]
            kwargs.update(pretreatment_cooling_w=-replay["dcc_duty_w"], dcc_pump_power_w=replay["dcc_pump_power_w"])
        problem = replace(problem, boundary=replace(problem.boundary, **{BOUNDARIES[case]: True}), **kwargs)
    elif case == "mesh_33x33":
        problem = replace(problem, nodes=(33, 33))
    else:
        raise ValueError(f"Unknown case {case}")
    return replace(_with_seed(problem, seed, seed_id), admission=admission,
                   comparison_reference=result_reference(incumbent, seed))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(model):
    import casadi
    epcsaft = ensure_epcsaft_importable()

    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    contract = read_json(ENGINE_CONTRACT)
    adoption = read_json(PAS_PRIME / "provenance.json")
    expected = adoption["upstream_p0_sha256" if model == "P0" else "pas_prime_sha256"]
    hashes = {name: _sha(MODELS[model] / name) for name in expected}
    wheel_sha = epcsaft.provenance()[1]
    if hashes != expected or wheel_sha != adoption["wheel_sha256"]:
        raise ValueError(f"{model} bundle or Engine wheel differs from the Issue #120 adoption record")
    return {
        "git_commit": source, "runner_sha256": _sha(Path(__file__)),
        "economic_nlp_sha256": _sha(ROOT / "src/mea_absorption_column/Flowsheet/economic_opt.py"),
        "engine_wheel_sha256": wheel_sha, "engine_pin": contract["final_identity"],
        "bundle_file_sha256": hashes, "bundle_upstream_commit": adoption["upstream_commit"],
        "bulk_vapor_sha256": _sha(BULK_VAPOR),
        "transport_sha256": _sha(TRANSPORT), "wash_replay_sha256": _sha(REPLAY),
        "casadi_version": casadi.__version__,
        "thread_counts": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }


@contextmanager
def _case_log(path):
    sys.stdout.flush()
    sys.stderr.flush()
    with path.open("a", encoding="utf-8") as log:
        stdout, stderr = os.dup(1), os.dup(2)
        try:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(stdout, 1)
            os.dup2(stderr, 2)
            os.close(stdout)
            os.close(stderr)


def run_case(model, case, output, seed_dir, seed_from, wall_limit, identity, *, retry_tag=None):
    case_id = f"{model}_{case}"
    if retry_tag is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", retry_tag):
            raise ValueError("Retry tags must use letters, digits, hyphens or underscores")
        case_id += f"__retry_{retry_tag}"
    directory = output / "attempts"
    path = directory / f"{case_id}.json"
    log = directory / f"{case_id}.log"
    old = read_json(path) if path.exists() else {}
    record = dict(case_id=case_id, model=model, case=case, state="running", selected_branch=None,
                  attempts=[], provenance=identity, log=log.name, retry_tag=retry_tag,
                  previous_runs=old.get("previous_runs", []))
    if old:
        record["previous_runs"].append({key: value for key, value in old.items() if key != "previous_runs"})
    atomic_json(path, record)
    try:
        directories = (directory,) if seed_dir is None else (directory, seed_dir, seed_dir / "attempts")
        start = plan_case(model, case, directories, diagnostic_retry=retry_tag is not None,
                          explicit_seed=seed_from is not None)
        if case == "preflight":
            diagnostic = read_case(model, "preflight_diagnostic", directories) or {}
            record["geometry_selection"] = dict(
                revision_1_design=B31B_REV1_INITIAL_DESIGN, admitted_design=B31B_PREFLIGHT_DESIGN,
                reason="increase_diameters_to_address_flooding_at_revision_1_geometry",
                diagnostic_case_id=f"{model}_preflight_diagnostic",
                diagnostic_state=diagnostic.get("state", "pending"),
                diagnostic_flood_violations=[
                    dict(**result_reference(diagnostic, result), **result["flood_violation"])
                    for result in diagnostic.get("attempts", []) if result.get("accepted_without_flood_limit")
                ],
            )
        seed_override = None
        if seed_from is not None:
            seed_bytes = seed_from.read_bytes()
            payload = json.loads(seed_bytes)
            if "attempts" in payload:
                seed_override = candidate(payload) or next(
                    (result for result in reversed(payload["attempts"]) if "blocks" in result), None,
                )
            else:
                seed_override = payload
            if not seed_override or "blocks" not in seed_override:
                raise ValueError(f"No physical state to seed from in {seed_from}")
        record["comparison_case_id"] = start.seed_id
        record["comparison_reference"] = start.comparison_reference
        if seed_override is not None:
            p = start.problem
            if p.dof and case not in INDEPENDENT_STARTS and "design" in seed_override:
                free_count = 7 if p.dof == 7 else 3 if p.dof == 3 else 2
                p = replace(p, design=(*design(seed_override)[:free_count], *p.design[free_count:]))
            branch = seed_override.get("flash_branch")
            named_branch = next((name for name, native in FLASH_BRANCHES.items() if branch in (name, native)), None)
            if named_branch is not None:
                p = replace(p, flash_branch=named_branch)
            start = replace(start, problem=p, seed=seed_override, seed_id=str(seed_from))
            record["explicit_seed_sha256"] = hashlib.sha256(seed_bytes).hexdigest()
        record.update(specification=asdict(start.problem), seed_id=start.seed_id,
                      source_hardware_id=start.source_hardware_id, admission=start.admission,
                      transfer_reference=start.transfer_reference)
        budget = wall_limit if wall_limit is not None else (900. if max(start.problem.nodes) == 33 else 600.)
        record["wall_limit_s"] = budget
        transport = read_json(TRANSPORT)["physical_inputs"]
        preferred = start.problem.flash_branch
        alternative = next(branch for branch in FLASH_BRANCHES if branch != preferred)
        seed = start.seed
        for branch in (preferred, alternative):
            if branch != preferred and start.problem.dof == 0:
                first = record["attempts"][0]
                if first["accepted"] or first.get("accepted_without_flood_limit"):
                    break
            record["running_branch"] = branch
            atomic_json(path, record)
            clock = perf_counter()
            with _case_log(log):
                print(f"{case_id}: {branch}, {budget:g} s IPOPT wall limit", flush=True)
                try:
                    nlp = EconomicNLP(MODELS[model], transport, replace(start.problem, flash_branch=branch),
                                      seed=seed, wall_limit_s=budget)
                    result = nlp.solve()
                except (ValueError, RuntimeError) as error:
                    traceback.print_exc()
                    result = dict(flash_branch=branch, accepted=False, status=type(error).__name__,
                                  failure_signature=[str(error)])
                result["branch_elapsed_s"] = perf_counter() - clock
                print(f"{result['status']} in {result['branch_elapsed_s']:.2f} s; {result['failure_signature']}", flush=True)
            record["attempts"].append(result)
            if seed is None and case not in INDEPENDENT_STARTS and "blocks" in result:
                seed = result
            atomic_json(path, record)
        selected = select_flash_candidate(record["attempts"])
        if selected is not None:
            record["selected_branch"] = selected["flash_branch"]
        record["fallback_used"] = bool(record["selected_branch"] and record["selected_branch"] != preferred)
        record["state"] = "complete"
    except (OSError, ValueError, RuntimeError) as error:
        record.update(state="blocked", failure_signature=[str(error)])
    record.pop("running_branch", None)
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    atomic_json(path, record)
    print(f"{case_id}: {record['selected_branch'] or record.get('failure_signature', 'no accepted branch')}", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--slice", choices=(*SLICES, "all"), required=True)
    parser.add_argument("--wall-limit-s", type=float)
    parser.add_argument("--seed-dir", type=Path)
    parser.add_argument("--seed-from", type=Path)
    parser.add_argument("--retry-tag", help="Write a separate diagnostic attempt for a single case.")
    parser.add_argument("--output-dir", type=Path, default=RUN)
    parser.add_argument("--list", action="store_true", help="Print the shard's case IDs and exit.")
    args = parser.parse_args()
    cases = CAMPAIGN_CASES if args.slice == "all" else SLICES[args.slice]
    if args.list:
        print("\n".join(f"{args.model}_{case}" for case in cases))
        return 0
    if args.wall_limit_s is not None and (args.wall_limit_s <= 0 or not np.isfinite(args.wall_limit_s)):
        parser.error("--wall-limit-s must be finite and positive")
    if args.retry_tag is not None and (len(cases) != 1 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.retry_tag)):
        parser.error("--retry-tag requires a single-case slice and a tag of letters, digits, hyphens or underscores")
    if args.seed_from is not None and cases[0] in INDEPENDENT_STARTS and args.retry_tag is None:
        parser.error("Independent Stage 3 starts cannot use --seed-from")
    try:
        identity = provenance(args.model)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    passed = []
    for case in cases:
        record = run_case(args.model, case, args.output_dir, args.seed_dir, args.seed_from,
                          args.wall_limit_s, identity, retry_tag=args.retry_tag)
        if case == "preflight_diagnostic":
            passed.append(any(result.get("accepted_without_flood_limit") and any(result["flood_violation"].values())
                              for result in record["attempts"]))
        else:
            passed.append(record["selected_branch"] is not None)
        # A manual seed launches the shard. Subsequent cases use their continuation.
        args.seed_from = None
    return int(not all(passed))


if __name__ == "__main__":
    sys.exit(main())
