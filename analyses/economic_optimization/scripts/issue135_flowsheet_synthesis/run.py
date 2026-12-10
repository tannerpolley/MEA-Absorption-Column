"""Run the serial B31B rich-solvent split and lean-vapor compression campaign."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from analyses.economic_optimization.scripts.issue134_absorber_intercooling import run as shared
from mea_absorption_column.Flowsheet.economic_opt import EconomicProblem, FLASH_BRANCHES
from mea_absorption_column.economics.accounts import (
    ADMIN_LABOR_FRACTION, CHEMICAL_INVENTORY_TPC_FRACTION, MAINTENANCE_FRACTION,
    MAINTENANCE_LABOR_SHARE, OTHER_OWNER_FRACTION, TAX_INSURANCE_FRACTION,
)
from mea_absorption_column.economics.mea_costing import account_bec_tpc

paper, mixed, MODELS = shared.paper, shared.mixed, shared.MODELS
ROOT = paper.ROOT
RUN = ROOT / ".pse-runs/economic_optimization/issue135_flowsheet_synthesis"
RETAINED_134 = paper.RETAINED.parent / "issue134_absorber_intercooling" / "attempts.tar.xz"
DRIVER = Path(__file__).resolve()
CORE = ("standard", "rss", "lvc", "rss_lvc")
MESHES = (17, 33)


def source_stamp():
    return shared.source_stamp(DRIVER)


def worker(request_path, result_path):
    shared.worker(request_path, result_path, driver=DRIVER)


def archive_seed(archive, model, case):
    with archive.extractfile(f"{model}/selected.json") as file:
        selected = json.load(file)
    attempt_id = selected[case]
    with archive.extractfile(f"{attempt_id}/attempt.json") as file:
        return json.load(file)


def read_attempt(path, *, request=None):
    request = paper.read_json(path / "request.json") if request is None else request
    attempt_path = path / "attempt.json"
    record = paper.read_json(attempt_path) if attempt_path.exists() else None
    if (isinstance(record, dict) and record.get("status") == "Uncollected_Worker_Result"
            and not record.get("accepted")
            and record.get("expected_source") == {**request["source"], "execution_id": request["execution_id"]}):
        return record
    returncode = None if record is None else record.get("returncode")
    failure = f"Resumed worker exit {returncode}; result missing or execution/source stamp differs"
    admitted = shared.previous.collect(request, record, returncode, failure)
    if admitted is record:
        return record
    admitted.update(
        attempt_id=(record or {}).get("attempt_id", "/".join(path.parts[-3:])),
        flash_branch=(record or {}).get("flash_branch", request["specification"]["flash_branch"]),
        specification=(record or {}).get("specification", request["specification"]),
        branch_elapsed_s=None if record is None else record.get("branch_elapsed_s"),
        execution=request["execution"],
        seed_attempt_id=(record or {}).get("seed_attempt_id", (request.get("seed") or {}).get("attempt_id")),
    )
    return admitted


def attempt(output, model, name, spec, seed):
    path = output / model / name / spec.flash_branch
    if path.exists():
        # Resume only from completed packets on the same executable and input basis.
        request = paper.read_json(path / "request.json")
        if (request["source"] != source_stamp() or request["specification"] != paper._json_value(asdict(spec))
                or request["seed"] != paper._json_value(shared.seed_for(seed))):
            raise ValueError(f"Incompatible retained attempt at {path}")
        admitted = read_attempt(path, request=request)
        if admitted.get("status") == "Uncollected_Worker_Result":
            paper.atomic_json(path / "attempt.json", admitted)
        return admitted
    return shared.attempt(output, model, name, spec, seed, driver=DRIVER)


def solve_pair(output, model, selected, name, spec, *starts, branch_seeds=None):
    results = []
    for label, seed in starts:
        branches = (seed["flash_branch"], *(branch for branch in FLASH_BRANCHES if branch != seed["flash_branch"]))
        for branch in branches:
            branch_seed = seed if branch_seeds is None else branch_seeds.get(branch, seed)
            start = spec if branch_seed is seed else replace(spec, design=design_point(branch_seed))
            results.append(attempt(output, model, name if label is None else f"{name}_{label}",
                                   replace(start, flash_branch=branch), branch_seed))
    return shared.previous.select_and_record(output, model, selected, name, results)


def independently_admitted(result):
    return result.get("kkt_accepted") and result.get("plant_accepted") and result.get("flash_phase_stable")


def design_point(result):
    return tuple(
        min(high, max(low, value)) for value, (low, high) in
        zip(paper.design(result), mixed.DESIGN_BOUNDS, strict=True)
    )


def branch_starts(output, model, coarse_name):
    starts = {}
    for branch in FLASH_BRANCHES:
        candidates = [
            read_attempt(path.parent) for path in sorted((output / model).glob(f"{coarse_name}*/{branch}/attempt.json"))
        ]
        eligible = [r for r in candidates if independently_admitted(r)]
        if eligible:
            starts[branch] = min(eligible, key=lambda r: r["objective"])
    return starts


def shallow_spec(spec, seed, *, with_rss):
    design = list(design_point(seed))
    design[1] -= 5e3
    # Give the fixed-controls feasibility start room at the incumbent stripper flood constraint.
    design[5] += .05
    design[6] += .05
    return replace(spec, mode="fixed_design", design=tuple(design), lvc=True, rss=with_rss,
                   lvc_fixed_pressure_pa=design[1] - 1e3, rss_fixed_fraction=0. if with_rss else None,
                   flash_branch=seed["flash_branch"])


def shallow_start(output, model, case, spec, seed, *, with_rss):
    shallow = shallow_spec(spec, seed, with_rss=with_rss)
    if with_rss:
        shallow = replace(shallow, rss_fixed_fraction=float(seed["blocks"]["rss_fraction"][0]))
    low = attempt(output, model, f"{case}_shallow_17", shallow, seed)
    if not independently_admitted(low):
        return ()
    # Continue the same fixed controls from a 1 to a 5 kPa flash before releasing the pressure.
    depth = replace(shallow, lvc_fixed_pressure_pa=shallow.design[1] - 5e3)
    deeper = attempt(output, model, f"{case}_depth_17", depth, low)
    return ((None, deeper), ("independent", low)) if independently_admitted(deeper) else ((None, low),)


def identity(model):
    record = mixed.provenance(model)
    record.update(source_stamp())
    sources = (
        DRIVER, DRIVER.with_name("summarize.py"), Path(shared.__file__), Path(shared.previous.__file__),
        *(ROOT / "src/mea_absorption_column" / p for p in (
            "Flowsheet/units.py", "Flowsheet/lean_vapor.py", "Flowsheet/compression.py",
            "economics/accounts.py", "economics/mea_costing.py", "Thermodynamics/casadi_reactive.py",
        )),
    )
    record["source_sha256"].update({str(path.relative_to(ROOT)): paper._sha(path) for path in sources})
    record["issue134_seed_archive_sha256"] = paper._sha(RETAINED_134)
    return record


def installed_cost_change(result, basis, increments_per_train):
    ledger = result["ledger"]
    direct = basis.n_trains * increments_per_train
    removal = ledger["removal_system_equipment_tpc_usd"]
    _, site_after = account_bec_tpc("32.1", removal + direct)
    extra_tpc = direct + float(site_after) - ledger["tpc_usd/32.1"]
    labor = MAINTENANCE_FRACTION * MAINTENANCE_LABOR_SHARE * (1. + ADMIN_LABOR_FRACTION)
    material = MAINTENANCE_FRACTION * (1. - MAINTENANCE_LABOR_SHARE)
    usd_t_per_tpc = (
        basis.fcf * basis.tasc_toc_factor * (
            1. + OTHER_OWNER_FRACTION + CHEMICAL_INVENTORY_TPC_FRACTION + labor / 2. + material / 12.
        ) + labor + TAX_INSURANCE_FRACTION + basis.capacity_factor * material
    ) / ledger["annual_capture_t"]
    return extra_tpc * usd_t_per_tpc


def break_even_increment(result, basis, reference_cost, low, high):
    def delta(increment):
        return result["c_cap_usd_per_t"] + installed_cost_change(result, basis, increment) - reference_cost

    return brentq(delta, low, high) if delta(low) * delta(high) <= 0. else None


def solve_rss_lvc_ic1(output, model, selected, ic_spec, solution):
    ic_lvc_spec = replace(ic_spec, rss=True, lvc=True, design=design_point(solution))
    branches = (solution["flash_branch"], *(b for b in FLASH_BRANCHES if b != solution["flash_branch"]))
    results = [attempt(output, model, "rss_lvc_ic1_33", replace(ic_lvc_spec, flash_branch=branch), solution)
               for branch in branches]
    sub = next(r for r in results if r["flash_branch"] == "subcooled")
    sub_seed_dir = output / model / "rss_lvc_33" / "subcooled"
    if sub["status"] != "Solve_Succeeded" and (sub_seed_dir / "request.json").exists():
        sub_seed = read_attempt(sub_seed_dir)
        if "design" in sub_seed and "blocks" in sub_seed:
            # Retry an unconverged cross-branch subcooled solve from the matched 33-node subcooled branch.
            results.append(attempt(output, model, "rss_lvc_ic1_33_branch_aligned",
                                   replace(ic_lvc_spec, flash_branch="subcooled", design=design_point(sub_seed)),
                                   sub_seed))
    return shared.previous.select_and_record(output, model, selected, "rss_lvc_ic1_33", results)


def study(output, model, archive):
    selected = {"paired_certificates": {}}
    paper.atomic_json(output / model / "identity.json", identity(model))
    retained = archive_seed(archive, model, "adiabatic_17")
    # The historical feasibility point comes from an independent closed-loop solve.
    historical = shared.previous.historic(model if model in paper.MODELS else "PAS_prime", "preflight")
    spec = EconomicProblem("stage3_full_7dof", design=design_point(retained))
    standard = solve_pair(output, model, selected, "standard_17", spec,
                          (None, retained), ("independent", historical))
    if standard is None:
        return
    spec = replace(spec, design=design_point(standard))
    rss_spec = replace(spec, rss=True)
    rss = solve_pair(output, model, selected, "rss_17", rss_spec,
                     (None, standard), ("independent", historical))
    lvc_spec = replace(spec, lvc=True)
    lvc_starts = shallow_start(output, model, "lvc", spec, standard, with_rss=False)
    lvc = solve_pair(output, model, selected, "lvc_17", lvc_spec, *lvc_starts) if lvc_starts else None
    combined_spec = replace(lvc_spec, rss=True)
    rss_starts = () if rss is None else shallow_start(output, model, "rss_lvc", spec, rss, with_rss=True)
    rss_first = rss_starts[0][1] if rss_starts else None
    starts = tuple((label, result) for label, result in (("from_lvc", lvc), ("from_rss", rss_first)) if result is not None)
    combined = solve_pair(output, model, selected, "rss_lvc_17", combined_spec, *starts) if starts else None

    fine = {}
    for label, config, winner in zip(CORE, (spec, rss_spec, lvc_spec, combined_spec),
                                    (standard, rss, lvc, combined), strict=True):
        if winner is None:
            continue
        refined = replace(config, design=design_point(winner), nodes=(33, 33))
        fine[label] = solve_pair(
            output, model, selected, f"{label}_33", refined, (None, winner),
            branch_seeds=branch_starts(output, model, f"{label}_17"),
        )
    # Use the exact #134 topology and Stage 3 boundary, with the retained +IC case as its seed.
    ic_base = archive_seed(archive, model, "ic1_33")
    ic_spec = replace(spec, nodes=(33, 33), intercooler_stages=1, design=design_point(ic_base))
    solve_pair(output, model, selected, "standard_ic1_33", ic_spec, (None, ic_base))
    if fine.get("rss_lvc") is not None:
        solve_rss_lvc_ic1(output, model, selected, ic_spec, fine["rss_lvc"])

    if fine.get("rss") is not None and fine.get("standard") is not None:
        result, reference = fine["rss"], fine["standard"]
        if reference["c_cap_usd_per_t"] - result["c_cap_usd_per_t"] >= .10:
            paper.atomic_json(output / model / "rss_break_even.json", {
                "result": result["attempt_id"], "reference": reference["attempt_id"],
                "incremental_installed_usd_per_train": break_even_increment(
                    result, spec.basis, reference["c_cap_usd_per_t"], 0., result["ledger"]["tpc_total_usd"],
                ),
            })

    for label, config in (("lvc", lvc_spec), ("rss_lvc", combined_spec)):
        result = fine.get(label)
        if result is None:
            continue
        # Reprice the certified design at both anchors. Reoptimize if the cost shift
        # could affect its ordering against the corresponding no-LVC reference.
        reference = fine.get("rss" if label == "rss_lvc" else "standard")
        if reference is None:
            continue
        tpc = result["ledger"]["tpc_usd/lvc_compressor"]
        base_cost = reference["c_cap_usd_per_t"]
        cost = result["c_cap_usd_per_t"]
        basis = config.basis
        increment = break_even_increment(result, basis, base_cost, -tpc, result["ledger"]["tpc_total_usd"])
        record = {
            "reference": reference["attempt_id"], "result": result["attempt_id"],
            "base_delta_usd_t": cost - base_cost, "cost_at_fixed_design_usd_t": {
                str(multiplier): cost + installed_cost_change(result, basis, (multiplier - 1.) * tpc)
                for multiplier in (.5, 2.)
            },
            "break_even_installed_cost_usd_per_train": None if increment is None else tpc + increment,
        }
        for multiplier in (.5, 2.):
            repriced = record["cost_at_fixed_design_usd_t"][str(multiplier)]
            if (cost - base_cost) * (repriced - base_cost) <= 0. or abs(repriced - base_cost) <= .10:
                case = f"{label}_cost_{multiplier:g}_33"
                optimum = solve_pair(output, model, selected, case, replace(
                    config, nodes=(33, 33), design=design_point(result),
                    lvc_compressor_cost_multiplier=multiplier,
                ), (None, result))
                record.setdefault("reoptimized", {})[str(multiplier)] = None if optimum is None else optimum["attempt_id"]
        paper.atomic_json(output / model / f"{label}_compressor_cost.json", record)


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
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src", "tests",
                                "analyses/economic_optimization/scripts"], cwd=ROOT, text=True).strip():
        parser.error("Commit the exact campaign and solver sources before running")
    # tarfile's seekable stream reads members without extracting prior run files to disk.
    with tarfile.open(RETAINED_134, "r:xz") as archive:
        for model in (args.model,) if args.model else MODELS:
            study(args.output, model, archive)


if __name__ == "__main__":
    main()
