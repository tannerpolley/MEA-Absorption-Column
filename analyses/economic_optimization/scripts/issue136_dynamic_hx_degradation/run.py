"""Run the serial B31B dynamic exchanger and thermal degradation comparison."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from analyses.economic_optimization.scripts.issue135_flowsheet_synthesis import run as prior
from mea_absorption_column.economics.degradation import TABLE_1_RATE_MULTIPLIER
from mea_absorption_column.economics.heat_exchangers import HXGeometry
from mea_absorption_column.Flowsheet.economic_opt import EconomicProblem, FLASH_BRANCHES

paper, mixed, MODELS, shared = prior.paper, prior.mixed, prior.MODELS, prior.shared
ROOT = paper.ROOT
DRIVER = Path(__file__).resolve()
RUN = ROOT / ".pse-runs/economic_optimization/issue136_dynamic_hx_degradation"
RETAINED_135 = paper.RETAINED.parent / "issue135_flowsheet_synthesis" / "attempts.tar.xz"
CORE = ("standard", "dynamic_u", "degradation", "combined")
MESHES = (17, 33)
GEOMETRY = HXGeometry(
    cross_tube_m2=.24, cross_shell_m2=.42, trim_tube_m2=.26, trim_shell_m2=1.10,
    steam_tube_m2=.30, overhead_tube_m2=.60, condenser_shell_m2=.64,
    tube_id_m=.01905, tube_od_m=.0254, wall_w_m_k=16.,
    tube_fouling_m2_k_w=.00017, shell_fouling_m2_k_w=.00017,
    pitch_ratio=1.33, baffle_crossflow_fraction=.75, leakage_to_crossflow=.10,
    shell_share_of_leakage=.50, bypass_to_crossflow=.07,
    sealing_strips_per_row=.10, rows_crossed=85, rohsenow_csf=.013,
)
OPTIONS = {
    "standard": {},
    "dynamic_u": {"dynamic_hx_u": True, "hx_geometry": GEOMETRY},
    "degradation": {"degradation_model": "temperature_dependent"},
    "combined": {"dynamic_hx_u": True, "hx_geometry": GEOMETRY, "degradation_model": "temperature_dependent"},
}
SENSITIVITIES = {
    "residence_2min": {"kettle_residence_min": 2.},
    "residence_10min": {"kettle_residence_min": 10.},
    "oxidative_0p3": {"oxidative_mea_kg_t": .3},
    "oxidative_1p5": {"oxidative_mea_kg_t": 1.5},
    "table1_4p3pct": {"degradation_rate_multiplier": TABLE_1_RATE_MULTIPLIER},
}


def source_stamp():
    return shared.source_stamp(DRIVER)


def worker(request_path, result_path):
    shared.worker(request_path, result_path, driver=DRIVER)


read_attempt = prior.read_attempt


def attempt(output, model, name, spec, seed):
    path = output / model / name / spec.flash_branch
    if path.exists():
        request = paper.read_json(path / "request.json")
        if (request["source"] != source_stamp() or request["specification"] != paper._json_value(asdict(spec))
                or request["seed"] != paper._json_value(shared.seed_for(seed))):
            raise ValueError(f"Incompatible retained attempt at {path}")
        result = read_attempt(path, request=request)
        if result.get("status") == "Uncollected_Worker_Result":
            paper.atomic_json(path / "attempt.json", result)
        return result
    return shared.attempt(output, model, name, spec, seed, driver=DRIVER)


def independently_admitted(result):
    return result.get("status") != "Uncollected_Worker_Result" and prior.independently_admitted(result)


def branch_starts(output, model, name):
    """Choose matching branch continuation states from collected packets only."""
    starts = {}
    for branch in FLASH_BRANCHES:
        candidates = [read_attempt(path.parent) for label in (name, f"{name}_independent")
                      if (path := output / model / label / branch / "attempt.json").is_file()]
        eligible = [r for r in candidates if independently_admitted(r)]
        if eligible:
            starts[branch] = min(eligible, key=lambda r: r["objective"])
    return starts


def archived_starts(archive, model, case):
    seeds = {}
    for branch in FLASH_BRANCHES:
        with archive.extractfile(f"{model}/{case}/{branch}/attempt.json") as file:
            seed = json.load(file)
        if seed.get("returncode") == 0 and independently_admitted(seed):
            seeds[branch] = seed
    return seeds


def optimize(output, model, selected, name, spec, seed, independent=None, *, aligned=None):
    aligned = aligned or {}
    results = []
    for label, start, branch_seeds in ((name, seed, aligned), (f"{name}_independent", independent, {})):
        if start is None:
            continue
        for branch in (start["flash_branch"], *(b for b in FLASH_BRANCHES if b != start["flash_branch"])):
            warm = branch_seeds.get(branch, start)
            problem = replace(spec, design=prior.design_point(warm), flash_branch=branch)
            results.append(attempt(output, model, label, problem, warm))
    return shared.previous.select_and_record(output, model, selected, name, results)


def fixed_design(output, model, selected, name, spec, seed):
    problem = replace(spec, mode="fixed_design", design=prior.design_point(seed))
    branches = FLASH_BRANCHES if seed.get("flash_boundary_one_sided_kkt") else (seed["flash_branch"],)
    results = [attempt(output, model, name, replace(problem, flash_branch=branch), seed) for branch in branches]
    return shared.previous.select_and_record(output, model, selected, name, results)


def identity(model):
    record = mixed.provenance(model)
    record.update(source_stamp())
    sources = (
        DRIVER, DRIVER.with_name("summarize.py"), Path(prior.__file__),
        Path(shared.__file__), Path(shared.previous.__file__),
        *(ROOT / "src/mea_absorption_column" / p for p in (
            "Flowsheet/closed_loop.py", "Flowsheet/stripper.py", "Flowsheet/economic_opt.py",
            "economics/accounts.py", "economics/degradation.py", "economics/heat_exchangers.py",
            "economics/mea_costing.py", "Thermodynamics/casadi_reactive.py",
        )),
    )
    record["source_sha256"].update({str(path.relative_to(ROOT)): paper._sha(path) for path in sources})
    record["issue135_seed_archive_sha256"] = paper._sha(RETAINED_135)
    return record


def study(output, model, archive):
    selected = {"paired_certificates": {}}
    paper.atomic_json(output / model / "identity.json", identity(model))
    historical = shared.previous.historic(model if model in paper.MODELS else "PAS_prime", "preflight")
    archive_17 = prior.archive_seed(archive, model, "standard_17")
    archive_33 = prior.archive_seed(archive, model, "standard_33")
    standard = {}
    for mesh, seed in ((17, archive_17), (33, archive_33)):
        spec = EconomicProblem("stage3_full_7dof", nodes=(mesh, mesh))
        case = f"standard_{mesh}"
        standard[mesh] = optimize(output, model, selected, case, spec, seed, historical,
                                  aligned=archived_starts(archive, model, case))
    if standard[33] is not None:
        for mode in CORE[1:]:
            spec = EconomicProblem("fixed_design", nodes=(33, 33), **OPTIONS[mode])
            fixed_design(output, model, selected, f"{mode}_fixed_33", spec, standard[33])
    fine = {}
    for mode in CORE[1:]:
        coarse_case = f"{mode}_17"
        spec = EconomicProblem("stage3_full_7dof", **OPTIONS[mode])
        coarse = optimize(output, model, selected, coarse_case, spec, standard[17] or archive_17, historical,
                          aligned=branch_starts(output, model, "standard_17"))
        fine[mode] = optimize(
            output, model, selected, f"{mode}_33", replace(spec, nodes=(33, 33)),
            coarse or archive_17, standard[33] or archive_33, aligned=branch_starts(output, model, coarse_case),
        )
    combined = fine["combined"]
    if combined is None:
        return
    for name, settings in SENSITIVITIES.items():
        spec = EconomicProblem("fixed_design", nodes=(33, 33), **OPTIONS["combined"], **settings)
        fixed_design(output, model, selected, f"{name}_fixed_33", spec, combined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=2, type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--output", type=Path, default=RUN / "campaign")
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    if any(os.environ.get(name) != "1" for name in mixed.THREADS) or not os.getenv("EPCSAFT_HSL_LIBRARY"):
        parser.error("Set all BLAS thread counts to 1 and declare EPCSAFT_HSL_LIBRARY for MA57")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        parser.error("Commit the exact campaign and solver sources before running")
    with tarfile.open(RETAINED_135, "r:xz") as archive:
        for model in (args.model,) if args.model else MODELS:
            study(args.output, model, archive)


if __name__ == "__main__":
    main()
