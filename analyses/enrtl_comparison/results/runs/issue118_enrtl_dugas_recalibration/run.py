"""Run the #118 Dugas profile and matched NCCC predictions from the repository root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time_ns

import numpy as np

from mea_absorption_column.Thermodynamics.enrtl import EnrtlColumnPhase, wheel_identity
from mea_absorption_column.Thermodynamics.solvent_inputs import SolventInputs
from mea_absorption_column.config.column import ENRTL_PRESETS

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[4]
PRIOR = OUT.with_name("issue115_species_film")
BASE = ROOT / "analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate"
FIT_A = ROOT / "analyses/species_film/results/runs/transport_basis/dugas_slope"
PAS = ROOT / "analyses/species_film/results/runs/issue114_pas_dugas/provenance.json"
MODELS = {"zhang": "enrtl_zhang2011", "local6": "enrtl_local6"}
CASES = tuple(f"{i}C" for i in range(1, 8))
RATES = (.001, .01, .05, .15, 1/3, .45, .55, .65, .8, 1., 1.3, 1.6, 2.,
         3., 4., 5.5, 7.5, 10., 13., 20., 30., 50., 100.)
EXTENSION = (200., 300.)
DEFECTS = ("residual_inf", "omitted_balance_scaled", "charge_scaled", "current_scaled",
           "element_flux_defect_scaled")
LOCAL6 = ("Local6 freezes permittivity, molar volume and ionic charge fractions in activity "
          "derivatives. Its Gibbs–Duhem residual reaches 0.10, which limits interpretation "
          "of VLE loading heat as a Gibbs-derived enthalpy and affects film activity gradients.")

sys.path.insert(0, str(ROOT / "analyses/species_film/scripts"))
from calibrate_dugas import TRAIN, read_lines, slope_profile
from film_cases import FilmCases
from wetted_wall import ATM_PA, INPUT, dugas_group, settings


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return json.load(stream)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def identity(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def bulk_domain(cases, first):
    temperature = first["T_C"] + 273.15
    pressure = ATM_PA + first["pressure_psig"] * 6894.757293168
    liquid = cases.phase.liquid
    feed = (first["loading"], 1., 1 / (first["mea_molal"] * liquid.molar_masses[2]))
    state = liquid.evaluator.solve(temperature, liquid._wheel_feed(feed))
    bulk = cases.phase.bulk(temperature, pressure, feed)
    return {"in_validated_domain": state.in_validated_domain, "equilibrium_residual": state.residual,
            "activity_equilibrium_defect": float(np.max(abs(cases.phase.stoichiometry @
                                                           bulk.log_activities - bulk.log_constants))),
            "transfer_henry_pa_m3_mol": bulk.fugacity_pa / bulk.concentrations[0]}


def group_worker(model, group, label, rates):
    solvent = SolventInputs(BASE / "inputs/thermodynamics.json", BASE / "inputs/3C.transport.json")
    liquid = EnrtlColumnPhase(ENRTL_PRESETS[MODELS[model]], solvent, solvent.paths["calorics"])
    cases = FilmCases(phase=liquid.film_phase)
    rows = settings()[6*group:6*(group+1)]
    directory = OUT / "dugas" / model
    stats = bulk_domain(cases, rows[0])
    raw = directory / f"{label}_{group}.jsonl"
    with raw.open("a") as results, raw.with_stem(raw.stem + "_solves").open("a") as log:
        for rate in rates:
            record = dugas_group(cases, rows, 24, log, rate, include_outlets=label != "profile",
                                 gondal_enabled=label != "frozen_no_gondal")
            defects = {k: max(float(np.max(s[k])) for s in record["solves"]) for k in DEFECTS}
            record.update(stats, maximum_defects=defects,
                          all_solves_accepted=record["all_solves_accepted"] and max(defects.values()) <= 1e-6)
            results.write(json.dumps(record, allow_nan=False) + "\n")
            results.flush()


def group_job(model, group, label, rates):
    directory = OUT / "dugas" / model
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{label}_{group}.jsonl"
    existing = {row["multiplier"] for row in read_lines(path)} if path.exists() else set()
    remaining = [str(rate) for rate in rates if rate not in existing]
    if remaining:
        with path.with_suffix(".log").open("a") as log:
            subprocess.run([sys.executable, __file__, "group", model, str(group), label, *remaining],
                           check=True, timeout=360, stdout=log, stderr=subprocess.STDOUT)


def parallel(jobs, worker, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: worker(*job), jobs))


def calibrate(workers):
    assert len(settings()) == 48
    assert identity(INPUT)["sha256"] == read(PAS)["dugas_settings"]["sha256"]
    parallel([(m, g, "profile", RATES) for m in MODELS for g in range(8)], group_job, workers)
    for model in MODELS:
        directory = OUT / "dugas" / model
        profile = slope_profile(directory, directory)
        curves = profile["relative_slope_error_at_profile_samples"]
        misses = [curves[i] for i in TRAIN if curves[i][100.] < 0]
        if (profile["unrestricted_multiplier"] > 70 and misses
                and all(-row[50.] > -row[100.] for row in misses)):
            parallel([(model, g, "profile", EXTENSION) for g in range(8)], group_job, workers)
            profile = slope_profile(directory, directory)
        rate = profile["unrestricted_multiplier"]
        _, high = profile["unrestricted_profile_range"]
        logo_low, logo_high = profile["unrestricted_leave_one_training_group_out_range"]
        # A small positive change in predicted slope alone cannot identify a
        # rate if the objective is flat and a training slope remains unreachable.
        scores = profile["relative_slope_error_at_profile_samples"]
        flat = all(np.isclose(scores[i][high], scores[i][sorted(scores[i])[-2]], atol=1e-6, rtol=0)
                   for i in TRAIN)
        eligible = (not profile["unrestricted_estimate_at_profile_endpoint"]
                    and not any(profile["unrestricted_leave_one_training_group_out_at_profile_endpoint"].values())
                    and not (rate > 70 and flat and any(scores[i][high] < 0 for i in TRAIN)))
        parallel([(model, g, label, (rate,)) for label in ("frozen", "frozen_no_gondal") for g in range(8)],
                 group_job, workers)
        frozen = [read_lines(directory / f"frozen_{g}.jsonl")[-1] for g in range(8)]
        eligible &= all(frozen[g]["all_solves_accepted"] for g in TRAIN)
        eligible &= all(g["in_validated_domain"] and g["activity_equilibrium_defect"] <= 1e-11
                        for g in frozen)
        profile.update(stage_2_eligible=bool(eligible), upper_profile_flat=bool(flat),
                       local6_limitation=LOCAL6)
        write(directory / "profile.json", profile)
        print(model, rate, (logo_low, logo_high), "Stage 2 eligible", eligible, flush=True)


def nodes_for(case):
    return 65 if case in ("6C", "7C") else 33


def seed_for(case, model, nodes):
    suffix = "_continuation" if (case, model) == ("1C", "local6") else ""
    return PRIOR / "attempts" / f"{case}_{model}_{nodes}_seed{suffix}/attempt.json"


def usable_seed(seed, source):
    if source.get("dependencies", {}).get("assets"):
        return seed
    # The #115 endpoint recovery retained the original attempt by SHA-256
    # but omitted its dependency block. Restore that block from the exact
    # checkpoint and let the normal column admission verify all identities.
    originals = list((PRIOR / "previous_attempts").glob(f"{seed.parent.name}_*/attempt.json"))
    original, = [p for p in originals if identity(p)["sha256"] == source.get("recovered_sha256")]
    checkpoint = read(original)["failure"]["last_checkpoint"]
    assert checkpoint["result"] == source["result"]
    assert checkpoint["resolved_inputs"] == source["resolved_inputs"]
    path = OUT / "seeds" / f"{seed.parent.name}.json"
    path.parent.mkdir(exist_ok=True)
    restored = {**source, "dependencies": {"assets": checkpoint["assets"],
                                         "capabilities": checkpoint["capabilities"]},
                "metadata_restored_from": identity(original), "accepted_endpoint": identity(seed)}
    if not path.exists():
        temporary = path.with_suffix(f".{time_ns()}.tmp")
        write(temporary, restored)
        temporary.replace(path)
    assert read(path) == restored
    return path


def column_job(case, model, nodes, cells, gondal, rate):
    request = read(BASE / case / f"{case}-{nodes_for(case)}-1-seed-1.json")["request"]
    seed = seed_for(case, model, nodes)
    source = read(seed)
    if not (source["physical_acceptance"] == source["numerical_acceptance"] == "accepted"
            and source["enrtl_wheel_sha256"] == wheel_identity()):
        raise ValueError(f"Inadmissible #115 seed: {seed}")
    transport = PRIOR / "inputs" / f"{case}.transport.json"
    if (case, model) == ("6C", "zhang"):
        transport = transport.with_name("6C.zhang.transport.json")
        request["case"]["physical_input_file"] = str(transport.with_name("6C.zhang.case.json").relative_to(ROOT))
    request["dependencies"]["transport_input"] = str(transport)
    request["dependencies"]["thermodynamics_input"] = str(ROOT / request["dependencies"]["thermodynamics_input"])
    admitted_seed = usable_seed(seed, source)
    request["initialization"] = {"values": {"retained_profile": str(admitted_seed.relative_to(ROOT))}}
    request["model"] = {"thermo_model": MODELS[model], "film_model": "species_film"}
    request["numerics"]["solver_settings"].update(nodes=nodes, liquid_density_source="correlation",
                                                  film_cells=cells, film_rate_multiplier=rate,
                                                  film_gondal_enabled=gondal)
    directory = OUT / "attempts" / f"{case}_{model}_{nodes}_{cells}_rate{rate}_gondal{int(gondal)}"
    attempt = directory / "attempt.json"
    archive = attempt.with_suffix(".json.gz")
    for path in (archive, attempt):
        if path.exists():
            result = read(path)
            if (directory / "ipopt.opt").exists():
                previous = OUT / "previous_attempts" / f"{directory.name}_ma57_option_file_probe"
                previous.parent.mkdir(exist_ok=True)
                directory.rename(previous)
                break
            if result.get("study_linear_solver") != "ma57" and result["physical_acceptance"] == "accepted":
                previous = OUT / "previous_attempts" / f"{directory.name}_mumps"
                previous.parent.mkdir(exist_ok=True)
                directory.rename(previous)
                break
            if (admitted_seed == seed or (result.get("failure") or {}).get("message")
                    != "Species film seed thermodynamic assets are missing or differ"):
                return result["physical_acceptance"] == "accepted"
            previous = OUT / "previous_attempts" / f"{directory.name}_seed_metadata_refusal"
            previous.parent.mkdir(exist_ok=True)
            directory.rename(previous)
            break
    request["execution"].update(output_dir=str(directory.relative_to(ROOT)), process_isolation=True,
                                wall_limit_s=900 if nodes >= 65 else 600)
    with TemporaryDirectory() as scratch:
        temporary = Path(scratch)
        write(temporary / "request.json", request)
        with (temporary / "run.log").open("w") as log:
            worker = subprocess.run([sys.executable, __file__, "column-worker", scratch],
                                    stdout=log, stderr=subprocess.STDOUT)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("request.json", "run.log"):
            shutil.move(temporary / name, directory / name)
        worker.check_returncode()
    result = read(attempt)
    stdout = (result.get("transport") or (result.get("failure") or {}).get("transport") or {}).get("stdout") or ""
    result["study_linear_solver"] = "ma57" if "running with linear solver ma57" in stdout.lower() else None
    write(attempt, result)
    with attempt.open("rb") as raw, gzip.open(archive, "wb", compresslevel=5) as target:
        shutil.copyfileobj(raw, target)
    attempt.unlink()
    print(directory.name, result["numerical_acceptance"], result["physical_acceptance"],
          (result.get("failure") or {}).get("message", ""), flush=True)
    if result["physical_acceptance"] == "accepted" and result["study_linear_solver"] != "ma57":
        raise RuntimeError(f"Missing MA57 solver evidence in {archive}")
    return result["physical_acceptance"] == "accepted"


def columns(workers, cases, models, checks):
    jobs = []
    blocked = []
    for model in models:
        profile = read(OUT / "dugas" / model / "profile.json")
        if not profile["stage_2_eligible"]:
            print(model, "blocked by Stage 1 identifiability or verification gate", flush=True)
            blocked.append(model)
            continue
        rate = profile["unrestricted_multiplier"]
        if checks in ("all", "primary"):
            jobs.extend((c, model, nodes_for(c), 96, True, rate) for c in cases)
        if checks in ("all", "sentinel"):
            jobs.extend((c, model, nodes_for(c), 96, False, rate) for c in cases if c in ("3C", "7C"))
        if checks in ("all", "mesh") and "3C" in cases:
            jobs.extend((("3C", model, 65, 96, True, rate), ("3C", model, 33, 192, True, rate)))
        if checks == "gondal-off":
            jobs.extend((c, model, nodes_for(c), 96, False, rate) for c in cases)
    accepted = all(parallel(jobs, column_job, workers))
    return accepted and not blocked


if __name__ == "__main__":
    if any(os.getenv(key) != "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise SystemExit("Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1")
    wheel_identity()
    if sys.argv[1:2] == ["group"]:
        model, group, label, *rates = sys.argv[2:]
        group_worker(model, int(group), label, [float(rate) for rate in rates])
    elif sys.argv[1:2] == ["column-worker"]:
        from mea_absorption_column.column import _run_conserved_preparation
        from mea_absorption_column.config.column import resolve_column_config

        scratch = Path(sys.argv[2])
        config = resolve_column_config(read(scratch / "request.json"))
        _run_conserved_preparation(config, worker_args=(__file__, "isolated-ma57"))
    elif sys.argv[1:2] == ["isolated-ma57"]:
        import casadi as ca
        from mea_absorption_column.benchmark_worker import main

        native_nlpsol = ca.nlpsol

        def study_nlpsol(name, plugin, problem, options):
            if (name, plugin) == ("conservative_column", "ipopt"):
                hsl = str(Path(os.environ["EPCSAFT_HSL_LIBRARY"]).resolve(strict=True))
                options = {**options, "ipopt.linear_solver": "ma57", "ipopt.hsllib": hsl, "ipopt.print_level": 5}
            return native_nlpsol(name, plugin, problem, options)

        # CasADi protects its programmatic options from ipopt.opt overrides.
        # Set only the column linear solver in this study-specific process.
        ca.nlpsol = study_nlpsol
        raise SystemExit(main(sys.argv[2:]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("stage", choices=["dugas", "nccc"])
        parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
        parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
        parser.add_argument("--models", nargs="+", choices=MODELS, default=tuple(MODELS))
        parser.add_argument("--checks", choices=("all", "primary", "sentinel", "mesh", "gondal-off"),
                            default="all")
        args = parser.parse_args()
        if args.stage == "dugas":
            calibrate(args.workers)
        else:
            raise SystemExit(int(not columns(args.workers, args.cases, args.models, args.checks)))
