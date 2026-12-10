"""Issue #131 replay against the pinned base in a separate checkout."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, fields
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import casadi as ca
import numpy as np

from benchmark import THREADS, read, write
from mea_absorption_column import column
from mea_absorption_column.benchmark_worker import _json_clean
from mea_absorption_column.config.column import resolve_column_config, verify_engine
from mea_absorption_column.Flowsheet.economic_opt import EconomicNLP, EconomicProblem
from mea_absorption_column.Flowsheet.units import COMMERCIAL_ENERGY_SCALE
from mea_absorption_column.Thermodynamics.casadi_reactive import EnginePhase
from mea_absorption_column.Thermodynamics.thermo_models import ensure_epcsaft_importable
from quick_wins import assembled_constraints
from worker import TimedSolver

BASE = "bec1ca88f7af87866e7a500a88a73a6af1ddc12f"
PAPER = Path("analyses/economic_optimization/results/runs/paper2_b31b_cost_opt")
P0 = Path("analyses/species_film/results/runs/issue120_pas_prime_absorber/inputs/P0")
FIT_A_REPLAY = Path("analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/3C")
TIMED = ("3C", "17-enhancement", "33-mixed")
SWEEP = ("17-finite", "17-mixed", "33-enhancement", "33-finite", "3C-finite-heat", "3C-species-heat")
DEADLINE = 300
DUTIES = ("reboiler_duty_w", "condenser_duty_w", "trim_duty_w", "hx_duty_w")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def finite_array(value):
    array = np.asarray(value, dtype="<f8")
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite fixed-iterate graph output")
    return array


def retained_seed(path):
    """Restore the admitted seed envelope using its retained metadata and exact arrays."""
    record = read(FIT_A_REPLAY / "3C-33-1-seed-1.json")
    numerical = FIT_A_REPLAY / record["numerical_record"]
    with gzip.open(numerical, "rb") as stream:
        assert sha(stream.read()) == record["numerical_record_sha256"]
    data = read(numerical)
    measurement, config = record["measurement"], record["resolved_config"]
    source = record["source_identity"]
    previous = Path(source["repository_root"])
    deps = config["dependencies"]
    archived_paths = dict.fromkeys([deps["dataset"], deps["thermal_reference"], *deps["references"]])
    paths = [Path(name).relative_to(previous) for name in archived_paths]
    # Anchor the directory digest and reference files to the seed's clean source tree.
    assert not source["dirty_paths"]
    subprocess.run(["git", "diff", "--quiet", source["commit"], "--", *map(str, paths)], check=True)
    assets = dict(zip(archived_paths, column._asset_digests(paths).values(), strict=True))
    write(path, {
        "attempt_id": record["attempt_id"], "config": config, "source_identity": source,
        "config_sha256": measurement["config_sha256"], "dependencies": {"assets": assets},
        "engine": measurement["engine"], "execution": measurement["execution"],
        **{key: measurement[key] for key in ("numerical_acceptance", "physical_acceptance")},
        **{key: data[key] for key in ("native_profile", "resolved_inputs", "scaling", "physical_certification")},
    })
    return record["numerical_record_sha256"]


def basis(workload, directory):
    request = read(FIT_A_REPLAY / "3C-33-1-species-1.json")["request"]
    if workload.startswith("3C"):
        if workload == "3C-finite-heat":
            # The ordinary initializer admits the changed heat equation on the same fit-A input basis.
            request = read(FIT_A_REPLAY / "3C-33-1-seed-1.json")["request"]
        if workload.endswith("-heat"):
            request["numerics"]["solver_settings"]["liquid_heat_resistance"] = 1.
        seed_hash = None
        if request["initialization"]["values"].get("retained_profile"):
            seed_path = directory / "retained_seed.json"
            seed_hash = retained_seed(seed_path)
            request["initialization"]["values"]["retained_profile"] = str(seed_path)
        request["execution"].update(wall_limit_s=DEADLINE, output_dir=str(directory / "column"))
        return resolve_column_config(request), {"seed_sha256": seed_hash}
    nodes, closure = workload.split("-")
    nodes = int(nodes)
    retained = (PAPER / "diagnosis/film_closed_33_relaxed.json" if closure == "mixed"
                else PAPER / "attempts/P0_preflight.json")
    seed = read(retained)
    if closure == "mixed":
        params = {f.name: seed["problem"][f.name] for f in fields(EconomicProblem)
                  if f.name not in ("basis", "boundary")}
        assert seed["problem"]["basis"] == vars(EconomicProblem("preflight").basis)
        assert seed["problem"]["boundary"] == vars(EconomicProblem("preflight").boundary)
        params["design"] = tuple(params["design"])
        problem = EconomicProblem(**{**params, "nodes": (nodes, nodes)})
    else:
        problem = EconomicProblem(
            "preflight", nodes=(nodes, nodes),
            absorber_film="finite_rate_film" if closure == "finite" else "enhancement_reference",
        )
        seed = next(result for result in seed["attempts"] if result["accepted"] and result["flash_branch"] == "flashing")
    transport_path = Path(request["case"]["physical_input_file"])
    transport = read(transport_path)["physical_inputs"]
    nlp = EconomicNLP(P0, transport, problem, seed=seed, wall_limit_s=DEADLINE)
    engine_request = read(FIT_A_REPLAY / "3C-33-1-seed-1.json")["request"]
    engine = verify_engine(resolve_column_config(engine_request).engine)
    return nlp, {"engine": engine, "seed": str(retained), "seed_sha256": sha(retained.read_bytes()),
                 "transport_sha256": sha(transport_path.read_bytes()), "problem": asdict(problem),
                 "dataset_sha256": {p.name: sha(p.read_bytes()) for p in sorted(P0.glob("*.json"))}}


def observe_native(stack):
    epcsaft = ensure_epcsaft_importable()
    count, elapsed, linear_solvers = Counter(), defaultdict(float), set()

    def instrument(owner, name, get_label):
        original = getattr(owner, name)

        def call(*args, **kwargs):
            label = get_label(args, kwargs)
            count[label] += 1
            start = perf_counter()
            try:
                value = original(*args, **kwargs)
                if name == "solve_equilibrium":
                    linear_solvers.add(value.linear_solver)
                return value
            finally:
                elapsed[label] += perf_counter() - start

        stack.enter_context(patch.object(owner, name, call))

    def bulk_label(observables):
        return ("enthalpy" if any(obs.kind.name == "PhaseProperty" for obs in observables)
                else "state")

    eq = epcsaft.equilibrium
    instrument(eq, "solve_equilibrium", lambda a, k: "equilibrium_solves")
    instrument(eq, "solved_state_actions", lambda a, k: "bulk_scalar")
    instrument(eq, "solved_state_first_actions", lambda a, k: f"bulk_{bulk_label(a[2])}_first_width_{len(a[3])}")
    instrument(EnginePhase, "actions", lambda a, k: f"bulk_{bulk_label(a[2])}_order_{len(a[3]) if len(a) > 3 else 0}")
    for name in ("pressure_actions", "pressure_first_actions"):
        instrument(epcsaft.Mixture, name, lambda a, k, name=name: f"{name}_{len(k['directions'])}")
    return count, elapsed, linear_solvers


def kkt(jac, candidate, kwargs):
    """Scaled KKT audit for the NCCC zero-objective equality NLP."""
    x, p = candidate["x"], ca.DM.zeros(0)
    _, j = jac(x, p)
    dual = np.asarray(candidate["lam_x"]).ravel()
    x = np.asarray(x).ravel()
    low, high = kwargs["lbx"], kwargs["ubx"]
    finite_l, finite_u = np.isfinite(low), np.isfinite(high)
    products = np.r_[np.minimum(dual[finite_l], 0.) * (low[finite_l] - x[finite_l]),
                     np.maximum(dual[finite_u], 0.) * (x[finite_u] - high[finite_u])]
    return {
        "stationarity": float(np.max(np.abs(j.sparse().T @ np.asarray(candidate["lam_g"]).ravel() + dual))),
        "complementarity": float(np.max(np.r_[0., np.abs(products)])),
        "dual_sign": float(np.max(np.r_[0., -dual[~finite_l], dual[~finite_u]])),
    }


class ReplayComplete(Exception):
    pass


def run_case(workload, directory, replay=None):
    from contextlib import ExitStack

    mode = "solve" if replay is None else "replay"
    start = perf_counter()
    records, checkpoint = [], {}
    nccc = workload.startswith("3C")
    nlp = None
    original = ca.nlpsol
    with ExitStack() as stack:
        count, elapsed, linear_solvers = observe_native(stack)

        def nlpsol(name, plugin, expressions, options):
            primary = name == ("conservative_column" if nccc else "mea_flowsheet")
            if mode == "replay" and primary:
                x = expressions["x"]
                g, jac = assembled_constraints(expressions, options)
                if nlp is None:
                    n, nodes = checkpoint["initial_profile"].shape
                    observable = ca.Function("replay_observables", [x], [1. - x[(nodes - 1)*n + 2] / x[2]])
                else:
                    absorber = next(block for block in nlp.system.blocks if block[0] == "absorber")
                    mobile = ca.reshape(absorber[1], 12, nlp.problem.nodes[0]) * ca.DM(absorber[3])
                    observable = ca.Function("replay_observables", [x], [
                        1. - mobile[2, -1] / nlp.loop.gas[0],
                        *(nlp.observables[d] / COMMERCIAL_ENERGY_SCALE for d in DUTIES),
                    ])

                def evaluate(**kw):
                    points = {sha(finite_array(kw["x0"]).ravel().tobytes()): kw["x0"]}
                    for path in replay:
                        data = np.load(path)
                        point = data["solution"]
                        points[sha(finite_array(point).ravel().tobytes())] = point
                    for label, point in points.items():
                        before = count.copy()
                        tick = perf_counter()
                        residual = g(point)
                        after_g = count.copy()
                        residual_jac, derivative = jac(point, ca.DM.zeros(0))
                        after_jac = count.copy()
                        wall = perf_counter() - tick
                        observed = observable(point)
                        arrays = {"residual": finite_array(residual), "residual_jac": finite_array(residual_jac),
                                  "jacobian": finite_array(derivative.nonzeros()),
                                  "jacobian_row": np.asarray(derivative.row(), dtype="<i8"),
                                  "jacobian_col": np.asarray(derivative.colind(), dtype="<i8"),
                                  "jacobian_shape": np.asarray(derivative.shape, dtype="<i8"),
                                  "observables": finite_array([float(v) for v in
                                                               (observed if isinstance(observed, tuple) else (observed,))])}
                        np.savez_compressed(directory / f"{label}.npz", **arrays)
                        records.append({"iterate": label, "sha256": {k: sha(v.tobytes()) for k, v in arrays.items()},
                                        "wall_s": wall, "residual_dispatch": dict(after_g - before),
                                        "jac_g_dispatch": dict(after_jac - after_g)})
                    raise ReplayComplete

                return evaluate
            if nccc and primary:
                options = {**options, "ipopt.max_wall_time": float(DEADLINE)}
            solver = original(name, plugin, expressions, options)

            def observe(kwargs, candidate, measurement):
                record = {"name": name, **measurement}
                records.append(record)
                if candidate is None:
                    return
                stats = solver.stats()
                record.update(status=stats["return_status"], iterations=stats.get("iter_count"))
                if primary:
                    np.savez_compressed(directory / "iterate.npz", initial=np.asarray(kwargs["x0"]).ravel(),
                                        solution=np.asarray(candidate["x"]).ravel())
                    if nccc:
                        record["kkt"] = kkt(options["jac_g"], candidate, kwargs)

            return TimedSolver(solver, count.copy, observe)

        stack.enter_context(patch.object(ca, "nlpsol", nlpsol))
        built, identity = basis(workload, directory)
        if nccc:
            identity["config"] = built.as_dict()
        else:
            nlp = built
        result = None
        try:
            if nccc:
                attempt = column._run_conserved_column_in_process(built, checkpoint)
                result = {"result": attempt["result"], "physical_certification": attempt["physical_certification"],
                          "engine": attempt["engine"], "scaling": attempt["scaling"]}
            else:
                result = nlp.solve()
        except ReplayComplete:
            pass
        if nccc:
            identity["engine"] = checkpoint["engine"]
    if result is not None:
        with gzip.open(directory / "result.json.gz", "wt") as stream:
            json.dump(_json_clean(result), stream, allow_nan=False)
    source = column._source_identity()
    identity["source"] = {k: source[k] for k in ("commit", "source_tree_sha256") if k in source}
    report = {"mode": mode, "workload": workload, "basis": identity, "wall_s": perf_counter() - start,
              "calls": dict(count), "call_wall_s": dict(elapsed), "engine_linear_solvers": sorted(linear_solvers),
              "solver": records}
    if result is not None:
        if nccc:
            certificate = result["physical_certification"]
            numerical = result["result"]
            audit = next((record.get("kkt") for record in records if record["name"] == "conservative_column"), None)
            report.update(status=numerical["status"], scaled_residual_inf=numerical["scaled_residual_inf"],
                          capture_fraction=certificate.get("capture", {}).get("percent", float("nan")) / 100.,
                          accepted=bool(numerical["accepted"] and certificate["accepted"] and audit
                                        and max(audit.values()) <= 1e-6))
        else:
            report.update(status=result["status"], scaled_residual_inf=result["scaled_residual_inf"],
                          capture_fraction=result.get("capture_fraction"), accepted=result["accepted"],
                          duties={key: result.get("observables", {}).get(key) for key in DUTIES})
    write(directory / "measurement.json", _json_clean(report))


def launch(root, workload, directory, replay=None):
    directory.mkdir(exist_ok=False, parents=True)
    command = ["timeout", str(DEADLINE), "uv", "run", "--frozen", "python", str(Path(__file__).resolve()),
               "case", workload, str(directory)]
    if replay is not None:
        command.extend(["--replay", *map(str, replay)])
    load = os.getloadavg()
    started = perf_counter()
    with (directory / "run.log").open("w") as log:
        run = subprocess.run(command, cwd=root, env={**os.environ, **THREADS}, stdout=log, stderr=subprocess.STDOUT)
    wall = perf_counter() - started
    write(directory / "process.json", {"status": run.returncode, "end_to_end_s": wall, "load_average": load})
    path = directory / "measurement.json"
    value = read(path) if path.exists() else {}
    print(directory.name, workload, run.returncode, round(wall, 2), value.get("status"), value.get("accepted"), flush=True)
    return run.returncode == 0 and (bool(value.get("solver")) if replay is not None else
                                   value.get("accepted") and value["status"] == "Solve_Succeeded")


def campaign(base, directory, only, pairs):
    candidate = Path.cwd()
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base, text=True).strip() == BASE
    roots = {"A": base, "B": candidate}
    for workload in only:
        folder = directory / workload
        starts = []
        if workload in TIMED:
            qualified = [launch(root, workload, folder / f"warm-{side}") for side, root in roots.items()]
            if not all(qualified):
                continue
            for repeat in range(1, pairs + 1):
                valid = []
                for side, root in roots.items():
                    attempt = folder / f"{repeat:02d}-{side}"
                    valid.append(launch(root, workload, attempt))
                    if (path := attempt / "iterate.npz").exists():
                        starts.append(path)
                if not all(valid):
                    break
        unique = {}
        for path in starts:
            with np.load(path) as data:
                unique.setdefault(sha(data["solution"].tobytes()), path)
        for side, root in roots.items():
            launch(root, workload, folder / f"replay-{side}", list(unique.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    one = sub.add_parser("case")
    one.add_argument("workload", choices=(*TIMED, *SWEEP))
    one.add_argument("directory", type=Path)
    one.add_argument("--replay", nargs="*", type=Path)
    all_ = sub.add_parser("campaign")
    all_.add_argument("base", type=Path)
    all_.add_argument("directory", type=Path)
    all_.add_argument("--only", nargs="+", choices=(*TIMED, *SWEEP), default=(*TIMED, *SWEEP))
    all_.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.mode == "case":
        run_case(args.workload, directory, args.replay)
    else:
        campaign(args.base.resolve(), directory, args.only, args.pairs)


if __name__ == "__main__":
    main()
