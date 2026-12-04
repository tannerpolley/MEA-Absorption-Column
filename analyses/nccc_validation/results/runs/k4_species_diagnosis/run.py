"""Bounded K4 species-film starts on the original collocation equations."""

import argparse
import gzip
import importlib
import json
import os
import shutil
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import casadi as ca
import numpy as np

from mea_absorption_column.benchmark_worker import main as run_worker
from mea_absorption_column.config.column import resolve_column_config

COLUMN = importlib.import_module("mea_absorption_column.column")
HERE = Path(__file__).parent
PRIOR = HERE.parent / "issue117_wider_nccc" / "attempts" / "K4"


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as data:
            return json.load(data)
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(COLUMN._safe(value), indent=2) + "\n")


def save_snapshot(path, x, g):
    pending = path.with_suffix(".pending.npz")
    np.savez_compressed(pending, x=x, g=g)
    pending.replace(path)


def project_seed(assembly, directory, lower, upper, *, polish=False):
    diagnostics = assembly["diagnostics"]
    initial = diagnostics.species_seed.copy()
    scaling = assembly["film_reference"]["scaling"]
    reduced_alg = np.asarray(scaling["algebraic_scale"])
    scale_alg = np.r_[reduced_alg[0], 1., reduced_alg[2:],
                      np.ones(initial.shape[0] - 7 - len(reduced_alg))]
    scale_state = np.r_[scaling["state_scale"][7:11], np.ones(initial.shape[0] - 11)]
    unknown = ca.MX.sym("algebraic_state", len(scale_state))
    context = ca.MX.sym("height_and_bulk_state", 8)
    state = ca.vertcat(context[1:], unknown * ca.DM(scale_state))
    equations = assembly["node"](context[0], state)[2] / ca.DM(scale_alg)
    residual = ca.Function("fixed_bulk_residual", [unknown, context], [equations])
    if polish:
        jacobian = ca.Function("fixed_bulk_jacobian", [unknown, context],
                               [ca.jacobian(equations, unknown)])
    else:
        root = ca.rootfinder("fixed_bulk_root", "newton", residual,
                             {"abstol": 1e-8, "max_iter": 25, "line_search": True,
                              "error_on_fail": False})
    with (directory / "projection.jsonl").open("w", buffering=1) as log:
        for index, z in enumerate(assembly["node_coordinates"]):
            started = perf_counter()
            bulk = np.r_[z, initial[:7, index]]
            old = initial[7:, index] / scale_state
            before = np.asarray(residual(old, bulk)).ravel()
            if polish:
                if np.max(np.abs(before)) <= 9e-8:
                    continue
                def evaluate(point):
                    return np.asarray(residual(point, bulk)).ravel()

                candidate, status = polish_node(old, before, evaluate, np.asarray(jacobian(old, bulk)))
                candidate *= scale_state
            else:
                candidate = np.asarray(root(old, bulk)).ravel() * scale_state
                status = root.stats()
            after = np.asarray(residual(candidate / scale_state, bulk)).ravel()
            old_norm, new_norm = np.max(np.abs(before)), np.max(np.abs(after))
            adopted = (np.isfinite(candidate).all() and np.isfinite(after).all()
                       and np.all(candidate[:4] >= lower[7:11])
                       and np.all(candidate[:4] <= upper[7:11]) and new_norm < old_norm)
            record = {"node": index, "height_m": assembly["coordinate"][index],
                      "before_inf": old_norm, "after_inf": new_norm,
                      "before_peak_row": int(np.argmax(np.abs(before))),
                      "after_peak_row": int(np.argmax(np.abs(after))),
                      "before_co2_continuity": before[1], "after_co2_continuity": after[1],
                      "adopted": bool(adopted), "status": status.get("return_status"),
                      "iterations": status.get("iter_count"), "seconds": perf_counter() - started}
            if polish:
                record["trial_residuals"] = status["trials"]
            print(json.dumps(COLUMN._safe(record)), file=log)
            if adopted:
                initial[7:, index] = candidate
    diagnostics.species_seed = initial


def polish_node(point, value, evaluate, jacobian):
    """Sample damped corrections where actual film residuals differ from Newton predictions."""
    from scipy.linalg import lu_factor, lu_solve

    row = np.max(np.abs(jacobian), axis=1)
    row_scaled = jacobian / row[:, None]
    col = np.max(np.abs(row_scaled), axis=0)
    factor = lu_factor(row_scaled / col)
    current = point.copy()
    trials = []
    for cycle in range(8):
        old_error = np.max(np.abs(value))
        direction = lu_solve(factor, -value / row) / col
        trial_values = [(current + factor * direction, factor)
                        for factor in np.linspace(0.1, 1.6, 16)]
        candidates = [(trial, evaluate(trial), factor) for trial, factor in trial_values]
        best, evaluated, factor_used = min(candidates, key=lambda pair: np.max(np.abs(pair[1])))
        error = float(np.max(np.abs(evaluated)))
        trials.append({"cycle": cycle, "factor": factor_used, "inf": error,
                       "sample_inf": [float(np.max(np.abs(row[1]))) for row in candidates]})
        if error >= old_error:
            break
        current, value = best, evaluated
        if error <= 9e-8:
            break
    return current, {"return_status": "sampled_scaled_residual", "iter_count": len(trials), "trials": trials}


def transfer_seed(assembly, old_grid, old):
    """Interpolate each bed independently across its two cooler-side states."""
    old_grid = np.asarray(old_grid)
    old = np.asarray(old)
    new_grid = assembly["coordinate"]
    new = assembly["diagnostics"].species_seed.copy()
    old_beds = np.split(np.arange(len(old_grid)), np.flatnonzero(np.diff(old_grid) == 0) + 1)
    new_beds = np.split(np.arange(len(new_grid)), np.flatnonzero(np.diff(new_grid) == 0) + 1)
    assert old.shape[0] == new.shape[0]
    for a, b in zip(old_beds, new_beds, strict=True):
        np.testing.assert_array_equal(old_grid[a[[0, -1]]], new_grid[b[[0, -1]]])
        for row in range(new.shape[0]):
            new[row, b] = np.interp(new_grid[b], old_grid[a], old[row, a])
    assembly["diagnostics"].species_seed = new


class Iterates(ca.Callback):
    def __init__(self, problem, directory):
        ca.Callback.__init__(self)
        self.x = problem["x"].numel()
        self.g = problem["g"].numel()
        self.directory = directory
        self.index = 0
        self.best = np.inf
        self.last = None
        self.started = perf_counter()
        self.log = (directory / "iterations.jsonl").open("w", buffering=1)
        self.construct("k4_iterations")

    def get_n_in(self):
        return ca.nlpsol_n_out()

    def get_n_out(self):
        return 1

    def get_name_in(self, i):
        return ca.nlpsol_out(i)

    def get_sparsity_in(self, i):
        name = self.get_name_in(i)
        size = {"x": self.x, "lam_x": self.x, "g": self.g, "lam_g": self.g,
                "f": 1}.get(name, 0)
        return ca.Sparsity.dense(size, 1)

    def eval(self, values):
        x = np.asarray(values[0]).ravel()
        g = np.asarray(values[2]).ravel()
        error = float(np.max(np.abs(g)))
        change = None if self.last is None else float(np.max(np.abs(x - self.last)))
        print(json.dumps({"iteration": self.index, "seconds": perf_counter() - self.started,
                          "g_inf": error, "g_row": int(np.argmax(np.abs(g))),
                          "step_inf": change}), file=self.log)
        save_snapshot(self.directory / "last_iterate.npz", x, g)
        if error < self.best:
            self.best = error
            save_snapshot(self.directory / "best_iterate.npz", x, g)
        self.last = x
        self.index += 1
        return [0]


def worker(input_path):
    config = read(Path(input_path))["config"]
    directory = Path(config["execution"]["output_dir"]).parent
    study = read(directory / "study.json")
    prepare_original = COLUMN._prepare_conserved_column_in_process
    nlpsol_original = ca.nlpsol
    callbacks = []

    def prepare(config):
        prepared = prepare_original(config)
        assembly = prepared["assembly"]
        lower, upper = COLUMN._conserved_state_bounds(COLUMN._conserved_execution_policy(config))
        if study.get("from_attempt"):
            folder = HERE / "attempts" / study["from_attempt"] / "result"
            path = folder / "attempt.json"
            source = read(path if path.exists() else path.with_suffix(".json.gz"))
            assert source["physical_acceptance"] == source["numerical_acceptance"] == "accepted"
            profile = source["native_profile"]
            transfer_seed(assembly, profile["grid"], profile["state_matrix"])
        if study.get("from_iterate"):
            origin = HERE / "attempts" / study["from_iterate"]
            nodes = read(origin / "study.json")["nodes"]
            reduced = read(PRIOR / f"reduced_{nodes}/result/attempt.json.gz")
            old_grid = reduced["native_profile"]["grid"]
            with np.load(directory / "transferred_iterate.npz") as snapshot:
                flat = snapshot["x"]
            old_scaled = flat.reshape((-1, len(old_grid)), order="F")
            scale = np.r_[reduced["scaling"]["state_scale"][:11],
                          np.ones(old_scaled.shape[0] - 11)]
            transfer_seed(assembly, old_grid, old_scaled * scale[:, None])
        if study["project"]:
            project_seed(assembly, directory, lower, upper, polish=study.get("polish", False))
        return prepared

    def nlpsol(name, plugin, problem, options):
        if name != "conservative_column":
            return nlpsol_original(name, plugin, problem, options)
        callback = Iterates(problem, directory)
        callbacks.append(callback)
        options = {**options, "iteration_callback": callback, "ipopt.print_level": 5,
                   "ipopt.linear_solver": study["linear_solver"]}
        if study["linear_solver"] == "ma57":
            options["ipopt.hsllib"] = os.environ["EPCSAFT_HSL_LIBRARY"]
        return nlpsol_original(name, plugin, problem, options)

    with patch.object(COLUMN, "_prepare_conserved_column_in_process", prepare), patch.object(ca, "nlpsol", nlpsol):
        return run_worker([input_path])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--nodes", type=int, choices=(17, 33), default=17)
    parser.add_argument("--linear-solver", choices=("ma57", "mumps"), default="ma57")
    parser.add_argument("--direct", action="store_true")
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--from-attempt")
    seed_group.add_argument("--from-iterate")
    parser.add_argument("--seed-snapshot", type=Path)
    parser.add_argument("--polish", action="store_true")
    parser.add_argument("--wall", type=int, default=900)
    parser.add_argument("--iterations", type=int, default=60)
    args = parser.parse_args()
    if args.seed_snapshot and not args.from_iterate:
        parser.error("--seed-snapshot requires --from-iterate to identify the source grid")
    directory = HERE / "attempts" / args.label
    directory.mkdir(parents=True)
    if args.from_iterate:
        shutil.copyfile(args.seed_snapshot or (HERE / "attempts" / args.from_iterate / "best_iterate.npz"),
                        directory / "transferred_iterate.npz")
    settings = vars(args) | {"project": not args.direct}
    write(directory / "study.json", settings)
    request = read(PRIOR / f"species_{args.nodes}" / "request.json")
    # The verified worker reads the original accepted reduced profile as JSON.
    # Inflate into task scratch, preserving the retained Issue 117 packet.
    seed_dir = Path(".tmp_local/k4_species_diagnosis")
    seed_dir.mkdir(parents=True, exist_ok=True)
    seed = seed_dir / f"reduced_{args.nodes}.json"
    seed.write_bytes(gzip.decompress(
        (PRIOR / f"reduced_{args.nodes}/result/attempt.json.gz").read_bytes()))
    request["initialization"]["values"]["retained_profile"] = str(seed)
    request["execution"].update(output_dir=str((directory / "result").relative_to(Path.cwd())),
                                wall_limit_s=args.wall)
    request["numerics"]["solver_settings"]["max_iterations"] = args.iterations
    write(directory / "request.json", request)
    execute_original = COLUMN.execute_conserved_column

    def execute(*positional, **keywords):
        result = execute_original(*positional, **keywords)
        for channel in ("stdout", "stderr"):
            log = result["transport"].get(channel)
            if log:
                (directory / f"{channel}.log").write_text(log)
        return result

    with patch.object(COLUMN, "execute_conserved_column", execute):
        result = COLUMN._run_conserved_preparation(
            resolve_column_config(request), worker_args=(str(Path(__file__).resolve()), "--worker"))
    print(result["execution"], result["numerical_acceptance"], result["physical_acceptance"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        raise SystemExit(worker(sys.argv[2]))
    main()
