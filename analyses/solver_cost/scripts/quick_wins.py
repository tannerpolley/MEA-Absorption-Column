"""Replay the film-cache and reduced-seed comparisons for issue #21."""
import argparse
import hashlib
from pathlib import Path
import subprocess

from mea_absorption_column.config.column import resolve_column_config

from benchmark import LIMIT, SCRATCH, inputs, read, run, write
from summarize import retain_arrays


def assembled_constraints(expressions, options):
    """The actual constraints and exact derivative IPOPT receives."""
    import casadi as ca

    return ca.Function("replay_constraints", [expressions["x"]], [expressions["g"]]), options["jac_g"]


def residual_and_jacobian(request):
    """Replay IPOPT's actual residual and Jacobian callbacks at one iterate."""
    from unittest.mock import patch

    import casadi as ca
    import numpy as np

    from mea_absorption_column import column

    class SweepComplete(Exception):
        pass

    result = {}
    build = column._build_conserved_assembly
    cache = None

    def assembly(*args):
        nonlocal cache
        value = build(*args)
        cache = value["diagnostics"].species_phase._states
        return value

    def digest(matrix):
        items = (matrix.row(), matrix.colind(), matrix.nonzeros())
        types = ("<i8", "<i8", "<f8")
        return hashlib.sha256(b"".join(np.asarray(v, dtype=t).tobytes() for v, t in zip(items, types, strict=True))).hexdigest()

    def nlpsol(name, plugin, expressions, options):
        g, jac_g = assembled_constraints(expressions, options)

        def evaluate(*, x0, **_):
            cache.cache_clear()
            residual = g(x0)
            after_residual = cache.cache_info()._asdict()
            residual_jac, jacobian = jac_g(x0, ca.DM.zeros(0))
            result.update(source=column._source_identity()["commit"], iterate_sha256=hashlib.sha256(x0.tobytes()).hexdigest(),
                          engine_sha256=checkpoint["engine"]["actual_sha256"],
                          seed_sha256=hashlib.sha256(Path(request["initialization"]["values"]["retained_profile"]).read_bytes()).hexdigest(),
                          residual_sha256=digest(residual), residual_with_jacobian_sha256=digest(residual_jac),
                          jacobian_sha256=digest(jacobian), jacobian_shape=jacobian.shape,
                          cache_after_residual=after_residual, cache_after_jacobian=cache.cache_info()._asdict())
            raise SweepComplete

        return evaluate

    checkpoint = {}
    with patch.object(column, "_build_conserved_assembly", assembly), patch.object(ca, "nlpsol", nlpsol):
        try:
            column._run_conserved_column_in_process(resolve_column_config(request), checkpoint)
        except SweepComplete:
            return result
    raise RuntimeError("The column did not evaluate the residual and Jacobian")


def relocate_species_seed(request, target):
    """Relocate checkout paths after matching the complete dependency record."""
    source = Path(request["initialization"]["values"]["retained_profile"])
    attempt = read(source)
    previous_root = Path(attempt["source_identity"]["repository_root"])
    current_root = Path.cwd()
    archived = attempt["config"]["dependencies"]
    current = resolve_column_config(request).as_dict()["dependencies"]

    def relocate(path):
        path = Path(path)
        return str(current_root / path.relative_to(previous_root)) if path.is_absolute() else str(path)

    relocated = {
        **archived,
        "dataset": relocate(archived["dataset"]),
        "thermal_reference": relocate(archived["thermal_reference"]),
        "references": [relocate(path) for path in archived["references"]],
        "input_hashes": {relocate(path): digest for path, digest in archived["input_hashes"].items()},
    }
    assert {key: value for key, value in relocated.items() if key != "mobility_law"} == {
        key: value for key, value in current.items() if key != "mobility_law"
    }
    attempt["config"]["dependencies"] = relocated
    attempt["seed_relocation"] = {"source": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    write(target, attempt)
    request["initialization"]["values"]["retained_profile"] = str(target)


def timed(output, scratch, repetition, case, nodes, film, request, reference, *, load_limit=LIMIT):
    print(subprocess.check_output(["uptime"], text=True).strip(), flush=True)
    record = run((repetition, case, nodes, film), output, scratch, workload=(request, reference),
                 launch_load_only=True, load_limit=load_limit)
    for path in sorted(output.glob(f"{case}-{nodes}-{repetition}-{film}-*.json")):
        previous = read(path)
        if "numerical_record" not in previous and (arrays := retain_arrays(output, path, scratch)):
            write(path, {**previous, **arrays})
    if record["status"] != "accepted":
        failure = (record.get("measurement") or {}).get("failure") or {}
        print(record["status"], failure.get("phase"), failure.get("message"), flush=True)
    return scratch / f"{case}-{nodes}-{repetition}-{film}-{record['retry']}" / "column" / "attempt.json", record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cache", "jacobian", "budget-source", "budget-control", "budget-retry", "fresh"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--budget-seed", type=Path)
    parser.add_argument("--reject-budget-seed", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    scratch = SCRATCH / output.parent.name / output.name
    output.mkdir(exist_ok=True, parents=True)
    scratch.mkdir(exist_ok=True, parents=True)

    if args.mode in ("cache", "jacobian"):
        request, reference = inputs("3C", 65, "species")
        relocate_species_seed(request, scratch / "reduced_seed.json")
        if args.mode == "jacobian":
            write(output / "residual_jacobian.json", residual_and_jacobian(request))
            return
        for repeat in range(1, args.repeats + 1):
            _, record = timed(output, scratch, repeat, "3C", 65, "species", request, reference)
            if record["status"] != "accepted":
                break
        return

    case = "7C"
    if args.mode == "budget-source":
        request, reference = inputs(case, 65, "reduced")
        request["numerics"]["solver_settings"]["max_iterations"] = 20
        timed(output, scratch, 1, case, 65, "reduced", request, reference)
        return

    request, _ = inputs(case, 33, "seed")
    reduced_reference = Path(f"analyses/species_film/results/runs/seven_case/{case}/reduced_n33/attempt.json")
    if args.mode == "budget-retry":
        if args.budget_seed is None:
            parser.error("budget-retry requires --budget-seed")
        request["initialization"]["values"]["retained_profile"] = str(args.budget_seed.resolve())
    elif args.mode == "fresh":
        request["initialization"]["values"].pop("retained_profile")
    for repeat in range(1, args.repeats + 1):
        seed, record = timed(output, scratch, repeat, case, 33, "seed", request, reduced_reference)
        if record["status"] == "machine_busy":
            break
        if args.reject_budget_seed:
            refusal = record.get("measurement", {}).get("failure") or {}
            assert "Retained profile model, physical inputs, or solver settings do not match" in refusal.get("message", "")
            continue
        if record["status"] != "accepted":
            break
        if args.mode in ("budget-control", "fresh"):
            species, reference = inputs(case, 33, "species")
            species["initialization"]["values"]["retained_profile"] = str(seed)
            _, record = timed(output, scratch, repeat, case, 33, "species", species, reference)
            if record["status"] != "accepted":
                break


if __name__ == "__main__":
    main()
