"""Bounded Case 7C continuation on the retained 33-node reduced-film graph."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
THERMAL = HERE.parent / "issue105_thermal_wave_probe"
BASELINE = THERMAL / "attempts/fit_a_hot/result.json"
WALL_LIMIT_S = 100
CALLBACK_LIMIT_S = 75
SCALE_KEYS = ("state_scale", "balance_scale", "algebraic_scale", "boundary_scale")

sys.path.insert(0, str(THERMAL))
import run as thermal
from run import (
    _build_conserved_assembly, _case_frame, _conserved_state_bounds,
    _resolved_inputs, _source_identity, digest, read, reduced_input,
    resolve_column_config, sample, solve_conservative_collocation, write,
)

MODES = ("aronu_log_pressure", "aronu_linear_pressure", "pas", "htc")


def setup(mode, amplitude, folder):
    request, archived, _ = reduced_input("7C", 33)
    request["execution"].update(wall_limit_s=WALL_LIMIT_S, output_dir=str(folder.relative_to(Path.cwd())))
    if mode == "pas":
        from pas import use_pas

        use_pas(request, folder, amplitude)
    config = resolve_column_config(request)
    frame, _ = _case_frame(config)
    inputs = _resolved_inputs(config, frame)
    scale = {key: np.asarray(archived["scaling"][key]) for key in SCALE_KEYS}
    policy = archived["scaling"]["policy"]
    lower, upper = _conserved_state_bounds(policy)
    return request, archived, config, inputs, scale, lower, upper


def graph(mode, amplitude, config, inputs):
    if mode.startswith("aronu_"):
        assembly, driving, bounds, provenance = thermal.build_probe(
            config, inputs, "aronu", amplitude, mode.removeprefix("aronu_"), 1.,
        )
        return assembly, driving, dict(
            merge_inverted=True, vle_provenance=provenance["sources"]["aronu"], loading_domain=bounds,
            temperature_c=thermal.TEMPERATURES_C, temperature_ramp_k=thermal.TEMPERATURE_RAMP_K,
            loading_ramp=thermal.SOLVENT_LOADING_RAMP,
        )
    if mode == "htc":
        from htc import build

        return build(config, inputs, amplitude)
    return _build_conserved_assembly(config, inputs), None, {}


def evaluate(assembly, grid, profile, scale, lower, upper):
    values = [assembly["node"](z, u) for z, u in zip(grid, profile.T, strict=True)]
    conserved, sources, algebraic = (
        np.column_stack([np.asarray(outputs[i]).ravel() for outputs in values]) for i in range(3)
    )
    dx = np.diff(grid)
    defects = np.diff(conserved, axis=1) - .5 * dx * (sources[:, :-1] + sources[:, 1:])
    boundary = np.asarray(assembly["boundary"](profile[:, 0], profile[:, -1])).ravel()
    residual = max(
        np.max(abs(defects) / (dx * scale["balance_scale"][:, None])),
        np.max(abs(algebraic) / scale["algebraic_scale"][:, None]),
        np.max(abs(boundary) / scale["boundary_scale"]),
    )
    violation = np.maximum(np.maximum(lower[:, None] - profile, profile - upper[:, None]), 0.)
    return dict(
        conserved=conserved, sources=sources, defects=defects, algebraic_residual=algebraic,
        boundary_residual=boundary, scaled_residual_inf=residual,
        scaled_bound_violation_inf=np.max(violation / scale["state_scale"][:, None]),
    )


def run_step(mode, amplitude, seed, folder, *, recover=False):
    start = perf_counter()
    request, archived, config, inputs, scale, lower, upper = setup(mode, amplitude, folder)
    seed_result = read(seed)["result"]
    initial = np.asarray(seed_result["profile"])
    identity = dict(
        mode=mode, amplitude=amplitude, restart=dict(path=os.path.relpath(seed), sha256=digest(seed)),
        request=request, config=config.as_dict(), resolved_inputs=inputs, source_identity=_source_identity(),
        archived_attempt_id=archived["attempt_id"], initial=initial, scaling=scale, lower=lower, upper=upper,
        scripts={str(path.relative_to(HERE.parent)): digest(path) for path in
                 (Path(__file__), THERMAL / "run.py", HERE.parent / "issue105_energy/probe.py")},
    )
    if not recover:
        write(folder / "inputs.json", identity)
    assembly, diagnostics, closure = graph(mode, amplitude, config, inputs)
    grid = assembly["coordinate"]
    np.testing.assert_array_equal(seed_result["grid"], grid)
    if not recover:
        write(folder / "inputs.json", dict(identity, closure=closure))
        try:
            initial_metrics = evaluate(assembly, grid, initial, scale, lower, upper)
            write(folder / "initial_defects.json", initial_metrics)
            print(f"Initial scaled defect {initial_metrics['scaled_residual_inf']:.6g}", flush=True)
        except RuntimeError as error:
            print(f"Initial profile evaluation: {error}", flush=True)
    settings = request["numerics"]["solver_settings"]
    if recover:
        state = read(folder / "iterate.json")
        profile = np.asarray(state["profile"])
        result = dict(status="Process timeout, last IPOPT callback iterate",
                      accepted=False, profile_finite=True, grid=grid, profile=profile, iterations=None)
    else:
        callback = thermal.Iteration(folder / "iterate.json", scale["state_scale"], grid.size,
                                     start, CALLBACK_LIMIT_S)
        result = solve_conservative_collocation(
            assembly["node"], assembly["boundary"], grid, initial, lower, upper, **scale,
            iteration_callback=callback, tolerance=settings["tolerance"],
            max_iterations=settings["max_iterations"],
        )
        profile = np.asarray(result["profile"])
    record = dict(result=result, scaling=scale, runtime_s=None if recover else perf_counter() - start)
    if result["profile_finite"]:
        checks = evaluate(assembly, grid, profile, scale, lower, upper)
        result.update({key: value for key, value in checks.items() if key not in ("conserved", "sources")})
        record.update(conserved=checks["conserved"], sources=checks["sources"])
        if diagnostics is not None:
            record["diagnostics"] = sample(diagnostics, profile)
        native = assembly["liquid"]._accepted
        record["engine_liquid_linear_solver"] = getattr(native[1], "linear_solver", None) if native else None
    write(folder / ("recovered_result.json" if recover else "result.json"), record)
    print(folder.name, result["status"], result["scaled_residual_inf"], record["runtime_s"], flush=True)


def child(mode, amplitude, seed, folder):
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "dispatch.json", dict(mode=mode, amplitude=amplitude, seed=os.path.relpath(seed)))
    with (folder / "solve.log").open("w") as log:
        command = [sys.executable, str(Path(__file__)), mode, "--step", str(amplitude),
                   "--seed", str(seed), "--attempt", str(folder)]
        try:
            status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=WALL_LIMIT_S, check=False).returncode
        except subprocess.TimeoutExpired:
            status = 124
        log.write(f"exit_code={status}\n")
        if status == 124 and (folder / "iterate.json").is_file() and not (folder / "result.json").is_file():
            try:
                subprocess.run([*command, "--recover"], stdout=log, stderr=subprocess.STDOUT,
                               timeout=WALL_LIMIT_S, check=False)
            except subprocess.TimeoutExpired:
                log.write("Recovery evaluation exceeded wall limit\n")
    path = folder / "result.json"
    success = path.is_file() and read(path)["result"]["accepted"]
    print(f"{mode} {amplitude:g}: {'accepted' if success else 'retained miss'} ({status})", flush=True)
    return path if success else None


def continue_from_fit_a(mode, output):
    current, seed = 0., BASELINE
    targets = [0.25, 0.5, 0.75, 1.]
    attempts = []
    while targets:
        target = targets[0]
        folder = output / f"{len(attempts) + 1:02d}_a{target:.6f}"
        result = child(mode, target, seed, folder)
        attempts.append(dict(amplitude=target, from_amplitude=current, accepted=result is not None,
                             folder=folder.name))
        if result is not None:
            targets.pop(0)
            current, seed = target, result
        elif (target - current) / 2 >= 1. / 64.:
            targets.insert(0, (target + current) / 2)
        else:
            break
    write(output / "path.json", dict(last_accepted_amplitude=current,
                                    last_accepted_result=os.path.relpath(seed), attempts=attempts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--output", type=Path, default=HERE / "attempts")
    parser.add_argument("--step", type=float)
    parser.add_argument("--seed", type=Path, default=BASELINE)
    parser.add_argument("--attempt", type=Path)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--label", help="Output subdirectory for a direct solve")
    args = parser.parse_args()
    if args.step is not None:
        run_step(args.mode, args.step, args.seed, args.attempt, recover=args.recover)
    elif args.direct:
        child(args.mode, 1., args.seed, args.output.resolve() / (args.label or f"{args.mode}_direct"))
    else:
        continue_from_fit_a(args.mode, args.output.resolve() / args.mode)
