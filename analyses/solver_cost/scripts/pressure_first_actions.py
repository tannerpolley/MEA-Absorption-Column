"""Compare Engine #395 with scalar film actions on one candidate-wheel Case 3C seed."""
import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import sys
from unittest.mock import patch

import benchmark
from benchmark import inputs, read, write
from quick_wins import residual_and_jacobian
from summarize import retain_arrays


SCRIPT = Path(__file__).resolve()
MODE = "MEA_PRESSURE_FIRST_ACTIONS_BENCHMARK"


@contextmanager
def pressure_route(mode):
    from mea_absorption_column.Thermodynamics.film_phase import epcsaft

    model_type = epcsaft.Mixture
    native = model_type.pressure_first_actions
    if mode == "scalar":
        del model_type.pressure_first_actions
    try:
        yield
    finally:
        if mode == "scalar":
            model_type.pressure_first_actions = native


def measure(output, scratch, stage, film, request, reference):
    directory = output / stage
    directory.mkdir(parents=True, exist_ok=True)
    stage_scratch = scratch / stage
    with patch.dict(os.environ, {MODE: stage}):
        result = benchmark.run((1, "3C", 33, film), directory, stage_scratch,
                               workload=(request, reference), launch_load_only=True, launcher=SCRIPT)
    for path in sorted(directory.glob("3C-*.json")):
        record = read(path)
        if "numerical_record" not in record and (arrays := retain_arrays(output, path, stage_scratch)):
            arrays["numerical_record"] = str(Path("..") / arrays["numerical_record"])
            write(path, {**record, **arrays})
    if result["status"] == "machine_busy":
        raise SystemExit(f"{stage}: one-minute load stayed at or above {benchmark.LIMIT}")
    return result, stage_scratch / f"3C-33-1-{film}-{result['retry']}" / "column" / "attempt.json"


def campaign(output, wheel, commit):
    scratch = benchmark.SCRATCH / output.name
    with wheel.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    engine = {"wheel": str(wheel.resolve()), "sha256": digest, "commit": commit}
    output.mkdir(parents=True, exist_ok=True)
    write(output / "wheel.json", engine)
    reduced, reduced_reference = inputs("3C", 33, "seed")
    reduced.update(engine=engine)
    reduced["execution"].update(wall_limit_s=220, process_isolation=True)
    reduced_result, seed = measure(output, scratch, "seed", "seed", reduced, reduced_reference)
    outcome = reduced_result.get("measurement") or {}
    if outcome.get("numerical_acceptance") != "accepted" or outcome.get("physical_acceptance") != "accepted":
        raise SystemExit("Candidate reduced seed failed its numerical or physical acceptance check")
    request, reference = inputs("3C", 33, "species")
    request.update(engine=engine)
    request["initialization"]["values"]["retained_profile"] = str(seed.resolve())
    request["execution"].update(wall_limit_s=220, process_isolation=True)
    for mode in ("scalar", "batched"):
        measure(output, scratch, mode, "species", request, reference)
    for mode in ("scalar", "batched"):
        with pressure_route(mode):
            probe = residual_and_jacobian(request)
        write(output / mode / "residual_jacobian.json", probe)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "worker":
        benchmark.worker(Path(sys.argv[2]), Path(sys.argv[3]), worker_script=SCRIPT)
    elif len(sys.argv) == 2 and MODE in os.environ:
        from worker import main

        with pressure_route(os.environ[MODE]):
            sys.exit(main())
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("output", type=Path)
        parser.add_argument("--wheel", type=Path, required=True)
        parser.add_argument("--commit", required=True)
        args = parser.parse_args()
        campaign(args.output.resolve(), args.wheel, args.commit)
