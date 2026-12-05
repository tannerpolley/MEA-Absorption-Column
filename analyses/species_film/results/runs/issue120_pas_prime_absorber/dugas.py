"""Replay the retained #111 slope-only calibration on the locked wheel."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN.parents[2] / "scripts"))

from calibrate_dugas import read_lines, slope_profile
from film_cases import FilmCases
from wetted_wall import dugas_group, settings
from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, PAS_PRIME

CONTROL = RUN.parent / "transport_basis/dugas_slope"
OUTPUT = RUN / "dugas"
P0_OUTPUT = RUN / "dugas_p0"


def group(label, index, *, fit_a):
    output = P0_OUTPUT if fit_a else OUTPUT
    reference = read_lines(CONTROL / f"{label}_{index}.jsonl")
    rates = ([r["multiplier"] for r in reference] if label == "profile"
             else [json.loads((output / "profile.json").read_text())["bounded_multiplier"]])
    rows = settings()[6 * index:6 * (index + 1)]
    cases = FilmCases(FIT_A if fit_a else PAS_PRIME)
    with ((output / f"{label}_{index}.jsonl").open("x") as out,
          (output / f"{label}_{index}_solves.jsonl").open("x") as log):
        for multiplier, baseline in zip(rates, reference, strict=True):
            assert rows == [{key: row[key] for key in expected} for expected, row in
                            zip(rows, baseline["rows"], strict=True)]
            result = dugas_group(cases, rows, baseline["cells"], log, multiplier, baseline["ion_factor"],
                                 include_outlets=label == "bounded", ionic_variant=baseline["ionic_variant"])
            out.write(json.dumps(result, allow_nan=False) + "\n")
            out.flush()


def run_group(label, index, fit_a):
    output = P0_OUTPUT if fit_a else OUTPUT
    command = ["timeout", "360", sys.executable, __file__, label, str(index)]
    if fit_a:
        command.append("--fit-a")
    with (output / f"{label}_{index}.log").open("x") as log:
        result = subprocess.run(command,
                                stdout=log, stderr=subprocess.STDOUT, check=False)
        log.write(f"exit_code={result.returncode}\n")
    return result.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profile", "bounded", "campaign"))
    parser.add_argument("group", type=int, nargs="?")
    parser.add_argument("--fit-a", action="store_true", help="Replay the Fit A control on the locked wheel")
    args = parser.parse_args()
    output = P0_OUTPUT if args.fit_a else OUTPUT
    if args.stage == "campaign":
        assert Path(os.environ["EPCSAFT_HSL_LIBRARY"]).is_file()
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            assert os.environ[key] == "1", key
        output.mkdir()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for label in ("profile", "bounded"):
                codes = list(pool.map(run_group, [label] * 8, range(8), [args.fit_a] * 8))
                if any(codes):
                    raise RuntimeError(f"Dugas {label} exit codes: {codes}")
                if label == "profile":
                    slope_profile(output, output)
    else:
        group(args.stage, args.group, fit_a=args.fit_a)
