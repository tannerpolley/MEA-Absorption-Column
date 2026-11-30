"""Run a bounded mesh, quadrature or initialization probe from a retained request."""

import argparse
import json
from pathlib import Path

from mea_absorption_column.column import run_column


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("request", type=Path)
    parser.add_argument("nodes", type=int)
    parser.add_argument("wall_limit_s", type=int)
    parser.add_argument("--method", choices=("upwind", "trapezoidal"))
    parser.add_argument("--quadrature", type=int)
    parser.add_argument("--end-clustering", type=float)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--seed", type=Path)
    start.add_argument("--fresh", action="store_true")
    parser.add_argument("--initial-scale", type=float)
    args = parser.parse_args()
    output = Path(__file__).resolve().parent / args.label
    request = json.loads(args.request.read_text())
    numerics = request["numerics"]
    settings = numerics["solver_settings"]
    settings["nodes"] = args.nodes
    if args.method:
        numerics["method"] = args.method
    if args.quadrature:
        settings["quadrature_points"] = args.quadrature
    if args.end_clustering is not None:
        settings["end_clustering"] = args.end_clustering
    if args.fresh:
        request.pop("initialization", None)
    if args.seed:
        request["initialization"] = {"values": {"retained_profile": str(args.seed)}}
    if args.initial_scale is not None:
        request["design"]["initial_scale"] = args.initial_scale
    request["execution"] = {
        "output_dir": str(output.relative_to(Path.cwd())),
        "wall_limit_s": args.wall_limit_s,
        "threads": 1,
    }
    with (output.parent / f"{args.label}_request.json").open("x") as file:
        json.dump(request, file, indent=2)
        file.write("\n")
    attempt = run_column(request)
    print(json.dumps({key: attempt.get(key) for key in (
        "numerical_acceptance", "physical_acceptance", "execution", "failure",
    )}, default=str), flush=True)
    return int(any(attempt.get(key) != "accepted" for key in ("numerical_acceptance", "physical_acceptance")))


if __name__ == "__main__":
    raise SystemExit(main())
