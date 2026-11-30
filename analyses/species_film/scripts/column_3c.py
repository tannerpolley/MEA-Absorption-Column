"""Run matched Case 3C column calculations on the #109 input basis."""
import argparse
import json
from pathlib import Path

from mea_absorption_column.column import run_column

from film_cases import ROOT

REFERENCE = ROOT / "analyses/species_film/results/runs/three_c_fit_a/reference.request.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--nodes", type=int, choices=(33, 65), required=True)
    parser.add_argument("--cells", type=int, default=24)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--mobility-power", type=int, choices=(-1, 0, 1), default=0)
    parser.add_argument("--solvent-convection", action="store_true")
    parser.add_argument("--reduced", action="store_true")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--wall-limit", type=int, default=450)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.reduced and args.calibration is None:
        parser.error("--calibration is required for the species film")
    request = json.loads(args.reference.read_text())
    request["numerics"]["solver_settings"]["nodes"] = args.nodes
    request["execution"].update(output_dir=str(args.output), threads=1, wall_limit_s=args.wall_limit)
    if args.reduced:
        # Use the #109 case's valid inlet bracket and measure from the feed seed.
        request["initialization"]["values"].pop("retained_profile", None)
    else:
        reduced = args.output.parent / f"reduced_n{args.nodes}" / "attempt.json"
        multiplier = json.loads(args.calibration.read_text())["bounded_multiplier"]
        request["model"] = {"film_model": "species_film"}
        request["initialization"].setdefault("values", {})["retained_profile"] = str(reduced)
        request["numerics"]["solver_settings"].update(
            film_cells=args.cells, film_rate_multiplier=multiplier,
            film_mobility_power=args.mobility_power, film_solvent_convection=args.solvent_convection,
        )
    args.output.with_suffix(".request.json").write_text(json.dumps(request, indent=2) + "\n")
    result = run_column(request)
    print(json.dumps({key: result[key] for key in ("execution", "numerical_acceptance", "physical_acceptance")}))
    if result["failure"]:
        failure = result["failure"]
        print(failure["message"] or (failure.get("transport") or {}).get("stderr") or failure["kind"])


if __name__ == "__main__":
    main()
