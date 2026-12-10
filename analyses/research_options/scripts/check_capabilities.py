"""Check preset resolution against supported requests and declared refusals."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER
from mea_absorption_column.config.column import CapabilityRefusal, ConfigurationError, ENRTL_PRESETS
from mea_absorption_column.research import resolve_config
from mea_absorption_column.Thermodynamics.solvent_inputs import copy_declarations_for_pinned_engine

INPUTS = Path("analyses/bvp_solution_methods/input")
INTERCOOLED = Path("analyses/bvp_solution_methods/results/runs/issue19_slice_b_intercooled")
ENRTL = Path("analyses/enrtl_comparison/results/runs/issue115_species_film")


def cases(output):
    """Yield a case label, request, and expected refusal text (if any)."""
    twelve = {"case": {"physical_input_file": str(INPUTS / "case_3c.json")}}
    seven = {"preset": "seven_state_legacy", "case": {"source": "C_cases_data", "id": "3C"}}
    staged = seven | {"case": {"source": "NCCC_2017_cases", "id": "3A"},
                      "numerics": {"method": "scipy-bvp"}}
    yield "default", twelve, None
    for method in ("trapezoidal", "central", "upwind"):
        for film in ("equilibrium_manifold", "finite_rate_film", "enhancement_reference"):
            yield f"{method}/{film}", twelve | {
                "model": {"film_model": film}, "numerics": {"method": method},
            }, None
    for method in ("shooting", "collocation", "finite"):
        yield f"twelve/{method}", twelve | {"numerics": {"method": method}}, "Unsupported twelve-state method"
    for choice, value in (
        ("thermo_model", "mdea"),
        ("film_model", "reactive_film_linearization"),
        ("energy_model", "isothermal"),
        ("pressure_model", "constant"),
    ):
        yield f"twelve/{value}", twelve | {"model": {choice: value}}, f"model.{choice}"
    yield "correlation density", twelve | {"numerics": {"solver_settings": {"liquid_density_source": "correlation"}}}, None
    yield "linear_absorption", twelve | {"initialization": {
        "policy": "linear_absorption", "values": {"capture_fraction": .5, "temperature_bulge_k": 10.},
    }}, None
    yield "linear_absorption without a profile specification", twelve | {
        "initialization": {"policy": "linear_absorption"},
    }, "requires capture_fraction and temperature_bulge_k"
    yield "mathematical_neutral", {
        "dependencies": {f"{name}_input": str(INPUTS / f"issue85/column/{name}.json")
                         for name in ("thermodynamics", "transport")},
        "numerics": {"method": "upwind", "solver_settings": {"quadrature_points": 129}},
    }, None
    for method in ("trapezoidal", "upwind", "central"):
        yield f"{method}/design", twelve | {
            "design": {"capture_target": .8, "scale_bounds": [.5, 2.]}, "numerics": {"method": method},
        }, "Design requires" if method == "central" else None

    for label in ("3C_33_species", "3A_17", "3C-split_17_cooled_species"):
        request = json.loads((INTERCOOLED / "inputs" / f"{label}.request.json").read_text())
        request["dependencies"] = copy_declarations_for_pinned_engine(
            **_declaration_paths(request["dependencies"]), output=output / label,
        )
        yield label, request, None
        yield f"{label}/upwind", request | {
            "numerics": request["numerics"] | {"method": "upwind"},
        }, "Species film requires" if label.endswith("species") else "Coolers require"
    yield "cooler override on uncooled case", twelve | {
        "case": twelve["case"] | {"intercooling": {"intercooler_draw_fractions": [.5]}},
    }, "Intercoolers must equal Beds - 1"

    for model, name in ENRTL_PRESETS.items():
        label = "zhang" if name == "zhang_que_chen_2011" else "local6"
        seed = ENRTL / "attempts" / f"3C_{label}_33_seed" / "attempt.json"
        reference = json.loads(seed.read_text())["config"]
        explicit = {key: reference[key] for key in ("model", "numerics")}
        explicit["dependencies"] = {key: reference["dependencies"][key] for key in (
            "thermodynamics_input", "transport_input",
        )}
        explicit["dependencies"] = copy_declarations_for_pinned_engine(
            **_declaration_paths(explicit["dependencies"]), output=output / model,
        )
        settings = explicit["numerics"]["solver_settings"]
        implicit = explicit | {"numerics": explicit["numerics"] | {
            "solver_settings": {key: value for key, value in settings.items() if key != "liquid_density_source"},
        }}
        yield f"{model}/declared density", implicit, None
        yield f"{model}/explicit density", explicit, None
        yield f"{model}/species_film", explicit | {
            "model": reference["model"] | {"film_model": "species_film"},
            "initialization": {"values": {"retained_profile": str(seed)}},
            "numerics": {"solver_settings": settings | {"film_cells": 96, "film_rate_multiplier": FIT_A_FILM_RATE_MULTIPLIER}},
        }, None
        yield f"{model}/solved density", explicit | {
            "numerics": {"solver_settings": settings | {"liquid_density_source": "solved_state"}},
        }, "require correlation density"
        yield f"seven/{model}", seven | {
            "model": {"thermo_model": model}, "numerics": {"method": "scipy-bvp"},
        }, None
        yield f"seven/{model}/single", seven | {"model": {"thermo_model": model}}, "requires the seven-state scipy-bvp"

        yield f"seven/staged/{model}", staged | {
            "model": {"thermo_model": model},
        }, "eNRTL requires the unstaged seven-state column"

    yield "seven/staged/native Jacobian", staged | {
        "model": {"thermo_model": "epcsaft_reactive_nine"},
        "numerics": staged["numerics"] | {"solver_settings": {"jacobian_mode": "native", "energy_model": "epcsaft"}},
    }, "Native Jacobian is implemented only for unstaged scipy-bvp"
    yield "seven/staged/pumparound enthalpy", staged | {
        "numerics": staged["numerics"] | {"solver_settings": {"intercooler_model": "pumparound_temperature_approach"}},
    }, "requires explicit thermal_state_mode='temperature'"

    for method in ("single", "scipy-bvp", "finite"):
        for model in ("ideal_henry", "epcsaft_neutral", "epcsaft_ionic", "epcsaft_reactive_nine"):
            yield f"seven/{method}/{model}", seven | {
                "model": {"thermo_model": model}, "numerics": {"method": method},
            }, None
    yield "seven/case.intercooling", seven | {
        "case": seven["case"] | {"intercooling": {"intercooler_draw_fractions": [.5]}},
    }, "case.intercooling requires twelve_state_conserved"


def _declaration_paths(dependencies):
    return {key: dependencies[f"{key}_input"] for key in ("thermodynamics", "transport")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the resolution matrix")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with (args.output / "resolution.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "expected_refusal", "resolution", "reason", "resolved_config_sha256", "matches"))
        for label, request, expected in cases(args.output):
            try:
                fingerprint = resolve_config(request).resolved_config_sha256
                outcome, reason, matches = "resolves", "", expected is None
            except (ConfigurationError, CapabilityRefusal) as exc:
                fingerprint = ""
                outcome, reason = "refuses", str(exc)
                matches = expected is not None and expected in reason
            counts[outcome] += 1
            counts["unexpected"] += not matches
            writer.writerow((label, expected, outcome, reason, fingerprint, matches))
    summary = json.dumps(dict(counts), indent=2)
    (args.output / "resolution_summary.json").write_text(summary + "\n")
    print(summary)
    return int(counts["unexpected"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
