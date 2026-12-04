"""Explicit research selections; preview by default, execute only with --run.

Run this file directly to preview a selection without solving a column.
Solver settings remain the runner's extensible numerical option mapping.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import importlib
import inspect
import importlib.util
from pathlib import Path
import tomllib

_COLUMN_API = None


def _column_api():
    global _COLUMN_API
    if _COLUMN_API is not None:
        return _COLUMN_API
    if __package__:
        from .config import column as module
    else:
        path = Path(__file__).with_name("config") / "column.py"
        spec = importlib.util.spec_from_file_location("_mea_absorption_column_config", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load configuration module: {path}")
        module = importlib.util.module_from_spec(spec)
        import sys

        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    _COLUMN_API = module
    return _COLUMN_API


OPTIONS = {
    "formulation": ("seven_state", "conserved"),
    "thermo_model": (*_column_api().SEVEN_THERMO_MODELS, *_column_api().ENRTL_PRESETS),
    "film_model": ("enhancement_factor", "reactive_film_linearization"),
    "method": ("single", "scipy-bvp", "finite"),
}
CONSERVED_METHODS = (*_column_api().TWELVE_METHODS, "shooting", "collocation")
CASE_KEYS = {"c_case_limit", "nccc_case_limit", "srp_case_limit", "c_case_ids", "nccc_case_ids", "srp_case_ids", "c_case_dataset", "nccc_dataset"}
SETTING_KEYS = {"data_type", "staged_beds", "profile_pngs", "profile_csvs", "subprocess_timeout_s", "write_artifacts"}
LIMITATION = (
    "Options depend on the case and model. Configuration resolution checks compatibility. "
    "Runtime preparation checks input assets and native capabilities. "
    "Numerical acceptance and physical agreement are assessed separately. "
    "Preset configurations default to twelve_state_conserved with "
    f"{_column_api().TWELVE_DEFAULT_METHOD} CasADi/IPOPT. "
    "See analyses/research_options/README.md for declared limits."
)


def _resolve_legacy_config(config):
    """Validate and copy a mapping without evaluating a column model."""
    column = _column_api()
    ConfigurationError = column.ConfigurationError
    if not isinstance(config, dict):
        raise ConfigurationError("Configuration must be a mapping")
    unknown = set(config) - set(OPTIONS) - {"cases", "settings", "solver_settings", "output_dir", "problem_factory"}
    if unknown:
        raise ConfigurationError(f"Unknown configuration keys: {sorted(unknown)}")
    resolved = deepcopy(config)
    conserved = resolved.get("formulation") == "conserved"
    for name, choices in OPTIONS.items():
        if conserved and name in {"thermo_model", "film_model"}:
            if not isinstance(resolved.get(name), str) or not resolved[name].strip():
                raise ConfigurationError(f"{name} requires an explicit builder-owned label")
            continue
        if conserved and name == "method":
            choices = CONSERVED_METHODS
        if resolved.get(name) not in choices:
            raise ConfigurationError(f"{name} must explicitly select one of {choices}; got {resolved.get(name)!r}. {LIMITATION}")
    if conserved:
        factory = resolved.get("problem_factory", "")
        if not isinstance(factory, str) or factory.count(":") != 1 or not all(factory.split(":")):
            raise ConfigurationError("conserved requires problem_factory='module:function'")
    elif "problem_factory" in resolved:
        raise ConfigurationError("problem_factory applies only to conserved formulation")
    for table, keys in (("cases", None if conserved else CASE_KEYS), ("settings", None if conserved else SETTING_KEYS), ("solver_settings", None)):
        value = resolved.setdefault(table, {})
        if not isinstance(value, dict):
            raise ConfigurationError(f"{table} must be a table")
        if keys is not None and set(value) - keys:
            raise ConfigurationError(f"Unknown {table} keys: {sorted(set(value) - keys)}")
    solver = resolved["solver_settings"]
    if not conserved:
        thermo_model, method, film = (resolved[name] for name in ("thermo_model", "method", "film_model"))
        enrtl = thermo_model in column.ENRTL_PRESETS
        column.check_enrtl_options(thermo_model, method, solver, film=film)
        ignored = set(solver) & {"energy_model", "pressure_model", "liquid_density_source", "density_source"}
        if ignored and not enrtl:
            raise ConfigurationError(f"Seven-state solver does not consume these model choices: {sorted(ignored)}. Use a compatible column preset.")
        if solver.get("enhancement_type", "explicit") not in {"explicit", "implicit"}:
            raise ConfigurationError("enhancement_type must be explicit or implicit")
    if not conserved and "co2_mass_transfer_model" in solver and solver["co2_mass_transfer_model"] != resolved["film_model"]:
        raise ConfigurationError("film_model conflicts with solver_settings.co2_mass_transfer_model")
    if not conserved:
        solver["co2_mass_transfer_model"] = resolved["film_model"]
        if resolved["film_model"] == "reactive_film_linearization" and "reactive_film_linearization" not in solver:
            raise ConfigurationError("reactive_film_linearization requires solver_settings.reactive_film_linearization = [positions, conductances, bulk_fugacities]")
    for name, value in resolved["cases"].items():
        if name.endswith("_limit") and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ConfigurationError(f"{name} must be a nonnegative integer")
        if name.endswith("_ids") and (not isinstance(value, (list, tuple)) or not value or any(not isinstance(item, str) for item in value)):
            raise ConfigurationError(f"{name} must be a nonempty list of case IDs")
    if not conserved:
        staged_beds = resolved["settings"].get("staged_beds", "auto")
        intercooler = solver.get("intercooler_model")
        staging = {"intercooler_model": intercooler, "staged_beds": staged_beds}
        column.check_seven_state_staging(method, thermo_model, solver, 1, 0, **staging)
        enthalpy_pumparound = (intercooler == "pumparound_temperature_approach"
                               and solver.get("thermal_state_mode") != "temperature")
        needs_case_counts = enthalpy_pumparound or (staged_beds == "auto" and (
            enrtl or solver.get("jacobian_mode") == "native" or film == "reactive_film_linearization"
        ))
        if method == "scipy-bvp" and staged_beds and needs_case_counts:
            from mea_absorption_column.benchmark import BenchmarkSettings, _selected_case_groups
            from mea_absorption_column.misc.Convert_Data import _table_bed_counts

            try:
                staging_solver = dict(solver)
                energy_model = solver.get("energy_model") if enrtl else None
                if thermo_model == "epcsaft_reactive_nine" and enthalpy_pumparound and "thermal_state_mode" not in solver:
                    from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, reactive_property_sources

                    energy_model = reactive_property_sources(solver.get("reactive_dataset", FIT_A), solver)["energy_model"]
                column.set_seven_state_thermal_default(staging_solver, energy_model)
                for _, frame in _selected_case_groups(BenchmarkSettings(**resolved["cases"])):
                    for _, row in frame.iterrows():
                        beds, intercoolers = _table_bed_counts(row)
                        column.check_seven_state_staging(method, thermo_model, staging_solver, beds, intercoolers, **staging)
            except ConfigurationError:
                raise
            except (ValueError, TypeError, IndexError, OverflowError, OSError) as error:
                raise ConfigurationError(f"Cannot check seven-state staging: {error}") from error
    if "output_dir" in resolved:
        if not isinstance(resolved["output_dir"], str) or not resolved["output_dir"].strip():
            raise ConfigurationError("output_dir must be a nonempty path string")
    return resolved


def resolve_config(config):
    """Resolve a new immutable preset or preserve the legacy mapping API."""
    if isinstance(config, _column_api().ColumnConfig):
        return config
    if isinstance(config, dict) and {"preset", "case", "dependencies"} & config.keys():
        return _column_api().resolve_column_config(config)
    return _resolve_legacy_config(config)


def run_research(config):
    """Run one selection using the existing benchmark and retain its settings."""
    resolved = resolve_config(config)
    if isinstance(resolved, _column_api().ColumnConfig):
        if resolved.execution.output_dir is None:
            raise ValueError("An explicit new output_dir is required for --run")
        from mea_absorption_column.column import run_column

        return run_column(resolved)
    if "output_dir" not in resolved:
        raise ValueError("An explicit new output_dir is required for --run")
    output = Path(resolved["output_dir"])
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output}")
    if resolved["formulation"] == "conserved":
        output.mkdir(parents=True, exist_ok=False)
        (output / "research_config.json").write_text(json.dumps(resolved, indent=2) + "\n")
        try:
            module, function = resolved["problem_factory"].split(":")
            problem = getattr(importlib.import_module(module), function)(deepcopy(resolved))
            result = run_conserved(problem, resolved["method"], resolved["solver_settings"])
            (output / "result.json").write_text(json.dumps(result, indent=2, default=_json_value) + "\n")
            return result
        except Exception as exc:
            (output / "failure.json").write_text(json.dumps({"error": type(exc).__name__, "message": str(exc)}, indent=2) + "\n")
            raise
    from mea_absorption_column.benchmark import BenchmarkSettings, run_benchmark

    settings = BenchmarkSettings(
        methods=(resolved["method"],), thermo_models=(resolved["thermo_model"],),
        output_dir=output, solver_settings=resolved["solver_settings"],
        **resolved["cases"], **resolved["settings"],
    )
    output.mkdir(parents=True, exist_ok=False)
    record = {"selection": resolved, "benchmark_settings": asdict(settings), "limitations": LIMITATION}
    (output / "research_config.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    return run_benchmark(settings)


def _json_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "full"):
        return value.full().tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot retain result value of type {type(value).__name__}")


def run_conserved(problem, method, settings=None):
    """Dispatch exact solver kwargs supplied by the caller; no physics substitution.

    For trapezoidal/central/upwind supply solve_conservative_collocation kwargs
    (including boundary_slots for central or cell_sources for upwind). For shooting/collocation
    supply solve_reduced_bvp kwargs, including a constructed ConservedReduction
    as model. Settings supply additional solver kwargs; duplicate keys fail.
    """
    if not isinstance(problem, dict) or not isinstance(settings or {}, dict):
        raise ValueError("problem and settings must be mappings of solver keyword arguments")
    if set(problem) & set(settings or {}):
        raise ValueError("Problem and solver_settings contain duplicate keys")
    kwargs = {**problem, **(settings or {})}
    if method in _column_api().TWELVE_METHODS:
        from mea_absorption_column.BVP.Methods.Casadi_Collocation import solve_conservative_collocation as solve
        selector = "scheme"
    elif method in {"shooting", "collocation"}:
        from mea_absorption_column.BVP.Methods.Conserved_Reduction import solve_reduced_bvp as solve
        selector = "method"
    else:
        raise ValueError(f"Unknown conserved method: {method}")
    if selector in kwargs:
        raise ValueError(f"Select {selector} only through method")
    kwargs[selector] = method
    inspect.signature(solve).bind(**kwargs)
    return solve(**kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path)
    parser.add_argument("--run", action="store_true", help="Execute the selected study; otherwise only preview")
    parser.add_argument("--list-options", action="store_true")
    args = parser.parse_args(argv)
    if args.list_options:
        column = _column_api()
        print(json.dumps({
            "options": OPTIONS,
            "conserved_methods": CONSERVED_METHODS,
            "conserved_physics": "Explicit thermo_model and film_model labels interpreted by problem_factory(config). Central needs boundary_slots. Upwind needs cell_sources.",
            "default_preset": column.TWELVE_PRESET,
            "twelve_state_methods": column.TWELVE_METHODS,
            column.TWELVE_PRESET: {
                "default_method": column.TWELVE_DEFAULT_METHOD,
                "thermo_model": ("reactive_epcsaft", "mathematical_neutral", *column.ENRTL_PRESETS),
                "film_model": column.TWELVE_FILMS,
                "initialization": column.TWELVE_INITIALIZATIONS,
                "case.intercooling": "Multi-bed trapezoidal with beds minus one coolers. Supports cooled species_film with a matching cooled reduced profile. Supply top-first draw fractions and return temperatures in the case JSON or override them here.",
                "design": "Minimize liquid inlet scale for a capture target with uncooled equilibrium_manifold on upwind or trapezoidal.",
                "declared_limits": {
                    "case": "Physical-input JSON required. Paired solvent/transport declarations fix the case, quadrature, density and continuation policy. No built-in MDEA preset.",
                    "thermodynamics": "Reactive ePC-SAFT fixes native total enthalpy and hydraulic pressure drop. Mathematical neutral requires its manufactured declarations and equilibrium_manifold with prescribed closures. eNRTL requires declared MEA, van_t_hoff energy, correlation density and trapezoidal enhancement_reference or species_film.",
                    "film": "Harmonic-mean mobility for equilibrium_manifold and finite_rate_film. Enhancement reference fixes MEA species order. Finite-rate and species films use supported MEA transport. Species film requires trapezoidal, film cells, rate multiplier and matched accepted reduced seed. Non-unit transport multipliers require finite_rate_film. Finite heat resistance requires finite-rate or species MEA film. Interface film properties require species film with finite heat resistance.",
                    "method": "Central needs at least three nodes. Shooting and reduced collocation require caller-owned equations. Source homotopy needs both steps and trapezoidal without coolers, design, species film or alternate starts.",
                    "initialization": "Case or transport inputs own bounds and interface brackets. Linear absorption requires capture_fraction and temperature_bulge_k within bounds and excludes retained profiles, species film and source homotopy.",
                    "intercooling": "Requires trapezoidal without source homotopy or design. Draw fractions are in [0,1] and return temperatures are strictly within the case temperature bounds.",
                    "execution": "Serial only. Execution always uses the verified worker. Explicit Engine selection requires process_isolation=true. Cache disable, resume and retry are unavailable.",
                    "acceptance": "Original-equation checks and exploratory physical diagnostics. Separate boundary and capture acceptance thresholds are unavailable.",
                },
            },
            column.SEVEN_PRESET: {
                "thermo_model": OPTIONS["thermo_model"],
                "film_model": ("enhancement_factor",),
                "method": OPTIONS["method"],
                "initialization": ("legacy_capture_temperature_guesses",),
                "declared_limits": {
                    "case_and_model": "Constant pressure, normalized height and legacy layouts. Coupled caloric selections can use temperature states. No declared solvent inputs, design, or case.intercooling. Frozen film linearization is available in the separate flat seven_state selection.",
                    "thermodynamics_and_derivatives": "eNRTL needs unstaged numerical-Jacobian scipy-bvp and correlation properties with wet PC-SAFT vapor. Native reactive Jacobian needs nine-species ePC-SAFT, explicit enhancement and unstaged scipy-bvp with raw temperature-state bidirectional equations.",
                    "intercooling": "Legacy staged SciPy only. Pumparound requires explicit temperature states.",
                    "execution": "Serial only. Cache disable and explicit Engine selection require isolation. Resume requires a matching attempt and retry requires resume.",
                    "acceptance": "Solver termination and original equations. Physical acceptance is unavailable.",
                },
            },
            "limitations": LIMITATION,
        }, indent=2))
        return
    if args.config is None:
        parser.error("Provide a TOML config or --list-options")
    with args.config.open("rb") as stream:
        config = resolve_config(tomllib.load(stream))
    selection = config.as_dict() if isinstance(config, _column_api().ColumnConfig) else config
    print(json.dumps({"selection": selection, "limitations": LIMITATION}, indent=2))
    if args.run:
        run_research(config)


if __name__ == "__main__":
    main()
