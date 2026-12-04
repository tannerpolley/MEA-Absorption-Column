"""Immutable configuration records for selectable absorber runs."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import math
import platform
import sys
import tomllib
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import unquote, urlparse

import numpy as np


SCHEMA_VERSION = 1
SEVEN_PRESET = "seven_state_legacy"
TWELVE_PRESET = "twelve_state_conserved"
TWELVE_DEFAULT_METHOD = "trapezoidal"
FIT_A_FILM_RATE_MULTIPLIER = 0.5902
TWELVE_METHODS = ("trapezoidal", "central", "upwind")
TWELVE_FILMS = ("equilibrium_manifold", "finite_rate_film", "enhancement_reference", "species_film")
TWELVE_INITIALIZATIONS = ("case_declared_native_inputs", "linear_absorption")
SEVEN_THERMO_MODELS = ("ideal_henry", "epcsaft_neutral", "epcsaft_ionic", "epcsaft_reactive_nine")
DEFAULT_CONSERVED_TEMPERATURE_BOUNDS_K = (293.15, 393.15)
ENRTL_PRESETS = {"enrtl_zhang2011": "zhang_que_chen_2011", "enrtl_local6": "local_6param_packet_v1"}
_ROOT = Path(__file__).resolve().parents[3]
_REACTIVE_DATASET = "src/mea_absorption_column/data/epcsaft_datasets/MEA_greenfield_exploratory"
_NEUTRAL_VAPOR_DATASET = "src/mea_absorption_column/data/epcsaft_datasets/MEA_neutral_vapor"
_CASE_3C_INPUT = "analyses/bvp_solution_methods/input/case_3c.json"

_METHOD_DEFAULTS = {
    "single": {
        "integrator": "euler", "ivp_method": "BDF", "ivp_rtol": 1e-5,
        "ivp_atol": 1e-8, "root_method": "Krylov", "fatol": 0.1,
        "maxiter": 50, "line_search": "armijo", "display": False,
    },
    "scipy-bvp": {
        "mesh_points": 51, "max_nodes": 1000, "tol": 0.5,
        "bc_tol": 0.001, "verbose": 0, "use_finite_jacobian": False,
    },
    "finite": {"maxfev": 500, "tol": 1e-4},
}
_COMMON_NUMERIC_KEYS = {
    "co2_mass_transfer_model", "enhancement_type", "chemical_equilibrium_model",
    "co2_capture_guess_pct", "h2o_capture_guess_pct", "mass_transfer_factor",
    "heat_transfer_factor", "eta_psi", "co2_flux_mode", "epcsaft_fugacity_blend",
    "guard_rhs", "strict_domain_guards", "transform_mode", "thermal_state_mode",
    "gas_velocity_area_exponent", "gas_velocity_area_reference_m_s", "gas_velocity_area_bounds",
    "jacobian_mode", "shooting_seed_jacobian_mode", "continuation_stage", "continuation_path",
    "return_profiles", "return_internal_profile", "profile_pngs", "profile_csvs", "profile_csv_dir",
    "enrtl_channels", "co2_vapor_basis",
    "reactive_dataset", "reactive_loading_anchor", "reactive_reuse_states", "reactive_kij_scale",
    "reactive_reaction_scale", "reactive_max_log_loading_step", "reactive_max_loading_steps",
    "success_boundary_residual_max", "success_capture_error_max_pct",
    "intercooler_strength", "intercooler_model", "max_runtime_s",
    "capture_correction_model", "seed_from_shooting", "seed_from_collapsed",
    "seed_from_henry", "use_finite_jacobian", "seed_jacobian_mode",
    "multistart_capture_guesses", "multistart_mass_transfer_factors",
    "multistart_intercooler_strengths", "multistart_co2_flux_modes",
    "initial_guess_scaled", "initial_guess_z", "case_source",
}


class ConfigurationError(ValueError):
    """A request cannot be resolved without changing its scientific meaning."""
    kind = "preflight_refusal"


def check_enrtl_options(thermo_model, method, settings, *, conserved=False, film="enhancement_factor"):
    if thermo_model not in ENRTL_PRESETS:
        return
    if not isinstance(settings, Mapping):
        raise ConfigurationError("numerics.solver_settings must be a table/mapping")
    if conserved:
        if method != "trapezoidal" or film not in ("enhancement_reference", "species_film"):
            raise ConfigurationError(
                "eNRTL requires twelve-state trapezoidal enhancement_reference or species_film, "
                "or the seven-state scipy-bvp enhancement-factor column"
            )
        if settings.get("liquid_density_source") != "correlation":
            raise ConfigurationError("Six-species eNRTL films require correlation density")
        return
    if method not in ("scipy-bvp", "collocation") or film != "enhancement_factor":
        raise ConfigurationError("eNRTL requires the seven-state scipy-bvp enhancement-factor column")
    if settings.get("jacobian_mode", "numerical") != "numerical":
        raise ConfigurationError("eNRTL requires a numerical Jacobian")
    for name in ("liquid_density_source", "energy_model", "water_transfer_source", "inlet_humidity_source",
                 "density_source", "enthalpy_source", "cp_source", "water_fugacity_source"):
        if name == "energy_model" and settings.get(name) == "van_t_hoff":
            continue
        if settings.get(name, "correlation") != "correlation":
            raise ConfigurationError(f"eNRTL requires correlation properties for {name}")
    if settings.get("co2_vapor_basis", "wet_pcsaft") != "wet_pcsaft":
        raise ConfigurationError("eNRTL requires the four-component wet PC-SAFT vapor")
    if settings.get("enrtl_channels", "both") not in ("both", "fugacity", "speciation"):
        raise ConfigurationError("enrtl_channels must select both, fugacity or speciation")


def set_seven_state_thermal_default(settings, energy_model):
    if energy_model in ("epcsaft", "van_t_hoff"):
        settings.setdefault("thermal_state_mode", "temperature")


def check_seven_state_staging(method, thermo_model, settings, beds, intercoolers, *,
                              intercooler_model, staged_beds="auto"):
    staged = (method == "scipy-bvp" and (beds > 1 or intercoolers > 0)
              if staged_beds == "auto" else bool(staged_beds))
    if staged and thermo_model in ENRTL_PRESETS:
        raise ConfigurationError("eNRTL requires the unstaged seven-state column")
    if staged and settings.get("co2_mass_transfer_model") == "reactive_film_linearization":
        raise ConfigurationError(
            "reactive_film_linearization requires unstaged beds; per-bed profile coordinates are not implemented"
        )
    if settings.get("jacobian_mode") == "native" and (method != "scipy-bvp" or staged):
        raise ConfigurationError("Native Jacobian is implemented only for unstaged scipy-bvp")
    if (method == "scipy-bvp" and staged and intercoolers > 0
            and intercooler_model == "pumparound_temperature_approach"
            and settings.get("thermal_state_mode") != "temperature"):
        raise ConfigurationError(
            "pumparound_temperature_approach requires explicit thermal_state_mode='temperature'; "
            "thermal_state_mode choices are 'enthalpy' and 'temperature', and 'enthalpy' "
            "is unsupported with this staged intercooler"
        )
    return staged


class CapabilityRefusal(RuntimeError):
    """A resolved formulation cannot be prepared by the selected runtime."""


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigurationError("Configuration values must be finite")
        return value
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise ConfigurationError(f"Unsupported configuration value: {type(value).__name__}")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, tuple):
        if all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in value):
            return {key: _thaw(item) for key, item in value}
        return [_thaw(item) for item in value]
    return value


def _sha256(value: Any) -> str:
    payload = json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _section(request: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = request.get(name, {})
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{name} must be a table/mapping")
    return value


@dataclass(frozen=True)
class CaseRequest:
    source: str
    case_id: str
    data_type: str = "mole"
    vapor_composition_mode: str = "legacy_ratio"
    gas_flow_basis: str = "reported_total_wet"
    physical_input_file: str | None = None
    intercooling: tuple[tuple[str, tuple[float, ...]], ...] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "id": self.case_id,
            "data_type": self.data_type,
            "vapor_composition_mode": self.vapor_composition_mode,
            "gas_flow_basis": self.gas_flow_basis,
            "physical_input_file": self.physical_input_file,
            **({"intercooling": {k: list(v) for k, v in self.intercooling}} if self.intercooling is not None else {}),
        }


@dataclass(frozen=True)
class ModelConfig:
    formulation: str
    thermo_model: str
    film_model: str
    energy_model: str
    pressure_model: str
    layout: str
    coordinate: str
    henry_basis: str | None = None
    mea_diffusivity_anchors: bool = False

    def as_dict(self) -> dict[str, str]:
        return {
            "formulation": self.formulation,
            "thermo_model": self.thermo_model,
            "film_model": self.film_model,
            "energy_model": self.energy_model,
            "pressure_model": self.pressure_model,
            "layout": self.layout,
            "coordinate": self.coordinate,
            **({"henry_basis": self.henry_basis} if self.henry_basis is not None else {}),
            **({"mea_diffusivity_anchors": True} if self.mea_diffusivity_anchors else {}),
        }


@dataclass(frozen=True)
class NumericConfig:
    method: str
    settings: tuple[tuple[str, Any], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"method": self.method, "solver_settings": _thaw(self.settings)}


@dataclass(frozen=True)
class InitializationConfig:
    policy: str = "legacy_capture_temperature_guesses"
    values: tuple[tuple[str, Any], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"policy": self.policy, "values": _thaw(self.values)}


@dataclass(frozen=True)
class AcceptanceConfig:
    numerical: str = "solver_termination_and_original_equations"
    physical: str = "not_evaluated"
    boundary_residual_max: float | None = None
    capture_error_max_pct: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "numerical": self.numerical,
            "physical": self.physical,
            "boundary_residual_max": self.boundary_residual_max,
            "capture_error_max_pct": self.capture_error_max_pct,
        }


@dataclass(frozen=True)
class ExecutionConfig:
    output_dir: str | None = None
    wall_limit_s: float | None = None
    threads: int = 1
    process_isolation: bool = False
    cache_policy: str = "legacy_explicit"
    resume: bool = False
    retry: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "wall_limit_s": self.wall_limit_s,
            "threads": self.threads,
            "process_isolation": self.process_isolation,
            "cache_policy": self.cache_policy,
            "resume": self.resume,
            "retry": self.retry,
        }


@dataclass(frozen=True)
class EngineConfig:
    wheel: str | None
    sha256: str | None
    commit: str | None
    python: str | None
    required: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "wheel": self.wheel,
            "sha256": self.sha256,
            "commit": self.commit,
            "python": self.python,
            "required": self.required,
        }


@dataclass(frozen=True)
class DependencyConfig:
    dataset: str | None = None
    mobility_law: str | None = None
    thermal_reference: str | None = None
    references: tuple[str, ...] = ()
    thermodynamics_input: str | None = None
    transport_input: str | None = None
    input_hashes: tuple[tuple[str, str], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "mobility_law": self.mobility_law,
            "thermal_reference": self.thermal_reference,
            "references": list(self.references),
            **({"thermodynamics_input": self.thermodynamics_input, "transport_input": self.transport_input, "input_hashes": dict(self.input_hashes)}
               if self.thermodynamics_input else {}),
        }


@dataclass(frozen=True)
class ColumnConfig:
    preset: str
    case: CaseRequest
    model: ModelConfig
    numerics: NumericConfig
    initialization: InitializationConfig
    acceptance: AcceptanceConfig
    execution: ExecutionConfig
    dependencies: DependencyConfig
    engine: EngineConfig
    schema_version: int = SCHEMA_VERSION
    solvent: Any = field(default=None, repr=False, compare=False)
    design: tuple[tuple[str, Any], ...] = ()
    resolved_config_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        identity = self.as_dict(include_fingerprint=False)
        identity["execution"] = dict(identity["execution"])
        identity["execution"].pop("resume", None)
        identity["execution"].pop("retry", None)
        object.__setattr__(self, "resolved_config_sha256", _sha256(identity))

    def as_dict(self, *, include_fingerprint: bool = True) -> dict[str, Any]:
        result = {
            "schema_version": self.schema_version,
            "preset": self.preset,
            "case": self.case.as_dict(),
            "model": self.model.as_dict(),
            "numerics": self.numerics.as_dict(),
            "initialization": self.initialization.as_dict(),
            "acceptance": self.acceptance.as_dict(),
            "execution": self.execution.as_dict(),
            "dependencies": self.dependencies.as_dict(),
            "engine": self.engine.as_dict(),
            **({"design": _thaw(self.design)} if self.design else {}),
        }
        if include_fingerprint:
            result["resolved_config_sha256"] = self.resolved_config_sha256
        return result

    def __getitem__(self, key: str) -> Any:
        return self.as_dict()[key]


def _default_engine() -> EngineConfig:
    wheel: str | None = None
    pyproject = _ROOT / "pyproject.toml"
    if pyproject.exists():
        with pyproject.open("rb") as stream:
            source = tomllib.load(stream)["tool"]["uv"]["sources"]["epcsaft"]["path"]
            wheel = str((_ROOT / source).resolve())
    contract = _ROOT / "integration" / "epcsaft_contract.json"
    sha256 = commit = None
    if contract.exists():
        record = json.loads(contract.read_text(encoding="utf-8"))
        identity = record.get("final_identity", {})
        sha256 = identity.get("wheel_sha256")
        commit = identity.get("engine_commit")
    return EngineConfig(wheel, sha256, commit, sys.executable, False)


def _engine(request: Mapping[str, Any], *, required: bool) -> EngineConfig:
    values = dict(request)
    unknown = set(values) - {"wheel", "sha256", "commit", "python", "required"}
    if unknown:
        raise ConfigurationError(f"Unknown engine keys: {sorted(unknown)}")
    default = _default_engine()
    wheel = values.get("wheel", default.wheel)
    sha256 = values.get("sha256", default.sha256)
    commit = values.get("commit", default.commit)
    python = values.get("python", default.python)
    if wheel is not None and not isinstance(wheel, str):
        raise ConfigurationError("engine.wheel must be a path string")
    if sha256 is not None and (not isinstance(sha256, str) or len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256.lower())):
        raise ConfigurationError("engine.sha256 must be a 64-character hexadecimal digest")
    if isinstance(sha256, str):
        sha256 = sha256.lower()
    if python is not None and not isinstance(python, str):
        raise ConfigurationError("engine.python must be a path string")
    supplied_required = values.get("required", required)
    if not isinstance(supplied_required, bool):
        raise ConfigurationError("engine.required must be boolean")
    return EngineConfig(wheel, sha256, commit, python, bool(required or supplied_required))


def _case(request: Mapping[str, Any]) -> CaseRequest:
    values = dict(request)
    unknown = set(values) - {
        "source", "dataset", "id", "case_id", "data_type", "vapor_composition_mode",
        "gas_flow_basis", "physical_input_file", "intercooling",
    }
    if unknown:
        raise ConfigurationError(f"Unknown case keys: {sorted(unknown)}")
    source = values.get("source", values.get("dataset"))
    case_id = values.get("id", values.get("case_id"))
    data_type = values.get("data_type", "mole")
    vapor_mode = values.get("vapor_composition_mode", "legacy_ratio")
    gas_basis = values.get("gas_flow_basis", "reported_total_wet")
    if data_type not in {"mole", "mass"}:
        raise ConfigurationError("case.data_type must be 'mole' or 'mass'")
    if vapor_mode not in {"legacy_ratio", "dry_saturated", "input_o2"}:
        raise ConfigurationError(f"Unsupported vapor_composition_mode: {vapor_mode!r}")
    if gas_basis not in {"reported_total_wet", "reported_dry_mass"}:
        raise ConfigurationError(f"Unsupported gas_flow_basis: {gas_basis!r}")
    physical = values.get("physical_input_file")
    if physical is not None and not isinstance(physical, str):
        raise ConfigurationError("case.physical_input_file must be a path string")
    if source is None and physical is not None:
        source = "physical_input_file"
    if not isinstance(source, str) or not source.strip():
        raise ConfigurationError("case.source is required")
    source = source.strip()
    if source not in {"C_cases_data", "C_cases_campaign_inputs", "NCCC_Data", "NCCC_2014_cases", "NCCC_2017_cases", "SRP_method_cases"}:
        source_path = Path(source)
        if not source_path.is_absolute():
            source_path = _ROOT / source_path
        source = str(source_path.resolve())
    if physical is not None:
        physical_path = Path(physical)
        if not physical_path.is_absolute():
            physical_path = _ROOT / physical_path
        physical = str(physical_path.resolve())
        if source == str((_ROOT / "physical_input_file").resolve()):
            source = physical
        if case_id is None and physical_path.is_file():
            try:
                payload = json.loads(physical_path.read_text(encoding="utf-8"))
                physical_inputs = payload.get("physical_inputs") if isinstance(payload, Mapping) else None
                if isinstance(physical_inputs, Mapping):
                    case_id = physical_inputs.get("case_id")
            except (OSError, json.JSONDecodeError):
                case_id = None
    if not isinstance(case_id, str) or not case_id.strip():
        raise ConfigurationError("case.id is required")
    intercooling = None
    if "intercooling" in values:
        override = _section(values, "intercooling")
        if set(override) - {"intercooler_return_temperatures_k", "intercooler_draw_fractions"}:
            raise ConfigurationError("Unknown case.intercooling key")
        if any(not isinstance(v, (list, tuple)) for v in override.values()):
            raise ConfigurationError("case.intercooling values must be lists")
        intercooling = _freeze(override)
    return CaseRequest(source, case_id.strip(), data_type, vapor_mode, gas_basis, physical, intercooling)


def _physical_bed_counts(payload):
    physical = payload["physical_inputs"]
    if not isinstance(physical, Mapping):
        raise ConfigurationError("physical_inputs must be a mapping")
    row = payload.get("model_input_row") or {}
    if not isinstance(row, Mapping):
        raise ConfigurationError("model_input_row must be a mapping")
    counts = []
    for key, field, default, minimum in (("Beds", "beds", None, 1), ("Intercoolers", "intercoolers", 0, 0)):
        value = row.get(key, physical.get(field, default))
        if type(value) not in (int, float) or not math.isfinite(value) or int(value) != value or value < minimum:
            requirement = "positive integer bed count" if minimum else "nonnegative integer intercooler count"
            raise ConfigurationError(f"physical_inputs must declare a {requirement}")
        counts.append(int(value))
    return tuple(counts)


def _check_seven_state_case(config):
    settings = dict(config.numerics.settings)
    thermo_model = config.model.thermo_model
    intercooler_model = settings.get("intercooler_model")
    if (config.numerics.method != "scipy-bvp"
            or not (thermo_model in ENRTL_PRESETS or settings.get("jacobian_mode") == "native"
                    or intercooler_model == "pumparound_temperature_approach")):
        return
    from mea_absorption_column.column import _case_frame, _physical_payload
    from mea_absorption_column.misc.Convert_Data import _table_bed_counts

    try:
        payload = _physical_payload(config)
        if payload is not None:
            beds, intercoolers = _physical_bed_counts(payload)
        else:
            frame, _ = _case_frame(config)
            beds, intercoolers = _table_bed_counts(frame.iloc[0])
    except ConfigurationError:
        raise
    except (ValueError, TypeError, IndexError, OverflowError, OSError) as error:
        raise ConfigurationError(f"Cannot read seven-state case bed counts: {error}") from error
    if thermo_model == "epcsaft_reactive_nine":
        set_seven_state_thermal_default(settings, settings.get("energy_model"))
    check_seven_state_staging(config.numerics.method, thermo_model, settings, beds, intercoolers,
                              intercooler_model=intercooler_model)


def _conserved_intercooling(config, payload):
    beds, count = _physical_bed_counts(payload)
    override = config.case.as_dict().get("intercooling")
    if not count and not override:
        return {}
    if count != beds - 1 or count == 0:
        raise ConfigurationError("Intercoolers must equal Beds - 1 for an intercooled column")
    if (config.numerics.method != "trapezoidal" or config.design
            or "source_homotopy_initial_step" in dict(config.numerics.settings)):
        raise ConfigurationError("Coolers require trapezoidal collocation without source homotopy or design")
    low, high = (config.solvent.transport["execution_policy"]["temperature_bounds_k"] if config.solvent
                 else DEFAULT_CONSERVED_TEMPERATURE_BOUNDS_K)
    coolers = {}
    for key in ("intercooler_draw_fractions", "intercooler_return_temperatures_k"):
        values = (override or {}).get(key, payload["physical_inputs"].get(key))
        if not isinstance(values, (list, tuple)) or len(values) != count:
            raise ConfigurationError(f"{key} needs one value per cooler, top first")
        if any(type(v) not in (int, float) or not math.isfinite(v)
               or not (0 <= v <= 1 if key == "intercooler_draw_fractions" else low < v < high) for v in values):
            raise ConfigurationError(f"{key} contains a value outside its physical bounds")
        coolers[key] = list(values)
    return coolers


def _numeric(request: Mapping[str, Any], thermo_model: str) -> NumericConfig:
    values = dict(request)
    settings = values.pop("solver_settings", values.pop("settings", {}))
    method = values.pop("method", "single")
    if method == "finite-difference":
        method = "finite"
    if values:
        raise ConfigurationError(f"Unknown numerics keys: {sorted(values)}")
    if method not in _METHOD_DEFAULTS:
        raise ConfigurationError(f"Unsupported seven-state method: {method!r}")
    if not isinstance(settings, Mapping):
        raise ConfigurationError("numerics.solver_settings must be a table/mapping")
    settings = dict(settings)
    enrtl_settings = {"liquid_density_source", "energy_model", "water_transfer_source", "inlet_humidity_source",
                      "water_vaporization_enthalpy"} if thermo_model in (*ENRTL_PRESETS, "epcsaft_reactive_nine") else set()
    unknown = set(settings) - set(_METHOD_DEFAULTS[method]) - _COMMON_NUMERIC_KEYS - enrtl_settings
    if unknown:
        raise ConfigurationError(f"Unknown or irrelevant solver settings: {sorted(unknown)}")
    if settings.get("co2_mass_transfer_model", "enhancement_factor") != "enhancement_factor":
        raise ConfigurationError("seven_state_legacy requires co2_mass_transfer_model='enhancement_factor'")
    settings.setdefault("co2_mass_transfer_model", "enhancement_factor")
    if settings.get("jacobian_mode") == "native":
        if method != "scipy-bvp" or thermo_model != "epcsaft_reactive_nine":
            raise ConfigurationError("native seven-state Jacobian requires unstaged scipy-bvp and nine-species ePC-SAFT")
        if settings.get("enhancement_type", "explicit") != "explicit":
            raise ConfigurationError("native seven-state Jacobian requires explicit enhancement")
        if (settings.get("energy_model") != "epcsaft" or settings.get("thermal_state_mode", "temperature") != "temperature"
                or settings.get("co2_flux_mode", "bidirectional") != "bidirectional"
                or settings.get("co2_vapor_basis", "reduced") != "reduced" or settings.get("gas_velocity_area_exponent")):
            raise ConfigurationError(
                "native seven-state preset Jacobian requires ePC-SAFT energy, temperature states, "
                "bidirectional flux, reduced vapor fugacity and no gas-velocity area tuning"
            )
    if (settings.get("thermal_state_mode", "enthalpy") != "enthalpy"
            and settings.get("energy_model") not in ("van_t_hoff", "epcsaft")):
        raise ConfigurationError("seven_state_legacy uses its enthalpy state layout")
    if settings.get("transform_mode") not in {None, "raw", "bounded_guarded_raw_state"}:
        raise ConfigurationError("Unsupported seven-state transform_mode")
    if settings.get("co2_flux_mode") not in {None, "bidirectional", "forward_only", "absorption_only"}:
        raise ConfigurationError("Unsupported co2_flux_mode")
    if settings.get("enhancement_type") not in {None, "explicit", "implicit"}:
        raise ConfigurationError("Unsupported enhancement_type")
    resolved = dict(_METHOD_DEFAULTS[method])
    resolved.update(settings)
    integer_keys = {"mesh_points", "max_nodes", "maxiter", "maxfev", "reactive_max_loading_steps"}
    positive_keys = {"mesh_points", "max_nodes", "maxiter", "maxfev", "tol", "bc_tol", "fatol", "ivp_rtol", "ivp_atol", "mass_transfer_factor", "heat_transfer_factor", "eta_psi"}
    for key, value in resolved.items():
        if key == "verbose":
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigurationError("numerics.solver_settings.verbose must be a nonnegative integer")
        elif key in integer_keys:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ConfigurationError(f"numerics.solver_settings.{key} must be a positive integer")
        elif key in positive_keys:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ConfigurationError(f"numerics.solver_settings.{key} must be finite and positive")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ConfigurationError(f"numerics.solver_settings.{key} must be finite")
    for key in (
        "guard_rhs", "strict_domain_guards", "return_profiles", "return_internal_profile",
        "profile_pngs", "profile_csvs", "reactive_reuse_states", "seed_from_shooting",
        "seed_from_collapsed", "seed_from_henry", "use_finite_jacobian",
    ):
        if key in resolved and not isinstance(resolved[key], bool):
            raise ConfigurationError(f"numerics.solver_settings.{key} must be boolean")
    if resolved.get("intercooler_model") not in {None, "liquid_temperature_reset", "pumparound_temperature_approach"}:
        raise ConfigurationError("Unsupported intercooler_model")
    if resolved.get("capture_correction_model") not in {None, "nccc_linear"}:
        raise ConfigurationError("Unsupported capture_correction_model")
    if resolved.get("max_runtime_s") is not None:
        value = resolved["max_runtime_s"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ConfigurationError("numerics.solver_settings.max_runtime_s must be finite and positive")
    bounds = resolved.get("gas_velocity_area_bounds")
    if bounds is not None:
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ConfigurationError("gas_velocity_area_bounds must contain two values")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in bounds):
            raise ConfigurationError("gas_velocity_area_bounds must contain finite positive values")
    for key in (
        "multistart_capture_guesses", "multistart_mass_transfer_factors",
        "multistart_intercooler_strengths", "multistart_co2_flux_modes",
    ):
        if key in resolved:
            values = resolved[key]
            if not isinstance(values, (list, tuple)) or not values:
                raise ConfigurationError(f"numerics.solver_settings.{key} must be a nonempty sequence")
            if key == "multistart_co2_flux_modes":
                if any(value not in {"bidirectional", "forward_only", "absorption_only"} for value in values):
                    raise ConfigurationError(f"Unsupported values in {key}")
            elif any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
                raise ConfigurationError(f"{key} must contain finite numeric values")
    return NumericConfig(method, _freeze(resolved))


def _conserved_numeric(request: Mapping[str, Any]) -> NumericConfig:
    """Resolve only the settings consumed by the native conserved methods."""
    values = dict(request)
    settings = values.pop("solver_settings", values.pop("settings", {}))
    method = values.pop("method", TWELVE_DEFAULT_METHOD)
    direct_nodes = values.pop("nodes", None)
    if values:
        raise ConfigurationError(f"Unknown numerics keys: {sorted(values)}")
    if method not in TWELVE_METHODS:
        raise ConfigurationError(f"Unsupported twelve-state method: {method!r}")
    if not isinstance(settings, Mapping):
        raise ConfigurationError("numerics.solver_settings must be a table/mapping")
    defaults = {"nodes": 11, "quadrature_points": 9, "tolerance": 1.0e-7, "max_iterations": 20}
    settings = dict(settings)
    homotopy = {"source_homotopy_initial_step", "source_homotopy_min_step"}
    configured_homotopy = homotopy & set(settings)
    if configured_homotopy and (configured_homotopy != homotopy or method != "trapezoidal"):
        raise ConfigurationError("Source homotopy requires both step settings and trapezoidal differences")
    if direct_nodes is not None:
        if "nodes" in settings:
            raise ConfigurationError("nodes must be supplied either directly or in solver_settings")
        settings["nodes"] = direct_nodes
    override_keys = {"reactive_loading_anchor", "reactive_max_log_loading_step", "reactive_max_loading_steps", "end_clustering", "liquid_density_source"}
    override_keys.update({"liquid_viscosity_multiplier", "liquid_co2_diffusivity_multiplier", "liquid_co2_transfer_multiplier"})
    override_keys.update({"film_cells", "film_rate_multiplier", "film_mobility_power", "film_gondal_enabled"})
    override_keys.update({"liquid_heat_resistance", "liquid_heat_film_temperature"})
    unknown = set(settings) - set(defaults) - override_keys - homotopy
    if unknown:
        raise ConfigurationError(f"Unknown or irrelevant conserved solver settings: {sorted(unknown)}")
    resolved = dict(defaults)
    resolved.update(settings)
    integer_keys = {"nodes", "quadrature_points", "max_iterations", "reactive_max_loading_steps", "film_cells"}
    for key, value in resolved.items():
        if key == "film_gondal_enabled":
            if not isinstance(value, bool):
                raise ConfigurationError("film_gondal_enabled must be boolean")
        elif key == "film_mobility_power":
            if isinstance(value, bool) or value not in (-1, 0, 1):
                raise ConfigurationError("film_mobility_power must be -1, 0 or 1")
        elif key == "liquid_heat_resistance":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ConfigurationError("liquid_heat_resistance must be finite and nonnegative")
        elif key == "liquid_heat_film_temperature":
            if value not in ("bulk", "interface"):
                raise ConfigurationError("liquid_heat_film_temperature must be bulk or interface")
        elif key == "liquid_density_source":
            if value not in ("solved_state", "correlation"):
                raise ConfigurationError("liquid_density_source must be solved_state or correlation")
        elif key in integer_keys:
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ConfigurationError(f"numerics.solver_settings.{key} must be an integer >= 2")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ConfigurationError(f"numerics.solver_settings.{key} must be finite and positive")
    if resolved["quadrature_points"] < 2:
        raise ConfigurationError("numerics.solver_settings.quadrature_points must be >= 2")
    if resolved.get("end_clustering", 1) > 1:
        raise ConfigurationError("numerics.solver_settings.end_clustering must lie in (0, 1]")
    if method == "central" and resolved["nodes"] < 3:
        raise ConfigurationError("central conserved differences require at least three nodes")
    if configured_homotopy and not (0 < resolved["source_homotopy_min_step"] <= resolved["source_homotopy_initial_step"] <= 1):
        raise ConfigurationError("Source homotopy requires 0 < minimum step <= initial step <= 1")
    return NumericConfig(method, _freeze(resolved))


def _execution(request: Mapping[str, Any]) -> ExecutionConfig:
    values = dict(request)
    unknown = set(values) - {"output_dir", "wall_limit_s", "threads", "process_isolation", "cache_policy", "resume", "retry"}
    if unknown:
        raise ConfigurationError(f"Unknown execution keys: {sorted(unknown)}")
    output_dir = values.get("output_dir")
    wall = values.get("wall_limit_s")
    threads = values.get("threads", 1)
    if output_dir is not None and (not isinstance(output_dir, str) or not output_dir.strip()):
        raise ConfigurationError("execution.output_dir must be a nonempty path string")
    if output_dir is not None:
        output_dir = str(Path(output_dir).expanduser().resolve())
    if wall is not None and (not isinstance(wall, (int, float)) or isinstance(wall, bool) or not math.isfinite(wall) or wall <= 0):
        raise ConfigurationError("execution.wall_limit_s must be a finite positive number")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads != 1:
        raise ConfigurationError("execution.threads currently supports only serial execution (1)")
    process_isolation = values.get("process_isolation", False)
    if not isinstance(process_isolation, bool):
        raise ConfigurationError("execution.process_isolation must be boolean")
    cache_policy = values.get("cache_policy", "legacy_explicit")
    if cache_policy not in {"legacy_explicit", "disabled"}:
        raise ConfigurationError(f"Unsupported cache policy: {cache_policy!r}")
    if cache_policy == "disabled" and not process_isolation:
        raise ConfigurationError("cache_policy='disabled' requires process_isolation=true")
    resume = values.get("resume", False)
    retry = values.get("retry", False)
    if not isinstance(resume, bool) or not isinstance(retry, bool):
        raise ConfigurationError("execution.resume and execution.retry must be boolean")
    if retry and not resume:
        raise ConfigurationError("execution.retry requires execution.resume=true")
    return ExecutionConfig(output_dir, None if wall is None else float(wall), threads, process_isolation, cache_policy, resume, retry)


def _acceptance(request: Mapping[str, Any]) -> AcceptanceConfig:
    values = dict(request)
    unknown = set(values) - {"numerical", "physical", "boundary_residual_max", "capture_error_max_pct"}
    if unknown:
        raise ConfigurationError(f"Unknown acceptance keys: {sorted(unknown)}")
    numerical = values.get("numerical", "solver_termination_and_original_equations")
    physical = values.get("physical", "not_evaluated")
    if numerical != "solver_termination_and_original_equations":
        raise ConfigurationError("Only solver_termination_and_original_equations is implemented")
    if physical != "not_evaluated":
        raise ConfigurationError("Physical acceptance is not implemented for seven_state_legacy")
    for name in ("boundary_residual_max", "capture_error_max_pct"):
        value = values.get(name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
            raise ConfigurationError(f"acceptance.{name} must be finite and nonnegative")
    return AcceptanceConfig(numerical, physical, values.get("boundary_residual_max"), values.get("capture_error_max_pct"))


def _conserved_acceptance(request: Mapping[str, Any]) -> AcceptanceConfig:
    values = dict(request)
    unknown = set(values) - {"numerical", "physical", "boundary_residual_max", "capture_error_max_pct"}
    if unknown:
        raise ConfigurationError(f"Unknown acceptance keys: {sorted(unknown)}")
    numerical = values.get("numerical", "conserved_original_equations")
    physical = values.get("physical", "not_evaluated")
    if numerical not in {"conserved_original_equations", "solver_termination_and_original_equations"}:
        raise ConfigurationError("Unsupported conserved numerical acceptance")
    if physical not in {"not_evaluated", "exploratory_not_evaluated"}:
        raise ConfigurationError("Conserved physical acceptance is exploratory and cannot be marked implemented")
    for name in ("boundary_residual_max", "capture_error_max_pct"):
        if values.get(name) is not None:
            raise ConfigurationError(f"twelve_state_conserved does not consume acceptance.{name}")
    return AcceptanceConfig(numerical, physical)


def _dependencies(request: Mapping[str, Any]) -> DependencyConfig:
    values = dict(request)
    unknown = set(values) - {"dataset", "mobility_law", "thermal_reference", "references", "thermodynamics_input", "transport_input", "input_hashes"}
    if unknown:
        raise ConfigurationError(f"Unknown dependencies keys: {sorted(unknown)}")
    refs = values.get("references", ())
    if not isinstance(refs, (list, tuple)) or any(not isinstance(item, str) for item in refs):
        raise ConfigurationError("dependencies.references must be a sequence of strings")
    for name in ("dataset", "mobility_law", "thermal_reference", "thermodynamics_input", "transport_input"):
        value = values.get(name)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ConfigurationError(f"dependencies.{name} must be a nonempty string")
    if bool(values.get("thermodynamics_input")) != bool(values.get("transport_input")):
        raise ConfigurationError("Both solvent input documents are required")
    if values.get("input_hashes") and not values.get("thermodynamics_input"):
        raise ConfigurationError("Input hashes require both solvent declarations")
    if not isinstance(values.get("input_hashes", {}), Mapping):
        raise ConfigurationError("dependencies.input_hashes must map paths to hashes")
    return DependencyConfig(values.get("dataset"), values.get("mobility_law"), values.get("thermal_reference"), tuple(refs),
                            values.get("thermodynamics_input"), values.get("transport_input"), tuple(sorted(values.get("input_hashes", {}).items())))


def _column_grid(height, nodes, clustering=None):
    """Uniform nodes, or blended toward cosine nodes to resolve inlet layers."""
    xi = np.linspace(0.0, 1.0, nodes)
    if clustering is None:
        return height * xi
    grid = height * ((1 - clustering) * xi + clustering * (1 - np.cos(np.pi * xi)) / 2)
    grid[0], grid[-1] = 0.0, height
    return grid


def _linear_absorption_temperatures(xi, liquid_feed_k, vapor_feed_k, bulge_k, bounds):
    bulge = (4.0 * xi * (1.0 - xi)) * bulge_k
    liquid = liquid_feed_k + bulge
    vapor = (1.0 - xi) * vapor_feed_k + xi * liquid_feed_k + bulge
    minimum, maximum = bounds
    if not np.all((minimum < liquid) & (liquid < maximum) & (minimum < vapor) & (vapor < maximum)):
        raise ConfigurationError(
            f"linear_absorption temperature_bulge_k requires both temperatures strictly inside "
            f"{minimum:g}–{maximum:g} K at every node"
        )
    return liquid, vapor


def resolve_column_config(request: Mapping[str, Any]) -> ColumnConfig:
    """Resolve declarations before native evaluation or solver construction.

    Optional design inlet_parameters follow the case's liquid feed order, then
    vapor feed order, liquid and vapor temperatures [K], and pressure [Pa].
    capture_target is a fraction and initial_scale defaults to 1.
    """
    if not isinstance(request, Mapping):
        raise ConfigurationError("Column configuration must be a mapping")
    allowed = {
        "schema_version", "preset", "case", "model", "numerics", "initialization",
        "acceptance", "execution", "dependencies", "engine", "resolved_config_sha256", "design",
    }
    unknown = set(request) - allowed
    if unknown:
        raise ConfigurationError(f"Unknown column configuration keys: {sorted(unknown)}")
    if request.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ConfigurationError(f"Unsupported schema_version: {request.get('schema_version')!r}")
    preset = request.get("preset", TWELVE_PRESET)
    if preset not in {SEVEN_PRESET, TWELVE_PRESET}:
        raise ConfigurationError(f"Unknown absorber preset: {preset!r}")
    case_values = dict(_section(request, "case"))
    model_values = dict(_section(request, "model"))
    dependencies = _dependencies(_section(request, "dependencies"))
    solvent = None
    if dependencies.thermodynamics_input and preset != TWELVE_PRESET:
        raise ConfigurationError("Declared inputs require the twelve-state route")
    if dependencies.thermodynamics_input:
        from mea_absorption_column.Thermodynamics.epcsaft_v02 import MEA_COMPONENT_IDS
        from mea_absorption_column.Thermodynamics.solvent_inputs import SolventInputs, SolventRefusal
        solvent = SolventInputs(dependencies.thermodynamics_input, dependencies.transport_input)
        case_values.setdefault('physical_input_file', str(solvent.case_path))
        if not isinstance(case_values['physical_input_file'], str) or (
            (_ROOT / case_values['physical_input_file']).resolve() != solvent.case_path.resolve()
        ):
            raise ConfigurationError("Case input differs from the transport declaration")
        if solvent.mathematical:
            if any((dependencies.dataset, dependencies.thermal_reference, dependencies.references)):
                raise SolventRefusal('Mathematical phase cannot consume native parameter/caloric dependencies')
            hashes = tuple(sorted(solvent.hashes.items()))
            if dependencies.input_hashes and dependencies.input_hashes != hashes:
                raise SolventRefusal('Resolved mathematical inputs changed before execution')
            dependencies = replace(dependencies, input_hashes=hashes)
        else:
            selected = {'dataset': solvent.paths['parameters'].parent, 'thermal_reference': solvent.paths['calorics']}
            if any(getattr(dependencies, k) and Path(getattr(dependencies, k)).resolve() != v.resolve() for k, v in selected.items()):
                raise SolventRefusal('Conflicting thermodynamic asset selections')
            references = (solvent.paths["gas_parameters"], solvent.paths["calorics"])
            if dependencies.references and tuple(Path(path).resolve() for path in dependencies.references) != tuple(
                path.resolve() for path in references
            ):
                raise SolventRefusal("Conflicting reference assets in the solvent declarations")
            hashes = tuple(sorted(solvent.hashes.items()))
            if dependencies.input_hashes and dependencies.input_hashes != hashes:
                raise SolventRefusal("Resolved solvent inputs changed before execution")
            dependencies = replace(dependencies, input_hashes=hashes, dataset=str(solvent.paths["parameters"].parent),
                                   thermal_reference=str(solvent.paths["calorics"]),
                                   references=tuple(map(str, references)))
    numerics_request = _section(request, "numerics")
    if model_values.get("thermo_model") in ENRTL_PRESETS:
        default_method = TWELVE_DEFAULT_METHOD if preset == TWELVE_PRESET else "single"
        enrtl_settings = numerics_request.get("solver_settings", numerics_request.get("settings", {}))
        if preset == TWELVE_PRESET and solvent and isinstance(enrtl_settings, Mapping):
            enrtl_settings = {"liquid_density_source": solvent.transport["hydraulic_density"], **enrtl_settings}
        check_enrtl_options(model_values.get("thermo_model"), numerics_request.get("method", default_method),
                            enrtl_settings, conserved=preset == TWELVE_PRESET,
                            film=model_values.get("film_model", "enhancement_factor"))
    if preset != TWELVE_PRESET and "intercooling" in case_values:
        raise ConfigurationError("case.intercooling requires twelve_state_conserved")
    case = _case(case_values)
    if preset == TWELVE_PRESET:
        film_model = model_values.get("film_model", "equilibrium_manifold")
        if film_model not in TWELVE_FILMS:
            raise ConfigurationError(
                "twelve_state_conserved model.film_model must be "
                "'equilibrium_manifold', 'enhancement_reference', 'finite_rate_film', or 'species_film'"
            )
        if film_model in ("enhancement_reference", "species_film") and dependencies.mobility_law is not None:
            raise ConfigurationError(f"{film_model} does not consume dependencies.mobility_law")
        mathematical = solvent is not None and solvent.mathematical
        if (
            solvent and not mathematical and film_model == "enhancement_reference"
            and tuple(solvent.species[:5]) != MEA_COMPONENT_IDS[:5]
        ):
            raise ConfigurationError("The enhancement reference requires the original MEA species order")
        if mathematical:
            if film_model != 'equilibrium_manifold' or dependencies.mobility_law not in (None,'harmonic_mean_onsager_v1'):
                raise SolventRefusal('Mathematical phase requires the declared harmonic-mean film')
            dependencies = replace(dependencies, mobility_law='harmonic_mean_onsager_v1')
        else:
            dependencies = replace(
                dependencies,
                dataset=dependencies.dataset or _REACTIVE_DATASET,
                mobility_law=(dependencies.mobility_law or "harmonic_mean_onsager_v1")
                if film_model not in ("enhancement_reference", "species_film") else None,
                thermal_reference=dependencies.thermal_reference or f"{_REACTIVE_DATASET}/ideal-gas-thermochemistry.json",
                references=dependencies.references or (
                    f"{_NEUTRAL_VAPOR_DATASET}/parameters.json",
                    f"{_REACTIVE_DATASET}/ideal-gas-thermochemistry.json",
                ),
            )
            if film_model not in ("enhancement_reference", "species_film") and dependencies.mobility_law != "harmonic_mean_onsager_v1":
                raise ConfigurationError("twelve_state_conserved requires mobility_law='harmonic_mean_onsager_v1'")
            if len(dependencies.references) != 2:
                raise ConfigurationError("twelve_state_conserved requires neutral-vapor parameter and reference assets")
        expected = {
            "formulation": "twelve_state_conserved",
            "thermo_model": "mathematical_neutral" if mathematical else "reactive_epcsaft",
            "film_model": film_model,
            "energy_model": "mathematical_total_enthalpy" if mathematical else "native_total_enthalpy",
            "pressure_model": "prescribed_gradient" if mathematical else "hydraulic_pressure_drop",
            "layout": "twelve_conserved",
            "coordinate": "physical_height",
        }
        if model_values.get("thermo_model") in ENRTL_PRESETS:
            if solvent is None or mathematical or set(solvent.feeds) != {"carbon-dioxide", "monoethanolamine", "water"}:
                raise ConfigurationError("Six-species eNRTL requires declared MEA column inputs")
            expected.update(thermo_model=model_values["thermo_model"], energy_model="van_t_hoff")
        if film_model == "finite_rate_film":
            basis = model_values.get("henry_basis", "n2o_analogy")
            if basis not in ("n2o_analogy", "epcsaft_free_co2"):
                raise ConfigurationError("finite_rate_film requires n2o_analogy or epcsaft_free_co2")
            expected["henry_basis"] = basis
            if not isinstance(model_values.get("mea_diffusivity_anchors", False), bool):
                raise ConfigurationError("model.mea_diffusivity_anchors must be boolean")
            expected["mea_diffusivity_anchors"] = model_values.get("mea_diffusivity_anchors", False)
    else:
        thermo_model = model_values.get("thermo_model", "ideal_henry")
        if thermo_model not in (*SEVEN_THERMO_MODELS, *ENRTL_PRESETS):
            raise ConfigurationError(f"Unsupported seven-state thermodynamic model: {thermo_model!r}")
        seven_settings = numerics_request.get("solver_settings", numerics_request.get("settings", {}))
        if not isinstance(seven_settings, Mapping):
            raise ConfigurationError("numerics.solver_settings must be a table/mapping")
        energy = seven_settings.get("energy_model")
        native_energy = energy in ("van_t_hoff", "epcsaft")
        expected = {
            "formulation": "seven_state",
            "thermo_model": thermo_model,
            "film_model": "enhancement_factor",
            "energy_model": energy if native_energy else "empirical_enthalpy",
            "pressure_model": "constant",
            "layout": "seven_temperature" if native_energy else "seven_enthalpy",
            "coordinate": "normalized_height",
        }
    for name, value in model_values.items():
        if name not in expected:
            raise ConfigurationError(f"Unknown model key: {name}")
        if value != expected[name]:
            raise ConfigurationError(f"{preset} fixes model.{name}={expected[name]!r}; got {value!r}")
    model = ModelConfig(**expected)
    numerics = _conserved_numeric(numerics_request) if preset == TWELVE_PRESET else _numeric(numerics_request, model.thermo_model)
    design = dict(_section(request, "design"))
    if "design" in request:
        if "source_homotopy_initial_step" in dict(numerics.settings):
            raise ConfigurationError("Design does not support source homotopy")
        if preset != TWELVE_PRESET or model.film_model != "equilibrium_manifold" or numerics.method not in {"upwind", "trapezoidal"}:
            raise ConfigurationError("Design requires a twelve-state equilibrium-manifold upwind or trapezoidal method")
        if set(design) - {"capture_target", "scale_bounds", "initial_scale", "inlet_parameters", "fd_relative_step"}:
            raise ConfigurationError("Unknown design settings")
        bounds = design.get("scale_bounds")
        target, start = design.get("capture_target"), design.get("initial_scale", 1.)
        def positive(value):
            return type(value) in (int, float) and math.isfinite(value) and value > 0.
        if "fd_relative_step" in design and not positive(design["fd_relative_step"]):
            raise ConfigurationError("Design fd_relative_step must be finite and positive")
        if not positive(target) or target >= 1. or not positive(start):
            raise ConfigurationError("Design needs 0 < capture_target < 1 and a positive initial_scale")
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not all(map(positive, bounds)) or bounds[0] >= bounds[1] or not bounds[0] <= start <= bounds[1]):
            raise ConfigurationError("Design needs increasing positive scale_bounds containing initial_scale")
        if "inlet_parameters" in design:
            values = design["inlet_parameters"]
            count = len(solvent.feeds) + len(solvent.gas) + 3 if solvent else 10
            if not isinstance(values, (tuple, list)) or len(values) != count or not all(map(positive, values)):
                raise ConfigurationError(f"Design needs {count} positive inlet_parameters in feed, temperature, pressure order")
        design["initial_scale"] = start
    init_values = _section(request, "initialization")
    if set(init_values) - {"policy", "values"}:
        raise ConfigurationError(f"Unknown initialization keys: {sorted(set(init_values) - {'policy', 'values'})}")
    init_payload = init_values.get("values", {})
    if not isinstance(init_payload, Mapping):
        raise ConfigurationError("initialization.values must be a table/mapping")
    init_payload = dict(init_payload)
    default_policy = "case_declared_native_inputs" if preset == TWELVE_PRESET else "legacy_capture_temperature_guesses"
    policy = init_values.get("policy", default_policy)
    linear_keys = {"capture_fraction", "temperature_bulge_k"}
    linear = policy == "linear_absorption"
    supplied = numerics.as_dict()["solver_settings"]
    if preset == TWELVE_PRESET and linear:
        if "retained_profile" in init_payload or film_model == "species_film" or "source_homotopy_initial_step" in supplied:
            raise ConfigurationError("linear_absorption cannot be combined with retained_profile, species_film, or source homotopy")
        if not linear_keys <= set(init_payload):
            raise ConfigurationError("linear_absorption requires capture_fraction and temperature_bulge_k")
    if solvent:
        density = solvent.transport['hydraulic_density']
        if density == 'correlation' and 'liquid_density_source' not in supplied:
            supplied['liquid_density_source'] = density
            numerics = replace(numerics, settings=_freeze(supplied))
        if (supplied['quadrature_points'] != solvent.transport['quadrature_points'] or
                supplied.get('liquid_density_source', 'solved_state') != density):
            raise SolventRefusal('Numerical quadrature/density selection disagrees with declared inputs')
        declared_init_keys = linear_keys if linear else {"retained_profile"}
        if any(k.startswith('reactive_') for k in supplied) or set(init_payload) - declared_init_keys:
            raise ConfigurationError('Declared continuation/initialization policy cannot be overridden')
    if preset == TWELVE_PRESET:
        if "interface_bracket" in init_payload:
            raise ConfigurationError("initialization.values.interface_bracket is not consumed by conserved preparation")
        if "retained_profile" in init_payload and "source_homotopy_initial_step" in supplied:
            raise ConfigurationError("Retained profiles cannot replace the exact source-homotopy start")
        if film_model != "finite_rate_film" and any(supplied.get(key, 1.) != 1. for key in (
            "liquid_viscosity_multiplier", "liquid_co2_diffusivity_multiplier", "liquid_co2_transfer_multiplier",
        )):
            raise ConfigurationError("Liquid transport multipliers require the finite-rate film")
        if film_model in ("finite_rate_film", "species_film") and solvent and tuple(solvent.roles["amines"]) != ("monoethanolamine",):
            raise ConfigurationError(f"{film_model} requires the supported aqueous MEA transport")
        if supplied.get("liquid_heat_resistance", 0) and (
            film_model not in ("finite_rate_film", "species_film") or mathematical or design
            or (solvent and solvent.species[1] != "monoethanolamine")
        ):
            raise ConfigurationError("Finite liquid heat resistance requires the native aqueous MEA film")
        if supplied.get("liquid_heat_film_temperature") == "interface" and (
            film_model != "species_film" or not supplied.get("liquid_heat_resistance")
        ):
            raise ConfigurationError("Interface film properties require species film and finite heat resistance")
        film_keys = {k for k in supplied if k.startswith("film_")}
        if film_model == "species_film":
            if numerics.method != "trapezoidal" or design or "source_homotopy_initial_step" in supplied:
                raise ConfigurationError("Species film requires a matched native MEA trapezoidal column")
            if not {"film_cells", "film_rate_multiplier"} <= film_keys or "retained_profile" not in init_payload:
                raise ConfigurationError("Species film requires film cells, a frozen rate multiplier, and a matched reduced profile")
        elif film_keys:
            raise ConfigurationError("Species film settings require model.film_model=species_film")
    if preset == TWELVE_PRESET:
        if policy not in TWELVE_INITIALIZATIONS:
            raise ConfigurationError("twelve_state_conserved initialization requires case_declared_native_inputs or linear_absorption")
        controls = {"loading_anchor", "max_log_loading_step", "max_loading_steps"}
        unknown_init = set(init_payload) - controls - (linear_keys if linear else {"retained_profile"})
    else:
        if policy != "legacy_capture_temperature_guesses":
            raise ConfigurationError("Only legacy_capture_temperature_guesses is implemented")
        unknown_init = set(init_payload) - {"co2_capture_guess_pct", "h2o_capture_guess_pct"}
    if unknown_init:
        raise ConfigurationError(f"Unknown initialization values: {sorted(unknown_init)}")
    for key, value in init_payload.items():
        if key == "retained_profile":
            if not isinstance(value, str) or not value:
                raise ConfigurationError("initialization.values.retained_profile must be an existing file path")
            path = Path(value)
            path = (path if path.is_absolute() else _ROOT / path).resolve()
            if not path.is_file():
                raise ConfigurationError("initialization.values.retained_profile must be an existing file path")
            init_payload[key] = str(path)
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ConfigurationError(f"initialization.values.{key} must be finite numeric")
        if key == "capture_fraction" and not 0 <= value < 1:
            raise ConfigurationError("initialization.values.capture_fraction must be in [0, 1)")
        if key in {"loading_anchor", "max_log_loading_step"} and value <= 0:
            raise ConfigurationError(f"initialization.values.{key} must be positive")
        if key == "max_loading_steps" and (not isinstance(value, int) or value < 1):
            raise ConfigurationError("initialization.values.max_loading_steps must be a positive integer")
    if preset == TWELVE_PRESET:
        if case.physical_input_file is None or Path(case.physical_input_file).suffix.lower() != ".json":
            raise ConfigurationError("twelve_state_conserved requires a physical_input_file JSON")
        try:
            physical_payload = solvent.case if solvent else json.loads(Path(case.physical_input_file).read_text(encoding="utf-8"))
            physical = physical_payload["physical_inputs"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ConfigurationError("twelve_state_conserved requires readable physical_inputs JSON") from error
        if not isinstance(physical, Mapping):
            raise ConfigurationError("twelve_state_conserved requires a physical_inputs mapping")
    if linear:
        try:
            height = float(physical["height_m"])
            liquid_feed_k = float(physical["liquid_temperature_k"])
            vapor_feed_k = float(physical["vapor_temperature_k"])
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ConfigurationError("linear_absorption requires physical input JSON with packed height and feed temperatures") from error
        if not math.isfinite(height) or height <= 0:
            raise ConfigurationError("linear_absorption requires a finite positive packed height")
        bounds = (solvent.transport["execution_policy"]["temperature_bounds_k"] if solvent
                  else DEFAULT_CONSERVED_TEMPERATURE_BOUNDS_K)
        xi = _column_grid(height, supplied["nodes"], supplied.get("end_clustering")) / height
        _linear_absorption_temperatures(xi, liquid_feed_k, vapor_feed_k, init_payload["temperature_bulge_k"], bounds)
    initialization = InitializationConfig(policy, _freeze(init_payload))
    engine_request = _section(request, "engine")
    execution = _execution(_section(request, "execution"))
    if preset == TWELVE_PRESET:
        if execution.cache_policy != "legacy_explicit":
            raise ConfigurationError("twelve_state_conserved does not support disabling native caches")
        if execution.resume or execution.retry:
            raise ConfigurationError("twelve_state_conserved does not support resume or retry")
    default_engine_record = _default_engine().as_dict()
    wire_roundtrip_default = (
        request.get("resolved_config_sha256") is not None
        and engine_request.get("required", False) in {False, True if model.thermo_model != "ideal_henry" else False}
        and all(engine_request.get(key, default_engine_record[key]) == default_engine_record[key]
                for key in ("wheel", "sha256", "commit", "python"))
    )
    engine_explicit = any(key in engine_request for key in ("wheel", "sha256", "commit", "python")) and not wire_roundtrip_default
    engine_required = bool(engine_request.get("required", False) or engine_explicit
                           or model.thermo_model != "ideal_henry")
    engine = _engine(engine_request, required=engine_required)
    if engine_explicit and not execution.process_isolation:
        raise ConfigurationError("explicit Engine selection requires execution.process_isolation=true")
    config = ColumnConfig(
        preset=preset,
        case=case,
        model=model,
        numerics=numerics,
        initialization=initialization,
        acceptance=(_conserved_acceptance(_section(request, "acceptance"))
                    if preset == TWELVE_PRESET else _acceptance(_section(request, "acceptance"))),
        execution=execution,
        dependencies=dependencies,
        engine=engine,
        solvent=solvent,
        design=_freeze(design),
    )
    if preset == TWELVE_PRESET:
        _conserved_intercooling(config, physical_payload)
    else:
        _check_seven_state_case(config)
    expected_fingerprint = request.get("resolved_config_sha256")
    if expected_fingerprint is not None:
        if not isinstance(expected_fingerprint, str) or expected_fingerprint != config.resolved_config_sha256:
            raise ConfigurationError("resolved_config_sha256 does not match the canonical configuration")
    return config


def verify_engine(engine: EngineConfig) -> dict[str, Any]:
    """Verify configured wheel bytes before a native worker is allowed to run."""
    result = {
        "wheel": engine.wheel,
        "expected_sha256": engine.sha256,
        "actual_sha256": None,
        "expected_commit": engine.commit,
        "commit": engine.commit,
        "python": engine.python,
        "required": engine.required,
        "platform": platform.platform(),
        "status": "not_required",
    }
    if not engine.required and (engine.wheel is None or engine.sha256 is None or not Path(engine.wheel).is_file()):
        result["status"] = "not_required"
        return result
    if engine.wheel is None or engine.sha256 is None:
        raise CapabilityRefusal("Configured native execution lacks an immutable wheel path and SHA-256")
    path = Path(engine.wheel)
    if not path.is_file():
        raise CapabilityRefusal(f"Configured Engine wheel is unavailable: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    result["actual_sha256"] = actual
    if actual != engine.sha256:
        raise CapabilityRefusal(f"Engine wheel SHA-256 mismatch: expected {engine.sha256}, got {actual}")
    result["status"] = "verified"
    return result


def default_engine(*, required: bool = False) -> EngineConfig:
    return replace(_default_engine(), required=required)


def _normalise_archive_sha256(value: Any) -> str:
    if not isinstance(value, str):
        raise CapabilityRefusal("Installed Engine archive hash is not a string")
    value = value.lower()
    if value.startswith("sha256="):
        value = value.removeprefix("sha256=")
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise CapabilityRefusal("Installed Engine archive hash is not a SHA-256 digest")
    return value


def _installed_wheel_contents(wheel: Path, distribution) -> int:
    """Verify every non-RECORD wheel member against the installed distribution."""
    package_root = Path(distribution.locate_file("")).resolve()
    checked = 0
    try:
        with zipfile.ZipFile(wheel) as archive:
            members = [
                name for name in archive.namelist()
                if not name.endswith("/") and not name.endswith(".dist-info/RECORD")
            ]
            for name in members:
                installed = package_root.joinpath(*name.split("/"))
                if not installed.is_file() or installed.read_bytes() != archive.read(name):
                    raise CapabilityRefusal(
                        f"Installed epcsaft artifact differs from selected wheel member: {name}"
                    )
                checked += 1
    except (OSError, zipfile.BadZipFile) as exc:
        raise CapabilityRefusal("Selected Engine wheel cannot establish installed artifact contents") from exc
    if checked == 0:
        raise CapabilityRefusal("Selected Engine wheel contains no installable artifact members")
    return checked


def verify_worker_identity(expected: Mapping[str, Any]) -> dict[str, Any]:
    """Check the interpreter and wheel selected by a worker before native use."""
    required = {"wheel", "sha256", "python"} - set(expected)
    if required:
        raise CapabilityRefusal(f"Worker identity is incomplete: missing {sorted(required)}")
    expected_python_path = Path(expected["python"]).expanduser()
    expected_python = expected_python_path.resolve()
    if expected_python != Path(sys.executable).resolve():
        raise CapabilityRefusal(f"Prepared interpreter mismatch: expected {expected['python']}, running {sys.executable}")
    selected_prefix = (
        expected_python_path.parent.parent
        if expected_python_path.parent.name.lower() in {"bin", "scripts"}
        else expected_python_path.parent
    )
    selected_prefix = selected_prefix.resolve()
    if Path(sys.prefix).resolve() != selected_prefix or Path(sys.exec_prefix).resolve() != selected_prefix:
        raise CapabilityRefusal(
            f"Prepared interpreter environment mismatch: expected prefix {selected_prefix}, "
            f"running prefix {Path(sys.prefix).resolve()}"
        )
    identity = verify_engine(EngineConfig(
        expected.get("wheel"), expected.get("sha256"), expected.get("commit"), expected.get("python"), True
    ))
    try:
        module = importlib.import_module("epcsaft")
        distribution = importlib.metadata.distribution("epcsaft")
        version = distribution.version
        module_path = getattr(module, "__file__", None)
    except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
        raise CapabilityRefusal("Selected worker cannot import epcsaft") from exc
    if module_path is None:
        raise CapabilityRefusal("Selected worker loaded epcsaft without a module path")
    package_root = Path(distribution.locate_file("" )).resolve()
    try:
        Path(module_path).resolve().relative_to(package_root)
    except ValueError as exc:
        raise CapabilityRefusal(f"Loaded epcsaft module is outside the selected environment: {module_path}") from exc
    direct_url = distribution.read_text("direct_url.json")
    declared_wheel = None
    archive_hashes = []
    if direct_url:
        try:
            direct_url_record = json.loads(direct_url)
            declared_wheel = unquote(urlparse(direct_url_record["url"]).path)
            archive_info = direct_url_record.get("archive_info") or {}
            for candidate in (
                archive_info.get("hash"),
                archive_info.get("sha256"),
                (archive_info.get("hashes") or {}).get("sha256"),
            ):
                if candidate is not None:
                    archive_hashes.append(_normalise_archive_sha256(candidate))
        except (KeyError, TypeError, json.JSONDecodeError, ValueError):
            declared_wheel = None
    if declared_wheel is None or Path(declared_wheel).resolve() != Path(expected["wheel"]).resolve():
        raise CapabilityRefusal("Loaded epcsaft distribution does not identify the selected wheel")
    if len(set(archive_hashes)) > 1:
        raise CapabilityRefusal("Installed Engine archive hash fields conflict")
    archive_hash = archive_hashes[0] if archive_hashes else None
    if archive_hash is not None and archive_hash != identity["actual_sha256"]:
        raise CapabilityRefusal("Loaded epcsaft distribution archive hash does not match the selected wheel")
    installed_members = _installed_wheel_contents(Path(expected["wheel"]), distribution)
    distribution_files = distribution.files or ()
    try:
        relative_module = Path(module_path).resolve().relative_to(package_root)
    except ValueError as exc:
        raise CapabilityRefusal(f"Loaded epcsaft module is outside the selected environment: {module_path}") from exc
    if distribution_files and relative_module.as_posix() not in {Path(item).as_posix() for item in distribution_files}:
        raise CapabilityRefusal("Loaded epcsaft module is not owned by the selected distribution")
    wheel_name = Path(expected["wheel"]).name
    wheel_parts = wheel_name.removesuffix(".whl").split("-")
    if len(wheel_parts) < 2 or wheel_parts[0].lower() != "epcsaft" or wheel_parts[1].replace("_", ".") != version:
        raise CapabilityRefusal(f"Loaded epcsaft version {version} disagrees with selected wheel {wheel_name}")
    identity.update({
        "loaded_version": version,
        "loaded_module": str(Path(module_path).resolve()),
        "loaded_distribution_root": str(package_root),
        "declared_wheel": str(Path(declared_wheel).resolve()),
        "declared_archive_sha256": archive_hash,
        "archive_hash_status": "verified" if archive_hash is not None else "verified_from_installed_contents",
        "installed_artifact_members": installed_members,
        "declared_commit": expected.get("commit"),
        "verified_commit": None,
        "commit_evidence": "not_available_from_installed_distribution",
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": platform.python_version(),
        "python_implementation": sys.implementation.name,
        "python_prefix": str(Path(sys.prefix).resolve()),
        "python_exec_prefix": str(Path(sys.exec_prefix).resolve()),
    })
    return identity
