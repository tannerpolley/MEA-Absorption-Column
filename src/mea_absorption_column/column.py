"""Common selectable-column execution facade."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .benchmark import BenchmarkSettings
from .config.column import (
    DEFAULT_CONSERVED_TEMPERATURE_BOUNDS_K,
    ENRTL_PRESETS,
    CapabilityRefusal,
    ColumnConfig,
    ConfigurationError,
    _column_grid,
    _conserved_intercooling,
    _linear_absorption_temperatures,
    _physical_bed_counts,
    resolve_column_config,
    TWELVE_PRESET,
    verify_engine,
    verify_worker_identity,
)
from .misc.Convert_Data import convert_data, physical_input_fingerprint
from .Thermodynamics.solvent_inputs import SolventRefusal


_ROOT = Path(__file__).resolve().parents[2]


def _physical_payload(config: ColumnConfig) -> Mapping[str, Any] | None:
    path = config.case.physical_input_file
    if path is None or Path(path).suffix.lower() != ".json":
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or "physical_inputs" not in payload:
        return None
    return payload


def _conserved_case_policy(config: ColumnConfig, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve case-owned conserved inputs; explicit solver settings win."""
    physical = payload.get("physical_inputs")
    if not isinstance(physical, Mapping):
        raise ConfigurationError("twelve_state_conserved requires physical_inputs JSON")
    branch = physical.get("liquid_branch_policy")
    diffusion = physical.get("species_diffusivity_model")
    if not isinstance(branch, Mapping) or not isinstance(diffusion, Mapping):
        raise ConfigurationError("Conserved physical inputs must declare branch and diffusivity policies")
    settings = dict(config.numerics.as_dict()["solver_settings"])
    initialization = dict(config.initialization.as_dict()["values"])
    anchor = settings.get("reactive_loading_anchor", initialization.get("loading_anchor", branch.get("loading_anchor")))
    step = settings.get(
        "reactive_max_log_loading_step",
        initialization.get("max_log_loading_step", branch.get("max_log_loading_step")),
    )
    steps = settings.get("reactive_max_loading_steps", initialization.get("max_loading_steps", branch.get("max_loading_steps")))
    if (isinstance(anchor, bool) or not isinstance(anchor, (int, float)) or not math.isfinite(anchor) or anchor <= 0
            or isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or step <= 0
            or isinstance(steps, bool) or not isinstance(steps, int) or steps < 1):
        raise ConfigurationError("Conserved loading policy must be finite positive with an integer step budget")
    required = ("co2_prefactor_m2_s", "co2_activation_j_mol", "gas_constant_j_mol_k", "other_species_m2_s")
    if any(name not in diffusion for name in required):
        raise ConfigurationError("Conserved species_diffusivity_model is incomplete")
    if diffusion.get("pair_closure") != "harmonic mean, common Reactive_Film.binary_diffusivities_from_species":
        raise ConfigurationError("Conserved species diffusivities require the declared harmonic-mean pair closure")
    other = diffusion["other_species_m2_s"]
    if (not isinstance(other, (list, tuple)) or len(other) != 8
            or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in other)):
        raise ConfigurationError("Conserved diffusivity model requires eight positive finite non-CO2 values")
    values = {name: diffusion[name] for name in required if name != "other_species_m2_s"}
    if any(isinstance(values[name], bool) or not isinstance(values[name], (int, float)) or not math.isfinite(values[name]) or values[name] <= 0 for name in values):
        raise ConfigurationError("Conserved diffusivity model coefficients must be positive finite numbers")
    values["other_species_m2_s"] = tuple(float(value) for value in other)
    return {
        "loading_anchor": float(anchor),
        "max_log_loading_step": float(step),
        "max_loading_steps": int(steps),
        "species_diffusivity_model": values,
        "precedence": "physical_inputs defaults, overridden by initialization.values, then numerics.solver_settings reactive_loading_* values",
    }


def _source_identity() -> dict[str, Any]:
    """Record executable source content plus a replayable Git dirty patch."""
    source_root = _ROOT / "src" / "mea_absorption_column"
    source_files = {}
    for path in sorted(source_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(_ROOT).as_posix()
        source_files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    tree_payload = json.dumps(source_files, sort_keys=True, separators=(",", ":"))
    tree_sha256 = hashlib.sha256(tree_payload.encode()).hexdigest()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        status_lines = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", "src/mea_absorption_column"],
            cwd=_ROOT, check=True, capture_output=True, text=True,
        ).stdout.splitlines()
        dirty_paths = [line[3:] for line in status_lines]
        tracked_patch = subprocess.run(
            ["git", "diff", "--binary", "HEAD", "--", "src/mea_absorption_column"],
            cwd=_ROOT, check=True, capture_output=True, text=True,
        ).stdout
        untracked_patches = []
        for line in status_lines:
            if line.startswith("?? "):
                path = _ROOT / line[3:]
                if path.is_file():
                    patch = subprocess.run(
                        ["git", "diff", "--no-index", "--binary", "/dev/null", line[3:]],
                        cwd=_ROOT, capture_output=True, text=True,
                    ).stdout
                    untracked_patches.append(patch)
        dirty_patch = tracked_patch + "\n".join(untracked_patches)
        return {
            "repository_root": str(_ROOT),
            "commit": commit,
            "dirty_paths": dirty_paths,
            "dirty": bool(dirty_paths),
            "source_tree_sha256": tree_sha256,
            "dirty_patch": dirty_patch,
            "dirty_patch_sha256": hashlib.sha256(dirty_patch.encode()).hexdigest(),
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        return {
            "repository_root": str(_ROOT),
            "status": "unavailable",
            "reason": str(exc),
            "source_tree_sha256": tree_sha256,
        }


def _safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, pd.DataFrame):
        return {
            "columns": [str(column) for column in value.columns],
            "index": [_safe(item) for item in value.index.tolist()],
            "data": _safe(value.to_numpy()),
        }
    if isinstance(value, pd.Series):
        return {"name": str(value.name), "index": [_safe(item) for item in value.index.tolist()], "data": _safe(value.to_numpy())}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_safe(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"value_class": "nan" if math.isnan(value) else ("positive_infinity" if value > 0 else "negative_infinity")}
    return value


def _digest(value: Any) -> str:
    payload = json.dumps(_safe(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _case_frame(config: ColumnConfig) -> tuple[pd.DataFrame, str]:
    from .benchmark import _filter_case_ids, load_case_data

    if config.case.physical_input_file is not None:
        path = Path(config.case.physical_input_file)
        if not path.is_file():
            raise ConfigurationError(f"Physical input file is unavailable: {path}")
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path, index_col=0)
        elif path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping) and isinstance(payload.get("model_input_row"), Mapping):
                row = dict(payload["model_input_row"])
                physical = payload.get("physical_inputs")
                case_id = physical.get("case_id", config.case.case_id) if isinstance(physical, Mapping) else config.case.case_id
                frame = pd.DataFrame([row], index=[case_id])
                if len(frame) == 1 and config.case.case_id not in frame.index:
                    frame.index = [config.case.case_id]
            elif isinstance(payload, Mapping) and isinstance(payload.get("values"), Mapping):
                frame = pd.DataFrame([payload["values"]], index=[payload.get("case_id", config.case.case_id)])
            elif isinstance(payload, Mapping) and isinstance(payload.get("rows"), list):
                frame = pd.DataFrame(payload["rows"])
            elif isinstance(payload, list):
                frame = pd.DataFrame(payload)
            else:
                raise ConfigurationError("Physical JSON input must contain values or rows")
            if "case_id" in frame.columns:
                frame = frame.set_index("case_id")
        else:
            raise ConfigurationError("physical_input_file must be CSV or JSON")
        return _filter_case_ids(frame, (config.case.case_id,), path.stem), path.stem

    source = config.case.source
    aliases = {
        "C_cases_data": ("C_cases_data", "legacy", "legacy"),
        "C_cases_campaign_inputs": ("C_cases_campaign_inputs", "campaign", "legacy"),
        "NCCC_Data": ("NCCC_Data", "legacy", "legacy"),
        "NCCC_2014_cases": ("NCCC_2014_cases", "legacy", "2014"),
        "NCCC_2017_cases": ("NCCC_2017_cases", "legacy", "2017"),
        "SRP_method_cases": ("SRP_method_cases", "legacy", "legacy"),
    }
    if source in aliases:
        label, c_dataset, nccc_dataset = aliases[source]
        c_cases, nccc_cases, srp_cases = load_case_data(c_dataset, nccc_dataset)
        frame = {
            "C_cases_data": c_cases,
            "C_cases_campaign_inputs": c_cases,
            "NCCC_Data": nccc_cases,
            "NCCC_2014_cases": nccc_cases,
            "NCCC_2017_cases": nccc_cases,
            "SRP_method_cases": srp_cases,
        }[label]
        return _filter_case_ids(frame, (config.case.case_id,), label), label
    path = Path(source)
    if not path.is_file():
        path = _ROOT / source
    if not path.is_file():
        raise ConfigurationError(f"Case source is unavailable: {source}")
    frame = pd.read_csv(path, index_col=0)
    return _filter_case_ids(frame, (config.case.case_id,), path.stem), path.stem


def _resolved_inputs(config: ColumnConfig, frame: pd.DataFrame) -> dict[str, Any]:
    physical_payload = _physical_payload(config)
    if physical_payload is None:
        parameters, raw, metadata = convert_data(
            frame,
            0,
            config.case.data_type,
            return_metadata=True,
            vapor_composition_mode=config.case.vapor_composition_mode,
            gas_flow_basis=config.case.gas_flow_basis,
        )
    else:
        parameters, raw, metadata = _direct_physical_inputs(physical_payload, config)
    solvent = config.solvent
    _validate_si_inputs(parameters, raw, metadata, solvent)
    payload = {
        "case_id": config.case.case_id,
        "data_type": config.case.data_type,
        "vapor_composition_mode": config.case.vapor_composition_mode,
        "gas_flow_basis": config.case.gas_flow_basis,
        "parameters": parameters,
        "raw_input": raw,
        "metadata": metadata,
        "source_lineage": {
            "source": config.case.source,
            "source_row_sha256": _digest(frame.iloc[0].to_dict()),
            "physical_input_file": config.case.physical_input_file,
        },
    }
    if solvent:
        payload["solvent_identity"] = solvent.hashes
        payload["feed_ids"] = {"liquid": solvent.feeds, "vapor": solvent.gas}
    if config.preset == "twelve_state_conserved":
        if physical_payload is None:
            raise ConfigurationError("twelve_state_conserved requires a physical_input_file")
        metadata.update(_conserved_intercooling(config, physical_payload))
        payload["conserved_policy"] = (_conserved_case_policy(config, physical_payload) if solvent is None else
                                       {**solvent.transport["execution_policy"]["branch_policy"],
                                        "species_diffusivity_model": solvent.transport["species_diffusivities"]})
    source_path = Path(config.case.source)
    alias_files = {
        "C_cases_data": "C_cases_data.csv",
        "C_cases_campaign_inputs": "C_cases_campaign_inputs.csv",
        "NCCC_Data": "NCCC_Data.csv",
        "NCCC_2014_cases": "NCCC_2014_model_inputs_mass.csv",
        "NCCC_2017_cases": "NCCC_2017_model_inputs_mass.csv",
        "SRP_method_cases": "SRP_method_cases.csv",
    }
    if not source_path.is_file() and config.case.source in alias_files:
        source_path = _ROOT / "src" / "mea_absorption_column" / "data" / alias_files[config.case.source]
    if source_path.is_file():
        payload["source_lineage"]["source_file_sha256"] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    else:
        payload["source_lineage"]["source_file_sha256"] = None
    if config.case.physical_input_file is not None:
        physical_path = Path(config.case.physical_input_file)
        payload["source_lineage"]["physical_input_file_sha256"] = hashlib.sha256(physical_path.read_bytes()).hexdigest()
    else:
        payload["source_lineage"]["physical_input_file_sha256"] = None
    payload["physical_input_sha256"] = physical_input_fingerprint(
        parameters,
        data_type=config.case.data_type,
        vapor_composition_mode=config.case.vapor_composition_mode,
        gas_flow_basis=config.case.gas_flow_basis,
    )
    return _safe(payload)


def _direct_physical_inputs(payload: Mapping[str, Any], config: ColumnConfig):
    beds, intercoolers = _physical_bed_counts(payload)
    values = payload["physical_inputs"]
    solvent = config.solvent
    liquid = np.asarray(values.get("liquid_feed_mol_s"), dtype=float)
    vapor = np.asarray(values.get("vapor_feed_mol_s"), dtype=float)
    if solvent:
        liquid_ids = values.get("liquid_feed_ids", solvent.feeds)
        vapor_ids = values.get("vapor_feed_ids", solvent.gas)
        if set(liquid_ids) != set(solvent.feeds) or set(vapor_ids) != set(solvent.gas):
            raise SolventRefusal("Case feed IDs disagree with declared analytical feeds")
        liquid = liquid[[liquid_ids.index(s) for s in solvent.feeds]]
        vapor = vapor[[vapor_ids.index(s) for s in solvent.gas]]
    if liquid.shape != (len(solvent.feeds) if solvent else 3,) or vapor.shape != (len(solvent.gas) if solvent else 4,):
        raise ConfigurationError("physical_inputs must provide three liquid and four vapor molar feeds")
    lp = [solvent.feeds.index(s) for s in (solvent.roles["co2"], *solvent.roles["amines"], solvent.roles["water"])] if solvent else [0, 1, 2]
    vp = [solvent.gas.index(s) for s in (solvent.roles["co2"], solvent.roles["water"], *solvent.roles["inert_gases"])] if solvent else [0, 1, 2, 3]
    l, v = liquid[lp], vapor[vp]
    total_vapor = float(vapor.sum())
    mathematical = solvent is not None and solvent.mathematical
    if mathematical:
        amine = sum(liquid[solvent.feeds.index(s)] for s in solvent.roles['amines'])
        masses = payload['liquid_molar_masses_kg_mol']
        amine_mass = sum(liquid[solvent.feeds.index(s)]*masses[solvent.feeds.index(s)] for s in solvent.roles['amines'])
        water_index = solvent.feeds.index(solvent.roles['water'])
        water_mass = liquid[water_index]*masses[water_index]
    raw = np.asarray([
        float(liquid.sum()) / total_vapor,
        total_vapor,
        float(l[0] / amine) if mathematical else float(l[0] / l[1]),
        float(amine_mass/(amine_mass+water_mass)) if mathematical else float(l[1] * 0.061084 / (l[1] * 0.061084 + l[2] * 0.01801528)),
        float(v[0] / total_vapor),
        float(values["liquid_temperature_k"]),
        float(values["vapor_temperature_k"]),
        float(values["bottom_pressure_pa"]),
        float(beds),
    ])
    total_height = float(values["height_m"])
    parameters = [
        liquid.tolist(),
        vapor.tolist(),
        float(values["liquid_temperature_k"]),
        float(values["vapor_temperature_k"]),
        np.linspace(0.0, 1.0, 101),
        total_height,
        float(values["area_m2"]),
        float(values["bottom_pressure_pa"]),
        list(values["packing"]),
    ]
    metadata = {
        "case_id": str(values.get("case_id", config.case.case_id)),
        "beds": beds,
        "intercoolers": int(intercoolers),
        "single_bed_height_m": total_height / beds,
        "total_packed_height_m": total_height,
        "diameter_m": math.sqrt(4.0 * float(values["area_m2"]) / math.pi),
        "vapor_composition_mode": config.case.vapor_composition_mode,
        "gas_flow_basis": config.case.gas_flow_basis,
        "physical_input_basis": "direct_canonical_SI",
    }
    if mathematical:
        metadata.update(total_amine_flow_mol_s=amine, loading_mol_co2_per_mol_total_amine=float(raw[2]),
                        unloaded_total_amine_mass_fraction=float(raw[3]),
                        unloaded_amine_mass_fractions={s: liquid[solvent.feeds.index(s)]*masses[solvent.feeds.index(s)]/(amine_mass+water_mass)
                                                       for s in solvent.roles['amines']})
    return parameters, raw, metadata


def _validate_si_inputs(inputs, raw, metadata, solvent=None) -> None:
    if not isinstance(inputs, (list, tuple)) or len(inputs) != 9:
        raise ConfigurationError("Converted case must contain the nine canonical SI input records")
    liquid, vapor, liquid_temperature, vapor_temperature, coordinate, height, area, pressure, packing = inputs
    liquid = np.asarray(liquid, dtype=float)
    vapor = np.asarray(vapor, dtype=float)
    coordinate = np.asarray(coordinate, dtype=float)
    packing = np.asarray(packing, dtype=float)
    if liquid.shape != (len(solvent.feeds) if solvent else 3,) or vapor.shape != (len(solvent.gas) if solvent else 4,) or packing.shape != (7,):
        raise ConfigurationError("Converted case has an invalid SI feed or packing shape")
    if any(not np.all(np.isfinite(values)) or np.any(values <= 0.0) for values in (liquid, vapor, packing)):
        raise ConfigurationError("Converted case contains non-finite or nonpositive SI flows/packing values")
    if not np.isfinite([liquid_temperature, vapor_temperature, height, area, pressure]).all() or any(
        float(value) <= 0.0 for value in (liquid_temperature, vapor_temperature, height, area, pressure)
    ):
        raise ConfigurationError("Converted case contains invalid SI temperature, geometry, or pressure")
    if coordinate.ndim != 1 or coordinate.size < 2 or not np.all(np.isfinite(coordinate)):
        raise ConfigurationError("Converted case coordinate must be a finite one-dimensional grid")
    if coordinate[0] != 0.0 or coordinate[-1] != 1.0 or not np.all(np.diff(coordinate) > 0.0):
        raise ConfigurationError("Converted case coordinate must increase strictly from 0 to 1")
    if not 0.0 < float(packing[1]) < 1.0:
        raise ConfigurationError("Converted case packing void fraction must lie strictly between zero and one")
    raw_values = np.asarray(raw, dtype=float).reshape(-1)
    if raw_values.size < 9 or not np.all(np.isfinite(raw_values[:9])):
        raise ConfigurationError("Raw case record must contain nine finite values")
    beds = metadata.get("beds")
    if isinstance(beds, bool) or not isinstance(beds, (int, np.integer)) or int(beds) < 1:
        raise ConfigurationError("Case bed identity must be a positive integer")
    single_height = float(metadata.get("single_bed_height_m", 0.0))
    if not math.isfinite(single_height) or single_height <= 0.0 or not math.isclose(
        float(height), single_height * int(beds), rel_tol=0.0, abs_tol=1.0e-12
    ):
        raise ConfigurationError("Case bed identity is inconsistent with packed height")


def _record(path: Path | None, name: str, value: Any) -> None:
    if path is None:
        return
    temporary = path / f".{name}.tmp"
    temporary.write_text(json.dumps(_safe(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path / name)


def _settings(config: ColumnConfig, output_dir: Path | None, resolved_inputs: dict[str, Any] | None = None) -> BenchmarkSettings:
    solver = dict(config.numerics.as_dict()["solver_settings"])
    if config.preset == "seven_state_legacy" and config.model.thermo_model == "epcsaft_reactive_nine":
        from .Thermodynamics.reactive_bundle import CORRELATION_SOURCES, DATASET, FIT_A

        solver = {**CORRELATION_SOURCES, **solver}
        solver.setdefault("reactive_dataset", str(FIT_A if solver["energy_model"] != "correlation" else DATASET))
    init_values = dict(config.initialization.as_dict()["values"])
    solver.update(init_values)
    if config.acceptance.boundary_residual_max is not None:
        solver["success_boundary_residual_max"] = config.acceptance.boundary_residual_max
    solver["vapor_composition_mode"] = config.case.vapor_composition_mode
    solver["gas_flow_basis"] = config.case.gas_flow_basis
    solver["return_internal_profile"] = True
    if solver.get("profile_csvs") or solver.get("profile_pngs"):
        solver["return_profiles"] = True
    return BenchmarkSettings(
        methods=(config.numerics.method,),
        thermo_models=(config.model.thermo_model,),
        output_dir=output_dir or Path(".tmp_column_runs"),
        write_artifacts=output_dir is not None,
        data_type=config.case.data_type,
        staged_beds="auto",
        solver_settings=solver,
        profile_csvs=bool(solver.get("profile_csvs", False)),
        profile_pngs=bool(solver.get("profile_pngs", False)),
        subprocess_timeout_s=config.execution.wall_limit_s,
        process_isolation=config.execution.process_isolation,
        worker_python=config.engine.python if config.execution.process_isolation else None,
        engine_wheel=config.engine.wheel if config.execution.process_isolation else None,
        engine_sha256=config.engine.sha256 if config.execution.process_isolation else None,
        engine_commit=config.engine.commit if config.execution.process_isolation else None,
        resolved_inputs=resolved_inputs,
        cache_policy=config.execution.cache_policy,
    )


def _dependency_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _ROOT / path


def _asset_digests(paths):
    assets = {}
    for path in paths:
        asset = Path(path)
        if asset.is_file():
            assets[path] = hashlib.sha256(asset.read_bytes()).hexdigest()
        elif asset.is_dir():
            assets[path] = _digest({item.relative_to(asset).as_posix(): hashlib.sha256(item.read_bytes()).hexdigest()
                                    for item in sorted(asset.rglob("*")) if item.is_file()})
    return assets


def _cooler_identity(inputs):
    metadata = inputs.get("metadata") or {}
    raw = inputs.get("raw_input", [])
    beds = metadata.get("beds", int(raw[8]) if len(raw) > 8 else 1)
    return (beds, metadata.get("intercooler_draw_fractions", []),
            metadata.get("intercooler_return_temperatures_k", []))


def _conserved_grid(height, settings, inputs, *, cooler_controls=()):
    if cooler_controls:
        fractions, temperatures = zip(*cooler_controls, strict=True)
        beds = len(cooler_controls) + 1
    else:
        beds, fractions, temperatures = _cooler_identity(inputs)
    nodes = settings["nodes"]
    if not fractions:
        return _column_grid(height, nodes, settings.get("end_clustering")), {}
    edges = np.linspace(0, height, beds + 1)
    grid = np.empty((beds, nodes))
    for b in range(beds):
        grid[b] = edges[b] + _column_grid(height / beds, nodes, settings.get("end_clustering"))
        grid[b, [0, -1]] = edges[b:b+2]
    return grid.ravel(), {(beds-i-1)*nodes-1: (phi, temp)
                          for i, (phi, temp) in enumerate(zip(fractions, temperatures, strict=True))}


def _retained_checkout_root(source):
    identity = source.get("source_identity")
    root = identity.get("repository_root") if isinstance(identity, Mapping) else None
    return Path(os.path.normpath(root)) if isinstance(root, str) and Path(root).is_absolute() else None


def _checkout_path(value, root):
    if root is None or not isinstance(value, str):
        return value
    recorded = Path(value)
    path = root / recorded
    if (".." in recorded.parts or not path.is_relative_to(root)
            or (root.exists() and not path.resolve(strict=False).is_relative_to(root.resolve()))):
        return str(path)
    return path.relative_to(root).as_posix()


def _checkout_hashes(hashes, root):
    if not isinstance(hashes, Mapping):
        return hashes
    normalized = {_checkout_path(path, root): digest for path, digest in hashes.items()}
    if len(normalized) != len(hashes):
        raise ConfigurationError("Retained profile contains duplicate normalized paths")
    return normalized


def _dependency_identity(dependencies, root):
    if not isinstance(dependencies, Mapping):
        return dependencies
    result = dict(dependencies)
    for key in ("dataset", "thermal_reference", "thermodynamics_input", "transport_input"):
        if key in result:
            result[key] = _checkout_path(result[key], root)
    if isinstance(result.get("references"), list):
        result["references"] = [_checkout_path(path, root) for path in result["references"]]
    if "input_hashes" in result:
        result["input_hashes"] = _checkout_hashes(result["input_hashes"], root)
    return result


def _build_conserved_assembly(config: ColumnConfig, resolved_inputs: Mapping[str, Any], *, finite_rate_multiplier=1., conductivity_law=None):
    """Build the native twelve-state graph and retain every callback owner."""
    import casadi as ca

    from .BVP.Coupled_Column import build_coupled_column_functions
    from .Thermodynamics.reactive_bundle import engine_liquid, engine_vapor
    from .Thermodynamics.thermo_models import ensure_epcsaft_importable
    ensure_epcsaft_importable()

    liquid_feed, vapor_feed, liquid_temperature, vapor_temperature, coordinate, height, area, pressure, packing = (
        resolved_inputs["parameters"]
    )
    policy = resolved_inputs.get("conserved_policy")
    if policy is None:
        raise ConfigurationError("Resolved conserved inputs lack their case-owned policy")
    solvent = config.solvent
    domain = solvent.transport.get("domain") if solvent else None
    mathematical = solvent is not None and solvent.mathematical
    if mathematical:
        from .Thermodynamics.manufactured_neutral import ManufacturedColumnPhase
        liquid, vapor = (ManufacturedColumnPhase(solvent, kind) for kind in ('liquid','vapor'))
        thermo_asset_paths = list(solvent.hashes)
    else:
        dataset = _dependency_path(config.dependencies.dataset)
        liquid_reference_path = _dependency_path(config.dependencies.thermal_reference)
        if config.model.thermo_model in ENRTL_PRESETS:
            from .Thermodynamics.enrtl import EnrtlColumnPhase
            liquid = EnrtlColumnPhase(ENRTL_PRESETS[config.model.thermo_model], solvent, liquid_reference_path)
        else:
            liquid = engine_liquid(dataset, liquid_reference_path, "column_liquid", loading_policy=policy,
                                   declarations=solvent.thermo if solvent else None,
                                   reaction_path=solvent.paths["reactions"] if solvent else None, domain=domain,
                                   parameter_path=solvent.paths["parameters"] if solvent else None)
            if solvent:
                liquid.film_constraints = solvent.constraints
        neutral_parameters = _dependency_path(config.dependencies.references[0])
        neutral_reference_path = _dependency_path(config.dependencies.references[1])
        thermo_asset_paths = list(map(str, (dataset, liquid_reference_path, neutral_parameters, neutral_reference_path)))
        vapor = engine_vapor(neutral_parameters, neutral_reference_path, "column_vapor",
                             declarations=solvent.thermo if solvent else None, domain=domain)
    diffusion = policy["species_diffusivity_model"]

    def species_diffusivities(temperature):
        return ca.vertcat(
            diffusion["co2_prefactor_m2_s"] * ca.exp(
                -diffusion["co2_activation_j_mol"]
                / (diffusion["gas_constant_j_mol_k"] * temperature)
            ),
            *diffusion["other_species_m2_s"],
        )

    settings = dict(config.numerics.as_dict()["solver_settings"])
    inlet = None
    if config.design:
        inlet_values = np.r_[liquid_feed, vapor_feed, liquid_temperature, vapor_temperature, pressure]
        inlet = ca.MX.sym("inlets", inlet_values.size)
    grid, coolers = _conserved_grid(float(height), settings, resolved_inputs)
    coordinates = np.arange(grid.size, dtype=float) if coolers and config.model.film_model == "species_film" else grid
    species_options, reference, film_assets = None, None, []
    if config.model.film_model == "species_film":
        from .Transport.Species_Film import TRANSPORT_INPUTS

        source = Path(config.initialization.as_dict()["values"]["retained_profile"])
        reference = json.loads(source.read_text())
        old_config, old_inputs = reference["config"], reference["resolved_inputs"]
        old_dependencies = {k: v for k, v in old_config["dependencies"].items() if k != "mobility_law"}
        selected_dependencies = {k: v for k, v in config.as_dict()["dependencies"].items() if k != "mobility_law"}
        old_root = _retained_checkout_root(reference)
        selected_root = _ROOT if old_root is not None else None
        enrtl = config.model.thermo_model in ENRTL_PRESETS
        if enrtl:
            from .Thermodynamics.enrtl import wheel_identity
            if reference.get("enrtl_wheel_sha256") != wheel_identity():
                raise ConfigurationError("Species film seed eNRTL wheel identity differs")
        if (reference["numerical_acceptance"] != "accepted" or reference["physical_acceptance"] != "accepted"
                or old_config["model"]["thermo_model"] != config.model.thermo_model
                or old_config["model"]["film_model"] != ("enhancement_reference" if enrtl else "finite_rate_film")
                or old_config["numerics"]["method"] != config.numerics.method
                or reference["engine"]["actual_sha256"] != config.engine.sha256
                or reference["engine"]["expected_commit"] != config.engine.commit
                or _cooler_identity(old_inputs) != _cooler_identity(resolved_inputs)
                or _dependency_identity(old_dependencies, old_root)
                != _dependency_identity(selected_dependencies, selected_root)
                or _checkout_hashes(old_inputs.get("solvent_identity"), old_root)
                != _checkout_hashes(resolved_inputs.get("solvent_identity"), selected_root)
                or (old_inputs.get("metadata") or {}).get("physical_input_basis")
                != (resolved_inputs.get("metadata") or {}).get("physical_input_basis")
                or any(old_inputs.get(k) != _safe(resolved_inputs.get(k)) for k in (
                    "case_id", "parameters", "raw_input", "conserved_policy", "physical_input_sha256", "feed_ids",
                ))):
            raise ConfigurationError("Species film seed must be a matched, accepted reduced-film profile")
        recorded_dependencies = reference.get("dependencies")
        current_thermo_assets = solvent.hashes if mathematical else _asset_digests(thermo_asset_paths)
        if (not isinstance(recorded_dependencies, Mapping)
                or _checkout_hashes(recorded_dependencies.get("assets"), old_root)
                != _checkout_hashes(current_thermo_assets, selected_root)):
            raise ConfigurationError("Species film seed thermodynamic assets are missing or differ")
        old_grid = np.asarray(reference["native_profile"]["grid"])
        reduced = np.asarray(reference["native_profile"]["state_matrix"])
        if not np.array_equal(old_grid, grid) or reduced.shape != (12, len(grid)) or not np.isfinite(reduced).all():
            raise ConfigurationError("Species film requires a reduced seed on the same axial grid")
        film_inputs = _ROOT / "analyses/rigorous_film_inputs"
        film_assets = [source, *(film_inputs / name for name in TRANSPORT_INPUTS)]
        species_options = {"inputs": film_inputs, "cells": settings["film_cells"],
                           "multiplier": settings["film_rate_multiplier"], "grid": coordinates, "reduced": reduced,
                           "mobility_power": settings.get("film_mobility_power", 0),
                           "gondal_enabled": settings.get("film_gondal_enabled", True)}
    node, boundary, diagnostics = build_coupled_column_functions(
        liquid,
        vapor,
        species_diffusivities=solvent.diffusivities if solvent else species_diffusivities,
        quadrature_points=settings["quadrature_points"],
        inlet=inlet,
        **({"prescribed_closures": solvent.transport["closures"]} if mathematical else {}),
        liquid_density_source=settings.get("liquid_density_source", "solved_state"),
        liquid_viscosity_multiplier=settings.get("liquid_viscosity_multiplier", 1.),
        liquid_co2_diffusivity_multiplier=settings.get("liquid_co2_diffusivity_multiplier", 1.),
        liquid_co2_transfer_multiplier=settings.get("liquid_co2_transfer_multiplier", 1.),
        species_film_options=species_options,
        liquid_heat_resistance=settings.get("liquid_heat_resistance", 0.),
        interface_film_temperature=settings.get("liquid_heat_film_temperature", "bulk") == "interface",
        conductivity_law=conductivity_law,
        co2_model={
            "equilibrium_manifold": "reactive_film",
            "enhancement_reference": "enhancement_reference",
            "finite_rate_film": "finite_rate_film",
            "species_film": "species_film",
        }[config.model.film_model],
        henry_basis=config.model.henry_basis,
        finite_rate_multiplier=finite_rate_multiplier,
        mea_diffusivity_anchors=config.model.mea_diffusivity_anchors,
        liquid_feed_mol_s=liquid_feed,
        vapor_feed_mol_s=vapor_feed,
        liquid_temperature_k=liquid_temperature,
        vapor_temperature_k=vapor_temperature,
        bottom_pressure_pa=pressure,
        area_m2=area,
        packing=packing,
    )
    balance = node._thermodynamic_callbacks[0]
    functions = {"node": node, "boundary": boundary, "balance": balance, "diagnostics": diagnostics}
    if inlet is not None:
        def bind(function):
            return lambda *args: function(*args, inlet_values)
        functions = {name: bind(function) for name, function in functions.items()}
        functions.update(design_node=node, design_boundary=boundary, inlet_values=inlet_values)
    return {
        "liquid": liquid,
        "vapor": vapor,
        **functions,
        "balance_count": int(node.size1_out(0)),
        "algebraic_count": int(node.size1_out(2)),
        "state_count": int(node.size1_in(1)),
        "boundary_count": int(boundary.size1_out(0)),
        "height_m": float(height),
        "coordinate": grid, "node_coordinates": coordinates, "coolers": coolers,
        "film_reference": reference,
        "diffusion_model": diffusion,
        "asset_paths": [*thermo_asset_paths, *map(str, film_assets)],
    }


def _prepare_conserved_column_in_process(config: ColumnConfig) -> dict[str, Any]:
    """Internal/test seam; callers use the configured worker wrapper below."""
    frame, source = _case_frame(config)
    resolved_inputs = _resolved_inputs(config, frame)
    engine = verify_engine(config.engine)
    worker_identity = verify_worker_identity({
        "wheel": config.engine.wheel,
        "sha256": config.engine.sha256,
        "commit": config.engine.commit,
        "python": config.engine.python,
    })
    engine.update(worker_identity)
    try:
        assembly = _build_conserved_assembly(config, resolved_inputs)
    except ConfigurationError:
        raise
    except (ValueError, KeyError, TypeError, RuntimeError) as error:
        if config.solvent:
            raise SolventRefusal(f"Native declarations/graph construction refused: {error}") from error
        raise
    assets = _asset_digests(assembly["asset_paths"])
    mathematical = config.solvent is not None and config.solvent.mathematical
    return {
        "preset": config.preset,
        "source": config.case.source,
        "case_source_label": source,
        "source_identity": _source_identity(),
        "config_sha256": config.resolved_config_sha256,
        "engine": engine,
        "resolved_inputs": resolved_inputs,
        "assets": assets,
        "layout": {
            "states": assembly["state_count"],
            "conserved_balances": assembly["balance_count"],
            "algebraic_equations": assembly["algebraic_count"],
            "boundary_equations": assembly["boundary_count"],
            "coordinate": "physical_height",
        },
        "assembly": assembly,
        "capabilities": {
            "evidence_type": "mathematical_numerical_verification_only" if mathematical else "native_Engine_evaluation",
            "a1_equilibrium_values": "analytic_mathematical" if mathematical else "required_on_evaluation",
            "a2_equilibrium_actions": (
                "analytic_mathematical_first_and_second" if mathematical else "required_on_outer_derivative"
                if config.model.film_model not in ("enhancement_reference", "species_film")
                else "not_required_by_selected_film"
            ),
            "caloric_actions": "analytic_mathematical_first_and_second" if mathematical else "required_on_outer_derivative",
            "finite_difference_fallback": False,
        },
    }


def prepare_conserved_column(config: ColumnConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Prepare through the configured interpreter; no full column solve."""
    config = resolve_column_config(config.as_dict() if isinstance(config, ColumnConfig) else config)
    if config.preset != TWELVE_PRESET:
        raise ConfigurationError("prepare_conserved_column requires the twelve_state_conserved preset")
    with tempfile.TemporaryDirectory(prefix="conserved_prepare_") as temporary:
        temporary = Path(temporary)
        input_path, output_path = temporary / "input.json", temporary / "output.json"
        input_path.write_text(json.dumps(_safe({
            "task": "conserved_preparation",
            "config": config.as_dict(),
            "output_path": str(output_path),
            "runtime_identity": {
                "wheel": config.engine.wheel,
                "sha256": config.engine.sha256,
                "commit": config.engine.commit,
                "python": config.engine.python,
            },
        })), encoding="utf-8")
        environment = os.environ.copy()
        source_root = str(_ROOT / "src")
        environment["PYTHONPATH"] = source_root + os.pathsep + environment.get("PYTHONPATH", "")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            environment[name] = "1"
        try:
            completed = subprocess.run(
                [config.engine.python, "-m", "mea_absorption_column.benchmark_worker", str(input_path)],
                cwd=_ROOT, env=environment, capture_output=True, text=True,
                timeout=config.execution.wall_limit_s,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("Conserved preparation worker exceeded its wall limit") from error
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip().splitlines()
            raise CapabilityRefusal(f"Conserved preparation worker failed: {detail[-1] if detail else completed.returncode}")
        if not output_path.is_file():
            raise CapabilityRefusal("Conserved preparation worker returned no result")
        result = json.loads(output_path.read_text(encoding="utf-8"))
        if result.get("failure_kind") == "capability_refusal":
            raise CapabilityRefusal(result.get("message", "Conserved worker capability refusal"))
        if result.get("failure_kind") == "preparation_failed":
            raise ConfigurationError(result.get("message", "Conserved preparation failed"))
        return result


def _conservation_drift(conserved, profile, result, assembly, temperature_scale, tolerance):
    drift = conserved[[2, 3, 5]] - conserved[[0, 1, 4]]
    drift -= drift[:, :1]
    coolers = assembly.get("coolers", {})
    if not coolers:
        return drift, {}
    records = []
    for k, (phi, temperature) in sorted(coolers.items(), reverse=True):
        inlet, outlet = profile[4, k+1], profile[4, k]
        duty = conserved[4, k+1] - conserved[4, k]
        drift[2, k+1:] += duty
        records.append({"elevation_m": result["grid"][k], "phi": phi, "T_return_K": temperature,
                        "T_L_in_K": inlet, "T_L_out_K": outlet, "Q_W": duty,
                        "temperature_residual_K": outlet - ((1 - phi)*inlet + phi*temperature)})
    error = max(abs(record["temperature_residual_K"]) for record in records)
    return drift, {"coolers": records, "global_energy_residual_W": drift[2, -1],
                   "cooler_temperature_max_error_K": error, "cooler_temperature_tolerance_K": tolerance*temperature_scale,
                   "cooler_temperature_accepted": bool(error <= tolerance*temperature_scale)}


def _equilibrium_physical_certification(
    result, assembly, liquid_feed, lower, upper, scaling, tolerance, quadrature_points, *, mode="absorber",
) -> dict[str, Any]:
    """Evaluate the case-owned native-grid and film-quadrature certificate."""
    profile = np.asarray(result["profile"], dtype=float)
    evaluated = [
        tuple(np.asarray(value).ravel() for value in assembly["node"](z, state))
        for z, state in zip(assembly.get("node_coordinates", result["grid"]), profile.T)
    ]
    conserved = np.column_stack([value[0] for value in evaluated])
    interface = np.column_stack([value[2] for value in evaluated])
    drift, cooling = _conservation_drift(conserved, profile, result, assembly, scaling["boundary_scale"][4], tolerance)
    charges = []
    liquid = assembly["liquid"]
    film = None
    if assembly.get("film_reference") is not None:
        film = _species_film_certificate(assembly["diagnostics"], assembly.get("node_coordinates", result["grid"]), profile)
        charges = film["scaled_charge"]
    else:
        for state in profile.T:
            for fraction in np.linspace(0.0, 1.0, quadrature_points):
                inputs = np.r_[state[4], state[6], np.asarray(liquid.flow(state[0] * np.exp(fraction * state[11]), state[1], liquid_feed)).ravel()]
                if hasattr(liquid, "film_phase"):
                    amounts = liquid.solve(tuple(inputs)) / sum(inputs[2:])
                else:
                    amounts = np.asarray(liquid(inputs)).ravel()[:len(liquid.component_ids)] / sum(inputs[2:])
                charges.append(float(amounts @ np.asarray(liquid.charges)))
    boundary = np.asarray(assembly["boundary"](profile[:, 0], profile[:, -1])).ravel()
    residuals = {
        "material": drift[:2], "energy": drift[2], "charge": np.asarray(charges),
        "interface": interface, "boundary": boundary,
    }
    height = assembly["height_m"]
    scaled = {
        "material": float(np.max(abs(drift[:2] / scaling["boundary_scale"][:2, None]))),
        "energy": float(np.max(abs(drift[2] / (scaling["balance_scale"][4] * height)))),
        "charge": float(np.max(abs(residuals["charge"]))),
        "interface": float(np.max(abs(interface / scaling["algebraic_scale"][:, None]))),
        "boundary": float(np.max(abs(boundary / scaling["boundary_scale"]))),
    }
    finite_profile = bool(np.all(np.isfinite(profile)))
    bounds = {
        "accepted": bool(finite_profile and np.all(profile >= lower[:, None]) and np.all(profile <= upper[:, None])),
        "finite_profile": finite_profile, "lower_satisfied": bool(np.all(profile >= lower[:, None])),
        "upper_satisfied": bool(np.all(profile <= upper[:, None])), "lower": lower, "upper": upper,
        "scope": "All twelve states at every native grid node",
    }
    inlet, outlet = float(profile[2, 0]), float(profile[2, -1])
    capture = {
        "accepted": _co2_direction_accepted(profile, mode),
        "inlet_vapor_co2_mol_s": inlet, "outlet_vapor_co2_mol_s": outlet,
        "criterion": ("0 <= outlet_vapor_co2_mol_s <= inlet_vapor_co2_mol_s" if mode == "absorber"
                      else "0 <= bottom_liquid_co2 <= top_liquid_co2 and top_vapor_co2 >= bottom_vapor_co2"),
    }
    accepted = bool(
        all(math.isfinite(value) and value <= tolerance for value in scaled.values())
        and cooling.get("cooler_temperature_accepted", True)
        and bounds["accepted"] and capture["accepted"] and (film is None or film["accepted"])
    )
    return {
        "accepted": accepted, **cooling, "original_residuals": residuals, "scaled_residual_inf": scaled,
        "criteria": {name: tolerance for name in scaled}, "original_bounds": bounds,
        "capture": capture | {"percent": 100 * (1 - outlet / inlet)},
        **({"species_film": film} if film is not None else {}),
        "scope": (
            "Native-grid material/energy invariants, bulk/film-quadrature charge, interface, boundary, "
            "original bounds, and CO2 capture direction; between-node accuracy still requires refinement"
            if film is None else "Native-grid conservation, interface, boundary, bounds, capture direction, and film conservation"
        ),
        "residual_units": {
            "material": "mol/s", "energy": "W",
            "charge": "elementary charge mol per apparent feed mol" if film is None else "bulk-scaled ionic equivalents",
            "interface": ("holdup fraction; mol/m/s; mol/m2/s; mol/m2/s; W/m2" if film is None else
                          "holdup fraction; scaled CO2 continuity; mol/m2/s; mol/m2/s; W/m2; scaled film residuals"),
            "boundary": "four mol/s; two K; Pa",
        },
        "conserved": conserved, "sources": np.column_stack([value[1] for value in evaluated]),
        "reason": "physical criteria accepted" if accepted else "one or more physical criteria failed",
    }


def _co2_direction_accepted(profile, mode):
    gas_in, gas_out = profile[2, [0, -1]]
    if mode == "absorber":
        return bool(np.isfinite([gas_in, gas_out]).all() and 0 <= gas_out <= gas_in)
    if mode == "stripper":
        liquid_out, liquid_in = profile[0, [0, -1]]
        return bool(np.isfinite([gas_in, gas_out, liquid_out, liquid_in]).all()
                    and 0 <= liquid_out <= liquid_in and 0 <= gas_in <= gas_out)
    raise ValueError("Column mode must be absorber or stripper")


def _species_film_certificate(diagnostics, grid, profile):
    from .Transport.Species_Film import film_conservation

    phase = diagnostics.species_phase
    rows, node_diagnostics = [], []
    for z, state in zip(grid, profile.T, strict=True):
        values = [np.asarray(value) for value in diagnostics.species_film(z, state)]
        _, flux, fugacity, defects, _, charge, current, _, affinity, rates, water_flux, neutral_factors, scale = values
        conservation = film_conservation(phase, values, scale, state[9])
        rows.append([conservation["omitted_balance_scaled"], conservation["charge_scaled"],
                     conservation["current_scaled"], max(conservation["element_flux_defect_scaled"])])
        node_diagnostics.append({"surface_co2_fugacity_pa": float(fugacity.item()),
                                 "solute_flux_mol_m2_s": flux, "water_flux_mol_m2_s": water_flux.ravel(),
                                 "neutral_thermodynamic_factors": neutral_factors.ravel(),
                                 "cell_balance_defects_mol_m2_s": defects,
                                 "element_flux_defects_mol_m2_s": conservation["element_flux_defect_mol_m2_s"],
                                 "current_over_faraday_mol_m2_s": current, "scaled_charge": charge,
                                 "finite_affinity": affinity, "finite_rates_mol_m3_s": rates, "flux_scales_mol_m2_s": scale})
    names = ("scaled_omitted_balance_inf", "scaled_charge", "scaled_current_inf", "scaled_element_flux_defect_inf")
    checks = dict(zip(names, np.asarray(rows).T, strict=True))
    return {**checks, "acceptance_limit": 1e-6, "accepted": bool(np.max(rows) <= 1e-6), "nodes": node_diagnostics}


def _retained_initial_profile(path, config, prepared, scaling, lower, upper):
    """Admit one accepted public profile (either scheme) and interpolate its physical states as a guess."""
    source_path = Path(path)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(source, Mapping):
        raise ConfigurationError("Retained profile source must be a public attempt record")
    records = tuple(source.get(name) for name in ("config", "resolved_inputs", "execution", "engine", "native_profile", "scaling", "physical_certification"))
    if any(not isinstance(value, Mapping) for value in records):
        raise ConfigurationError("Retained profile source record is incomplete")
    source_config, source_inputs, source_execution, source_engine, native, source_scaling, source_certificate = records
    current_config, current_inputs = config.as_dict(), prepared["resolved_inputs"]
    accepted = {
        "execution": source_execution.get("status"),
        "numerical_acceptance": source.get("numerical_acceptance"),
        "physical_acceptance": source.get("physical_acceptance"),
        "physical_certification": source_certificate.get("accepted"),
    }
    if accepted != {"execution": "completed", "numerical_acceptance": "accepted", "physical_acceptance": "accepted", "physical_certification": True}:
        raise ConfigurationError("Retained profile source must be completed, numerically accepted, and physically accepted")
    source_numerics = source_config.get("numerics")
    source_settings = source_numerics.get("solver_settings") if isinstance(source_numerics, Mapping) else None
    if not isinstance(source_settings, Mapping):
        raise ConfigurationError("Retained profile source solver settings are incomplete")
    current_settings = current_config["numerics"]["solver_settings"]
    seed_overrides = ("nodes", "end_clustering", "max_iterations")
    optional_defaults = {"liquid_heat_resistance": 0.0, "liquid_heat_film_temperature": "bulk"}
    def normalize_settings(values):
        out = {}
        for k, v in values.items():
            if k in seed_overrides:
                continue
            if k in optional_defaults and v == optional_defaults[k]:
                continue
            out[k] = float(v) if k == "liquid_heat_resistance" else v
        return out
    source_root = _retained_checkout_root(source)
    current_root = _ROOT if source_root is not None else None
    identity_matches = (
        source.get("preset") == config.preset
        and source.get("formulation") == config.model.formulation
        and source.get("native_layout") == config.model.layout
        and source.get("coordinate") == config.model.coordinate
        and source_config.get("model") == current_config["model"]
        and _dependency_identity(source_config.get("dependencies"), source_root)
        == _dependency_identity(current_config["dependencies"], current_root)
        and source.get("config_sha256") == source_config.get("resolved_config_sha256")
        and normalize_settings(source_settings) == normalize_settings(current_settings)
        and _cooler_identity(source_inputs) == _cooler_identity(current_inputs)
        and source_inputs.get("case_id") == current_inputs.get("case_id")
        and source_inputs.get("physical_input_sha256") == current_inputs.get("physical_input_sha256")
        and source_inputs.get("parameters") == current_inputs.get("parameters")
        and source_inputs.get("raw_input") == current_inputs.get("raw_input")
        and (source_inputs.get("metadata") or {}).get("physical_input_basis")
        == (current_inputs.get("metadata") or {}).get("physical_input_basis")
        and source_inputs.get("conserved_policy") == current_inputs.get("conserved_policy")
        and _checkout_hashes(source_inputs.get("solvent_identity"), source_root)
        == _checkout_hashes(current_inputs.get("solvent_identity"), current_root)
        and source_inputs.get("feed_ids") == current_inputs.get("feed_ids")
    )
    if not identity_matches:
        raise ConfigurationError("Retained profile model, physical inputs, or solver settings do not match")
    engine_keys = ("actual_sha256", "expected_commit", "expected_sha256")
    current_engine = prepared["engine"]
    if any(source_engine.get(key) != current_engine.get(key) for key in engine_keys):
        raise ConfigurationError("Retained profile Engine identity does not match")
    source_grid = np.asarray(native.get("grid"), dtype=float)
    profile = np.asarray(native.get("state_matrix"), dtype=float)
    target_grid = np.asarray(prepared["assembly"]["coordinate"], dtype=float)
    height = prepared["assembly"]["height_m"]
    beds, fractions, temperatures = _cooler_identity(current_inputs)
    segments = beds if fractions else 1
    source_nodes = source_settings.get("nodes")
    if (native.get("available") is not True or source_grid.ndim != 1 or len(source_grid) < 2
            or np.any(~np.isfinite(source_grid))
            or source_grid[0] != 0.0 or source_grid[-1] != height
            or profile.shape != (12, len(source_grid)) or np.any(~np.isfinite(profile))
            or source_nodes != len(source_grid) / segments or current_settings["nodes"] != len(target_grid) / segments
            or target_grid[0] != 0.0 or target_grid[-1] != height):
        raise ConfigurationError("Retained profile grid or state matrix is invalid for the current domain")
    scale_keys = ("state_scale", "balance_scale", "algebraic_scale", "boundary_scale")
    if any(not np.array_equal(np.asarray(source_scaling.get(key)), scaling[key]) for key in scale_keys):
        raise ConfigurationError("Retained profile scales do not match")
    source_beds = source_grid.reshape(segments, -1)
    target_beds = target_grid.reshape(segments, -1)
    if (np.any(np.diff(source_beds) <= 0) or not np.array_equal(source_beds[:, [0, -1]], target_beds[:, [0, -1]])):
        raise ConfigurationError("Retained profile has invalid bed endpoints or non-increasing coordinates")
    initial = np.concatenate([
        [np.interp(target_z, source_z, row) for row in states]
        for source_z, target_z, states in zip(source_beds, target_beds, np.split(profile, segments, axis=1), strict=True)
    ], axis=1)
    if (initial.shape != (12, len(target_grid)) or np.any(~np.isfinite(initial))
            or np.any(initial < lower[:, None]) or np.any(initial > upper[:, None])):
        raise ConfigurationError("Retained profile interpolation violates current bounds")
    provenance = {
        "attempt_id": source.get("attempt_id"), "config_sha256": source.get("config_sha256"),
        "source_file": str(source_path), "source_file_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "engine_identity": {key: source_engine[key] for key in engine_keys},
        "source_grid": source_grid.tolist(), "target_grid": target_grid.tolist(),
        **({"beds": beds, "intercooler_draw_fractions": fractions, "intercooler_return_temperatures_k": temperatures} if fractions else {}),
        "interpolation": ("numpy.interp per bed and row in physical state basis" if fractions
                          else "numpy.interp row-wise in physical state basis"),
        "accepted_source": accepted,
    }
    return initial, provenance


def _conserved_execution_policy(config):
    if config.solvent:
        return config.solvent.transport["execution_policy"]
    return dict(id="case_declared_native_inputs", temperature_bounds_k=list(DEFAULT_CONSERVED_TEMPERATURE_BOUNDS_K),
                temperature_scale_k=300.0, temperature_span_k=100.0, void_fraction=.97)


def _conserved_state_bounds(policy):
    minimum, maximum = policy["temperature_bounds_k"]
    void = policy["void_fraction"]
    margin = void * np.finfo(float).eps
    lower = np.r_[[0.0] * 4, minimum, minimum, 1.0, margin, [-np.inf] * 4]
    upper = np.r_[[np.inf] * 4, maximum, maximum, 1e7, void-margin, [np.inf] * 4]
    return lower, upper


def _linear_absorption_profile(point, xi, values, lower, upper):
    profile = np.tile(point[:, None], (1, len(xi)))
    capture = values["capture_fraction"]
    profile[0] += capture * point[2] * (1.0 - xi)
    profile[2] = point[2] * (1.0 - capture * xi)
    profile[4:6] = _linear_absorption_temperatures(
        xi, point[4], point[5], values["temperature_bulge_k"], (lower[4], upper[4]),
    )
    profile[11] = 0.0
    if not np.all(np.isfinite(profile) & (profile >= lower[:, None]) & (profile <= upper[:, None])):
        raise ConfigurationError("linear_absorption generated a state outside the conserved column bounds")
    return profile


def _signed_interface_bracket(residual, negative=-1.5, positive=1.):
    """Select the sign of the log-loading search from the zero-jump defect."""
    center = residual(0.)
    if center == 0.:
        return 0., 0.
    # The liquid driving-force residual increases with interface loading.
    return (negative, 0.) if center > 0. else (0., positive)


def _initialize_conserved_column(config, prepared, bulk, bracket, tolerance, checkpoint):
    """Feed-seeded algebraic state and scales consumed by the column solve."""
    from scipy.optimize import brentq
    payload = _physical_payload(config)
    assembly, inputs = prepared['assembly'], prepared['resolved_inputs']
    settings = dict(config.numerics.as_dict()['solver_settings'])
    liquid, vapor = assembly['liquid'], assembly['vapor']
    balance, node, boundary, diagnostics = (assembly[k] for k in ('balance','node','boundary','diagnostics'))
    liquid_feed, vapor_feed = (np.asarray(v, dtype=float) for v in inputs['parameters'][:2])
    bulk = np.asarray(bulk, dtype=float).copy()
    np.testing.assert_array_equal([liquid.molar_masses[liquid.component_ids.index(s)] for s in liquid.feed_ids], payload["liquid_molar_masses_kg_mol"])
    np.testing.assert_array_equal(vapor.molar_masses, payload["vapor_molar_masses_kg_mol"])
    bulk[7] -= float(balance(bulk, [0.0, 0.0, 0.0])[2])
    gas = np.asarray(balance(bulk, [0.0, 0.0, 0.0])[4]).ravel()
    liquid_water = liquid.output_index[f"fugacity:{liquid.roles['water']}"]
    gas_flux = [vapor.output_index[f"fugacity:{vapor.roles[r]}"] for r in ("co2", "water")]
    evaluations = []
    finite_rate = config.model.film_model == "finite_rate_film"

    def co2_flux_and_residual(value):
        drive = gas[gas_flux[0]] - value[7]
        liquid_flux = value[1] / value[2]
        if finite_rate:
            flux = drive / (value[10] + value[11])
            return flux, liquid_flux - value[13] * flux
        return liquid_flux, liquid_flux - value[3][0] * drive

    def interface_residual(loading):
        value = diagnostics(np.r_[bulk, 0.0, 0.0, 0.0, loading])
        residual = float(co2_flux_and_residual(value)[1])
        evaluations.append({"loading": float(loading), "original_co2_residual": residual})
        checkpoint.update(stage="interface_initialization", initialization_evaluations=evaluations)
        return residual

    loading, root = brentq(interface_residual, *bracket, full_output=True, disp=False)
    diagnostic = diagnostics(np.r_[bulk, 0.0, 0.0, 0.0, loading])
    point = np.r_[bulk, float(co2_flux_and_residual(diagnostic)[0]),
                  float(diagnostic[3][1] * (gas[gas_flux[1]] - balance(bulk, [0.0, 0.0, 0.0])[3][liquid_water])), 0.0, loading]
    point[10] = float(diagnostic[4]) * (bulk[5] - bulk[4]) + point[8:10] @ np.asarray(diagnostic[6]).ravel()
    policy = _conserved_execution_policy(config)
    height, span = assembly["height_m"], policy["temperature_span_k"]
    temperature_scale, void = policy["temperature_scale_k"], policy["void_fraction"]
    capacity = np.array([
        liquid.enthalpy_temperature_derivative(np.r_[bulk[4], bulk[6], liquid_feed]),
        vapor.enthalpy_temperature_derivative(np.r_[bulk[5], bulk[6], vapor_feed]),
    ])
    if np.any(~np.isfinite(capacity)) or np.any(capacity <= 0):
        raise RuntimeError("Native capacity scales must be finite positive")
    flux_scale = np.asarray(diagnostic[3]).ravel() * gas[gas_flux]
    heat_scale = float(diagnostic[4]) * span + np.abs(np.asarray(diagnostic[6]).ravel()) @ flux_scale
    state_scale = np.r_[bulk[:4], temperature_scale, temperature_scale, bulk[6], void, flux_scale, heat_scale, 1.0]
    balance_scale = np.r_[bulk[:4] / height, capacity * span / height, bulk[6] / height]
    algebraic_scale = np.r_[void, flux_scale[0] * float(diagnostic[2]), flux_scale, heat_scale]
    boundary_scale = np.r_[bulk[:4], span, span, bulk[6]]
    if any(np.any(~np.isfinite(scale)) or np.any(scale <= 0) for scale in (state_scale, balance_scale, algebraic_scale, boundary_scale)):
        raise RuntimeError("Conserved state, balance, algebraic and boundary scales must be finite positive")
    lower, upper = _conserved_state_bounds(policy)
    if settings.get("liquid_heat_resistance", 0.):
        # The zero-jump guess above balances water and heat at bulk liquid T.
        # Finite resistance couples both fluxes, total heat and surface loading.
        from scipy.optimize import root as solve_interface

        def coupled_residual(scaled_interface):
            trial = np.r_[bulk, scaled_interface * state_scale[8:]]
            return np.asarray(node(0., trial)[2]).ravel()[1:] / algebraic_scale[1:]

        solution = solve_interface(coupled_residual, point[8:] / state_scale[8:], tol=tolerance)
        point[8:] = solution.x * state_scale[8:]
    algebraic = np.asarray(node(0.0, point)[2]).ravel()
    initialized = bool(root.converged and np.max(abs(algebraic / algebraic_scale)) <= tolerance)
    checkpoint.update(stage="initialized", initialization={"state": point, "algebraic_residual": algebraic, "accepted": initialized},
                      scaling={"state_scale": state_scale, "balance_scale": balance_scale, "algebraic_scale": algebraic_scale,
                               "boundary_scale": boundary_scale, "capacity_rates_w_k": capacity,
                               "policy": policy})
    if not initialized:
        raise RuntimeError("Full original algebraic initialization check failed")
    grid = assembly["coordinate"]
    values = config.initialization.as_dict()["values"]
    if config.initialization.policy == "linear_absorption":
        initial = _linear_absorption_profile(point, grid / height, values, lower, upper)
    else:
        initial = np.tile(point[:, None], (1, len(grid)))
    retained = values.get("retained_profile")
    if retained is not None:
        initial, provenance = _retained_initial_profile(
            retained, config, prepared, checkpoint["scaling"], lower, upper,
        )
        checkpoint.update(initialization={**checkpoint["initialization"], "retained_profile": provenance})
    checkpoint.update(stage="global_solve", initial_profile=initial)
    return initial, lower, upper


def _run_conserved_column_in_process(config: ColumnConfig, checkpoint, *, design_check=None) -> dict[str, Any]:
    """Run the case-owned twelve-state collocation path in the verified worker."""
    payload = _physical_payload(config)
    physical = payload["physical_inputs"] if payload is not None else None
    if not isinstance(physical, Mapping):
        raise ConfigurationError("Conserved execution requires the case physical_inputs record")
    bulk = np.asarray(payload.get("initial_bulk_state"), dtype=float)
    bracket = np.asarray(payload.get("initial_interface_bracket"), dtype=float)
    tolerance = payload.get("physical_residual_tolerance")
    if bulk.shape != (8,) or np.any(~np.isfinite(bulk)):
        raise ConfigurationError("Conserved execution needs a finite eight-state initial_bulk_state")
    if bracket.shape != (2,) or np.any(~np.isfinite(bracket)) or bracket[0] >= bracket[1]:
        raise ConfigurationError("Conserved execution needs an increasing initial_interface_bracket")
    if not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ConfigurationError("Conserved execution needs a positive physical_residual_tolerance")
    solvent = config.solvent
    policy = _conserved_execution_policy(config)
    if solvent:
        bulk = np.asarray(policy["initial_bulk_state"], dtype=float)
        bracket, tolerance = np.asarray(policy["initial_interface_bracket"]), policy["physical_residual_tolerance"]
    canonical = (_resolved_inputs(config, _case_frame(config)[0])["parameters"][:2] if solvent else
                 (physical.get("liquid_feed_mol_s"), physical.get("vapor_feed_mol_s")))
    liquid_feed, vapor_feed = (np.asarray(v) for v in canonical)
    lf = {s: i for i, s in enumerate(solvent.feeds)} if solvent else {"carbon-dioxide": 0, "water": 2}
    vf = {s: i for i, s in enumerate(solvent.gas)} if solvent else {"carbon-dioxide": 0, "water": 1}
    co2, water = (solvent.roles[r] for r in ("co2", "water")) if solvent else ("carbon-dioxide", "water")
    expected_seed = np.r_[liquid_feed[lf[co2]], liquid_feed[lf[water]], vapor_feed[[vf[co2], vf[water]]],
                          physical.get("liquid_temperature_k"), physical.get("vapor_temperature_k"),
                          physical.get("bottom_pressure_pa")]
    packing = np.asarray(physical.get("packing"), dtype=float)
    minimum, maximum = policy["temperature_bounds_k"]
    if (liquid_feed.shape != (len(solvent.feeds) if solvent else 3,) or vapor_feed.shape != (len(solvent.gas) if solvent else 4,) or packing.shape != (7,)
            or not np.allclose(bulk[:7], expected_seed, rtol=0.0, atol=1e-12)
            or packing[1] != policy["void_fraction"] or not np.all((minimum <= bulk[4:6]) & (bulk[4:6] <= maximum))):
        raise ConfigurationError(
            f"Seed must match feeds, packing void fraction {policy['void_fraction']:g}, and {minimum:g}–{maximum:g} K bounds"
        )
    checkpoint.update(stage="policy_checked", support_limits={
        "policy": policy,
        "unsupported": "feed-seed, packing, and temperature domain mismatches",
    })
    preparation_started = time.perf_counter()
    prepared = _prepare_conserved_column_in_process(config)
    preparation_s = time.perf_counter() - preparation_started
    assembly, inputs = prepared["assembly"], prepared["resolved_inputs"]
    checkpoint.update(resolved_inputs=inputs, engine=prepared["engine"], assets=prepared["assets"],
                      capabilities=prepared["capabilities"], layout=prepared["layout"])
    settings = dict(config.numerics.as_dict()["solver_settings"])
    node, boundary, diagnostics, balance = (assembly[name] for name in ("node", "boundary", "diagnostics", "balance"))
    liquid, vapor = assembly["liquid"], assembly["vapor"]
    liquid_feed, vapor_feed = (np.asarray(value, dtype=float) for value in inputs["parameters"][:2])
    checkpoint.update(stage="initializing", native_calls={})

    def instrument(owner, name, label):
        original = getattr(owner, name)
        counts = checkpoint["native_calls"].setdefault(label, {"started": 0, "returned": 0, "failed": 0, "wall_s": 0.0})
        def observed(*args, **kwargs):
            counts["started"] += 1
            started = time.perf_counter()
            try:
                value = original(*args, **kwargs)
                counts["returned"] += 1
                return value
            except Exception as error:
                counts["failed"] += 1
                accepted = getattr(owner, "_accepted", None)
                native_state = None
                if accepted:
                    native_state = {"inputs": accepted[0], "feed_ids": owner.feed_ids,
                                    "species_ids": owner.component_ids,
                                    "mole_fractions": list(accepted[1].mole_fractions),
                                    "phase_amounts_mol": list(accepted[1].amounts),
                                    "phase_densities_mol_m3": list(accepted[1].molar_densities),
                                    "native_residuals": list(accepted[1].residuals),
                                    "message": accepted[1].message}
                checkpoint.update(evaluation_failure={"kind": getattr(error, "kind", "native_evaluation_failure"),
                                                      "message": str(error), "inputs": [str(v) for v in args],
                                                      "last_accepted_native_state": native_state} if not (config.solvent and config.solvent.mathematical) else
                                  {"kind": getattr(error, "kind", "mathematical_evaluation_failure"),
                                   "message": str(error), "phase": owner.name,
                                   "inputs": {"temperature_k": float(args[0][0]), "pressure_pa": float(args[0][1]),
                                              "feed_mol_s": dict(zip(owner.feed_ids,np.asarray(args[0],dtype=float).ravel()[2:].tolist()))}})
                raise
            finally:
                counts["wall_s"] += time.perf_counter() - started
        setattr(owner, name, observed)

    mathematical = solvent is not None and solvent.mathematical
    phase_caches = (liquid.solve.cache_info, vapor.solve.cache_info) if config.design and not mathematical else ()
    if not mathematical:
        instrument(liquid, "solve", "liquid_solve")
    for phase, label in ((liquid, "liquid_actions"), (vapor, "vapor_actions")):
        instrument(phase, "actions", label)
        if hasattr(phase, "first_actions"):
            instrument(phase, "first_actions", label)
    if mathematical:
        instrument(liquid, 'check_domain', 'liquid_domain')
        instrument(vapor, 'check_domain', 'vapor_domain')
        checkpoint['mathematical_calls'], checkpoint['native_calls'] = checkpoint['native_calls'], {}
    source = assembly.get("film_reference")
    if source is None:
        initial, lower, upper = _initialize_conserved_column(config, prepared, bulk, bracket, tolerance, checkpoint)
    else:
        initial = diagnostics.species_seed
        extra = initial.shape[0] - 11
        lower, upper = _conserved_state_bounds(policy)
        lower, upper = np.r_[lower[:11], np.full(extra, -np.inf)], np.r_[upper[:11], np.full(extra, np.inf)]
        scaling = {**source["scaling"], **{key: np.asarray(source["scaling"][key])
                   for key in ("balance_scale", "boundary_scale")}}
        scaling["state_scale"] = np.r_[scaling["state_scale"][:11], np.ones(extra)]
        scaling["algebraic_scale"] = np.r_[np.asarray(scaling["algebraic_scale"])[[0]], 1.,
                                            scaling["algebraic_scale"][2:], np.ones(extra - 1)]
        if not hasattr(liquid, "film_phase"):
            instrument(diagnostics.species_phase, "actions", "film_actions")
            instrument(diagnostics.species_phase, "first_actions", "film_actions")
        checkpoint.update(stage="global_solve", scaling=scaling, initial_profile=initial,
                          initialization={"accepted": True, "reduced_attempt_id": source["attempt_id"],
                                          "reduced_runtime_s": source["execution"]["runtime_s"],
                                          "preparation_s": preparation_s,
                                          **({k: inputs["metadata"][k] for k in ("beds", "intercooler_draw_fractions",
                                                                                  "intercooler_return_temperatures_k")}
                                             if assembly["coolers"] else {}),
                                          "film_initialization_s": diagnostics.species_seed_s})
    state_scale, balance_scale, algebraic_scale, boundary_scale = (np.asarray(checkpoint['scaling'][k]) for k in
        ('state_scale','balance_scale','algebraic_scale','boundary_scale'))
    height = assembly['height_m']
    grid = assembly['coordinate']
    homotopy_step = settings.get('source_homotopy_initial_step')
    from .BVP.Methods.Casadi_Collocation import solve_conservative_collocation
    design = None
    if config.design:
        import casadi as ca

        requested = config.as_dict()["design"]
        liquid.fd_relative_step = vapor.fd_relative_step = requested.get("fd_relative_step")
        base_inlets = assembly["inlet_values"]
        inlet_parameters = requested.get("inlet_parameters", base_inlets)
        scale, p = ca.MX.sym("s"), ca.MX.sym("p", len(base_inlets) + 1)
        bottom, top = ca.MX.sym("bottom", len(lower)), ca.MX.sym("top", len(lower))
        n_liquid = len(liquid_feed)
        s_min, s_max = requested["scale_bounds"]
        node, boundary = assembly["design_node"], assembly["design_boundary"]
        design = {
            "initial": [requested["initial_scale"]], "lower": [s_min], "upper": [s_max],
            "parameters": np.r_[inlet_parameters, requested["capture_target"]],
            "inlets": ca.Function("design_inlets", [scale, p], [ca.vertcat(scale * p[:n_liquid], p[n_liquid:-1])]),
            "objective": ca.Function("solvent_scale", [scale, p], [scale]),
            "rows": ca.Function("capture", [bottom, top, scale, p],
                                [top[2] - (1. - p[-1]) * p[n_liquid + vf[co2]]]),
            "row_scale": [boundary_scale[2]],
        }
        if design_check is not None:
            design["check"] = lambda *args: design_check(node._thermodynamic_callbacks[0], design["inlets"], *args)

    def solve(profile, multiplier=None):
        return solve_conservative_collocation(
            node, boundary, grid, profile, lower, upper, state_scale=state_scale, balance_scale=balance_scale,
            algebraic_scale=algebraic_scale, boundary_scale=boundary_scale, tolerance=settings["tolerance"],
            max_iterations=settings["max_iterations"], scheme=config.numerics.method,
            boundary_slots=[(0, -1), (1, -1), (2, 0), (3, 0), (4, -1), (5, 0), (6, 0)] if config.numerics.method == "central" else None,
            source_multiplier=multiplier, design=design, coolers=assembly.get("coolers"),
            node_coordinates=assembly.get("node_coordinates"),
            # Liquid flows down (leaves a cell at its lower node), gas and its pressure up.
            cell_sources=("lower", "lower", "upper", "upper", "lower", "upper", "upper", *["cell"] * 5)
            if config.numerics.method == "upwind" else None,
        )
    if homotopy_step is None:
        result = solve(initial)
    else:
        algebraic = checkpoint["initialization"]["algebraic_residual"]
        zero_inf = max(np.max(abs(algebraic / algebraic_scale)),
                       np.max(abs(np.asarray(boundary(initial[:, 0], initial[:, -1])).ravel() / boundary_scale)))
        zero_bound, zero_failed = float(np.max(np.maximum(np.maximum(lower[:, None] - initial, initial - upper[:, None]), 0.) / state_scale[:, None])), sum(counts["failed"] for counts in checkpoint["native_calls"].values())
        if not np.all(np.isfinite(initial)) or not math.isfinite(zero_inf) or zero_inf > settings["tolerance"] or zero_bound > settings["tolerance"] or zero_failed:
            raise RuntimeError("Exact source-homotopy start failed original finite, bound, algebraic, boundary, or native checks")
        alpha, step = 0.0, homotopy_step
        stages = [{"source_multiplier": 0.0, "step": 0.0, "accepted": True, "status": "exact_initial", "profile_finite": True,
                   "scaled_residual_inf": zero_inf, "scaled_bound_violation_inf": zero_bound, "native_failures": zero_failed, "profile": initial}]
        while alpha < 1.0:
            target = min(1.0, alpha + step)
            continuation = {"last_accepted_source_multiplier": alpha, "last_accepted_profile": initial,
                            "target_source_multiplier": target, "step": step, "stages": stages}
            checkpoint.update(stage="global_solve", continuation=continuation)
            failed_before = sum(counts["failed"] for counts in checkpoint["native_calls"].values())
            candidate = solve(initial, target)
            failed = sum(counts["failed"] for counts in checkpoint["native_calls"].values()) - failed_before
            candidate["candidate_by_residual"] = bool(
                target == 1.0 and failed == 0 and candidate.get("profile") is not None
                and candidate.get("scaled_residual_inf", math.inf) <= settings["tolerance"]
                and candidate.get("scaled_bound_violation_inf", math.inf) <= settings["tolerance"])
            accepted = bool(candidate["accepted"] and failed == 0)
            stages.append({"source_multiplier": target, "step": step, "accepted": accepted,
                           "native_failures": failed, "result": {**candidate}})
            if accepted:
                alpha, initial, result = target, np.asarray(candidate["profile"]), candidate
            else:
                step *= 0.5
                if step < settings["source_homotopy_min_step"]:
                    result = {**candidate, "accepted": False, "profile": None,
                              "status": "Source_Homotopy_Incomplete",
                              "failure": "Source homotopy exhausted its minimum step"}
                    break
            checkpoint.update(stage="global_solve", continuation={**continuation,
                "last_accepted_source_multiplier": alpha, "last_accepted_profile": initial,
                "target_source_multiplier": None, "step": step, "stages": stages})
        result["continuation"] = {"last_accepted_source_multiplier": alpha,
            "last_accepted_profile": initial, "initial_step": homotopy_step,
            "minimum_step": settings["source_homotopy_min_step"], "stages": stages}
    if not result.get("accepted") and solvent:
        result["failure_kind"] = checkpoint.get("evaluation_failure", {}).get("kind", "outer_solve_failure")
    checkpoint.update(stage="physical_verification", result=result)
    physical = ({"accepted": None, "reason": "Source homotopy did not reach full physics"}
                if result.get("status") == "Source_Homotopy_Incomplete" else
                {"accepted": False, "reason": "No completed candidate profile was returned"})
    if result["profile"] is not None:
        profile = np.asarray(result["profile"], dtype=float)
        if design is not None:
            inlets = design["inlets"](result["design"]["decision"], design["parameters"])
            liquid_feed = np.asarray(inlets).ravel()[:len(liquid_feed)]
            assembly = {**assembly, "node": lambda z, state: node(z, state, inlets),
                        "boundary": lambda bottom, top: boundary(bottom, top, inlets)}
        if config.model.film_model != "enhancement_reference" or config.model.thermo_model in ENRTL_PRESETS:
            physical = _equilibrium_physical_certification(
                result, assembly, liquid_feed, lower, upper, checkpoint["scaling"],
                tolerance, settings["quadrature_points"],
            )
        else:
            evaluated = [tuple(np.asarray(value).ravel() for value in node(z, state)) for z, state in zip(assembly.get("node_coordinates", result["grid"]), profile.T)]
            conserved = np.column_stack([value[0] for value in evaluated])
            interface = np.column_stack([value[2] for value in evaluated])
            drift, cooling = _conservation_drift(conserved, profile, result, assembly, boundary_scale[4], tolerance)
            residual = {
                "material": drift[:2], "energy": drift[2], "interface": interface,
                "boundary": np.asarray(boundary(profile[:, 0], profile[:, -1])).ravel(),
            }
            scaled = {
                "material": float(np.max(abs(drift[:2] / boundary_scale[:2, None]))),
                "energy": float(np.max(abs(drift[2] / (balance_scale[4] * height)))),
                "interface": float(np.max(abs(interface / algebraic_scale[:, None]))),
                "boundary": float(np.max(abs(residual["boundary"] / boundary_scale))),
            }
            if cooling:
                scaled["cooler_temperature"] = cooling["cooler_temperature_max_error_K"] / boundary_scale[4]
                cooling["subset_accepted"] = bool(
                    all(math.isfinite(v) and v <= tolerance for v in scaled.values())
                    and np.all(profile >= lower[:, None]) and np.all(profile <= upper[:, None]))
            physical = {"accepted": False, **cooling,
                "original_residuals": residual, "scaled_residual_inf": scaled,
                "criteria": {key: tolerance for key in scaled},
                "scope": (
                    "Subset: native grid conservation, interface, boundary, and original bounds; "
                    "capture checks remain unavailable"
                ),
                "reason": "Subset checks cannot establish physical certification"}
    for phase, cache in zip((liquid, vapor), phase_caches):
        native = phase._accepted[1] if phase._accepted else None
        result.setdefault("engine_cost", {})[phase.kind] = dict(phase.stats, cache=cache()._asdict(), linear_solver=getattr(native, "linear_solver", None))
    result_record = {key: value for key, value in prepared.items() if key != "assembly"}
    if source is not None and not hasattr(liquid, "film_phase"):
        result["film_pressure_state_cache"] = diagnostics.species_phase._states.cache_info()._asdict()
        native = liquid._accepted[1] if liquid._accepted else None
        result["engine_liquid_linear_solver"] = getattr(native, "linear_solver", None)
    if config.model.film_model == "finite_rate_film" and result["profile"] is not None:
        names = diagnostics.name_out()[8:13]
        result_record["finite_rate_film"] = [
            {name: None if name == "manifold_resistance" and state[8] == 0. else float(value)
             for name, value in zip(names, diagnostics(state)[8:13], strict=True)}
            for state in profile.T
        ]
    if hasattr(liquid, "film_phase"):
        result["enrtl_statistics"] = dict(liquid.evaluator.stats)
    if mathematical:
        result_record['mathematical_calls'] = checkpoint['mathematical_calls']
    result_record.update(stage="finished", execution_status="completed", initialization=checkpoint["initialization"],
                         scaling=checkpoint["scaling"], initial_profile=checkpoint["initial_profile"], result=result,
                         physical_certification=physical, native_calls=checkpoint["native_calls"],
                         evaluation_failure=checkpoint.get("evaluation_failure"))
    return result_record


def execute_conserved_column(config: ColumnConfig | Mapping[str, Any], *, worker_args=("-m", "mea_absorption_column.benchmark_worker")) -> dict[str, Any]:
    """Execute one twelve-state case through its selected verified interpreter."""
    config = resolve_column_config(config.as_dict() if isinstance(config, ColumnConfig) else config)
    if config.preset != TWELVE_PRESET:
        raise ConfigurationError("execute_conserved_column requires the twelve_state_conserved preset")
    with tempfile.TemporaryDirectory(prefix="conserved_execute_") as temporary:
        temporary = Path(temporary)
        input_path, output_path = temporary / "input.json", temporary / "output.json"
        input_path.write_text(json.dumps(_safe({"task": "conserved_execution", "config": config.as_dict(),
            "output_path": str(output_path), "runtime_identity": config.engine.as_dict()})), encoding="utf-8")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(_ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            environment[name] = "1"
        completed = None
        cause = None
        try:
            completed = subprocess.run(
                [config.engine.python, *worker_args, str(input_path)],
                cwd=_ROOT, env=environment, capture_output=True, text=True,
                timeout=config.execution.wall_limit_s, check=False,
            )
        except BaseException as error:
            cause = error
        raw_output = output_path.read_text(encoding="utf-8") if output_path.is_file() else None
        transport = {
            "returncode": getattr(completed, "returncode", None),
            "stdout": getattr(completed, "stdout", None) if completed is not None else getattr(cause, "stdout", None),
            "stderr": getattr(completed, "stderr", None) if completed is not None else getattr(cause, "stderr", None),
            "cause": type(cause).__name__ if cause is not None else None,
            "message": str(cause) if cause is not None else None,
        }
        transport = {key: value.decode(errors="replace") if isinstance(value, bytes) else value for key, value in transport.items()}
        parsed = None
        output_error = None
        if raw_output is not None:
            try:
                parsed = json.loads(raw_output)
                if not isinstance(parsed, Mapping):
                    raise ValueError("worker output must be a JSON object")
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                output_error = str(error)
        checkpoint = parsed.get("last_checkpoint") if isinstance(parsed, Mapping) else None
        worker_failure = parsed.get("failure_kind") if isinstance(parsed, Mapping) else None
        timed_out = isinstance(cause, subprocess.TimeoutExpired)
        interrupted = isinstance(cause, KeyboardInterrupt)
        if output_error is not None or raw_output is None:
            status = ("interrupted" if interrupted else "timed_out" if timed_out else
                      "launch_failed" if isinstance(cause, OSError) else "output_invalid")
            return {"failure_kind": status, "execution_status": status, "message": output_error or "worker returned no output",
                    "raw_output": raw_output, "last_checkpoint": checkpoint or {}, "transport_failure":
                    "launch_failed" if isinstance(cause, OSError) else None, "transport": transport}
        if timed_out or interrupted:
            status = "interrupted" if interrupted else "timed_out"
            return {**parsed, "failure_kind": status, "execution_status": status,
                    "message": "Conserved execution worker was interrupted" if interrupted else "Conserved execution worker exceeded its wall limit",
                    "completed_payload": parsed if parsed.get("stage") == "finished" and isinstance(parsed.get("result"), Mapping) else None,
                    "last_checkpoint": checkpoint or {}, "transport": transport}
        if parsed.get("stage") == "finished" and not isinstance(parsed.get("result"), Mapping):
            return {"failure_kind": "output_invalid", "execution_status": "output_invalid",
                    "message": "Worker completed payload has the wrong shape", "raw_output": raw_output,
                    "last_checkpoint": checkpoint or {}, "transport": transport}
        transport_failure = "nonzero_exit" if transport["returncode"] not in (None, 0) else None
        status = worker_failure or transport_failure
        if status is not None:
            return {**parsed, "failure_kind": status, "execution_status": "failed",
                    "worker_failure_kind": worker_failure, "transport_failure": transport_failure,
                    "transport": transport}
        if parsed.get("stage") != "finished":
            return {**parsed, "failure_kind": "incomplete", "execution_status": "incomplete",
                    "message": "Worker returned a checkpoint without a completed payload",
                    "last_checkpoint": checkpoint or {}, "transport": transport}
        return {**parsed, "execution_status": "completed", "transport": transport}


def _structured_solver_success(method: str, stages: Mapping[str, Any]) -> bool:
    required = {"single": ("root", "ivp"), "scipy-bvp": ("outer",), "finite": ("outer",)}.get(method, ("outer",))
    if not stages or any(
        isinstance(stage, Mapping) and (
            stage.get("success") is False or stage.get("status") == "timed_out"
        )
        for stage in stages.values()
    ):
        return False
    return all(
        isinstance(stages.get(name), Mapping) and stages[name].get("success") is True
        for name in required
    )


def _run_conserved_preparation(config: ColumnConfig, *, worker_args=None) -> dict[str, Any]:
    """Run the configured conserved column and retain the actual worker result."""
    output_dir = Path(config.execution.output_dir) if config.execution.output_dir else None
    if output_dir is not None:
        if output_dir.exists():
            raise FileExistsError(f"Refusing overwrite existing output directory: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    base = {
        "schema_version": 1,
        "attempt_id": f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:12]}",
        "preset": config.preset,
        "formulation": config.model.formulation,
        "native_layout": config.model.layout,
        "coordinate": config.model.coordinate,
        "config": config.as_dict(),
        "config_sha256": config.resolved_config_sha256,
        "source_identity": _source_identity(),
        "execution": {"status": "prepared", "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "numerical_acceptance": "not_evaluated",
        "physical_acceptance": "not_evaluated",
        "scientific_acceptance": "not_evaluated",
        "physical_certification": {"accepted": None, "reason": "worker has not returned a candidate"},
        "native_profile": {"available": False, "reason": "worker has not returned a native profile"},
        "solver": {"method": config.numerics.method, "stages": {}},
        "limitations": [
            "exploratory numerical attempt only; no solution-verification, validation, or scientific-promotion claim",
            (
                "diagonal ionic mobilities are estimated from the retained #112 input table"
                if config.model.film_model == "species_film"
                else "species mobilities are case-estimated and use the declared harmonic-mean closure"
                if config.model.film_model != "enhancement_reference"
                else "the enhancement reference retains its declared empirical kinetics and diffusivity basis"
            ),
            "native vapor caloric reference remains provisional for thermal interpretation",
            "physical certification is limited to the native grid and configured film quadrature",
            "the case-declared 3C policy does not establish continuous-profile or peak behavior",
        ],
        "failure": None,
    }
    if config.model.thermo_model in ENRTL_PRESETS:
        from .Thermodynamics.enrtl import wheel_identity
        base["enrtl_wheel_sha256"] = wheel_identity()
    if config.solvent and config.solvent.mathematical:
        base['limitations'] = ['Mathematical numerical verification only; no physical validation or real second-solvent prediction',
                               'Prescribed mathematical closures and one-second reference amounts; immutable Engine identity identifies environment only']
    _record(output_dir, "resolved_config.json", config.as_dict())
    _record(output_dir, "attempt.json", base)
    try:
        prepared = execute_conserved_column(config, worker_args=worker_args) if worker_args else execute_conserved_column(config)
        if prepared.get("failure_kind") or prepared.get("execution_status") in {"incomplete", "output_invalid", "interrupted"}:
            kind = prepared["failure_kind"]
            base["execution"].update(status=prepared.get("execution_status", "failed"), runtime_s=time.perf_counter() - started)
            base["physical_certification"] = prepared.get("physical_certification", base["physical_certification"])
            base["failure"] = {"kind": kind, "phase": prepared.get("last_checkpoint", {}).get("stage", "worker"),
                               "message": prepared.get("message"), "last_checkpoint": prepared.get("last_checkpoint"),
                               "worker_failure_kind": prepared.get("worker_failure_kind"),
                               "transport_failure": prepared.get("transport_failure"),
                               "transport": prepared.get("transport"), "raw_output": prepared.get("raw_output"),
                               "completed_payload": prepared.get("completed_payload")}
            _record(output_dir, "attempt.json", base)
            return base
        base.update({
            "resolved_inputs": prepared["resolved_inputs"],
            "engine": prepared["engine"],
            "transport": prepared.get("transport"),
            "dependencies": {"assets": prepared["assets"], "capabilities": prepared["capabilities"]},
            "assembly": prepared["layout"],
            "result": prepared.get("result"),
            "initialization": prepared.get("initialization"), "scaling": prepared.get("scaling"),
            "initial_profile": prepared.get("initial_profile"), "native_calls": prepared.get("native_calls"),
            "mathematical_calls": prepared.get("mathematical_calls"),
            "physical_certification": prepared.get("physical_certification"),
            "diagnostics": {"assembly": "complete", "solver_failure": prepared.get("result", {}).get("failure"),
                            "physical_certification": prepared.get("physical_certification")},
            "native_profile": {"available": prepared.get("result", {}).get("profile") is not None,
                               "grid": prepared.get("result", {}).get("grid"),
                               "state_matrix": prepared.get("result", {}).get("profile")},
            "solver": {"method": config.numerics.method, "stages": {"outer": {
                "success": bool((prepared.get("result", {}).get("solver_statistics") or {}).get("success", False)),
                "status": prepared.get("result", {}).get("status")}}},
        })
        if config.model.thermo_model in ENRTL_PRESETS:
            from .Thermodynamics.enrtl import wheel_identity
            base["enrtl_wheel_sha256"] = wheel_identity()
        if "finite_rate_film" in prepared:
            base["diagnostics"]["finite_rate_film"] = prepared["finite_rate_film"]
    except CapabilityRefusal as error:
        base["execution"].update(status="failed", runtime_s=time.perf_counter() - started)
        base["failure"] = {"kind": "capability_refusal", "phase": "preparation", "message": str(error)}
    except TimeoutError as error:
        base["execution"].update(status="timed_out", runtime_s=time.perf_counter() - started)
        base["failure"] = {"kind": "timed_out", "phase": "preparation", "message": str(error)}
    except (ConfigurationError, OSError, RuntimeError, ValueError) as error:
        base["execution"].update(status="failed", runtime_s=time.perf_counter() - started)
        base["failure"] = {"kind": "preparation_failed", "phase": "preparation", "message": str(error)}
    else:
        base["execution"]["runtime_s"] = time.perf_counter() - started
        base["execution"]["status"] = "completed"
        base["numerical_acceptance"] = "accepted" if prepared.get("result", {}).get("accepted") else "rejected"
        profile = prepared.get("result", {}).get("profile")
        certificate = prepared.get("physical_certification") or {}
        if profile is None:
            base["physical_acceptance"] = "not_evaluated"
            reason = "candidate profile unavailable"
        elif certificate.get("accepted") is True:
            base["physical_acceptance"] = "accepted"
            reason = "complete physical certification accepted"
        else:
            base["physical_acceptance"] = "rejected"
            reason = certificate.get("reason", "physical certification rejected")
        base["diagnostics"]["physical_acceptance_reason"] = reason
        if config.dependencies.thermodynamics_input and (base["numerical_acceptance"] != "accepted" or base["physical_acceptance"] != "accepted"):
            base["failure"] = {"kind": prepared["result"].get("failure_kind", "outer_solve_failure"),
                               "phase": "solve_or_certification", "message": reason,
                               "native_cause": prepared.get("evaluation_failure")}
    if output_dir is not None:
        _record(output_dir, "resolved_config.json", config.as_dict())
        _record(output_dir, "attempt.json", base)
    return base

def run_column(config: ColumnConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Run one column case and retain stage and failure provenance."""
    if not isinstance(config, ColumnConfig):
        if hasattr(config, "as_dict"):
            config = config.as_dict()
        if not isinstance(config, Mapping):
            raise ConfigurationError("Column configuration must be a mapping or resolved config record")
        config = resolve_column_config(config)
    else:
        # Re-resolve even a dataclass instance so dataclasses.replace cannot bypass
        # the same wire-level validation used for TOML/JSON configurations.
        config = resolve_column_config(config.as_dict())
    if config.preset == "twelve_state_conserved":
        return _run_conserved_preparation(config)
    if config.preset != "seven_state_legacy":
        raise ConfigurationError(f"Unsupported column preset: {config.preset}")

    output_dir = None
    parent_attempt_id = None
    prepared = None
    if config.execution.output_dir is not None:
        output_dir = Path(config.execution.output_dir)
        if output_dir.exists():
            existing_path = output_dir / "attempt.json"
            existing = json.loads(existing_path.read_text(encoding="utf-8")) if existing_path.is_file() else None
            if not config.execution.resume or existing is None:
                raise FileExistsError(f"Refusing overwrite existing output directory: {output_dir}")
            if existing.get("config_sha256") != config.resolved_config_sha256:
                raise ConfigurationError("Resume configuration fingerprint does not match retained attempt")
            if existing is None or existing.get("resolved_inputs") is None:
                raise ConfigurationError("Retained attempt lacks resolved inputs required for safe resume")
            retained_source = existing.get("source_identity") or {}
            current_source = _source_identity()
            for key in ("commit", "dirty_paths", "source_tree_sha256", "dirty_patch_sha256"):
                if retained_source.get(key) != current_source.get(key):
                    raise ConfigurationError(f"Resume source identity mismatch: {key}")
            prepared_frame, prepared_source = _case_frame(config)
            prepared_inputs = _resolved_inputs(config, prepared_frame)
            prepared_engine = verify_engine(config.engine)
            stored_lineage = (existing.get("resolved_inputs") or {}).get("source_lineage", {})
            current_lineage = prepared_inputs.get("source_lineage", {})
            for key in ("source_file_sha256", "source_row_sha256", "physical_input_file_sha256"):
                if stored_lineage.get(key) != current_lineage.get(key):
                    raise ConfigurationError(f"Resume input identity mismatch: {key}")
            stored_engine = existing.get("engine") or {}
            for key in ("wheel", "expected_sha256", "actual_sha256", "expected_commit", "python", "status"):
                if stored_engine.get(key) != prepared_engine.get(key):
                    raise ConfigurationError(f"Resume Engine identity mismatch: {key}")
            prepared = (prepared_frame, prepared_source, prepared_inputs, prepared_engine)
            if existing.get("numerical_acceptance") == "accepted" and existing.get("execution", {}).get("status") == "completed":
                return existing
            if not config.execution.retry:
                return existing
            parent_attempt_id = existing.get("attempt_id")
            output_dir = output_dir.parent / f"{output_dir.name}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:8]}"
        output_dir.mkdir(parents=True, exist_ok=False)

    attempt_id = f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:12]}"

    base = {
        "schema_version": 1,
        "attempt_id": attempt_id,
        "parent_attempt_id": parent_attempt_id,
        "preset": config.preset,
        "formulation": config.model.formulation,
        "native_layout": config.model.layout,
        "coordinate": config.model.coordinate,
        "config": config.as_dict(),
        "config_sha256": config.resolved_config_sha256,
        "source_identity": _source_identity(),
        "resolved_inputs": None,
        "engine": None,
        "execution": {
            "status": "prepared",
            "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "solver": {"method": config.numerics.method, "stages": {}},
        "legacy_outcome": None,
        "numerical_acceptance": "not_evaluated",
        "physical_acceptance": "not_evaluated",
        "scientific_acceptance": "not_evaluated",
        "native_profile": {"available": False, "reason": "preparation has not completed"},
        "observables": {},
        "diagnostics": {},
        "failure": None,
    }
    _record(output_dir, "resolved_config.json", config.as_dict())
    _record(output_dir, "attempt.json", base)
    started = time.perf_counter()

    def finish() -> dict[str, Any]:
        _record(output_dir, "attempt.json", base)
        return base

    try:
        if prepared is None:
            frame, case_source = _case_frame(config)
            inputs = _resolved_inputs(config, frame)
            engine = verify_engine(config.engine)
        else:
            frame, case_source, inputs, engine = prepared
        base["resolved_inputs"] = inputs
        base["engine"] = engine
        _record(output_dir, "attempt.json", base)

        from . import benchmark

        result = benchmark._run_one_case(
            frame, 0, case_source, config.numerics.method, config.model.thermo_model,
            _settings(config, output_dir, inputs),
        )
        stage_status = result.get("solver_stage_status") or {}
        message = str(result.get("message") or "")
        timed_out = (
            result.get("jacobian_status") == "subprocess_timeout"
            or any(stage.get("status") == "timed_out" for stage in stage_status.values() if isinstance(stage, Mapping))
            or "exceeded subprocess_timeout_s" in message
        )
        failed_stage = any(
            isinstance(stage, Mapping) and stage.get("success") is False
            for stage in stage_status.values()
        )
        solver_success = bool(result.get("success", False))
        worker_failure_kind = result.get("failure_kind")
        if worker_failure_kind == "capability_refusal":
            execution_status = "failed"
            failure_kind = "capability_refusal"
        elif timed_out:
            execution_status = "timed_out"
            failure_kind = "timed_out"
        elif failed_stage or not solver_success:
            execution_status = "failed"
            failure_kind = "solver_failed"
        else:
            execution_status = "completed"
            failure_kind = None

        base["execution"].update({"status": execution_status, "runtime_s": time.perf_counter() - started})
        base["solver"]["stages"] = stage_status
        base["solver"]["legacy_message"] = result.get("message")
        base["solver"]["iterations"] = result.get("solver_iterations")
        base["solver"]["final_mesh_nodes"] = result.get("final_mesh_nodes")
        base["legacy_outcome"] = {"success": solver_success, "message": result.get("message")}

        boundary = result.get("boundary_residual_norm")
        capture_error = result.get("capture_error_pct")
        numerical_criteria = []
        if config.acceptance.boundary_residual_max is not None:
            numerical_criteria.append(
                boundary is not None and math.isfinite(float(boundary))
                and float(boundary) <= config.acceptance.boundary_residual_max
            )
        observation_criteria = []
        if config.acceptance.capture_error_max_pct is not None:
            observation_criteria.append(
                capture_error is not None and math.isfinite(float(capture_error))
                and abs(float(capture_error)) <= config.acceptance.capture_error_max_pct
            )
        if not observation_criteria:
            base["observation_agreement"] = "not_evaluated"
        elif execution_status != "completed":
            base["observation_agreement"] = "rejected"
        else:
            base["observation_agreement"] = "accepted" if all(observation_criteria) else "rejected"
        base["observation_agreement_scope"] = "capture agreement only"
        if execution_status != "completed":
            base["numerical_acceptance"] = "rejected"
        elif numerical_criteria:
            if not stage_status:
                # A passing scalar criterion cannot turn an unstructured legacy
                # row into a numerical acceptance. A failing criterion can still
                # reject the row without inventing solver-stage evidence.
                base["numerical_acceptance"] = "not_evaluated" if all(numerical_criteria) else "rejected"
            else:
                structured = _structured_solver_success(config.numerics.method, stage_status)
                base["numerical_acceptance"] = (
                    "accepted" if all(numerical_criteria) and structured and not failed_stage else "rejected"
                )
        else:
            base["numerical_acceptance"] = "not_evaluated"

        base["observables"] = {
            "capture": {
                "value": result.get("capture_pct"),
                "unit": "percent",
                "basis": "specified inlet vapor CO2",
                "model_value": result.get("raw_capture_pct", result.get("capture_pct")),
                "corrected_value": result.get("capture_pct"),
            },
            "temperature_rmse": {
                "value": result.get("temperature_rmse_K"),
                "unit": "K",
                "basis": "case temperature taps",
            },
            "boundary_residual_norm": {
                "value": boundary,
                "unit": "percent-norm",
                "basis": "legacy seven-state boundary equations",
            },
        }
        base["diagnostics"] = {
            "solver_stage_status": stage_status,
            "failure_kind": worker_failure_kind,
            "boundary_residual_components": result.get("boundary_residual_components"),
            "max_rms_residual": result.get("max_rms_residual"),
            "max_scaled_boundary_residual": result.get("max_scaled_boundary_residual"),
            "first_failed_domain": result.get("first_failed_domain"),
            "domain_guard_counts": result.get("domain_guard_counts"),
        }
        if result.get("_native_grid") is not None and result.get("_native_state_scaled") is not None:
            base["native_profile"] = {
                "available": True,
                "grid": {
                    "values": result["_native_grid"],
                    "unit": "normalized_height",
                    "identity": "native_solver_grid",
                },
                "state_matrix_scaled": result["_native_state_scaled"],
                "layout": result.get("_native_state_layout"),
                "sampled_profiles": result.get("_profiles"),
            }
        else:
            base["native_profile"] = {
                "available": False,
                "reason": "solver did not return an internal native profile",
            }
        if result.get("worker_identity") is not None:
            base["engine"]["worker"] = result["worker_identity"]
        base["result"] = result
        if failure_kind:
            base["failure"] = {
                "kind": failure_kind,
                "phase": "worker_preparation" if result.get("jacobian_status") == "capability_refusal" else "solver",
                "cause": result.get("message"),
                "diagnostics": base["diagnostics"],
            }
    except KeyboardInterrupt as exc:
        base["execution"].update({"status": "interrupted", "runtime_s": time.perf_counter() - started})
        base["failure"] = {"kind": "interrupted", "cause": str(exc), "diagnostics": base["diagnostics"]}
        base["result"] = None
    except TimeoutError as exc:
        base["execution"].update({"status": "timed_out", "runtime_s": time.perf_counter() - started})
        base["failure"] = {"kind": "timed_out", "cause": str(exc), "diagnostics": base["diagnostics"]}
        base["result"] = None
    except Exception as exc:
        base["execution"].update({"status": "failed", "runtime_s": time.perf_counter() - started})
        base["failure"] = {"kind": type(exc).__name__, "cause": str(exc), "diagnostics": base["diagnostics"]}
        base["result"] = None
    return finish()
