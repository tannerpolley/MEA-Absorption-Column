"""Retry K4's fine species solve with a fixed-bulk film initialization."""

import importlib
import os
import sys
from pathlib import Path
from unittest.mock import patch

import casadi as ca
import numpy as np
from run import STUDY, THREADS, read, write

from mea_absorption_column.benchmark_worker import main as run_worker
from mea_absorption_column.config.column import resolve_column_config

COLUMN = importlib.import_module("mea_absorption_column.column")


def project_seed(assembly):
    diagnostics = assembly["diagnostics"]
    initial = diagnostics.species_seed.copy()
    reference = assembly["film_reference"]["scaling"]
    reduced_scale = np.asarray(reference["algebraic_scale"])
    scale_algebraic = np.r_[
        reduced_scale[0],
        1.0,
        reduced_scale[2:],
        np.ones(initial.shape[0] - 7 - len(reduced_scale)),
    ]
    scale_state = np.r_[reference["state_scale"][7:11], np.ones(initial.shape[0] - 11)]
    unknown = ca.MX.sym("algebraic_state", initial.shape[0] - 7)
    context = ca.MX.sym("height_and_bulk_state", 8)
    state = ca.vertcat(context[1:], unknown * ca.DM(scale_state))
    equations = assembly["node"](context[0], state)[2] / ca.DM(scale_algebraic)
    residual = ca.Function("fixed_bulk_film_residual", [unknown, context], [equations])
    root = ca.rootfinder(
        "fixed_bulk_film_root",
        "newton",
        residual,
        {"abstol": 1e-7, "max_iter": 20, "line_search": True, "error_on_fail": False},
    )
    records = []
    for index, coordinate in enumerate(assembly["node_coordinates"]):
        context_value = np.r_[coordinate, initial[:7, index]]
        old = initial[7:, index] / scale_state
        evaluated = np.asarray(residual(old, context_value)).ravel()
        continuity = abs(float(evaluated[1]))
        if continuity <= 1e3:
            continue
        candidate = np.asarray(root(old, context_value)).ravel() * scale_state
        after = np.asarray(residual(candidate / scale_state, context_value)).ravel()
        # Seed projection only. The common outer tolerances and original
        # acceptance certificates still apply to the returned column solve.
        adopted = bool(
            np.isfinite(candidate).all()
            and 0 < candidate[0] < 0.97
            and np.isfinite(after).all()
            and np.max(np.abs(after)) < continuity / 1000
        )
        records.append(
            {
                "node": index,
                "physical_height_m": float(assembly["coordinate"][index]),
                "before_scaled_co2_continuity": continuity,
                "before_scaled_algebraic_inf": float(np.abs(evaluated).max()),
                "after_scaled_algebraic_inf": float(np.abs(after).max())
                if np.isfinite(after).all()
                else None,
                "before_gas_co2_flux_mol_m2_s": float(initial[8, index]),
                "after_gas_co2_flux_mol_m2_s": float(candidate[1])
                if np.isfinite(candidate[1])
                else None,
                "local_iterations": root.stats().get("iter_count"),
                "adopted_in_seed": adopted,
            }
        )
        if adopted:
            initial[7:, index] = candidate
    diagnostics.species_seed = initial
    return records


def run_projected_worker(input_path):
    original = COLUMN._prepare_conserved_column_in_process
    payload = read(input_path)
    destination = Path(payload["config"]["execution"]["output_dir"]).parent

    def prepare(config):
        prepared = original(config)
        records = project_seed(prepared["assembly"])
        assert any(row["adopted_in_seed"] for row in records)
        write(destination / "local_projection.json", records)
        return prepared

    with patch.object(COLUMN, "_prepare_conserved_column_in_process", prepare):
        return run_worker([input_path])


def main():
    assert all(os.environ.get(key) == value for key, value in THREADS.items()), THREADS
    assert Path(os.environ["EPCSAFT_HSL_LIBRARY"]).is_file()
    case = STUDY / "attempts/K4"
    base = case / "species_33_projected"
    request = read(case / "species_33/request.json")
    base.mkdir()
    request["execution"]["output_dir"] = str(base / "result")
    write(base / "request.json", request)
    with (base / "run.log").open("w") as log:
        result = COLUMN._run_conserved_preparation(
            resolve_column_config(request),
            worker_args=(str(Path(__file__).resolve()), "--worker"),
        )
        failure = result.get("failure") or {}
        print(
            result["numerical_acceptance"],
            result["physical_acceptance"],
            {key: failure.get(key) for key in ("kind", "phase", "message")},
            file=log,
        )
    print(
        base, result["numerical_acceptance"], result["physical_acceptance"], flush=True
    )
    return 0 if result["physical_acceptance"] == "accepted" else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        raise SystemExit(run_projected_worker(sys.argv[2]))
    raise SystemExit(main())
