"""Evaluate the finite-rate interface initialization bracket at a declared feed."""

import argparse
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import casadi as ca
import numpy as np

from mea_absorption_column.column import _prepare_conserved_column_in_process
from mea_absorption_column.config.column import resolve_column_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("loading", nargs="+", type=float)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    case = json.loads(Path(request["case"]["physical_input_file"]).read_text())
    coupled = importlib.import_module("mea_absorption_column.BVP.Coupled_Column")
    fractions = coupled.finite_rate_film_fractions

    def record_bound(thickness, diffusivity, rate, conductance, tangent):
        expression = conductance - diffusivity * tangent
        nonlocal bound
        bound = ca.Function("positive_film_conductance", ca.symvar(expression), [expression])
        return fractions(thickness, diffusivity, rate, conductance, tangent)

    bound = None
    with patch.object(coupled, "finite_rate_film_fractions", record_bound):
        assembly = _prepare_conserved_column_in_process(resolve_column_config(request))["assembly"]
    bulk = np.asarray(case["initial_bulk_state"], dtype=float)
    balance = assembly["balance"]
    bulk[7] -= float(balance(bulk, [0., 0., 0.])[2])
    vapor = assembly["vapor"]
    gas_fugacity = float(balance(bulk, [0., 0., 0.])[4][vapor.output_index[f"fugacity:{vapor.roles['co2']}"]])
    rows = []
    for loading in args.loading:
        state = np.r_[bulk, 0., 0., 0., loading]
        conductance_difference = float(bound(state))
        residual = None
        if conductance_difference > 0.:
            diagnostics = assembly["diagnostics"](state=state)
            drive = gas_fugacity - diagnostics["interface_fugacity"]
            flux = drive / (diagnostics["gas_resistance"] + diagnostics["kinetic_resistance"])
            residual = float(diagnostics["integral"] / diagnostics["thickness"] - diagnostics["one_minus_theta"] * flux)
        rows.append(dict(log_loading=loading, conductance_minus_diffusivity_times_tangent=conductance_difference,
                         co2_flux_residual_mol_m2_s=residual))
    print(json.dumps({"request": str(args.request), "evaluations": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
