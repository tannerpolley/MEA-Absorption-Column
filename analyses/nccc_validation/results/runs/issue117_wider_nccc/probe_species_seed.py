"""Evaluate initial species-film constraints without starting a column solve."""

import argparse
from pathlib import Path

import numpy as np
from run import read, write

from mea_absorption_column.column import _prepare_conserved_column_in_process
from mea_absorption_column.config.column import resolve_column_config


def initial_residual(request_path):
    prepared = _prepare_conserved_column_in_process(
        resolve_column_config(read(request_path))
    )
    assembly = prepared["assembly"]
    profile = assembly["diagnostics"].species_seed
    reference = assembly["film_reference"]["scaling"]
    grid = assembly["coordinate"]
    evaluated = [
        tuple(np.asarray(value).ravel() for value in assembly["node"](z, state))
        for z, state in zip(assembly["node_coordinates"], profile.T, strict=True)
    ]
    conserved, sources, algebraic = [
        np.column_stack(values) for values in zip(*evaluated, strict=True)
    ]
    spacing = np.diff(grid)
    defects = np.diff(conserved, axis=1) - 0.5 * spacing * (
        sources[:, :-1] + sources[:, 1:]
    )
    balance_scale = np.asarray(reference["balance_scale"])
    denominator = balance_scale[:, None] * spacing
    for k, (fraction, return_temperature) in assembly["coolers"].items():
        denominator[:, k] = balance_scale * (grid[-1] - grid[0])
        denominator[4, k] = reference["boundary_scale"][4]
        defects[4, k] = profile[4, k] - (
            (1 - fraction) * profile[4, k + 1] + fraction * return_temperature
        )
    reduced_scale = np.asarray(reference["algebraic_scale"])
    film_scale = np.r_[
        reduced_scale[0],
        1.0,
        reduced_scale[2:],
        np.ones(len(algebraic) - len(reduced_scale)),
    ]
    scaled = np.abs(defects / denominator)
    row, cell = np.unravel_index(np.argmax(scaled), scaled.shape)
    algebraic_scaled = np.abs(algebraic / film_scale[:, None])
    equation, node = np.unravel_index(
        np.argmax(algebraic_scaled), algebraic_scaled.shape
    )
    boundary = np.asarray(assembly["boundary"](profile[:, 0], profile[:, -1])).ravel()
    return {
        "request": str(request_path),
        "scope": "Initial species state only, before the outer solver",
        "scaled_balance_inf": float(scaled.max()),
        "largest_balance_row": int(row),
        "largest_balance_cell_center_m": float((grid[cell] + grid[cell + 1]) / 2),
        "scaled_algebraic_inf": float(algebraic_scaled.max()),
        "largest_algebraic_zero_based_row": int(equation),
        "largest_algebraic_z_m": float(grid[node]),
        "scaled_boundary_inf": float(
            np.abs(boundary / reference["boundary_scale"]).max()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write(args.output, [initial_residual(path) for path in args.request])
