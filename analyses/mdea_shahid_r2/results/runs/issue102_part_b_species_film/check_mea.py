"""Evaluate the full coupled 3C equations on the retained #21 candidate solution."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from mea_absorption_column.BVP.Coupled_Column import build_coupled_column_functions
from mea_absorption_column.column import _prepare_conserved_column_in_process
from mea_absorption_column.config.column import resolve_column_config

ROOT = Path(__file__).resolve().parents[5]
CANDIDATE = ROOT / 'analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate'


def data(film):
    header = json.loads((CANDIDATE / '3C' / f'3C-33-1-{film}-1.json').read_text())
    name = Path(header['numerical_record']).name
    with gzip.open(CANDIDATE / '3C' / 'numerical' / name) as f:
        return header, json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--solve', action='store_true')
    a = parser.parse_args()
    seed_record, seed = data('seed')
    inputs = CANDIDATE / 'inputs'
    request = seed_record['request']
    request['dependencies'].update(
        thermodynamics_input=str(inputs / 'thermodynamics.json'),
        transport_input=str(inputs / '3C.transport.json'),
    )
    request['case'].pop('physical_input_file')
    config = resolve_column_config(request)
    assembly = _prepare_conserved_column_in_process(config)['assembly']
    meta, native = data('species')
    grid = np.array(native['native_profile']['grid'])
    state = np.array(native['native_profile']['state_matrix'])
    fl, fv, tl, tv, _, _, area, pressure, packing = seed['resolved_inputs']['parameters']
    settings = meta['request']['numerics']['solver_settings']
    options = dict(
        cells=settings['film_cells'],
        multiplier=settings['film_rate_multiplier'],
        grid=grid,
        reduced=np.array(seed['native_profile']['state_matrix']),
        inputs=ROOT / 'analyses/rigorous_film_inputs',
        mobility_power=settings['film_mobility_power'],
    )
    node, boundary, diag = build_coupled_column_functions(
        assembly['liquid'],
        assembly['vapor'],
        species_diffusivities=None,
        co2_model='species_film',
        species_film_options=options,
        liquid_feed_mol_s=fl,
        vapor_feed_mol_s=fv,
        liquid_temperature_k=tl,
        vapor_temperature_k=tv,
        bottom_pressure_pa=pressure,
        area_m2=area,
        packing=packing,
    )
    values = {}
    for z, col in zip(grid, state.T, strict=True):
        for label, outputs in [
            ('node', node(z, col)),
            ('diagnostics', diag(z, col)),
            ('film', diag.species_film(z, col)),
        ]:
            for i, v in enumerate(outputs):
                values.setdefault(f'{label}_{i}', []).append(np.asarray(v))
    if a.solve:
        from mea_absorption_column.column import _conserved_execution_policy, _conserved_state_bounds
        from mea_absorption_column.BVP.Methods.Casadi_Collocation import solve_conservative_collocation

        low, high = _conserved_state_bounds(_conserved_execution_policy(config))
        extra = state.shape[0] - 11
        keys = ("state_scale", "balance_scale", "algebraic_scale", "boundary_scale")
        result = solve_conservative_collocation(
            node,
            boundary,
            grid,
            diag.species_seed,
            np.r_[low[:11], np.full(extra, -np.inf)],
            np.r_[high[:11], np.full(extra, np.inf)],
            **{key: native["scaling"][key] for key in keys},
            tolerance=settings["tolerance"],
            max_iterations=settings["max_iterations"],
        )
        profile = result["profile"]
        if profile is None:
            raise RuntimeError(result["failure"])
        values["solved_state"] = profile
        capture = 100 * (1 - profile[2, -1] / profile[2, 0])
        print(
            "capture",
            capture,
            "delta from #21 candidate",
            capture - 100 * (1 - state[2, -1] / state[2, 0]),
            "iterations",
            result["iterations"],
            "scaled residual",
            result["scaled_residual_inf"],
            flush=True,
        )
    np.savez_compressed(
        a.output, **values, boundary=np.asarray(boundary(state[:, 0], state[:, -1])), seed=diag.species_seed
    )


if __name__ == '__main__':
    main()
