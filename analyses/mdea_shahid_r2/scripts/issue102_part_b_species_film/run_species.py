"""Couple the common conservative collocation solver to the Shahid R2 closures."""

import argparse
import runpy
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import brentq

from mea_absorption_column.BVP.Coupled_Column import build_coupled_column_functions
from mea_absorption_column.BVP.Methods.Casadi_Collocation import solve_conservative_collocation
from mea_absorption_column.column import _species_film_certificate
from mea_absorption_column.Transport.shahid_transport import MdeaFilmTransport, ShahidTransport

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EARLIER = HERE.parent / 'issue102_exploratory_r2'
PART_A = ROOT / "analyses/mdea_shahid_r2/results/runs/issue102_part_a_thermal_pinch/attempts"
OUTPUT = ROOT / ".pse-runs/mdea_shahid_r2/issue102_part_b_species_film"
sys.path.insert(0, str(EARLIER))
import run_r2 as r2

IONS = ROOT / 'analyses/rigorous_film_inputs/transport/ionic_diffusivities.json'


def run(a):
    if a.seed and not a.seed.is_file():
        raise FileNotFoundError(a.seed)
    name = 'zero_wall' if a.wall == 0 else 'wall_15_amb_298.15'
    seed_file = PART_A / (name + '.json')
    source = r2.read(seed_file)
    audit = runpy.run_path(str(ROOT / 'scripts/check_epcsaft_integration.py'))
    contract = audit['load_contract']()
    engine = audit['resolve_epcsaft'](contract)
    pin = contract['final_identity']
    if (
        pin['engine_commit'] != '38fba6d496b64f932c3235359f86fc4ffa7393cf'
        or pin['wheel_sha256'] != engine['wheel_sha256']
    ):
        raise ValueError("R2 requires the identified 38fba6d4 wheel")
    z0 = source['z_from_gas_inlet_m']
    grid = (
        r2.case_grid((a.nodes - 1) // 17)
        if a.nodes in (35, 69) and not a.uniform
        else np.linspace(0.0, r2.LENGTH, a.nodes)
    )
    # Interpolate on the actual retained grid, including both feed boundaries.
    seed = np.zeros((12, a.nodes))
    seed[:7] = [np.interp(grid, z0, y) for y in np.array(source['states']).T]
    for j, key in enumerate(['liquid_holdup', 'co2_flux', 'water_flux'], 7):
        seed[j] = np.interp(grid, z0, [n[key] for n in source['nodes']])
    fl, fv = source['lean_feed_mol_s'], source['gas_feed_mol_s']
    liquid, vapor = r2.make_phases()
    packing = r2.PACKING.copy()
    if a.packing == 'bx':
        packing[:2] = 492.0, 0.90
    tr = ShahidTransport(a.viscosity, a.packing, a.sigma)
    if a.bx_fraction < 1.0:
        # The BX kL is about eight times the Tsai/Chinen value. Continue the
        # positive transfer coefficients in log space to initialize the BX run.
        tsai = ShahidTransport(a.viscosity, "tsai", a.sigma)
        bx_transfer = tr.transfer

        def interpolate_transfer(*args):
            left = tsai.transfer(*args)
            right = bx_transfer(*args)
            return [l * (r / l) ** a.bx_fraction for l, r in zip(left, right, strict=True)]

        tr.transfer = interpolate_transfer
    film_transport = lambda phase: MdeaFilmTransport(
        phase, tr, IONS, a.kinetics, a.cation, 0.0 if a.unloaded_amine_diffusion else 0.6
    )
    for i, col in enumerate(seed.T):
        fc, fw, _, _, tl, _, pressure = col[:7]
        surface_f = np.interp(grid[i], z0, [n['interface_co2_fugacity_pa'] for n in source['nodes']])

        def free_f(c):
            return float(liquid([tl, pressure, c, fw, fl[2]])[liquid.output_index['fugacity:carbon-dioxide']])

        # Approximate the instantaneous-ion loading at the interface from
        # part of the fugacity rise. Molecular CO2 takes the remaining rise.
        bulk_f = free_f(fc)
        target = bulk_f + 0.4 * (surface_f - bulk_f)
        upper = max(1.5 * fl[2], 1.1 * fc)
        if target > bulk_f and free_f(upper) > target:
            ci = brentq(lambda c: free_f(c) - target, fc, upper)
            seed[11, i] = np.log(ci / fc)
    options = dict(
        cells=a.cells,
        multiplier=1.0,
        mobility_power=a.mobility,
        gondal_enabled=not a.no_oh,
        reduced=seed,
        grid=grid,
        transport_factory=film_transport,
        equilibrium=a.equilibrium,
    )
    node, boundary, diag = build_coupled_column_functions(
        liquid,
        vapor,
        liquid_feed_mol_s=fl,
        vapor_feed_mol_s=fv,
        liquid_temperature_k=303.15,
        vapor_temperature_k=303.15,
        bottom_pressure_pa=r2.PRESSURE,
        area_m2=r2.AREA,
        packing=packing,
        species_diffusivities=None,
        co2_model='species_film',
        species_film_options=options,
        transport=tr,
        wall=(a.wall, 0.046, 298.15),
    )
    state = diag.species_seed
    for i, col in enumerate(state.T):
        d = diag(grid[i], col)
        col[10] = float(d[4]) * (col[5] - col[4]) + np.asarray(d[6]).ravel() @ col[8:10]
    if a.seed:
        with np.load(a.seed) as prev:
            warm = np.array([np.interp(grid, prev['grid'], v) for v in prev['state']])
            state[:11] = warm[:11]
            old_faces = (
                np.asarray(prev["faces"])
                if "faces" in prev
                else np.tile(np.linspace(0, 1, 7), (len(prev['grid']), 1))
            )
            old_faces = np.array([np.interp(grid, prev['grid'], v) for v in old_faces.T]).T
            old_cells = old_faces.shape[1] - 1
            old_start, new_start = 11 + 7 * (old_cells + 1), 11 + 7 * (a.cells + 1)
            n_source = (warm.shape[0] - old_start) // old_cells
            for i, faces in enumerate(diag.species_faces):
                old_mid = (old_faces[i, 1:] + old_faces[i, :-1]) / 2
                mid = (faces[1:] + faces[:-1]) / 2
                old_y = warm[11:old_start, i].reshape(-1, 7).T
                new_y = [np.interp(np.r_[0, mid], np.r_[0, old_mid, 1], np.r_[row, 0]) for row in old_y]
                state[11:new_start, i] = np.asarray(new_y).ravel(order="F")
                old_q = warm[old_start:, i].reshape(-1, n_source).T
                new_q = state[new_start:, i].reshape(a.cells, -1)
                for j in range(min(new_q.shape[1], n_source)):
                    new_q[:, j] = np.interp(mid, old_mid, old_q[j])
    n = state.shape[0]
    lower = np.r_[[1e-10] * 4, 285.0, 285.0, 3.9e6, 1e-8, -0.5, -0.1, -1e6, np.full(n - 11, -np.inf)]
    upper = np.r_[[0.2] * 4, 370.0, 370.0, 4.1e6, packing[1] - 0.001, 0.5, 0.1, 1e6, np.full(n - 11, np.inf)]
    print('solving', a.label, a.nodes, a.cells, 'seed_extent', float(np.max(abs(state[11:]))), flush=True)
    result = solve_conservative_collocation(
        node,
        boundary,
        grid,
        state,
        lower,
        upper,
        state_scale=np.r_[0.005, 0.06, 0.007, 0.0001, 310, 310, 4e6, 0.02, 0.01, 0.001, 1e4, np.ones(n - 11)],
        balance_scale=[0.005, 0.0001, 0.005, 0.0001, 1000.0, 1000.0, 100.0],
        algebraic_scale=np.r_[0.02, 1.0, 0.01, 0.001, 1e4, np.ones(n - 12)],
        boundary_scale=r2.BOUNDARY_SCALE,
        tolerance=1e-6 if a.cells >= 48 else 1e-7,
        max_iterations=65,
    )
    record = {
        k: result.get(k) for k in ['accepted', 'status', 'iterations', 'scaled_residual_inf', 'failure']
    }
    record.update(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        starting_profile=str(seed_file.relative_to(ROOT)),
        engine=pin['engine_commit'],
        wheel_sha256=engine['wheel_sha256'],
    )
    if result.get('profile') is not None:
        u = result['profile']
        np.savez_compressed(a.output / (a.label + '.npz'), grid=grid, state=u, faces=diag.species_faces)
        _, inlet = liquid.solve((source['inputs']['liquid_t'], u[6, -1], *fl))
        record.update(
            liquid_linear_solver=inlet.linear_solver, inlet_tolerance_met=inlet.requested_tolerance_met
        )
        ztap, observed = r2.figure_data()
        dry = u[2] / (u[2] + fv[2])
        wet = u[2] / (u[2] + u[3] + fv[2])
        taps = 100 * np.interp(r2.LENGTH - ztap, grid, dry)
        wet_taps = 100 * np.interp(r2.LENGTH - ztap, grid, wet)
        film = _species_film_certificate(diag, grid, u)
        evaluated = [node(z, col) for z, col in zip(grid, u.T, strict=True)]
        conserved = np.array([np.asarray(v[0]).ravel() for v in evaluated])
        wall_w_m = a.wall * np.pi * 0.046 * (u[4] - 298.15)
        integrated = np.r_[0.0, np.cumsum(np.diff(grid) * (wall_w_m[1:] + wall_w_m[:-1]) / 2)]
        energy = conserved[:, 4] - conserved[:, 5] - integrated
        record.update(
            dry_removal=100 * (1 - taps[0] / taps[-1]),
            wet_removal=100 * (1 - wet_taps[0] / wet_taps[-1]),
            dry_tap_mol_pct=taps,
            wet_tap_mol_pct=wet_taps,
            rmse=np.sqrt(np.mean((taps[:-1] - 100 * observed[:-1]) ** 2)),
            max_liquid_T=max(u[4]),
            wall_W=integrated[-1],
            energy_span_W=np.ptp(energy),
            material_span_mol_s=max(
                np.ptp(conserved[:, 0] - conserved[:, 2]), np.ptp(conserved[:, 1] - conserved[:, 3])
            ),
            film_max={k: float(np.max(v)) for k, v in film.items() if k.startswith('scaled_')},
            material_cell_mol_s=float(np.max(abs(result['defects'][:4]))),
            energy_cell_W=float(np.max(abs(result['defects'][4:6]))),
            max_film_equation=float(np.max(abs(result['algebraic_residual'][5:]))),
            axial=dict(z=grid, dry_co2=dry, liquid_T=u[4], gas_T=u[5], surface_flux=u[8], wall_w_m=wall_w_m),
        )
        record["physical_checks_pass"] = bool(
            max(record["material_span_mol_s"], record["material_cell_mol_s"]) <= 1e-12
            and max(record["energy_span_W"], record["energy_cell_W"]) <= 1e-5
            and max(record["film_max"].values()) <= 1e-6
            and record["max_film_equation"] <= 1e-6
            and result["scaled_residual_inf"] <= 1e-6
            and result["scaled_bound_violation_inf"] == 0
        )
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--uniform', action='store_true', help='Uniform physical nodes for initialization')
    parser.add_argument('--unloaded-amine-diffusion', action='store_true', help='Match Part A Snijder basis')
    parser.add_argument('--nodes', type=int, default=35)
    parser.add_argument('--cells', type=int, default=24)
    parser.add_argument('--wall', type=int, choices=[0, 15], default=15)
    parser.add_argument('--viscosity', choices=['weiland', 'pinto'], default='weiland')
    parser.add_argument('--kinetics', choices=['versteeg', 'pacheco', 'camacho'], default='versteeg')
    parser.add_argument('--no-oh', action='store_true')
    parser.add_argument('--sigma', type=float, default=1.0)
    parser.add_argument('--mobility', type=int, choices=[-1, 0, 1], default=0)
    parser.add_argument('--cation', choices=['walden', 'stokes'], default='walden')
    parser.add_argument('--packing', choices=['tsai', 'bx', 'bx_area_only'], default='tsai')
    parser.add_argument('--bx-fraction', type=float, default=1.0)
    parser.add_argument('--equilibrium', action='store_true')
    parser.add_argument('--output', type=Path, default=OUTPUT / 'attempts')
    parser.add_argument('--seed', type=Path)
    parser.add_argument('--wall-limit-s', type=int, default=600)
    a = parser.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    # Wall bound covers assembly, initialization, and all native solver calls.
    import signal

    signal.alarm(a.wall_limit_s)
    t = time.monotonic()
    record = run(a)
    record['elapsed_s'] = time.monotonic() - t
    r2.write(a.output / (a.label + '.json'), record)
    print(
        {
            k: record.get(k)
            for k in [
                'status',
                'iterations',
                'scaled_residual_inf',
                'dry_removal',
                'energy_span_W',
                'film_max',
                'failure',
            ]
        },
        flush=True,
    )


if __name__ == '__main__':
    main()
