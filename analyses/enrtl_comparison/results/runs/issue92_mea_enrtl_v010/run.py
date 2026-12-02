"""Matched NCCC campaign. Run from the repository root; each worker has a wall limit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from mea_absorption_column.Run_Model import run_model
from mea_absorption_column.Thermodynamics.reactive_bundle import CORRELATION_SOURCES, FIT_A, MODEL
from mea_absorption_column.misc.Get_Temperature_Enthalpy import get_liquid_enthalpy, get_vapor_enthalpy
from mea_absorption_column.misc.Scaling import scaling
from mea_absorption_column.Properties.Thermophysical_Properties import WATER_VAPORIZATION_ENTHALPY

OUT = Path(__file__).resolve().parent
DATA = Path('src/mea_absorption_column/data/NCCC_2017_model_inputs_mass.csv')
BASE = Path('analyses/nccc_validation/results/runs/fitA_article_20261128')
CASES = tuple(f'{i}C' for i in range(1, 8))
MODELS = {'fit_a': MODEL, 'zhang': 'enrtl_zhang2011', 'local6': 'enrtl_local6'}
LIMIT = 300


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda obj: obj.tolist()) + '\n')


def seed(case):
    """Convert one retained same-case profile from temperature to enthalpy-flow coordinates."""
    source = BASE / ('coarse' if case == '3C' else 'campaign_' + case)
    liquid = pd.read_csv(source/'Fl.csv').iloc[:, 1:4].to_numpy()
    vapor = pd.read_csv(source/'Fv.csv').iloc[:, 1:5].to_numpy()
    t = pd.read_csv(source/'T.csv')
    values = pd.read_csv(source/'solution_scaled.csv').to_numpy().T
    # Same default 95% capture and -100% water capture guesses as run_model.
    bottom_guess = liquid[-1] + np.array([.95*vapor[0, 0], 0., -vapor[0, 1]])
    hl_scale, hv_scale = scaling(t.Position.to_numpy(), [0., 0., 0., 0.,
        get_liquid_enthalpy(bottom_guess, 325.)*bottom_guess.sum(),
        get_vapor_enthalpy(vapor[0], t.Tv.iloc[0])*vapor[0].sum(), 0.])[4:6]
    for i, (fl, fv, tl, tv) in enumerate(zip(liquid, vapor, t.Tl, t.Tv, strict=True)):
        values[4, i] = get_liquid_enthalpy(fl, tl)*fl.sum()/hl_scale
        values[5, i] = get_vapor_enthalpy(fv, tv)*fv.sum()/hv_scale
    return values, source


def solve(arm, channels, case, nodes, directory):
    data = pd.read_csv(DATA, index_col=0)
    initial, source = seed(case)
    settings = dict(**CORRELATION_SOURCES, thermal_state_mode='enthalpy', transform_mode='raw',
                    co2_vapor_basis='wet_pcsaft', vapor_composition_mode='dry_saturated',
                    gas_flow_basis='reported_dry_mass', jacobian_mode='numerical',
                    reactive_reuse_states=True, reactive_dataset=str(FIT_A.relative_to(Path.cwd())),
                    mesh_points=nodes, tol=.05, bc_tol=.001, max_nodes=1000,
                    return_internal_profile=True, return_profiles=True, verbose=0)
    if arm != 'fit_a':
        settings['enrtl_channels'] = channels
    identity = dict(case=case, model=MODELS[arm], channel=channels, settings=settings,
                    execution={'wall_limit_s': LIMIT}, seed_source=str(source),
                    seed_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                    water_vaporization_J_mol=WATER_VAPORIZATION_ENTHALPY)
    write_json(directory/'inputs.json', identity)
    print(f'{arm} {channels} {case} {nodes} initial nodes; seed {identity["seed_sha256"]}', flush=True)
    result = run_model(data, method='scipy-bvp', run=data.index.get_loc(case),
                       thermo_model=MODELS[arm], staged_beds=False, return_details=True,
                       solver_settings={**settings, 'initial_guess_scaled': initial})
    write_json(directory/'result.json', {k:v for k,v in result.items() if not k.startswith('_')})
    profiles = result['_profiles']
    columns = {'Fl': list(profiles['Fl']), 'Fv': list(profiles['Fv']), 'T': ['Tl', 'Tv'],
               'Cl': list(profiles['Cl']), 'x': list(profiles['x']), 'Hl': ['Hlf','dHlf_dz'],
               'Hv': ['Hvf','dHvf_dz'], 'CO2': ['Nl_CO2','fv_CO2','fl_CO2','H_CO2_mix'],
               'enhance_factor': ['Ha','E'], 'Prop_l': ['rho_mol_l']}
    profile = pd.concat([profiles[key][names] for key, names in columns.items()], axis=1)
    profile.to_csv(directory/'profile.csv.gz', compression={'method': 'gzip', 'mtime': 0})
    np.savez_compressed(directory/'native.npz', z=result['_native_grid'],
                        state=result['_native_state_scaled'])
    print(result['message'], result['capture_pct'], flush=True)
    return 0 if result['success'] else 1


def label(arm, channel, case, nodes):
    return f'{case}_{arm}_{channel}_{nodes}'


def execute(job):
    directory = OUT/'attempts'/label(*job)
    directory.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, str(Path(__file__)), '--one', *map(str,job)]
    start = time.monotonic()
    with (directory/'solver.log').open('w') as log:
        log.write(f'Starting {job} with {LIMIT} s wall limit\n')
        log.flush()
        try:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=LIMIT).returncode
        except subprocess.TimeoutExpired:
            code = 124
    write_json(directory/'execution.json', dict(returncode=code, elapsed_s=time.monotonic()-start,
                                               wall_limit_s=LIMIT))
    print(directory.name, code, flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--one', nargs=4, metavar=('ARM','CHANNEL','CASE','NODES'))
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if any(os.getenv(k) != '1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')):
        parser.error('Set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1')
    if args.one:
        arm, channel, case, n = args.one
        sys.exit(solve(arm, channel, case, int(n), OUT/'attempts'/label(*args.one)))
    jobs = list(itertools.product(MODELS, ['both'], CASES, [21]))
    jobs += list(itertools.product(MODELS, ['both'], ['3C'], [41]))
    jobs += list(itertools.product(['zhang', 'local6'], ['fugacity','speciation'], CASES, [21]))
    if args.pilot:
        jobs = [('zhang', 'both', '3C', 21), ('fit_a', 'both', '3C', 21)]
    pending = []
    for job in jobs:
        existing = OUT/'attempts'/label(*job)
        if not existing.exists():
            pending.append(job)
        elif not (existing/'execution.json').is_file() or json.loads((existing/'execution.json').read_text())['returncode']:
            parser.error(f'Retained incomplete attempt in {existing}. Use a new output directory for another run.')
    jobs = pending
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        sys.exit(int(any(list(pool.map(execute, jobs)))))
