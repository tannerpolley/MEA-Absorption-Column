"""Issue 115 matched seven-state runs on the archived issue 92 feeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from mea_absorption_column.Run_Model import run_model

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / 'issue92_mea_enrtl_v010'
LIMIT = 600


def solve(arm, case, nodes, directory):
    baseline = BASE / 'attempts' / f'{case}_{arm if arm != "eos" else "fit_a"}_both_21'
    prior = json.loads((baseline / 'inputs.json').read_text())
    settings = prior['settings']
    data = pd.read_csv('src/mea_absorption_column/data/NCCC_2017_model_inputs_mass.csv', index_col=0)
    state = np.load(baseline / 'native.npz')
    grid = state['z']
    initial = state['state'].copy()
    profile = pd.read_csv(baseline / 'profile.csv.gz')
    for idx, name in ((4,'Tl'),(5,'Tv')):
        initial[idx] = np.interp(grid,profile.Position,profile[name]) / 400
    source = baseline
    coarse = OUT/'attempts'/f'{case}_{arm}_21'
    if nodes != 21 and (coarse/'native.npz').is_file():
        state = np.load(coarse/'native.npz')
        grid, initial = state['z'], state['state']
        source = coarse
    settings.update(energy_model='epcsaft' if arm == 'eos' else 'van_t_hoff',
                    thermal_state_mode='temperature', mesh_points=nodes, tol=.001, bc_tol=.0001)
    identity = dict(case=case, model=prior['model'], settings=settings,
                    seed=str(source), seed_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                    execution={'wall_limit_s': LIMIT})
    (directory / 'inputs.json').write_text(json.dumps(identity, indent=2))
    result = run_model(data, method='scipy-bvp', run=data.index.get_loc(case),
                       thermo_model=prior['model'], staged_beds=False, return_details=True,
                       solver_settings={**settings, 'initial_guess_scaled': initial,'initial_guess_z':grid})
    record = {k: v for k, v in result.items() if not k.startswith('_')}
    (directory / 'result.json').write_text(json.dumps(record, indent=2, default=lambda x:x.tolist()))
    np.savez_compressed(directory/'native.npz', z=result['_native_grid'],state=result['_native_state_scaled'])
    p = result['_profiles']
    profile = pd.concat([p['Fl'], p['Fv'].add_prefix('gas_'), p['T'][['Tl','Tv']],
                         p['Hl'][['Hlf']], p['Hv'][['Hvf']]], axis=1)
    profile.to_csv(directory/'profile.csv.gz')
    return int(not result['success'])


def execute(job):
    arm, case, nodes = job
    directory = OUT/'attempts'/f'{case}_{arm}_{nodes}'
    if (directory/'result.json').is_file() and json.loads((directory/'result.json').read_text())['success']:
        return 0
    if directory.exists():
        archive = OUT/'previous_attempts'
        archive.mkdir(exist_ok=True)
        directory.rename(archive/(directory.name+'_'+str(time.time_ns())))
    directory.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with (directory/'solver.log').open('w') as log:
        try:
            code = subprocess.run([sys.executable, __file__, '--one', arm, case, str(nodes)],
                                  stdout=log, stderr=subprocess.STDOUT, timeout=LIMIT).returncode
        except subprocess.TimeoutExpired:
            code = 124
    (directory/'execution.json').write_text(json.dumps(dict(returncode=code, elapsed_s=time.monotonic()-start,
                                                            wall_limit_s=LIMIT)))
    print(directory.name, code, flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--one', nargs=3)
    parser.add_argument('--arms', nargs='+', default=['zhang','local6','fit_a','eos'])
    parser.add_argument('--cases', nargs='+', default=[f'{i}C' for i in range(1,8)])
    parser.add_argument('--nodes', type=int, default=21)
    parser.add_argument('--workers', type=int, choices=(1,), default=1)
    args = parser.parse_args()
    if any(os.getenv(k) != '1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')):
        parser.error('Set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1')
    if args.one:
        arm, case, nodes = args.one
        sys.exit(solve(arm,case,int(nodes),OUT/'attempts'/f'{case}_{arm}_{nodes}'))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        sys.exit(int(any(list(pool.map(execute, [(a,c,args.nodes) for a in args.arms for c in args.cases])))))
