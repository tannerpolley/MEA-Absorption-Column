"""Paired eNRTL seed, 96-cell finite-rate column and Gondal sensitivity on #21 inputs."""

from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from mea_absorption_column.column import run_column

OUT = Path(__file__).resolve().parent
BASE = Path('analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate')
MODELS = {'zhang':'enrtl_zhang2011','local6':'enrtl_local6'}


def read(path):
    return json.loads(path.read_text())


def calculate(case, model, nodes, cells, gondal, rate, seed_continuation=False):
    reference_nodes = 65 if case in ('6C','7C') else 33
    request = read(BASE/case/f'{case}-{reference_nodes}-1-seed-1.json')['request']
    thermo = Path(request['dependencies']['thermodynamics_input'])
    transport = read(Path(request['dependencies']['transport_input']))
    inputs = OUT/'inputs'
    inputs.mkdir(exist_ok=True)
    path = inputs/f'{case}.transport.json'
    transport.update(thermodynamic_input=os.path.relpath(thermo,inputs), hydraulic_density='correlation')
    if model == 'zhang' and case == '6C':
        path = inputs/'6C.zhang.transport.json'
        original = read(Path(transport['case']['repository_path']))
        widened = {**original, 'initial_interface_bracket':[0.,1.5]}
        case_path = inputs / '6C.zhang.case.json'
        case_path.write_text(json.dumps(widened,indent=2)+'\n')
        request['case']['physical_input_file'] = os.path.relpath(case_path)
        transport['case'] = {'repository_path':os.path.relpath(case_path),
                             'sha256':hashlib.sha256(case_path.read_bytes()).hexdigest()}
        transport['execution_policy']['initial_interface_bracket'] = widened['initial_interface_bracket']
    payload = json.dumps(transport, indent=2)+'\n'
    if not path.exists() or path.read_text() != payload:
        path.write_text(payload)
    request['dependencies']['transport_input'] = os.path.relpath(path)
    request['initialization'] = {'values':{}}
    settings = request['numerics']['solver_settings']
    settings.update(nodes=nodes, liquid_density_source='correlation')
    request['model'] = dict(thermo_model=MODELS[model], film_model='enhancement_reference')
    seed = OUT/'attempts'/f'{case}_{model}_{nodes}_seed'
    continuation = seed.with_name(seed.name+'_continuation')
    if seed_continuation or (continuation/'attempt.json').is_file():
        seed = continuation
        settings.update(source_homotopy_initial_step=.25,source_homotopy_min_step=.0625)
    request['execution'].update(output_dir=str(seed), wall_limit_s=900 if nodes>=65 else 600,process_isolation=True)
    result = read(seed/'attempt.json') if (seed/'attempt.json').is_file() else None
    if result and result['physical_acceptance'] != 'accepted':
        prior = OUT/'previous_attempts'/(seed.name+'_'+str(time.time_ns()))
        prior.parent.mkdir(exist_ok=True)
        cp = (result.get('failure') or {}).get('last_checkpoint') or {}
        if cp.get('stage') == 'physical_verification' and (cp.get('result') or {}).get('accepted'):
            from recover import certify
            result = certify(seed/'attempt.json',result,request)
            seed.rename(prior)
            seed.mkdir()
            (seed/'attempt.json').write_text(json.dumps(result,indent=2))
        else:
            seed.rename(prior)
            result = None
    if result is None:
        result = run_column(request)
    if result['physical_acceptance'] != 'accepted' or result['numerical_acceptance'] != 'accepted':
        print(seed.name,result['execution']['status'], result['failure']['message'],flush=True)
        return False
    del result
    request['model']['film_model']='species_film'
    request['initialization']['values']['retained_profile']=str(seed/'attempt.json')
    settings.pop('source_homotopy_initial_step',None)
    settings.pop('source_homotopy_min_step',None)
    settings.update(film_cells=cells,film_rate_multiplier=rate,film_gondal_enabled=gondal)
    directory=OUT/'attempts'/f'{case}_{model}_{nodes}_{cells}_rate{rate}_gondal{int(gondal)}'
    if directory.exists():
        old = directory/'attempt.json.gz'
        if old.is_file():
            with gzip.open(old,'rt') as f:
                previous = json.load(f)
            if previous['physical_acceptance']=='accepted':
                return True
        prior = OUT/'previous_attempts'/(directory.name+'_'+str(time.time_ns()))
        prior.parent.mkdir(exist_ok=True)
        directory.rename(prior)
    request['execution'].update(output_dir=str(directory),wall_limit_s=900 if nodes>=65 else 600)
    result=run_column(request)
    print(directory.name,result['numerical_acceptance'],result['physical_acceptance'],
          result['failure']['message'] if result.get('failure') else '',flush=True)
    source = directory/'attempt.json'
    with source.open('rb') as raw, gzip.open(source.with_suffix('.json.gz'),'wb',compresslevel=5) as archive:
        shutil.copyfileobj(raw,archive)
    source.unlink()
    return result['physical_acceptance']=='accepted'


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',nargs='+',default=[f'{i}C' for i in range(1,8)])
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    parser.add_argument('--nodes',type=int)
    parser.add_argument('--cells',type=int,default=96)
    parser.add_argument('--no-gondal',action='store_true')
    parser.add_argument('--seed-continuation',action='store_true')
    parser.add_argument('--rate',type=float,default=FIT_A_FILM_RATE_MULTIPLIER)
    parser.add_argument('--workers',type=int,choices=(1,),default=1)
    args=parser.parse_args()
    if any(os.getenv(k)!='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')):
        parser.error('Set all three BLAS/OpenMP thread counts to one')
    jobs=[(c,m,args.nodes or (65 if c in ('6C','7C') else 33),args.cells,not args.no_gondal,args.rate,args.seed_continuation)
          for c in args.cases for m in args.models]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(lambda job:calculate(*job),jobs))
    raise SystemExit(int(not all(results)))
