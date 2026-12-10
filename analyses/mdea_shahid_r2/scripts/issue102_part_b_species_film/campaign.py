"""Run the paired wall anchors and individual R2 perturbations on at most two cores."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
RETAINED = HERE.parents[1] / "results/runs/issue102_part_b_species_film"


def run(output, label, flags, seed, limit):
    if seed is not None:
        flags = [*flags, '--seed', str(seed)]
    attempt_dir = output / '_attempts' / f'{label}_{time.time_ns()}'
    attempt_dir.mkdir(parents=True, exist_ok=False)
    cmd = [
        sys.executable,
        str(HERE / 'run_species.py'),
        label,
        '--output',
        str(attempt_dir),
        '--wall-limit-s',
        str(limit),
        *flags,
    ]
    log_path = attempt_dir / (label + '.log')
    with log_path.open('w') as log:
        try:
            outcome = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=limit + 10)
        except subprocess.TimeoutExpired:
            log.write(f'Process exceeded {limit + 10} s.\n')
            return None
    if outcome.returncode != 0:
        print(label, 'exit', outcome.returncode, 'see log', log_path, flush=True)
        return None
    result = attempt_dir / (label + '.json')
    if not result.exists():
        print(label, 'exit', outcome.returncode, 'missing result; see log', log_path, flush=True)
        return None
    record = json.loads(result.read_text())
    shutil.copy2(log_path, output / (label + '.log'))
    shutil.copy2(result, output / (label + '.json'))
    npz = attempt_dir / (label + '.npz')
    if npz.exists():
        shutil.copy2(npz, output / (label + '.npz'))
    print(label, record.get('dry_removal'), record['status'], record['elapsed_s'], flush=True)
    return output / (label + '.npz') if record.get('physical_checks_pass') else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=['column', 'mesh', 'packing', 'all'], default='all')
    parser.add_argument('--workers', type=int, choices=[1, 2], default=2)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--warm-starts', type=Path, default=RETAINED / 'attempts')
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    groups = {k: [] for k in ('column', 'mesh', 'packing')}
    for name in (
        'cooled35',
        'adiabatic35',
        'pacheco',
        'camacho',
        'no_oh',
        'pinto',
        'sigma_low',
        'sigma_high',
        'mobility_low',
        'mobility_high',
        'cation_stokes',
        'equilibrium',
        'equilibrium_adiabatic',
        'cooled_n35_m48',
        'cooled_n35_m96',
        'cooled_n69_m96',
        'adiabatic_n35_m48',
        'adiabatic_n35_m96',
        'adiabatic_n69_m96',
    ):
        opt = json.loads((a.warm_starts / (name + '.json')).read_text())['options']
        flags = ['--' + k.replace('_', '-') for k in ('no_oh', 'equilibrium') if opt[k]]
        for k in (
            'cells',
            'nodes',
            'wall',
            'kinetics',
            'sigma',
            'mobility',
            'cation',
            'viscosity',
            'packing',
        ):
            flags.extend(['--' + k, str(opt[k])])
        group = 'mesh' if '_n' in name else 'column'
        groups[group].append((name, flags, a.warm_starts / (name + '.npz')))
    for name, source, flags in [
        ('pacheco_no_oh', 'pacheco', ['--kinetics', 'pacheco', '--no-oh']),
        ('camacho_no_oh', 'camacho', ['--kinetics', 'camacho', '--no-oh']),
        ('matched_cooled', 'camacho', ['--kinetics', 'camacho', '--no-oh', '--unloaded-amine-diffusion']),
        (
            'matched_adiabatic',
            'adiabatic35',
            ['--wall', '0', '--kinetics', 'camacho', '--no-oh', '--unloaded-amine-diffusion'],
        ),
    ]:
        groups['column'].append((name, flags, a.warm_starts / (source + '.npz')))
    groups['packing'] = [
        ('bx_area_only', ['--packing', 'bx_area_only'], a.warm_starts / 'cooled35.npz'),
        ('bx_geometry', ['--packing', 'bx', '--bx-fraction', '0'], RETAINED / 'qualification/bx_geometry.npz'),
        ('bx', ['--packing', 'bx'], RETAINED / 'qualification/bx_stage_final.npz'),
    ]
    selection = sum(groups.values(), []) if a.group == 'all' else groups[a.group]
    with ThreadPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(run, a.output, label, flags, seed, 1600) for label, flags, seed in selection]
        outputs = [f.result() for f in jobs]
        if any(path is None for path in outputs):
            raise SystemExit("One or more cases missed a check. See their retained records.")


if __name__ == '__main__':
    main()
