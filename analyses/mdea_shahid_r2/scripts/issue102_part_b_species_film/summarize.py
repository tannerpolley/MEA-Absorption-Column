"""Summarize retained Shahid R2 cases and compare both gas-composition bases."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_species import OUTPUT, PART_A, r2

ANCHORS = {0: 'adiabatic35', 15: 'cooled35'}


def extract(directory, path):
    record = json.loads(path.read_text())
    opts = record['options']
    label = opts['label']
    row = dict(
        case=label,
        **{
            k: opts[k]
            for k in (
                'wall',
                'nodes',
                'cells',
                'kinetics',
                'no_oh',
                'viscosity',
                'mobility',
                'cation',
                'sigma',
                'packing',
                'equilibrium',
            )
        },
        film="equilibrium" if opts["equilibrium"] else "finite_rate",
        amine_loading_power=0.0 if opts.get("unloaded_amine_diffusion") else 0.6,
        bx_transfer_fraction=opts.get("bx_fraction", 1.0) if opts["packing"] == "bx" else None,
        status=record['status'],
        solver_target_met=record['accepted'],
        elapsed_s=record['elapsed_s'],
    )
    npz = directory / (label + '.npz')
    if not npz.exists():
        return row, None
    with np.load(npz) as data:
        grid, state = data['grid'], data['state']
    seed = json.loads(
        (PART_A / ('zero_wall.json' if opts['wall'] == 0 else 'wall_15_amb_298.15.json')).read_text()
    )
    methane = seed['gas_feed_mol_s'][2]
    tdepth, measured = r2.figure_data()
    ztap = r2.LENGTH - tdepth
    dry = 100 * state[2] / (state[2] + methane)
    wet = 100 * state[2] / (state[2] + state[3] + methane)
    taps = np.interp(ztap, grid, dry)
    wet_taps = np.interp(ztap, grid, wet)
    rmse = np.sqrt(np.mean((taps[:-1] - measured[:-1] * 100) ** 2))
    row.update(
        dry_removal_pct=100 * (1 - dry[-1] / dry[0]),
        wet_removal_pct=100 * (1 - wet[-1] / wet[0]),
        dry_tap_rmse_pp=rmse,
        peak_liquid_K=max(state[4]),
        wall_W=record['wall_W'],
        energy_span_W=record['energy_span_W'],
        material_span_mol_s=record['material_span_mol_s'],
        material_cell_mol_s=record.get('material_cell_mol_s'),
        energy_cell_W=record.get('energy_cell_W'),
        film_conservation_max=max(record['film_max'].values()),
        film_equation_max=record['max_film_equation'],
        physical_checks_pass=record.get(
            'physical_checks_pass',
            bool(
                record['energy_span_W'] <= 1e-5
                and record['material_span_mol_s'] <= 1e-12
                and max(record['film_max'].values()) <= 1e-6
                and record['max_film_equation'] <= 1e-6
            ),
        ),
    )
    profile = dict(z=grid, dry=dry, wet=wet, temperature=state[4], dry_taps=taps, wet_taps=wet_taps)
    return row, profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempts', type=Path, default=OUTPUT / 'final')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    a = parser.parse_args()
    rows, profiles = {}, {}
    for p in sorted(a.attempts.glob('*.json')):
        row, profile = extract(a.attempts, p)
        rows[p.stem] = row
        if profile is not None:
            profiles[p.stem] = profile
    with (PART_A.parent / 'scenarios.csv').open() as f:
        source_rows = {v['case']: v for v in csv.DictReader(f)}
    with (PART_A.parent / 'taps.csv').open() as f:
        source_taps = list(csv.DictReader(f))
    for name, ref, wall in [
        ('wellek_adiabatic', 'zero_wall', 0),
        ('wellek_cooled', 'wall_15_amb_298.15', 15),
    ]:
        row = source_rows[ref]
        selected = [v for v in source_taps if v['case'] == ref]
        profiles[name] = {
            b + '_taps': np.array([float(v['model_' + b + '_mol_pct']) for v in selected])
            for b in ['dry', 'wet']
        }
        rows[name] = dict(
            case=name,
            film='Wellek',
            wall=wall,
            nodes=int(row['axial_nodes']),
            cells=None,
            kinetics='camacho',
            no_oh=True,
            viscosity='weiland',
            amine_loading_power=0.0,
            sigma=1.0,
            packing='tsai',
            status=row['status'],
            physical_checks_pass=row['balance_passed'] == 'True',
            peak_liquid_K=float(row['max_liquid_k']),
            wall_W=float(row['wall_duty_w']),
            **{k: float(row[k]) for k in ['dry_removal_pct', 'wet_removal_pct', 'dry_tap_rmse_pp']},
        )
    for name, row in rows.items():
        base = ANCHORS[row['wall']]
        if name not in profiles or base not in profiles:
            continue
        row.update(
            delta_removal_pp=row['dry_removal_pct'] - rows[base]['dry_removal_pct'],
            max_dry_tap_shift_pp=np.max(abs(profiles[name]['dry_taps'] - profiles[base]['dry_taps'])),
            max_wet_tap_shift_pp=np.max(abs(profiles[name]['wet_taps'] - profiles[base]['wet_taps'])),
        )
    ztap, observed = r2.figure_data()
    result = dict(
        cases=list(rows.values()),
        z_taps_m=(r2.LENGTH - ztap).tolist(),
        measured_mol_pct=(100 * observed).tolist(),
        taps_mol_pct={k: {s: v[s].tolist() for s in ('dry_taps', 'wet_taps')} for k, v in profiles.items()},
    )
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / 'summary.json').open('w') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    with (a.output / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, lineterminator='\n', fieldnames=list(dict.fromkeys(k for r in rows.values() for k in r)))
        writer.writeheader()
        writer.writerows(rows.values())
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.0), layout='constrained')
    for wall, cc in [(0, '#aa4b26'), (15, '#216483')]:
        case = ANCHORS[wall]
        best = case.replace('35', '_n69_m96')
        if best in profiles and rows[best]['physical_checks_pass']:
            case = best
        if case not in profiles or not rows[case]['physical_checks_pass']:
            continue
        p = profiles[case]
        wall_label = 'adiabatic' if wall == 0 else 'cooled'
        prev = json.loads(
            (PART_A / ('zero_wall.json' if wall == 0 else 'wall_15_amb_298.15.json')).read_text()
        )
        z0 = prev['z_from_gas_inlet_m']
        for ax, new, old in zip(
            axs,
            [p['dry'], p['temperature']],
            [[100 * n['dry_co2'] for n in prev['nodes']], np.array(prev['states'])[:, 4]],
            strict=True,
        ):
            ax.plot(p['z'], new, color=cc, label=f'Finite rate, {wall_label}')
            ax.plot(z0, old, '--', color=cc, label=f'Wellek, {wall_label}')
    axs[0].scatter(
        r2.LENGTH - ztap,
        100 * observed,
        s=26,
        facecolor='white',
        edgecolor='black',
        zorder=5,
        label='Shahid Table 3',
    )
    for ax, ylab in zip(axs, ['Dry gas CO₂ (mol%)', 'Liquid temperature (K)'], strict=True):
        ax.set(xlabel='Height from gas inlet (m)', ylabel=ylab, xlim=(0, 2.04))
        ax.grid(alpha=0.16)
    axs[0].legend(fontsize=8, frameon=False)
    fig.savefig(a.output / 'profiles.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
