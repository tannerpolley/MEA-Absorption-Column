"""Read completed attempts and compare against Morgan Table C2 and the 2017 feeds."""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from run import OUT, BASE, CASES, DATA, MODELS, write_json
from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, BULK_VAPOR, dataset_input_paths
from mea_absorption_column.misc.Convert_Data import convert_data

TAPS = Path('analyses/nccc_validation/figures/reactive_parallel/inputs/morgan2020_table_c2.csv')


def summarize():
    data = pd.read_csv(DATA, index_col=0)
    obs = pd.read_csv(TAPS, index_col=0)
    rows, taps, feeds = [], [], []
    for directory in sorted((OUT/'attempts').iterdir()):
        identity_name, channel, mesh_label = directory.name.rsplit('_', 2)
        case, arm = identity_name.split('_', 1)
        mesh = int(mesh_label)
        result = json.loads((directory/'result.json').read_text())
        identity = json.loads((directory/'inputs.json').read_text())
        execution = json.loads((directory/'execution.json').read_text())
        p = pd.read_csv(directory/'profile.csv.gz')
        case_i = data.index.get_loc(case)
        expected = convert_data(data, case_i, type='mass', return_metadata=True, vapor_composition_mode='dry_saturated',
                                gas_flow_basis='reported_dry_mass', inlet_humidity_source='correlation')[0]
        inlet = result['resolved_feeds_mol_s']
        matches = list(expected[0]) == inlet['liquid_CO2_MEA_H2O'] and list(expected[1]) == inlet['vapor_CO2_H2O_N2_O2']
        feeds.append(dict(case=case, arm=arm, channel=channel, initial_nodes=mesh,
                          **dict(zip(('liquid_CO2','liquid_MEA','liquid_H2O','vapor_CO2','vapor_H2O','vapor_N2','vapor_O2'),
                                     [*inlet['liquid_CO2_MEA_H2O'],*inlet['vapor_CO2_H2O_N2_O2']], strict=True)),
                          matches_resolved_dry_mass_feed=matches, seed_sha256=identity['seed_sha256']))
        records = []
        for key, value in obs.loc[case].items():
            source_z = float(key.removeprefix('position_').removesuffix('_C'))
            z = 1.-source_z
            entry = dict(case=case, arm=arm, channel=channel, initial_nodes=mesh, source_top_to_bottom=source_z,
                         column_bottom_to_top=z, observed_K=value+273.15)
            for phase, column in [('liquid','Tl'),('vapor','Tv')]:
                entry[phase+'_K'] = np.interp(z, p.Position, p[column])
                entry[phase+'_error_K'] = entry[phase+'_K']-entry['observed_K']
            records.append(entry)
        taps.extend(records)
        capture = result['capture_pct']
        row = dict(case=case, arm=arm, channel=channel, initial_nodes=mesh, final_nodes=result['final_mesh_nodes'],
                   success=result['success'], returncode=execution['returncode'], rms_residual=result['max_rms_residual'],
                   bc_residual=result['max_scaled_boundary_residual'], guard_penalties=result['guard_penalty_count'],
                   capture_pct=capture, observed_pct=data.loc[case,'CO2  %'],
                   error_pp=capture-data.loc[case,'CO2  %'], wall_s=execution['elapsed_s'],
                   domain_exceedances=result.get('enrtl_evaluations',{}).get('outside_validated_domain',0),
                   Henry_max_relative_error=np.max(np.abs(p.H_CO2_mix*p.Cl_CO2_true/p.fl_CO2-1)))
        for name, flow in [('CO2_mol_s', p.Fv_CO2-p.Fl_CO2), ('H2O_mol_s',p.Fv_H2O-p.Fl_H2O),
                           ('enthalpy_W',p.Hvf-p.Hlf)]:
            row[name+'_range'] = np.ptp(flow)
            row[name+'_out_minus_in'] = flow.iloc[-1]-flow.iloc[0]
        for phase in ('liquid','vapor'):
            row[phase+'_RMSE_K'] = np.sqrt(np.mean([x[phase+'_error_K']**2 for x in records]))
        rows.append(row)

    cases, taps, feeds = map(pd.DataFrame,(rows,taps,feeds))
    cases.to_csv(OUT/'case_results.csv', index=False)
    taps.to_csv(OUT/'temperature_taps.csv', index=False)
    feeds.to_csv(OUT/'resolved_feeds_mol_s.csv', index=False)
    grid = cases.set_index(['case','arm','channel','initial_nodes'])
    metrics, attr, refinement = [], [], []
    for arm in MODELS:
        for count in (7,6):
            group = cases[
                (cases.arm==arm) & (cases.initial_nodes==21) & (cases.channel=='both') & cases.case.isin(CASES[:count])]
            ts = taps[(taps.arm==arm) & (taps.initial_nodes==21) & (taps.channel=='both') & taps.case.isin(CASES[:count])]
            metrics.append(dict(arm=arm, cases=count, taps=len(ts), MAE_pp=group.error_pp.abs().mean(),
                                bias_pp=group.error_pp.mean(), liquid_RMSE_K=np.sqrt(np.mean(ts.liquid_error_K**2)),
                                vapor_RMSE_K=np.sqrt(np.mean(ts.vapor_error_K**2))))
        a, b = (grid.loc['3C',arm,'both',mesh] for mesh in (21,41))
        ct = taps[(taps.case=='3C') & (taps.arm==arm) & (taps.channel=='both')]
        coarse, fine = (ct[ct.initial_nodes==n].sort_values('column_bottom_to_top') for n in (21,41))
        refinement.append(dict(arm=arm, capture21_pct=a.capture_pct, capture41_pct=b.capture_pct,
                               delta_pp=b.capture_pct-a.capture_pct, final_nodes21=a.final_nodes,
                               final_nodes41=b.final_nodes,
                               max_liquid_tap_change_K=max(abs(fine.liquid_K.values-coarse.liquid_K.values)),
                               max_vapor_tap_change_K=max(abs(fine.vapor_K.values-coarse.vapor_K.values))))
        if arm != 'fit_a':
            for case in CASES:
                base = grid.loc[case,'fit_a','both',21].capture_pct
                f,s,full = (grid.loc[case,arm,c,21].capture_pct-base for c in ('fugacity','speciation','both'))
                attr.append(dict(case=case, arm=arm, fugacity_pp=f, speciation_concentration_pp=s,
                                 interaction_pp=full-f-s, full_delta_pp=full))
    for name, records in [('headline',metrics),('refinement_3C',refinement),('attribution',attr)]:
        pd.DataFrame(records).to_csv(OUT/f'{name}.csv', index=False)
    checks = dict(attempts=len(cases), converged=int(cases.success.sum()), guard_penalties=int(cases.guard_penalties.sum()),
                  all_exact_feeds=bool(feeds.matches_resolved_dry_mass_feed.all()), one_seed_per_case=bool(
                      feeds.groupby('case').seed_sha256.nunique().eq(1).all()),
                  maximum_balance_range=cases[['CO2_mol_s_range','H2O_mol_s_range','enthalpy_W_range']].max().to_dict(),
                  max_Henry_relative_error=cases.Henry_max_relative_error.max(),
                  domain_exceedances=int(cases.domain_exceedances.sum()))
    write_json(OUT/'checks.json', checks)
    if not (checks['attempts']==checks['converged']==52 and checks['all_exact_feeds'] and checks['one_seed_per_case']):
        raise RuntimeError(f'See retained results and {OUT}/checks.json: {checks}')

    paths = [DATA,TAPS,BULK_VAPOR,Path('uv.lock'),Path('integration/epcsaft_contract.json'),
             *dataset_input_paths(FIT_A), OUT/'run.py',*Path('src/mea_absorption_column').rglob('*.py')]
    for case in CASES:
        src = BASE/('coarse' if case=='3C' else 'campaign_'+case)
        paths.extend(src/name for name in ['Fl.csv','Fv.csv','T.csv','solution_scaled.csv'])
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    from mea_absorption_column.config.column import ENRTL_PRESETS
    from mea_enrtl import load
    wheel = json.loads(Path('integration/mea_enrtl.json').read_text())
    wheel_path = Path('build/enrtl-wheels')/wheel['tag']/wheel['wheel']
    provenance = dict(eNRTL=wheel, actual_wheel_sha256=digest(wheel_path),
                      presets={preset:load(preset).fingerprint for preset in ENRTL_PRESETS.values()},
                      engine=json.loads(Path('integration/epcsaft_contract.json').read_text())['final_identity'],
                      versions={k:version(k) for k in ['mea-enrtl','epcsaft','scipy','numpy','casadi']},
                      input_sha256={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in paths})
    write_json(OUT/'provenance.json',provenance)


if __name__ == '__main__':
    summarize()
