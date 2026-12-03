"""Reduce all A0/A1/A2 cases and paired axial refinements from the retained records."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mea_absorption_column.config.column import ENRTL_PRESETS
from mea_absorption_column.Properties.Thermophysical_Properties import enthalpy
from mea_absorption_column.Thermodynamics.enrtl import EnrtlLiquid
from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, ReactiveLiquid
from mea_absorption_column.Thermodynamics.vle_calorics import differential_heat

OUT = Path(__file__).resolve().parent
BASE = OUT.parent/'issue92_mea_enrtl_v010'


def summarize():
    base = pd.read_csv(BASE/'case_results.csv').query("channel == 'both' and initial_nodes == 21").copy()
    taps = pd.read_csv(BASE/'temperature_taps.csv').query("channel == 'both' and initial_nodes == 21").copy()
    cols = ['case','arm','initial_nodes','capture_pct','observed_pct','error_pp','wall_s','rms_residual',
            'bc_residual','guard_penalties','CO2_mol_s_range','H2O_mol_s_range','enthalpy_W_range','success']
    rows = base[cols].assign(calorics='A0').to_dict('records')
    tap_rows = taps.assign(calorics='A0').to_dict('records')
    attempts = []
    evaluators = {m:EnrtlLiquid(v) for m,v in zip(("zhang","local6"),ENRTL_PRESETS.values(),strict=True)}
    for path in sorted((OUT/'attempts').iterdir()):
        case, label = path.name.split('_',1)
        model, nodes = label.rsplit('_',1)
        nodes = int(nodes)
        arm = 'fit_a' if model=='eos' else model
        calorics = 'A2' if model=='eos' else 'A1'
        identity = dict(case=case,arm=arm,initial_nodes=nodes,calorics=calorics)
        if not (path/'execution.json').exists():
            continue
        execution = json.loads((path/'execution.json').read_text())
        attempt = dict(attempt=path.name, **identity, **execution)
        attempts.append(attempt)
        if not (path/'result.json').is_file():
            continue
        result = json.loads((path/'result.json').read_text())
        source = BASE/'attempts'/f'{case}_{arm}_both_21'/'result.json'
        reference = json.loads(source.read_text())
        p = pd.read_csv(path/'profile.csv.gz')
        obs = base.loc[(base.case==case)&(base.arm==arm), 'observed_pct'].item()
        row = dict(**identity, capture_pct=result['capture_pct'], observed_pct=obs,
                   error_pp=result['capture_pct']-obs,wall_s=execution['elapsed_s'],
                   feed_matches_issue92=(reference['resolved_feeds_mol_s']==result['resolved_feeds_mol_s']),
                   rms_residual=result['max_rms_residual'],bc_residual=result['max_scaled_boundary_residual'],
                   guard_penalties=result['guard_penalty_count'],CO2_mol_s_range=np.ptp(p.gas_Fv_CO2-p.Fl_CO2),
                   H2O_mol_s_range=np.ptp(p.gas_Fv_H2O-p.Fl_H2O),enthalpy_W_range=np.ptp(p.Hvf-p.Hlf),
                   success=result['success'],message=result['message'])
        if arm in evaluators:
            evaluator = evaluators[arm]
            row['profile_samples'] = len(p)
            row['bulk_outside_validated_domain'] = sum(
                not evaluator.solve(r.Tl,(r.Fl_CO2,r.Fl_MEA,r.Fl_H2O)).in_validated_domain for r in p.itertuples())
            row['total_outside_validated_domain_evaluations'] = result['enrtl_evaluations']['outside_validated_domain']
        rows.append(row)
        attempt.update(success=result['success'],message=result['message'])
        for obs in taps[(taps.case==case)&(taps.arm==arm)].itertuples():
            tr=dict(**identity,column_bottom_to_top=obs.column_bottom_to_top, observed_K=obs.observed_K)
            for phase, col in [('liquid','Tl'),('vapor','Tv')]:
                tr[f'{phase}_K']=np.interp(obs.column_bottom_to_top,p.Position,p[col])
                tr[f'{phase}_error_K']=tr[f'{phase}_K']-obs.observed_K
            tap_rows.append(tr)

    cases,t = pd.DataFrame(rows),pd.DataFrame(tap_rows)
    cases.to_csv(OUT/'cases.csv',index=False)
    t.to_csv(OUT/'taps.csv',index=False)
    for d in sorted((OUT/'previous_attempts').glob('*')):
        e = json.loads((d/'execution.json').read_text()) if (d/'execution.json').exists() else {'returncode':None}
        attempts.append(dict(attempt=str(d.relative_to(OUT)),**e,success=False,
                             message=('wall limit reached before saved result' if e['returncode']==124 else 'interrupted before result')))
    pd.DataFrame(attempts).to_csv(OUT/'attempts.csv',index=False)
    metrics=[]
    for (calorics,arm),g in cases[(cases.initial_nodes==21)&cases.success].groupby(['calorics','arm']):
        ts=t[(t.initial_nodes==21)&(t.arm==arm)&(t.calorics==calorics)&t.case.isin(g.case)]
        metrics.append(dict(calorics=calorics,arm=arm,cases=len(g),taps=len(ts),capture_mae_pp=g.error_pp.abs().mean(),
                            bias_pp=g.error_pp.mean(),liquid_rmse_K=np.sqrt(np.mean(ts.liquid_error_K**2)),
                            vapor_rmse_K=np.sqrt(np.mean(ts.vapor_error_K**2)),wall_s=g.wall_s.sum()))
    pd.DataFrame(metrics).to_csv(OUT/'summary.csv',index=False)
    pairs=cases[cases.initial_nodes==21].pivot(index=['case','arm'],columns='calorics',values='capture_pct')
    if 'A1' in pairs:
        pairs['caloric_shift_pp']=pairs.A1-pairs.A0
        for model in ('zhang','local6'):
            delta = pairs.xs(model,level='arm')-pairs.xs('fit_a',level='arm')
            for case, r in delta.iterrows():
                pairs.loc[(case,model),'A0_VLE_speciation_minus_FitA_pp']=r.A0
                pairs.loc[(case,model),'A1_minus_FitA_pp']=r.A1
                pairs.loc[(case,model),'differential_caloric_shift_pp']=r.caloric_shift_pp
    pairs.to_csv(OUT/'attribution.csv')
    mesh=[]
    for (arm,calorics),g in cases[cases.case=='3C'].groupby(['arm','calorics']):
        if set(g.initial_nodes)!={21,41}:
            continue
        row=dict(arm=arm,calorics=calorics,delta_capture_pp=g.set_index('initial_nodes').capture_pct.loc[41]-g.set_index('initial_nodes').capture_pct.loc[21])
        ts=t[(t.case=='3C')&(t.calorics==calorics)&(t.arm==arm)]
        for phase in ('liquid','vapor'):
            temps=ts.pivot(index='column_bottom_to_top',columns='initial_nodes',values=f'{phase}_K')
            row[f'max_delta_{phase}_K']=(temps[41]-temps[21]).abs().max()
        mesh.append(row)
    pd.DataFrame(mesh).to_csv(OUT/'refinement.csv',index=False)


def heat_table():
    liquid = ReactiveLiquid(FIT_A,reuse_states=True)
    liquids = {label:EnrtlLiquid(preset) for label,preset in ENRTL_PRESETS.items()}
    rows=[]
    baseline = pd.concat([pd.read_csv(path, usecols=['Tl'])
                          for path in sorted((BASE/'attempts').glob('*_both_21/profile.csv.gz'))])
    for t in (baseline.Tl.min(),333.15,baseline.Tl.max()):
        for loading in (.25,.50):
            feed = (loading,1.,.7/.3*.061084/.018015)
            hv=enthalpy(t,[1.,0.,0.,0.],phase='vapor')[0][0]
            row=dict(T_K=t,loading=loading,A0_kJ_mol=(enthalpy(t,np.array(feed)/sum(feed))[0][0]-hv)/1000)
            row['fit_a_kJ_mol']=differential_heat(lambda t,f,p:liquid.solve(t,p,f)['fugacities_pa'][0],t,feed,109500.)/1000
            for name,phase in liquids.items():
                row[name+'_kJ_mol']=differential_heat(lambda t,f,p:phase.solve(t,f).fugacity_CO2_Pa,t,feed,109500.)/1000
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'differential_heats.csv',index=False)


if __name__=='__main__':
    summarize()
    heat_table()
