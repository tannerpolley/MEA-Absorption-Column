"""Report every attempt, common-feed metrics, mesh comparisons and kinetic sensitivities."""

from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER
import gzip
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from mea_absorption_column.Transport.Species_Film import ELEMENTS
from mea_absorption_column.Thermodynamics.enrtl import EnrtlLiquid
from mea_absorption_column.config.column import ENRTL_PRESETS

OUT=Path(__file__).resolve().parent
BASE=Path('analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate')
OBS=Path('analyses/enrtl_comparison/results/runs/issue92_mea_enrtl_v010')
SPECIES_PATTERN=re.compile(r'(\dC)_(\w+)_(\d+)_(\d+)_rate([0-9.]+)_gondal([01])')


def read(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        return json.load(f)


def summarize():
    observed=pd.read_csv(OBS/'case_results.csv').query("arm=='fit_a' and channel=='both' and initial_nodes==21").set_index('case')
    positions=pd.read_csv(OBS/'temperature_taps.csv').query("arm=='fit_a' and channel=='both' and initial_nodes==21")
    rows,taps,attempts=[],[],[]
    common_feeds={}
    evaluators={m:EnrtlLiquid(v) for m,v in zip(("zhang","local6"),ENRTL_PRESETS.values(),strict=True)}
    def add(case,model,nodes,cells,rate,gondal,record,wall,source):
        native=record['native_profile']
        checks=record['physical_certification']
        film=checks['species_film']
        current_feeds=record['resolved_inputs']['parameters']
        if model=='fit_a':
            common_feeds[case]=current_feeds
        grid=np.array(native['grid'])
        state=np.asarray(native['state_matrix'])
        elements=ELEMENTS[:,:9 if model=='fit_a' else 6]
        face_defect=[]
        for node in film['nodes']:
            flux=np.insert(np.array(node['solute_flux_mol_m2_s']),2,node['water_flux_mol_m2_s'],axis=0)
            inventory=elements@flux
            scale=np.delete(elements,2,axis=1)@node['flux_scales_mol_m2_s']
            face_defect.append(np.max(np.abs(inventory-inventory[:,:1])/scale[:,None]))
        key=dict(case=case,model=model,nodes=nodes,cells=cells,rate=rate,gondal=gondal)
        cap=checks['capture']['percent']
        rows.append(dict(**key,capture_pct=cap,observed_pct=observed.loc[case,'observed_pct'],
                         error_pp=cap-observed.loc[case,'observed_pct'],wall_s=wall,
                         source=str(source),matches_fit_a_inputs=common_feeds[case]==current_feeds,
                         column_residual=record['result']['scaled_residual_inf'],
                         omitted_balance=max(film['scaled_omitted_balance_inf']),zero_current=max(film['scaled_current_inf']),
                         charge=max(film['scaled_charge']),element_defect=max(film['scaled_element_flux_defect_inf']),
                         actual_face_element_defect=max(face_defect),accepted=checks['accepted']))
        if model in evaluators:
            rows[-1]['bulk_outside_validated_domain']=sum(not evaluators[model].solve(
                u[4],(u[0],current_feeds[0][1],u[1])).in_validated_domain for u in state.T)
            rows[-1]['total_outside_validated_domain_evaluations']=record['result']['enrtl_statistics']['outside_validated_domain']
        for pt in positions[positions.case==case].itertuples():
            z=pt.column_bottom_to_top
            row=dict(**key,z_over_H=z,observed_K=pt.observed_K)
            for phase,idx in [('liquid',4),('vapor',5)]:
                row[f'{phase}_K']=np.interp(z,grid/grid[-1],state[idx])
                row[f'{phase}_error_K']=row[f'{phase}_K']-pt.observed_K
            taps.append(row)

    for c in observed.index:
        n=65 if c in ('6C','7C') else 33
        records=sorted((BASE/c).glob(f'{c}-{n}-1-species-*.json'))
        for entry in records:
            r=read(entry)
            if r.get('measurement',{}).get('physical_acceptance')!='accepted':
                continue
            source=entry.parent/r['numerical_record']
            add(c,'fit_a',n,96,FIT_A_FILM_RATE_MULTIPLIER,True,read(source),r['process_wall_s'],source)
            break
    for directory in sorted([*(OUT/'attempts').iterdir(),*(OUT/'previous_attempts').glob('*')]):
        f=directory/'attempt.json'
        if not f.exists():
            f=f.with_suffix('.json.gz')
        if not f.exists():
            continue
        record=read(f)
        failure=record.get('failure') or {}
        status=record['execution']
        cert=record.get('physical_certification') or {}
        cp=failure.get('last_checkpoint') or {}
        checkpoint_result=cp.get('result') or {}
        attempts.append(dict(attempt=directory.name,stage=record['config']['model']['film_model'],source=str(f.relative_to(OUT)),
                             status=status['status'],numerical=record['numerical_acceptance'],physical=record['physical_acceptance'],
                             wall_s=status.get('runtime_s'),cause=failure.get('message'),stage_at_failure=failure.get('phase'),
                             bracket_evaluations=cp.get('initialization_evaluations'),
                             scaled_residual_inf=(record.get('result') or checkpoint_result).get('scaled_residual_inf'),
                             capture_pct=(cert.get('capture') or {}).get('percent')))
        m=SPECIES_PATTERN.fullmatch(directory.name)
        if m and cert.get('species_film'):
            case,model,nodes,cells,rate,gondal=m.groups()
            add(case,model,int(nodes),int(cells),float(rate),bool(int(gondal)),record,status['runtime_s'],f.relative_to(OUT))
    c,t=pd.DataFrame(rows),pd.DataFrame(taps)
    c.to_csv(OUT/'cases.csv',index=False)
    t.to_csv(OUT/'taps.csv',index=False)
    pd.DataFrame(attempts).to_csv(OUT/'attempts.csv',index=False)
    def standard(frame):
        return frame[(frame.nodes==np.where(frame.case.isin(['6C','7C']),65,33))&(frame.cells==96)&(frame.rate==FIT_A_FILM_RATE_MULTIPLIER)]
    cases,temps=standard(c),standard(t)
    metrics=[]
    for (model,gondal),g in cases[cases.accepted].groupby(['model','gondal']):
        ts=temps[(temps.model==model)&(temps.gondal==gondal)&temps.case.isin(g.case)]
        metrics.append(dict(model=model,gondal=gondal,cases=len(g),taps=len(ts),capture_mae_pp=g.error_pp.abs().mean(),
                            bias_pp=g.error_pp.mean(),liquid_rmse_K=np.sqrt(np.mean(ts.liquid_error_K**2)),
                            vapor_rmse_K=np.sqrt(np.mean(ts.vapor_error_K**2)),species_wall_s=g.wall_s.sum()))
    pd.DataFrame(metrics).to_csv(OUT/'summary.csv',index=False)
    changes=[]
    for r in cases[cases.gondal].itertuples():
        main=t[(t.case==r.case)&(t.model==r.model)&t.gondal&(t.cells==96)&(t.nodes==r.nodes)&(t.rate==FIT_A_FILM_RATE_MULTIPLIER)].sort_values('z_over_H')
        for v in c[(c.case==r.case)&(c.model==r.model)].itertuples():
            variant=t[(t.case==v.case)&(t.model==v.model)&(t.gondal==v.gondal)&(t.nodes==v.nodes)&(t.cells==v.cells)&(t.rate==v.rate)].sort_values('z_over_H')
            if (v.nodes,v.cells,v.rate,v.gondal)==(r.nodes,r.cells,r.rate,r.gondal):
                continue
            changes.append(dict(case=r.case,model=r.model,nodes=v.nodes,cells=v.cells,rate=v.rate,gondal=v.gondal,
                                delta_capture_pp=v.capture_pct-r.capture_pct,
                                max_liquid_tap_change_K=np.abs(variant.liquid_K.to_numpy()-main.liquid_K.to_numpy()).max(),
                                max_vapor_tap_change_K=np.abs(variant.vapor_K.to_numpy()-main.vapor_K.to_numpy()).max()))
    pd.DataFrame(changes).to_csv(OUT/'sensitivities.csv',index=False)


if __name__=='__main__':
    summarize()
