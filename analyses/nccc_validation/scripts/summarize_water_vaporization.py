"""#95: correlation properties at the corrected 43.99 kJ/mol against ePC-SAFT properties, NCCC 1C-7C."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from check_epcsaft_properties import INPUTS  # noqa: E402
from run_epcsaft_properties import RESULTS  # noqa: E402
from summarize_epcsaft_properties import TAPS, summarize  # noqa: E402

OUT = Path('analyses/nccc_validation/results/runs/water_vaporization_43990_20261130')
observed = pd.read_csv(INPUTS, index_col=0)['CO2  %']
taps = pd.read_csv(TAPS, index_col='case_id')
rows, frames = [], []
for step, root, prefix in (('correlation_43990', OUT, 'correlation_'), ('epcsaft', RESULTS, 'inlet_humidity_')):
    for case in (f'{i}C' for i in range(1, 8)):
        row, frame = summarize(root/(prefix+case), step, case, observed[case], taps.loc[case])
        rows.append(row)
        frames.append(frame)
runs, temps = pd.DataFrame(rows), pd.concat(frames, ignore_index=True)
temps = temps[temps.observed_K.notna()]
summary = {}
for step, group in runs.groupby('step', sort=False):
    t = temps[temps.step == step]
    summary[step] = dict(capture_mae_pp=group.capture_error_pp.abs().mean(), matched_taps=len(t),
                         liquid_rmse_K=float(np.sqrt(((t.liquid_K-t.observed_K)**2).mean())),
                         vapor_rmse_K=float(np.sqrt(((t.vapor_K-t.observed_K)**2).mean())),
                         mean_liquid_deviation_K=float((t.liquid_K-t.observed_K).mean()),
                         capture_pct=dict(zip(group.case, group.capture_pct)),
                         peak_liquid_K=dict(zip(group.case, group.peak_liquid_K)))
c, e = summary['correlation_43990'], summary['epcsaft']
summary['epcsaft_minus_correlation'] = dict(
    capture_pp={k: e['capture_pct'][k]-c['capture_pct'][k] for k in c['capture_pct']},
    peak_liquid_K={k: e['peak_liquid_K'][k]-c['peak_liquid_K'][k] for k in c['peak_liquid_K']})
runs.to_csv(OUT/'case_comparison.csv', index=False)
(OUT/'temperature_summary.json').write_text(json.dumps(summary, indent=1)+'\n')
for k in ('correlation_43990', 'epcsaft'):
    print(k, {m: round(v, 2) for m, v in summary[k].items() if isinstance(v, float)})
for m, d in summary['epcsaft_minus_correlation'].items():
    print(m, {k: round(v, 2) for k, v in d.items()})
