"""Plot the retained model-minus-observation capture errors for each NCCC case."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parent
data = pd.read_csv(out/'case_results.csv').query('initial_nodes==21 and channel=="both"')
fig, ax = plt.subplots(figsize=(7.0,3.6), layout='constrained')
for arm, name, marker, color, offset in [
    ('fit_a','Fit A','o','#282c34',-.15),('zhang','Zhang 2011','s','#087997',0),
    ('local6','Local six-parameter','^','#b85428',.15)]:
    group = data[data.arm==arm].sort_values('case')
    ax.scatter([i+offset for i in range(1,8)],group.error_pp,s=47,label=name,marker=marker,color=color,zorder=3)
ax.axhline(0, color='0.32', lw=1)
ax.set(xticks=range(1,8),xticklabels=[f'{i}C' for i in range(1,8)],xlabel='NCCC 2017 case',
       ylabel='Capture error (percentage points)')
ax.grid(axis='y', color='0.88', lw=.6)
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='upper left', frameon=False, ncol=3)
fig.savefig(out/'capture_errors.png',dpi=180)
