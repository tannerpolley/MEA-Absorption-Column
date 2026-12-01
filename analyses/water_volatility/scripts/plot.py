"""Plot the retained water-pressure comparisons without evaluating thermodynamics."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUN = Path(__file__).resolve().parents[1] / 'results/runs/fit_a'
with (RUN / 'measurements.csv').open() as stream:
    observations = list(csv.DictReader(stream))
with (RUN / 'case_7c.csv').open() as stream:
    column = list(csv.DictReader(stream))

fig, (points, bed) = plt.subplots(2, figsize=(7, 7), layout='constrained')
colors = {40: '#0072B2', 60: '#D55E00', 80: '#009E73', 120: '#7649A0'}
styles = [
    ('Mahi et al. 2022', 40, 'o', False, 'Mahi 40 °C'),
    ('Mahi et al. 2022', 60, 's', False, 'Mahi 60 °C'),
    ('Mahi et al. 2022', 80, '^', False, 'Mahi 80 °C'),
    ('Hilliard 2008', 40, 'o', True, 'Hilliard 40 °C'),
    ('Hilliard 2008', 60, 's', True, 'Hilliard 60 °C'),
    ('Xu 2011 thesis', 120, 'D', True, 'Xu 120 °C'),
]
for source, series, marker, hollow, label in styles:
    selected = [r for r in observations if r['source'] == source
                and r['temperature_series_C'] == str(series) and r['bias_percent']
                and float(r['loading_mol_co2_per_mol_mea']) > 0]
    color = colors[series]
    points.scatter(
        [float(r['loading_mol_co2_per_mol_mea']) for r in selected],
        [float(r['bias_percent']) for r in selected],
        marker=marker, s=28, facecolor='none' if hollow else color,
        edgecolor=color, linewidth=1.2, label=label, zorder=3,
    )
points.axhline(0, color='.5', linewidth=.9)
points.set(title='Loaded solvent measurements near 30 wt% MEA',
           xlabel='CO₂ loading (mol/mol MEA)', ylabel='Signed fit A bias (%)')
points.legend(ncol=3, fontsize=9, loc='upper center', bbox_to_anchor=(.5, 1.01))
points.set_ylim(-5, 26)

height = np.array([float(r['height_m']) for r in column])
correction = np.array([float(r['correction_to_fit_a_percent']) for r in column])
taps = [r['temperature_tap'] == 'True' and float(r['height_m']) > 0 for r in column]
# Propagate Mahi's 4% pressure uncertainty at fixed vapor coefficient.
width = .04 * (100 + correction)
bed.fill_between(height, correction-width, correction+width, color='#0072B2', alpha=.16,
                 label='Mahi pressure uncertainty (±4%)')
bed.plot(height, correction, color='#0072B2', label='Mahi correction estimate')
bed.scatter(height[taps], correction[taps], color='#0072B2', marker='s', s=27,
            zorder=4, label='Upper temperature taps')
for level in (-20, 20):
    bed.axhline(level, color='.4', linestyle='--', linewidth=1,
                label='#105 probes (±20%)' if level < 0 else None)
bed.axhline(0, color='.6', linewidth=.8)
bed.set(title='Fugacity correction implied along the retained Case 7C bed',
        xlabel='Height above bed bottom (m)', ylabel='Change from fit A (%)',
        xlim=(0, 6), ylim=(-24, 25))
bed.legend(ncol=2, loc='upper center', fontsize=9)
for axis in (points, bed):
    axis.spines[['top', 'right']].set_visible(False)
    axis.grid(axis='y', color='.91', linewidth=.8)
    axis.set_axisbelow(True)
fig.savefig(RUN / 'water_volatility.png', dpi=160)
