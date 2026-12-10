"""Recompute all viscosities by measurement, preserving temperature and loading."""

import csv
from pathlib import Path

from mea_absorption_column.Properties.Amine_Properties import weiland_mdea_viscosity
from mea_absorption_column.Transport.shahid_transport import pinto_viscosity

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parents[1] / 'inputs'
OUTPUT = HERE.parents[3] / ".pse-runs/mdea_shahid_r2/issue102_part_b_species_film"


def records():
    with (INPUTS / 'shokouhi_table2.csv').open() as f:
        for row in csv.DictReader(f):
            yield (
                'Shokouhi Table 2',
                0.45,
                float(row['temperature_K']),
                float(row['loading_corrected']),
                float(row['viscosity_mPa_s']),
            )
    with (INPUTS / 'pinto_table_b13.csv').open() as f:
        for row in csv.DictReader(f):
            loading = float(row.pop('loading'))
            for t, value in row.items():
                if value:
                    yield 'Pinto Table B.13', 0.50, float(t), loading, float(value)


if __name__ == '__main__':
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'viscosity.csv').open('w') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(
            [
                'source',
                'unloaded_amine_mass_fraction',
                'T_K',
                'loading',
                'observed_mPa_s',
                'weiland_mPa_s',
                'pinto_reconstruction_mPa_s',
            ]
        )
        for source, w, t, loading, observed in records():
            out.writerow(
                [
                    source,
                    w,
                    t,
                    loading,
                    observed,
                    1000 * weiland_mdea_viscosity(t, w, loading),
                    1000 * float(pinto_viscosity(t, w, loading)),
                ]
            )
