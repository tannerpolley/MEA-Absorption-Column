"""Twelve-state against nine-species vapor partial enthalpies on one wet-gas state.

Both vapors take ideal-gas records from the fit-A calorics, so their CO2 and water
partial enthalpies differ only by the PC-SAFT residual of the two parameter sets.
"""
import json
from pathlib import Path

import numpy as np

from mea_absorption_column.Thermodynamics.casadi_reactive import build_caloric_flow_function
from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, bulk_vapor_state, engine_vapor

RUN = Path('analyses/nccc_validation/results/runs/chapter3_mea_20261128')
GAS = Path('src/mea_absorption_column/data/epcsaft_datasets/MEA_neutral_vapor/parameters.json')
FEED = (2., 1.67, 20., 2.)  # CO2, H2O, N2, O2 (mol), the water-latent state of compare_absorption_enthalpy.py
PRESSURE = 109500.

thermo = json.loads((RUN/'inputs/thermodynamics.json').read_text())
caloric = build_caloric_flow_function(engine_vapor(GAS, FIT_A/'ideal-gas-thermochemistry.json', 'twelve_state_vapor',
                                                   declarations=thermo))
rows = []
for temperature in (313.15, 353.15):
    twelve = np.asarray(caloric(np.r_[temperature, PRESSURE, FEED])[2]).ravel()
    nine = np.asarray(bulk_vapor_state(temperature, PRESSURE, FEED, str(FIT_A), True)['enthalpy_partials'])[1:]
    rows.append(dict(temperature_K=temperature, pressure_Pa=PRESSURE,
                     twelve_state_h_J_mol=dict(zip(('CO2', 'H2O'), twelve.tolist())),
                     nine_species_h_J_mol=dict(zip(('CO2', 'H2O'), nine.tolist())),
                     difference_J_mol=dict(zip(('CO2', 'H2O'), (twelve-nine).tolist()))))
out = RUN/'twelve_state/vapor_enthalpy_reference.json'
out.write_text(json.dumps(dict(feed_mol=dict(zip(('CO2', 'H2O', 'N2', 'O2'), FEED)), rows=rows), indent=2)+'\n')
print(json.dumps(rows, indent=1))
