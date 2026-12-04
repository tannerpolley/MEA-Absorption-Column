"""Liquid species, guard behavior and the unmodified nine-species reference."""
import importlib
from pathlib import Path

import mea_enrtl
import numpy as np
import pandas as pd
import pytest

from mea_absorption_column.BVP.ABS_Column import abs_column
from mea_absorption_column.BVP.robust_core import guard_column_rhs
from mea_absorption_column.Run_Model import run_model
from mea_absorption_column.Thermodynamics.enrtl import EnrtlLiquid, SPECIES
from mea_absorption_column.Thermodynamics.reactive_bundle import CORRELATION_SOURCES, MODEL
from mea_absorption_column.config.column import ENRTL_PRESETS, resolve_column_config
from mea_absorption_column.misc.Convert_Data import convert_data
from mea_absorption_column.research import resolve_config

DATA = pd.read_csv('src/mea_absorption_column/data/NCCC_2017_model_inputs_mass.csv', index_col=0).loc[
    [f'{i}C' for i in range(1, 8)]
]


def request(model, **solver):
    return dict(preset='seven_state_legacy', case=dict(source='NCCC_2017_cases', id='3C'),
                model=dict(thermo_model=model), numerics=dict(method='scipy-bvp', solver_settings=solver))


@pytest.mark.parametrize('model', ENRTL_PRESETS)
def test_selectable_presets_and_twelve_state_refusal(model):
    assert resolve_column_config(request(model, **CORRELATION_SOURCES, water_vaporization_enthalpy=43990.)).model.thermo_model == model
    legacy = dict(formulation='seven_state', film_model='enhancement_factor', thermo_model=model, method='scipy-bvp')
    with pytest.raises(ValueError, match='eNRTL requires the unstaged seven-state column'):
        resolve_config(legacy)
    legacy['cases'] = dict(c_case_limit=0, nccc_dataset='2017', nccc_case_ids=['3C'])
    assert resolve_config(legacy)['thermo_model'] == model
    with pytest.raises(ValueError, match='seven-state'):
        resolve_column_config(request(model) | {'preset':'twelve_state_conserved'})


@pytest.mark.parametrize('option,value,message', [
    *((key,'epcsaft','correlation') for key in (*CORRELATION_SOURCES, 'density_source',
        'enthalpy_source', 'cp_source', 'water_fugacity_source')),
    ('jacobian_mode','native','numerical Jacobian'),
    ('enrtl_channels','density','enrtl_channels'),
    ('co2_mass_transfer_model','reactive_film_linearization','enhancement-factor'),
    ('co2_vapor_basis','reduced','wet PC-SAFT'),
])
def test_enrtl_refuses_incompatible_settings_before_solving(option, value, message):
    with pytest.raises(ValueError, match=message):
        run_model(DATA, method='scipy-bvp', thermo_model='enrtl_zhang2011', solver_settings={option: value})


def test_enrtl_refuses_other_methods_and_native_config_alias():
    with pytest.raises(ValueError, match='scipy-bvp'):
        run_model(DATA, method='finite', thermo_model='enrtl_zhang2011')
    with pytest.raises(ValueError, match='unstaged'):
        run_model(DATA, method='scipy-bvp', thermo_model='enrtl_zhang2011', staged_beds=True)
    cfg = request('enrtl_zhang2011')
    cfg['numerics']['settings'] = {'jacobian_mode': 'native'}
    del cfg['numerics']['solver_settings']
    with pytest.raises(ValueError, match='numerical Jacobian'):
        resolve_column_config(cfg)


@pytest.mark.parametrize('label,preset', ENRTL_PRESETS.items())
def test_species_and_concentrations_in_column_profiles(label, preset):
    feed, vapor, tl, tv, _, height, area, pressure, packing = convert_data(
        DATA, run=2, type='mass', return_metadata=True,
        vapor_composition_mode='dry_saturated', gas_flow_basis='reported_dry_mass')[0]
    opts = dict(thermo_model=label, chemical_equilibrium_model=label, thermal_state_mode='temperature',
                co2_vapor_basis='wet_pcsaft', reactive_liquid=EnrtlLiquid(preset))
    scales = np.ones(7)
    params = scales, scales, (feed[1], *vapor[2:]), height, area, packing, opts
    y = np.array([feed[0], feed[2], *vapor[:2], tl, tv, pressure])
    out, keys = abs_column(0., y, params, run_type='saving', column_names=True)
    reference = mea_enrtl.load(preset).solve(tl, dict(zip(['CO2','MEA','H2O'], feed, strict=True)))
    amounts = np.array([reference.true_amounts[name] for name in SPECIES])
    assert keys['Cl'][3:] == ['Cl_'+s+'_true' for s in ('CO2','MEA','H2O','MEAH','MEACOO','HCO3')]
    np.testing.assert_allclose(out['Cl'][3:], amounts*out['Prop_l'][0])
    np.testing.assert_allclose(out['Fl'][4:], amounts*sum(feed))
    np.testing.assert_allclose(out['x'][3:], amounts/amounts.sum())
    assert out['CO2'][-1]*out['Cl'][3] == pytest.approx(reference.fugacity_CO2_Pa)

    # A valid outer state can still contain an invalid evaluator input. Force the
    # wheel's temperature error through the actual ABS RHS and guard.
    opts.update(guard_invalid_states=False, solver_diagnostics={})
    y[4] = -1.
    with pytest.raises(ValueError, match='T_K must be finite and positive'):
        guard_column_rhs(0., y, params, abs_column)
    assert opts['solver_diagnostics']['invalid_state_count'] == 1
    assert opts['solver_diagnostics'].get('guard_penalty_count', 0) == 0
    y[0] = -1.
    with pytest.raises(ValueError, match='non-positive molar flow'):
        guard_column_rhs(0., y, params, abs_column)


def test_all_nccc_feeds_identical_at_solver_entry(monkeypatch):
    runner = importlib.import_module('mea_absorption_column.Run_Model')
    entries = []

    class ReachedSolver(Exception):
        pass

    def record(a, b, z, params, settings):
        scales = np.array(params[0])
        # The seven-state boundary arrays and the three constant species flows
        # are exactly what scipy-bvp receives.
        entries.append((tuple(a*scales), tuple(b*scales), tuple(params[2])))
        raise ReachedSolver

    monkeypatch.setattr(runner, 'scipy_BVP_solve', record)
    for i in range(7):
        entries.clear()
        for model in (MODEL, *ENRTL_PRESETS):
            with pytest.raises(ReachedSolver):
                run_model(DATA, run=i, method='scipy-bvp', thermo_model=model,
                          solver_settings={**CORRELATION_SOURCES, 'jacobian_mode':'numerical'})
        assert entries[0] == entries[1] == entries[2]


def test_replay_retained_native_fit_a_3c():
    seed = Path('analyses/nccc_validation/results/runs/fitA_article_20261128/coarse/initial_scaled.csv')
    result = run_model(DATA, run=2, method='scipy-bvp', thermo_model=MODEL, staged_beds=False,
        return_details=True, solver_settings={**CORRELATION_SOURCES, 'thermal_state_mode':'temperature',
            'jacobian_mode':'native', 'mesh_points':21, 'tol':.5, 'bc_tol':.001, 'transform_mode':'raw',
            'reactive_reuse_states':True, 'return_profiles':True, 'initial_guess_scaled':pd.read_csv(seed).to_numpy().T})
    assert result['success']
    # Base 6893ff97 with #95 inputs and the #94 enhancement law. Restoring
    # the former concentration divisor gives the archived 92.83% instead.
    assert round(result['capture_pct'], 2) == 92.70
    assert result['_profiles']['Cl'].columns[-3:].tolist() == ['Cl_CO3_true','Cl_H3O_true','Cl_OH_true']
