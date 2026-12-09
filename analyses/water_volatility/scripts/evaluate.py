"""Replay fit A water fugacity against measured aqueous MEA vapor pressures."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np

from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, engine_liquid, engine_vapor
from mea_absorption_column.Thermodynamics.solvent_inputs import NativeEvaluationFailure

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / 'analyses/water_volatility'
MEASUREMENTS = STUDY / 'inputs/water_partial_pressure.csv'
PROFILE = ROOT / 'analyses/species_film/results/runs/seven_case/7C/species_n65_m96/attempt.json.gz'
THERMO = ROOT / 'analyses/nccc_validation/results/runs/chapter3_mea_20261128/inputs/thermodynamics.json'
ATM = 101325.
CELSIUS_ZERO = 273.15


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def liquid_fugacity(liquid, temperature, pressure, feed):
    water = liquid.component_ids.index('water')
    if feed[0] == 0:
        # Zero CO2 lies outside the positive-feed reactive solver. Use the
        # neutral binary pressure root, with the ionic species absent.
        composition = np.zeros(len(liquid.component_ids))
        composition[:3] = feed / np.sum(feed)
        state = liquid.model.state(temperature, P=pressure, x=composition, phase='liquid')
        evidence = {}
    else:
        inputs = (temperature, pressure, *feed)
        _, equilibrium = liquid.solve(inputs)
        composition = np.array(equilibrium.mole_fractions)
        state = liquid.model.state(
            temperature, rho=equilibrium.molar_densities[0], x=composition
        )
        amounts = composition * equilibrium.amounts[0]
        closure = np.asarray(list(liquid.components.values())) @ amounts - feed
        evidence = dict(
            max_component_balance_error_mol=max(abs(closure)),
            charge_balance_mol=abs(np.dot(liquid.charges, amounts)),
            max_equilibrium_residual=max(map(abs, equilibrium.residuals)),
            linear_solver=equilibrium.linear_solver,
        )
    fugacity = pressure * composition[water] * math.exp(state.log_fugacity_coefficient[water])
    if not math.isfinite(fugacity) or fugacity <= 0:
        raise ValueError(f'Nonpositive or nonfinite liquid water fugacity: {fugacity}')
    return dict(f_water_fit_a_pa=fugacity, **evidence)


def gas_water_coefficient(vapor, temperature, pressure, co2, water, nitrogen=0.):
    amounts = np.array([co2, water, nitrogen, 0.])
    phase = vapor.model.state(temperature, P=pressure, x=amounts / amounts.sum(), phase='vapor')
    return math.exp(phase.log_fugacity_coefficient[vapor.component_ids.index('water')])


def compare(row, liquid, vapor, reaction_temperature_max):
    temperature = float(row['temperature']) + (CELSIUS_ZERO if row['temperature_unit'] == 'C' else 0.)
    loading = float(row['loading_mol_co2_per_mol_mea'])
    mea_mass, water_mass = liquid.molar_masses[1:3]
    composition = float(row['mea_composition'])
    if row['mea_composition_basis'] == 'molality':
        mea_amount = composition
    elif row['mea_composition_basis'] == 'mole_fraction':
        mea_amount = composition / ((1. - composition) * water_mass)
    else:
        mea_amount = composition / ((1. - composition) * mea_mass)
    feed = np.array([loading * mea_amount, mea_amount, 1. / water_mass])
    total = float(row['total_pressure_kPa'] or 0.) * 1000
    co2 = float(row['co2_partial_pressure_kPa'] or 0.) * 1000
    mea = float(row['mea_partial_pressure_kPa'] or 0.) * 1000
    water = float(row['water_partial_pressure_kPa'] or 0.) * 1000
    source = row['source']
    if row['vapor_mea_mole_fraction']:
        water = total * (1. - float(row['vapor_mea_mole_fraction']))
    if source == 'Hilliard 2008':
        pressure = ATM
        gas_pressure, gas_nitrogen = pressure, pressure - water - co2 - mea
    elif source == 'Mahi et al. 2022':
        # Table 5 omits total pressure. The condensable subtotal defines a
        # carrier-free estimate for phi and the liquid pressure is nominal.
        gas_pressure, gas_nitrogen = total or (water + co2 + mea), 0.
        pressure = max(gas_pressure, ATM)
    else:
        pressure = gas_pressure = total
        gas_nitrogen = 0.
    evaluated_temperature = min(temperature, reaction_temperature_max) if loading else temperature
    result = dict(
        **row,
        temperature_k=temperature,
        co2_free_mea_mass_fraction=mea_amount * mea_mass / (1. + mea_amount * mea_mass),
        liquid_pressure_pa=pressure,
        gas_pressure_pa=gas_pressure,
        temperature_evaluated_k=evaluated_temperature,
        p_water_observed_pa=water if water else '',
    )
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always')
        try:
            result.update(liquid_fugacity(liquid, evaluated_temperature, pressure, feed))
            if water:
                phi = gas_water_coefficient(vapor, temperature, gas_pressure, co2, water, gas_nitrogen)
                equivalent_pressure = result['f_water_fit_a_pa'] / phi
                bias = 100 * (equivalent_pressure / water - 1)
                same_temperature = evaluated_temperature == temperature
                result.update(
                    vapor_water_fugacity_coefficient=phi,
                    f_water_observation_estimate_pa=phi * water,
                    p_water_fit_a_equivalent_pa=equivalent_pressure,
                    ideal_vapor_bias_percent=(
                        100 * (result['f_water_fit_a_pa'] / water - 1) if same_temperature else ''
                    ),
                    bias_percent=bias if same_temperature else '',
                    reaction_limit_bias_percent=bias if not same_temperature else '',
                )
                if source == 'Mahi et al. 2022' and gas_pressure < ATM:
                    # N2 is a sensitivity calculation for gas nonideality.
                    # The model has no He parameters for the GC carrier.
                    phi_n2 = gas_water_coefficient(vapor, temperature, ATM, co2, water, ATM-gas_pressure)
                    result['bias_with_n2_at_1atm_percent'] = 100 * (
                        result['f_water_fit_a_pa'] / (phi_n2 * water) - 1
                    )
        except (NativeEvaluationFailure, ValueError, RuntimeError) as error:
            result['evaluation_error'] = f'{type(error).__name__}: {error}'
    result['model_warnings'] = ' | '.join(sorted({str(item.message) for item in notices}))
    return result


def mahi_bias(rows, temperature, loading, field):
    # Interpolate the ratio after the EOS has accounted for the strong T
    # dependence of absolute pressures. Use actual T at each loading.
    temperatures, biases = [], []
    for series in (40, 60, 80):
        group = sorted(
            (float(row['loading_mol_co2_per_mol_mea']), row['temperature_k'], row[field])
            for row in rows
            if row['source'] == 'Mahi et al. 2022' and row['temperature_series_C'] == str(series)
            and row.get(field, '') != '' and float(row['loading_mol_co2_per_mol_mea']) > 0.
        )
        alpha, t, b = np.asarray(group).T
        if not alpha[0] <= loading <= alpha[-1]:
            raise ValueError(f'7C loading {loading} lies outside Mahi {series} °C series')
        temperatures.append(np.interp(loading, alpha, t))
        biases.append(np.interp(loading, alpha, b))
    if not temperatures[0] <= temperature <= temperatures[-1]:
        raise ValueError(f'7C temperature {temperature} K lies outside Mahi series')
    return np.interp(temperature, temperatures, biases)


def column_rows(profile, observations, liquid):
    grid = np.array(profile['native_profile']['grid'])
    states = np.array(profile['native_profile']['state_matrix'])
    mea = profile['resolved_inputs']['parameters'][0][1]
    taps = (0., 1.2, 2.4, 3.6, 4.8)
    results = []
    for z in sorted(set(grid) | set(taps)):
        # Retained twelve-state order: liquid CO2/H2O flows, gas CO2/H2O
        # flows, liquid/vapor temperatures, pressure.
        co2, water, _, _, temperature, _, pressure = (
            np.interp(z, grid, row) for row in states[:7]
        )
        loading = co2 / mea
        feed = np.array([co2, mea, water])
        bias = mahi_bias(observations, temperature, loading, 'bias_percent')
        ideal_bias = mahi_bias(observations, temperature, loading, 'ideal_vapor_bias_percent')
        n2_bias = mahi_bias(observations, temperature, loading, 'bias_with_n2_at_1atm_percent')
        fugacity = liquid_fugacity(liquid, temperature, pressure, feed)
        mea_mass, water_mass = np.array(liquid.molar_masses)[1:3] * feed[1:]
        feed_at_30_percent = feed.copy()
        feed_at_30_percent[2] = mea_mass * (0.70 / 0.30) / liquid.molar_masses[2]
        reference_composition = liquid_fugacity(liquid, temperature, pressure, feed_at_30_percent)
        results.append(dict(
            height_m=z, temperature_tap=z in taps, temperature_C=temperature-CELSIUS_ZERO,
            loading_mol_co2_per_mol_mea=loading, pressure_pa=pressure,
            co2_free_mea_mass_fraction=mea_mass / (mea_mass + water_mass),
            **fugacity,
            f_water_fit_a_at_30_wt_percent_pa=reference_composition['f_water_fit_a_pa'],
            mahi_interpolated_bias_percent=bias,
            mahi_interpolated_ideal_vapor_bias_percent=ideal_bias,
            mahi_interpolated_n2_bias_percent=n2_bias,
            fugacity_reference_estimate_pa=fugacity['f_water_fit_a_pa'] / (1. + bias / 100),
            correction_to_fit_a_percent=100 * (1. / (1. + bias / 100) - 1.),
        ))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '.pse-runs/water_volatility/fit_a')
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)

    with gzip.open(PROFILE, 'rt') as stream:
        profile = json.load(stream)
    thermo = json.loads(THERMO.read_text())
    files = {key: ROOT / thermo[key]['repository_path']
             for key in ('parameters', 'reactions', 'calorics', 'gas_parameters')}
    if any(sha256(path) != thermo[key]['sha256'] for key, path in files.items()):
        raise ValueError('The case thermodynamics inputs differ from the retained declarations')
    if (thermo['engine']['engine_commit'], thermo['engine']['wheel_sha256']) != (
        profile['engine']['commit'], profile['engine']['expected_sha256']
    ):
        raise ValueError('Engine identity differs between the dataset declaration and the 7C run')
    liquid = engine_liquid(
        FIT_A, files['calorics'], declarations=thermo,
        parameter_path=files['parameters'], reaction_path=files['reactions'],
        loading_policy=profile['resolved_inputs']['conserved_policy'],
    )
    vapor = engine_vapor(files['gas_parameters'], files['calorics'])
    reaction_temperature_max = min(
        reaction.correlation.temperature_max for reaction in liquid.reactions
    )

    with MEASUREMENTS.open() as stream:
        predictions = [compare(row, liquid, vapor, reaction_temperature_max) for row in csv.DictReader(stream)]
    write_csv(output / 'measurements.csv', predictions)
    column = column_rows(profile, predictions, liquid)
    write_csv(output / 'case_7c.csv', column)
    provenance = dict(
        dataset=FIT_A.name,
        declared_engine=thermo['engine'],
        profile_scaled_residual=profile['result']['scaled_residual_inf'],
        sha256={str(path.relative_to(ROOT)): sha256(path)
                for path in (MEASUREMENTS, PROFILE, THERMO, *files.values())},
    )
    (output / 'inputs.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'{len(predictions)} experimental rows and {len(column)} Case 7C states')
    failures = [r for r in predictions if r.get('evaluation_error')]
    for row in failures:
        print(row['row_id'], row['evaluation_error'])
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
