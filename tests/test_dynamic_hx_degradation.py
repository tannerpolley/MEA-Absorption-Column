"""Dynamic sizing, reactive calorics, and the solvent loss ledger (Issue #136)."""

from dataclasses import replace
from math import exp, log
import os
import subprocess
import sys

import casadi as ca
import numpy as np
import pytest

from mea_absorption_column.economics.degradation import (
    TABLE_1_RATE_MULTIPLIER, degradation_losses, thermal_rate_constant,
)
from mea_absorption_column.economics.heat_exchangers import (
    CW_COLD_K, CW_HOT_K, FilmFluid, HXGeometry, HXStreams, bell_delaware, condenser_zones, dittus_boelter, guard_pos,
)
from mea_absorption_column.economics.mea_costing import (
    HX_ACCOUNTS, capture_island_cost, equipment_sizing,
)
from mea_absorption_column.Flowsheet.economic_opt import DESIGN_NAMES, HX_AREA_SCALE, EconomicNLP, EconomicProblem
from mea_absorption_column.Flowsheet.units import phase_at
from mea_absorption_column.Thermodynamics.reactive_bundle import engine_condenser_liquid, engine_stripper_vapor
from test_flowsheet_synthesis import P0, base, graph  # noqa: F401 (reused fixture)
from test_mea_costing_replay import _GEOMETRY, _OBSERVABLES

GEOMETRY = HXGeometry(
    cross_tube_m2=.30, cross_shell_m2=.38, trim_tube_m2=.20, trim_shell_m2=.8,
    steam_tube_m2=.25, overhead_tube_m2=.48, condenser_shell_m2=.7,
    tube_id_m=.01905, tube_od_m=.0254, wall_w_m_k=16.,
    tube_fouling_m2_k_w=.00017, shell_fouling_m2_k_w=.00017,
    pitch_ratio=1.25, baffle_crossflow_fraction=.8, leakage_to_crossflow=.08,
    shell_share_of_leakage=.55, bypass_to_crossflow=.05,
    sealing_strips_per_row=.10, rows_crossed=75, rohsenow_csf=.013,
)


def test_shah_vapor_film_eq_25():
    vapor_mass, total_mass, area, diameter = 15., 20., .6, .01905
    cp, mu, k = 1210., 1.46e-5, .022
    film = FilmFluid(vapor_mass, cp, mu, k)
    re, pr = total_mass * diameter / (area * mu), cp * mu / k
    assert float(dittus_boelter(film, total_mass / area, diameter)) == pytest.approx(
        .023 * k / diameter * re**.8 * pr**.4)


def test_taborek_triangular_pitch_factor_at_re_300():
    re, cp, mu, k = 300., 3750., .0013, .483
    flux = re * mu / GEOMETRY.tube_od_m
    film = FilmFluid(flux * GEOMETRY.cross_shell_m2, cp, mu, k)
    # Taborek Table 3.1 at 100 < Re < 1000. The shell corrections cancel in the ratio.
    unit_pitch = replace(GEOMETRY, pitch_ratio=1.33)
    nominal = float(bell_delaware(film, GEOMETRY.cross_shell_m2, unit_pitch))
    pitched = float(bell_delaware(film, GEOMETRY.cross_shell_m2, GEOMETRY))
    assert pitched / nominal == pytest.approx((1.33 / 1.25)**(1.45 / (1 + .14 * re**.519)), rel=1e-12)


def test_native_condenser_zone_duties_conserve_enthalpy():
    vapor, liquid = engine_stripper_vapor(P0), engine_condenser_liquid(P0)
    mw = ca.DM(vapor.molar_masses)
    overhead, outlet, pressure = 390., 313.15, 160e3
    product, reflux = ca.DM([352.5, 14.]), ca.DM([.1, 900.])

    def film(t, p, flow):
        return FilmFluid(ca.dot(mw, flow), 1210., 1.46e-5, .022)

    def gas_h(t, p, flow):
        return phase_at(vapor, t, p, flow)[-1]

    def liquid_h(t, p, flow):
        return phase_at(liquid, t, p, flow)[-1]

    sensible, hot, cold = condenser_zones(
        overhead, outlet, pressure, product, reflux, mw, film, gas_h, liquid_h)
    drops = [float(zone.duty_weight_w) for zone in (sensible, hot, cold)]
    total = gas_h(overhead, pressure, product + reflux) - gas_h(outlet, pressure, product) - liquid_h(outlet, pressure, reflux)
    assert min(drops) > 0
    assert sum(drops) == pytest.approx(float(total), rel=1e-12)
    mid_h = gas_h(hot.cold_k, pressure, product + .5 * reflux) + liquid_h(hot.cold_k, pressure, .5 * reflux)
    assert drops[2] == pytest.approx(float(mid_h - gas_h(outlet, pressure, product) - liquid_h(outlet, pressure, reflux)))


@pytest.mark.parametrize(
    "coordinates",
    [
        (10., 4., 6000., 2.),
        (-1., 4., 6000., 2.),
        (-100., 4., 6000., 2.),
        (10., 0., 6000., 2.),
        (10., 4., 3000., 0.),
    ],
    ids=("equal_approach", "crossed_1k", "crossed_100k", "zero_duty", "tube_and_phase_joins"),
)
def test_cost_objective_and_fixed_area_exact_jacobian(coordinates):
    x = ca.MX.sym("trial", 4)
    approach, duty, re, superheat = ca.vertsplit(x)
    cp, mu, k = 3750., .0013, .483
    rich = FilmFluid(re * mu * GEOMETRY.cross_tube_m2 / GEOMETRY.tube_id_m, cp, mu, k)
    lean = FilmFluid(950., cp, mu, k)
    boil_density, liquid_density = 2., 1040.
    product, reflux = ca.DM([352.5, 14.]), ca.DM([.1, 900.])
    mw = ca.DM([.04401, .018015])
    pressure, t_out = 160e3, 313.15
    inlet = product + reflux
    y_in, y_out = float(inlet[1] / ca.sum1(inlet)), float(product[1] / ca.sum1(product))
    dew = 1 / (1 / t_out - 8.314462618 / (2.257e6 * float(mw[1])) * log(y_in / y_out))
    overhead = dew + superheat

    def gas(t, p, flow):
        return FilmFluid(ca.dot(mw, flow), 1210., 1.46e-5, .022)

    def vapor_h(t, p, flow):
        return ca.dot(mw, flow) * (1210. * (t - t_out) + 2.257e6)

    def liquid_h(t, p, flow):
        return ca.dot(mw, flow) * 4184. * (t - t_out)

    zones = condenser_zones(overhead, t_out, pressure, product, reflux, mw, gas, vapor_h, liquid_h)
    # Exercise the condensing film at equal and crossed coolant approaches too.
    duty_weights = sum(zone.duty_weight_w for zone in zones)
    cw_span = CW_HOT_K - CW_COLD_K
    cw_hot = CW_HOT_K - cw_span * zones[0].duty_weight_w / duty_weights
    cw_cold = cw_hot - cw_span * zones[1].duty_weight_w / duty_weights
    condensing = replace(zones[1], hot_k=cw_hot + approach, cold_k=cw_cold + 10.)
    o = replace(_OBSERVABLES, hx_geometry=GEOMETRY, hx_streams=HXStreams(
        rich, lean, lean, lean, liquid_density, boil_density, .052, (zones[0], condensing, zones[2])),
        rich_hot_k=_OBSERVABLES.reboiler_k - approach, lean_cold_k=_OBSERVABLES.rich_absorber_k + 10.,
        overhead_vapor_k=overhead, reboiler_duty_w=duty * 1e6, condenser_duty_w=-duty * 1e6,
        trim_duty_w=-duty * 1e6)
    ledger = capture_island_cost(o, *_GEOMETRY)
    sizes, _, _ = equipment_sizing(o, *_GEOMETRY)
    area = (sizes["9.3"] - 4000.) / HX_AREA_SCALE
    outputs = ca.vertcat(ledger["c_cap_usd_per_t"] / 50., area,
                         *(ledger["sizes"][account] / 4000. for account in HX_ACCOUNTS.values()))
    function = ca.Function("sizing", [x], [outputs, ca.jacobian(outputs, x)])
    values, jac = map(np.asarray, function(coordinates))
    assert np.isfinite(values).all() and np.isfinite(jac).all()
    assert min(values[2:, 0]) > 0.
    # At the 1 mW trial floor, resolve the floor on the input scale of MW.
    step = np.array([1e-4, 1e-11 if coordinates[1] == 0. else 1e-5, 1e-2, 1e-5])
    for j, increment in enumerate(np.diag(step)):
        high = np.asarray(function(np.array(coordinates) + increment)[0])[:, 0]
        low = np.asarray(function(np.array(coordinates) - increment)[0])[:, 0]
        np.testing.assert_allclose((high - low) / (2 * step[j]), jac[:, j], rtol=2e-4, atol=3e-6)


def test_strict_floor_including_softplus_join():
    x = ca.MX.sym("x")
    guarded = guard_pos(x, .1, .01)
    f = ca.Function("guarded", [x], [guarded, ca.jacobian(guarded, x)])
    for value, expected in ((-100., (.1, 0.)), (-1., (.1, 0.)), (.1, (.1 + .01 * log(2), .5)),
                            (100., (100., 1.))):
        np.testing.assert_allclose([float(v) for v in f(value)], expected, atol=1e-14)


def test_davis_rochelle_reduced_rate_and_ledger():
    temperatures = (373.15, 383.15, 393.149, 408.15)
    rates = [float(thermal_rate_constant(t, .4)) for t in temperatures]
    assert rates == sorted(set(rates))
    assert rates[-1] == pytest.approx(log(7 / 6.3) / (14 * 86400), rel=1e-14)
    losses = [1 - exp(-14 * 86400 * float(thermal_rate_constant(393.15, .4, factor)))
              for factor in (1., TABLE_1_RATE_MULTIPLIER)]
    assert losses == pytest.approx((.027, .043), abs=.0005)
    assert losses[-1] == pytest.approx(.043, abs=1e-12)
    capture_kg_s = _OBSERVABLES.dry_co2_mol_s * .04401
    for minutes in (2., 5., 10.):
        loss = degradation_losses(temperatures[2], .3, 47., capture_kg_s, residence_min=minutes,
                                  oxidative_kg_t=.5, multiplier=1.)
        ledger = capture_island_cost(replace(_OBSERVABLES, mea_degradation=loss), *_GEOMETRY)
        expected_thermal_kg_s = 47. * minutes * 60 * .75 * rates[2]
        expected_total_kg_s = expected_thermal_kg_s + .0005 * capture_kg_s
        assert float(loss["thermal_kg_s_train"]) == pytest.approx(expected_thermal_kg_s, rel=1e-14)
        assert float(ledger["sizes"]["17.3"]) == pytest.approx(4 * 3600 * expected_total_kg_s, rel=1e-14)
        details = ledger["mea_degradation"]
        assert float(details["total_kg_t"]) == pytest.approx(1000 * expected_total_kg_s / capture_kg_s)
        assert float(details["thermal_usd_t"] + details["oxidative_usd_t"]) == pytest.approx(
            float(ledger["cost_per_t"]["mea"]), rel=1e-14)


def test_default_off_graph_and_transfer_row(base):  # noqa: F811
    transport, seed, spec = base
    problem = EconomicProblem("stage4_fixed_design_film", hx_area_m2=16000., flash_branch=seed["flash_branch"])
    reference, disabled, active = [
        EconomicNLP(P0, transport, p, seed=seed, seed_specification=spec)
        for p in (problem, replace(problem, dynamic_hx_u=False, hx_geometry=GEOMETRY,
                                   degradation_model="constant", oxidative_mea_kg_t=1.5),
                  replace(problem, dynamic_hx_u=True, hx_geometry=GEOMETRY))
    ]
    assert reference.system.row_names == disabled.system.row_names == active.system.row_names
    assert [b[0] for b in reference.system.blocks] == [b[0] for b in active.system.blocks]
    assert reference.ledger.keys() == disabled.ledger.keys()
    evaluated = []
    for nlp in (reference, disabled, active):
        x, guess, g = graph(nlp)
        area = nlp.ledger["sizes"]["9.3"]
        row_index = nlp.system.row_names.index("fixed_cross_hx_area_m2")
        transfer = nlp.system.rows[row_index]
        checks = [g, ca.jacobian(g, x), ca.MX(nlp.objective), area,
                  transfer - (area - problem.hx_area_m2) / HX_AREA_SCALE]
        evaluated.append(ca.Function("transfer", [x], checks)(guess))
    for before, after in zip(*evaluated[:2], strict=True):
        np.testing.assert_array_equal(before, after)
    assert abs(float(evaluated[2][-1])) < 1e-14
    assert float(evaluated[2][3]) != float(evaluated[0][3])


@pytest.mark.parametrize("dynamic,thermal", [(True, False), (False, True), (True, True)])
def test_active_plant_certificate(base, dynamic, thermal):  # noqa: F811
    transport, seed, spec = base
    design = [seed["design"][name] for name in DESIGN_NAMES]
    design[1] -= 1e3
    design[5] += .02
    design[6] += .05
    problem = EconomicProblem("fixed_design", design=tuple(design), flash_branch=seed["flash_branch"],
                              dynamic_hx_u=dynamic, hx_geometry=GEOMETRY,
                              degradation_model="temperature_dependent" if thermal else "constant")
    nlp = EconomicNLP(P0, transport, problem, seed=seed, seed_specification=spec, wall_limit_s=120.,
                      hsl_library=os.getenv("EPCSAFT_HSL_LIBRARY"))
    result = nlp.solve()
    assert result["accepted"], (result["status"], result["failure_signature"], result.get("certificate_error"))
    assert abs(result["plant_energy_residual_w"]) < 1
    assert result["plant_relative_material_error"] <= 1e-7 and result["plant_charge_defect"] <= 1e-7
    for name, account in HX_ACCOUNTS.items():
        assert result["ledger"][f"sizes/{account}"] > 0
        if dynamic:
            assert result["ledger"][f"heat_exchangers/{name}/u_w_m2_k"] > 0


def test_campaign_collection_resume_and_paired_witnesses(tmp_path):
    subprocess.run([sys.executable, "-c", """
from dataclasses import asdict
from pathlib import Path
import sys
from analyses.economic_optimization.scripts.issue136_dynamic_hx_degradation import run, summarize

root = Path(sys.argv[1])
identity = {k: 'stamp' for k in ('git_commit', 'worker_sha256', 'driver_sha256')}
selected = {'paired_certificates': {}, 'standard_17': 'P0/standard_17/flashing'}
paths = {}
for branch in ('flashing', 'subcooled'):
    attempt_id = f'P0/standard_17/{branch}'
    path = paths[branch] = root / attempt_id
    spec = asdict(run.EconomicProblem('stage3_full_7dof', flash_branch=branch))
    request = {'source': identity, 'execution_id': branch, 'specification': spec, 'execution': {'wall_limit_s': 600.}}
    result = {**identity, 'execution_id': branch, 'status': 'Solve_Succeeded', 'attempt_id': attempt_id,
              'flash_branch': branch, 'specification': spec, 'returncode': 0, 'kkt_accepted': True,
              'plant_accepted': True, 'flash_phase_stable': True, 'flash_incipience': True,
              'blocks': {'d_a_m': [17.], 'stripper': [[1., 2.]]}, 'accepted': False, 'objective': 1.,
              'c_cap_usd_per_t': 50., 'failure_signature': ['flash_incipience_requires_one_sided_check']}
    assert run.shared.previous.collect(request, result, 0, 'sentinel') == result
    assert not run.shared.previous.collect(request, result, -143, 'terminated')['accepted']
    assert run.shared.previous.collect(request, dict(result, execution_id='stale'), 0, 'stale')['status'] == 'Uncollected_Worker_Result'
    run.paper.atomic_json(path / 'request.json', request)
    run.paper.atomic_json(path / 'attempt.json', result)
    assert run.read_attempt(path)['objective'] == 1.
    assert run.branch_starts(root, 'P0', 'standard_17')[branch]['objective'] == 1.

pair = {b: f'P0/standard_17/{b}' for b in paths}
paired = {pair['subcooled']: {'accepted': True, 'flash_boundary_one_sided_kkt': True,
                            'flash_boundary_pairs': [pair], 'flash_boundary_attempt_ids': pair}}
selected.update(paired_certificates=paired, standard_17=pair['subcooled'])
run.paper.atomic_json(root / 'P0' / 'identity.json', identity)
run.paper.atomic_json(root / 'P0' / 'selected.json', selected)
rows = {r['case']: r for r in summarize.summarize_model(root, 'P0')[0]}
assert rows['standard_17']['accepted'] and rows['standard_17']['delta_c_cap_usd_per_t'] == 0.
assert rows['standard_17']['flash_boundary_one_sided_kkt']
run.paper.atomic_json(root / 'P0' / 'selected.json', {**selected, 'combined_17': pair['subcooled'],
                                                      'standard_33': pair['subcooled']})
mismatched = {r['case']: r for r in summarize.summarize_model(root, 'P0')[0]}
assert not mismatched['combined_17']['accepted'] and mismatched['combined_17']['delta_c_cap_usd_per_t'] is None
assert not mismatched['standard_33']['accepted'] and mismatched['standard_33']['delta_c_cap_usd_per_t'] is None
run.paper.atomic_json(root / 'P0' / 'selected.json', selected)
flashing = paths['flashing'] / 'attempt.json'
original = run.paper.read_json(flashing)
for amendment in ({'flash_incipience': False},
                  {'blocks': {**original['blocks'], 'd_a_m': [19.]}},
                  {'blocks': {**original['blocks'], 'stripper': [[1., 3.]]}}):
    run.paper.atomic_json(flashing, {**original, **amendment})
    assert run.read_attempt(flashing.parent)['plant_accepted']
    rows = {r['case']: r for r in summarize.summarize_model(root, 'P0')[0]}
    assert not rows['standard_17']['accepted'] and not rows['standard_17']['flash_boundary_one_sided_kkt']
run.paper.atomic_json(flashing, original)
for branch, path in paths.items():
    original = run.paper.read_json(path / 'attempt.json')
    for amendment in ({'execution_id': 'stale'}, {'returncode': 143}, {'returncode': -143}):
        run.paper.atomic_json(path / 'attempt.json', {**original, **amendment})
        assert run.read_attempt(path)['status'] == 'Uncollected_Worker_Result'
        assert branch not in run.branch_starts(root, 'P0', 'standard_17')
        rows = {r['case']: r for r in summarize.summarize_model(root, 'P0')[0]}
        assert not rows['standard_17']['accepted']
        assert rows['dynamic_u_17']['delta_reference_case'] == 'standard_17'
        assert rows['dynamic_u_17']['delta_c_cap_usd_per_t'] is None
    run.paper.atomic_json(path / 'attempt.json', original)
""", str(tmp_path)], check=True)
