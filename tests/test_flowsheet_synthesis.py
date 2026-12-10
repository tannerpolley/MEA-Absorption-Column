"""RSS topology parity and LVC conservation, trial domains and retention."""

from dataclasses import replace
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import casadi as ca
import numpy as np
import pytest

from mea_absorption_column.Flowsheet.economic_opt import DESIGN_NAMES, EconomicNLP, EconomicProblem
from mea_absorption_column.Flowsheet.lean_vapor import (
    MIN_TEMPERATURE_K, PRESSURE_BOUNDS_PA, drum_rows,
)
from mea_absorption_column.Flowsheet.units import TEMPERATURE_MAX, phase_at
from mea_absorption_column.Flowsheet.compression import MAX_DISCHARGE_K
from mea_absorption_column.Thermodynamics.reactive_bundle import (
    PAS_PRIME, PAS_PRIME_SO, engine_liquid, engine_stripper_vapor,
)

ROOT = Path(__file__).resolve().parents[1]
P0 = ROOT / "analyses/species_film/results/runs/issue120_pas_prime_absorber/inputs/P0"


@pytest.mark.parametrize("dataset", [P0, PAS_PRIME, PAS_PRIME_SO])
def test_native_lvc_caloric_corner_actions(dataset):
    liquid = engine_liquid(dataset, dataset / "ideal-gas-thermochemistry.json")
    vapor = engine_stripper_vapor(dataset)
    caloric = vapor.caloric_callback("corner_caloric")
    u = ca.MX.sym("u", 5)
    liquid_out = phase_at(liquid, u[0], u[1], u[2:])
    vapor_out = ca.vertcat(caloric(u[:4]), phase_at(vapor, u[0], u[1], u[2:4]))
    functions = [ca.Function("corner", [u], [f, ca.jacobian(f, u)]) for f in (liquid_out, vapor_out)]
    for function, temperatures, pressures, flow in (
        (functions[0], (MIN_TEMPERATURE_K, TEMPERATURE_MAX), PRESSURE_BOUNDS_PA, (310., 1300., 10200.)),
        (functions[1], (MIN_TEMPERATURE_K, MAX_DISCHARGE_K), (*PRESSURE_BOUNDS_PA, 220e3), (0.07, 0.93, 1.)),
    ):
        for t, p in product(temperatures, pressures):
            values, jacobian = map(np.asarray, function([t, p, *flow]))
            assert np.isfinite(values).all() and np.isfinite(jacobian).all()
            dt = .001 if t == MIN_TEMPERATURE_K else -.001
            values_dt, _ = function([t + dt, p, *flow])
            np.testing.assert_allclose((np.asarray(values_dt) - values).ravel() / dt, jacobian[:, 0], rtol=5e-4, atol=2e-5)


@pytest.fixture(scope="module")
def base():
    model, case = "P0", "stage3"
    archive = ROOT / "analyses/economic_optimization/results/runs/paper2_b31b_cost_opt/attempts"
    cases = [json.loads(path.read_text()) for path in archive.glob(f"{model}_{case}*.json")]
    seed, specification = min(
        ((a, r["specification"]) for r in cases for a in r["attempts"] if a["accepted"] and "design" in a),
        key=lambda item: item[0]["c_cap_usd_per_t"],
    )
    transport = ROOT / "analyses/nccc_validation/results/runs/chapter3_mea_20261128/twelve_state/epcsaft_henry/case_3c_b0.9.json"
    return json.loads(transport.read_text())["physical_inputs"], seed, specification


def graph(nlp):
    system = nlp.system
    values = np.concatenate([(np.clip(initial, lo, hi) / scale).ravel(order="F")
                             for _, _, initial, scale, lo, hi in system.blocks])
    x = ca.vertcat(*(block[1] for block in system.blocks))
    return x, values, ca.vertcat(*system.rows)


@pytest.mark.parametrize("branch", ("flashing", "subcooled"))
def test_fixed_zero_rss_and_inactive_lvc_use_exact_standard_graph(base, branch):
    transport, seed, _ = base
    standard = EconomicProblem("stage3_full_7dof", flash_branch=branch)
    split = replace(standard, rss=True, rss_fixed_fraction=0., lvc=False)
    nlp1, nlp2, free = [
        EconomicNLP(P0, transport, spec, seed=seed) for spec in (standard, split, replace(standard, rss=True))
    ]
    for nlp in (nlp1, nlp2):
        assert not any(block[0].startswith(("rss", "lvc")) for block in nlp.system.blocks)
    outputs = lambda nlp: ca.vertcat(nlp.objective, *[ca.vec(v) for v in nlp.observables.values()])
    first, second = [(ca.Function("recycle", [x], [g, outputs(nlp), ca.jacobian(g, x)]), guess)
                     for nlp in (nlp1, nlp2) for x, guess, g in (graph(nlp),)]
    for a, b in zip(first[0](first[1]), second[0](second[1]), strict=True):
        np.testing.assert_array_equal(a, b)
    x, guess, g = graph(free)
    split_index = next(i for i, block in enumerate(free.system.blocks) if block[0] == "rss_fraction")
    split_index = sum(block[1].numel() for block in free.system.blocks[:split_index])
    f = ca.Function("split_at_zero", [x], [g, free.objective, ca.jacobian(g, x)[:, split_index]])
    g0, f0, derivative = f(guess)
    base_g, base_o, _ = first[0](first[1])
    hx_row = sum(row.numel() for row in free.system.rows[:free.system.row_names.index("cross_hx_duty_w")])
    np.testing.assert_allclose(np.delete(np.asarray(g0).ravel(), hx_row), np.asarray(base_g).ravel(), atol=1e-13, rtol=0)
    assert float(f0) == float(base_o[0])
    guess[split_index] += 1e-6
    right, _, _ = f(guess)
    np.testing.assert_allclose((np.asarray(right) - np.asarray(g0)) / 1e-6, derivative, atol=1e-7, rtol=3e-5)
    assert np.max(np.abs(np.asarray(derivative))) > 1e-3


@pytest.mark.parametrize("rss,lvc", [(True, False), (False, True), (True, True)])
def test_active_synthesis_plant_certificate(base, rss, lvc):
    transport, seed, specification = base
    design = [seed["design"][name] for name in DESIGN_NAMES]
    design[1] -= 5e3
    design[5] += .05
    design[6] += .05
    problem = EconomicProblem("fixed_design", design=tuple(design), flash_branch=seed["flash_branch"],
                              rss=rss, lvc=lvc, rss_fixed_fraction=.03 if rss else None,
                              lvc_fixed_pressure_pa=design[1] - 1e3 if lvc else None)
    nlp = EconomicNLP(P0, transport, problem, seed=seed, seed_specification=specification,
                      hsl_library=os.getenv("EPCSAFT_HSL_LIBRARY"), wall_limit_s=120.)
    result = nlp.solve()
    assert result["accepted"], (result["status"], result["failure_signature"], result.get("certificate_error"),
                                 result.get("lvc_certificate"))
    assert abs(result["plant_energy_residual_w"]) < 1.
    assert result["plant_relative_material_error"] <= 1e-7 and result["plant_charge_defect"] <= 1e-7
    assert result["observables"]["hx_duty_w"] > 0.
    if rss:
        assert result["rss_bypass_bubble_margin_pa"] > 0.
        assert result["rss_mixer_bubble_margin_pa"] > 0.
    if lvc:
        x, guess, rows = graph(nlp)
        ledger = nlp.ledger
        costs = ca.vertcat(ledger["c_cap_usd_per_t"], *(ledger["tpc_usd"][name]
                            for name in ("lvc_drum", "lvc_compressor", "lvc_lean_booster")))
        cursor = 0
        for name, _, initial, scale, lower, upper in nlp.system.blocks:
            if name in ("lvc_work", "lvc_drum_velocity", "lvc_drum_diameter", "lvc_drum_volume",
                        "lvc_flash_pressure", "lvc_flash_temperature", "lvc_mixed_temperature"):
                guess[cursor:cursor + initial.size] = lower / scale
            if name in ("lvc_isentropic_temperature", "lvc_discharge_temperature"):
                guess[cursor:cursor + initial.size] = upper / scale
            cursor += initial.size
        audit = ca.Function("extreme_lvc", [x], [costs, ca.jacobian(ca.vertcat(costs, rows), x)])
        trial_costs, jac = map(np.asarray, audit(guess))
        assert np.all(trial_costs > 0.) and np.isfinite(jac).all()
        d = ca.MX.sym("sizing", 7)
        eq = ca.vertcat(*drum_rows(*ca.vertsplit(d)))
        drill = ca.Function("inverted_density", [d], [eq, ca.jacobian(eq, d)])
        residual, derivative = map(np.asarray, drill([1e-3, 1e-2, 1e-2, 1., 2., .25, .01]))
        assert residual[0, 0] > 0. and np.isfinite(derivative).all()

        lvc_cost, pump_power = result["ledger"]["tpc_usd/lvc_compressor"], result["ledger"]["auxiliary_power_w/lvc_compressor"]
        assert lvc_cost > 0.
        assert pump_power == pytest.approx(4. * result["observables"]["lvc_shaft_work_w"] / .95)
        price = ca.Function("lvc_equipment", [x], [costs[1:]])
        original = np.asarray(price(guess)).ravel()
        impacts = {}
        cursor = 0
        for name, _, initial, *_ in nlp.system.blocks:
            if name in ("lvc_drum_volume", "lvc_work"):
                doubled = guess.copy()
                doubled[cursor] *= 2
                impacts[name] = np.asarray(price(doubled)).ravel() / original
            cursor += initial.size
        np.testing.assert_allclose(impacts["lvc_drum_volume"], [2**.6, 1., 1.])
        np.testing.assert_allclose(impacts["lvc_work"], [1., 2**.6, 1.])
        for name, wrong in (
            ("lvc_lean_hot_temperature", result["blocks"]["reboiler_temperature"]),
            ("boil", result["blocks"]["boil"] + result["blocks"]["lvc_vapor_flow"]),
            ("lvc_work", np.zeros(1)),
        ):
            tampered = dict(result["blocks"], **{name: wrong})
            invalid = nlp.loop.certificate(
                tampered, pressure=design[1], absorber_geometry=tuple(design[3:5]),
                stripper_geometry=tuple(design[5:]), rss=problem.rss_fixed_fraction, lvc=nlp.lvc,
            )
            assert not invalid["plant_accepted"], name


def test_synthesis_worker_failure_collection_and_all_paired_certificates(tmp_path):
    subprocess.run([sys.executable, "-c", """
from dataclasses import asdict
from pathlib import Path
import sys
from analyses.economic_optimization.scripts.issue135_flowsheet_synthesis import run

out = Path(sys.argv[1])
spec = dict(asdict(run.EconomicProblem('fixed_design')), mode='invalid')
request = dict(source=run.source_stamp(), execution_id='expected', specification=spec)
request_path, result_path = out / 'request.json', out / 'raw_result.json'
run.paper.atomic_json(request_path, request)
run.worker(request_path, result_path)
result = run.paper.read_json(result_path)
collect = run.shared.previous.collect
assert result['status'] == 'ValueError' and not result['accepted']
assert collect(request, result, 0, 'failure') == result
for candidate, code in ((result, 1), (dict(result, execution_id='stale'), 0), (None, 0),
                        (dict(result, worker_sha256='wrong source'), 0), (result, None)):
    assert collect(request, candidate, code, 'failure')['status'] == 'Uncollected_Worker_Result'

def sample(branch, tag, coordinate):
    return dict(flash_branch=branch, attempt_id=tag, flash_incipience=True, kkt_accepted=True, plant_accepted=True,
                flash_phase_stable=branch == 'subcooled', blocks={'flash_temperature': [coordinate]},
                failure_signature=['flash_incipience_requires_one_sided_check'], accepted=False,
                objective=coordinate)

attempts = [sample('flashing', 'f1', 390.), sample('flashing', 'f2', 390.00001), sample('subcooled', 's1', 390.),
            sample('flashing', 'f3', 391.), sample('subcooled', 's2', 391.), sample('subcooled', 's3', 389.)]
run.paper.atomic_json(out / 'raw_attempts.json', attempts)
winner = run.shared.previous.select_and_record(out, 'P0', {}, 'test', attempts)
assert winner['attempt_id'] == 's1'
paired = run.paper.read_json(out / 'P0/selected.json')['paired_certificates']
assert set(paired) == {'s1', 's2'}
assert [p['flashing'] for p in paired['s1']['flash_boundary_pairs']] == ['f1', 'f2']
assert [p['flashing'] for p in paired['s2']['flash_boundary_pairs']] == ['f3']
assert attempts == run.paper.read_json(out / 'raw_attempts.json')

# Resume path must enforce the same execution-ID, source-stamp and exit-code gate as fresh collection.
resume_spec = run.EconomicProblem('fixed_design')
seed = dict(attempt_id='seed/1', blocks={}, flash_branch='flashing', specification=asdict(resume_spec))
resume_dir = out / 'resume' / 'P0' / 'case' / 'flashing'
resume_dir.mkdir(parents=True)
good_req = dict(source=run.source_stamp(), execution_id='exec-good',
                specification=run.paper._json_value(asdict(resume_spec)),
                seed=run.paper._json_value(run.shared.seed_for(seed)), execution=dict(wall_limit_s=600.))
good_rec = dict(**good_req['source'], execution_id='exec-good', returncode=0, status='Solve_Succeeded',
                accepted=True, attempt_id='P0/case/flashing', flash_branch='flashing')
run.paper.atomic_json(resume_dir / 'request.json', good_req)
run.paper.atomic_json(resume_dir / 'attempt.json', good_rec)
assert run.attempt(out / 'resume', 'P0', 'case', resume_spec, seed) == good_rec
for bad in (
    dict(good_rec, execution_id='stale', returncode=143, kkt_accepted=True, plant_accepted=True,
         flash_phase_stable=True, objective=40.),
    dict(good_rec, returncode=143, kkt_accepted=True, plant_accepted=True,
         flash_phase_stable=True, objective=40.),
    dict(good_rec, worker_sha256='wrong'),
    dict(good_rec, returncode=None),
):
    run.paper.atomic_json(resume_dir / 'attempt.json', bad)
    # branch_starts and read_attempt reject stale packets even before attempt() persists the rejection.
    assert run.branch_starts(out / 'resume', 'P0', 'case') == {}
    resumed = run.attempt(out / 'resume', 'P0', 'case', resume_spec, seed)
    assert resumed['status'] == 'Uncollected_Worker_Result' and not resumed['accepted']
    assert run.branch_starts(out / 'resume', 'P0', 'case') == {}
    assert run.paper.read_json(resume_dir / 'attempt.json')['status'] == 'Uncollected_Worker_Result'

# shallow_start returns both the 5 kPa continuation and 1 kPa independent seed when both admit.
calls = []
orig_attempt = run.attempt
def fake_attempt(output, model, name, spec, seed):
    calls.append(name)
    return dict(attempt_id=f'{model}/{name}/flashing', kkt_accepted=True, plant_accepted=True,
                flash_phase_stable=True, flash_branch='flashing', blocks={'rss_fraction': [0.]},
                specification=asdict(spec))
run.attempt = fake_attempt
try:
    lvc_starts = run.shallow_start(out, 'P0', 'lvc', resume_spec,
                                   dict(design={k: v for k, v in zip(run.paper.DESIGN_NAMES, resume_spec.design)},
                                        flash_branch='flashing'), with_rss=False)
finally:
    run.attempt = orig_attempt
assert [label for label, _ in lvc_starts] == [None, 'independent']
assert calls == ['lvc_shallow_17', 'lvc_depth_17']

# solve_rss_lvc_ic1 skips an uncollected subcooled seed cleanly and selects an accepted lower-cost retry.
design_dict = {k: v for k, v in zip(run.paper.DESIGN_NAMES, resume_spec.design)}
ic_spec = run.EconomicProblem('stage3_full_7dof', nodes=(33, 33), intercooler_stages=1)
sol = dict(attempt_id='P0/rss_lvc_33/flashing', flash_branch='flashing', design=design_dict, blocks={},
           specification=asdict(ic_spec))
sub_dir = out / 'ic_test' / 'P0' / 'rss_lvc_33' / 'subcooled'
sub_dir.mkdir(parents=True)
sub_req = dict(source=run.source_stamp(), execution_id='sub-exec', specification=asdict(ic_spec),
               seed=None, execution=dict(wall_limit_s=900.))
run.paper.atomic_json(sub_dir / 'request.json', sub_req)
run.paper.atomic_json(sub_dir / 'attempt.json',
                      dict(status='Uncollected_Worker_Result', accepted=False, expected_source={**sub_req['source'], 'execution_id': 'sub-exec'}))
def fake_ic_attempt(output, model, name, spec, seed):
    if name == 'rss_lvc_ic1_33' and spec.flash_branch == 'flashing':
        return dict(attempt_id=f'{model}/{name}/flashing', flash_branch='flashing', status='Solve_Succeeded',
                    accepted=True, kkt_accepted=True, plant_accepted=True, flash_phase_stable=True,
                    flash_incipience=False, objective=48.0, c_cap_usd_per_t=48.0)
    if name == 'rss_lvc_ic1_33' and spec.flash_branch == 'subcooled':
        return dict(attempt_id=f'{model}/{name}/subcooled', flash_branch='subcooled', status='Maximum_WallTime_Exceeded',
                    accepted=False, kkt_accepted=False, plant_accepted=False, flash_phase_stable=False,
                    flash_incipience=False, objective=50.0, c_cap_usd_per_t=50.0)
    return dict(attempt_id=f'{model}/{name}/subcooled', flash_branch='subcooled', status='Solve_Succeeded',
                accepted=True, kkt_accepted=True, plant_accepted=True, flash_phase_stable=True,
                flash_incipience=False, objective=47.0, c_cap_usd_per_t=47.0)
run.attempt = fake_ic_attempt
try:
    sel_uncollected = {'paired_certificates': {}}
    w1 = run.solve_rss_lvc_ic1(out / 'ic_test', 'P0', sel_uncollected, ic_spec, sol)
    assert w1['attempt_id'] == 'P0/rss_lvc_ic1_33/flashing'
    assert sel_uncollected['rss_lvc_ic1_33'] == 'P0/rss_lvc_ic1_33/flashing'
    # Now supply a valid 33-node subcooled seed; the accepted lower-cost branch-aligned retry must win selection.
    run.paper.atomic_json(sub_dir / 'attempt.json',
                          dict(**sub_req['source'], execution_id='sub-exec', returncode=0, status='Solve_Succeeded',
                               accepted=False, flash_branch='subcooled', attempt_id='P0/rss_lvc_33/subcooled',
                               design=design_dict, blocks={}, specification=asdict(ic_spec)))
    sel_retry = {'paired_certificates': {}}
    w2 = run.solve_rss_lvc_ic1(out / 'ic_test', 'P0', sel_retry, ic_spec, sol)
    assert w2['attempt_id'] == 'P0/rss_lvc_ic1_33_branch_aligned/subcooled'
    assert sel_retry['rss_lvc_ic1_33'] == 'P0/rss_lvc_ic1_33_branch_aligned/subcooled'
finally:
    run.attempt = orig_attempt

# Summarizer reports both the adiabatic reference and matched intercooling delta explicitly,
# and rejects a stale/exit-143 attempt packet as Uncollected_Worker_Result without aborting.
sys.path.insert(0, str(run.DRIVER.parent))
import summarize
stale_dir = out / 'stale_sum' / 'P0' / 'stale_case' / 'flashing'
stale_dir.mkdir(parents=True)
stale_req = dict(source=run.source_stamp(), execution_id='sum-exec',
                 specification=run.paper._json_value(asdict(resume_spec)),
                 seed=None, execution=dict(wall_limit_s=600.))
run.paper.atomic_json(stale_dir / 'request.json', stale_req)
run.paper.atomic_json(stale_dir / 'attempt.json',
                      dict(**stale_req['source'], execution_id='wrong', returncode=143, status='Solve_Succeeded',
                           accepted=True, attempt_id='P0/stale_case/flashing', flash_branch='flashing'))
gated = run.read_attempt(stale_dir, request=stale_req)
assert gated['status'] == 'Uncollected_Worker_Result' and not gated['accepted']
assert gated['expected_source']['execution_id'] == 'sum-exec'
row = summarize.flatten('P0', 'rss_lvc_ic1_33',
                        dict(status='Solve_Succeeded', accepted=True, c_cap_usd_per_t=47.966183,
                             specification=dict(nodes=[33, 33], intercooler_stages=1, lvc=True)),
                        47.922188, base_case='standard_33', matched_base=47.925063, matched_case='standard_ic1_33')
assert row['delta_reference_case'] == 'standard_33'
assert abs(row['delta_c_cap_usd_per_t'] - 0.043995) < 1e-9
assert row['matched_reference_case'] == 'standard_ic1_33'
assert abs(row['matched_delta_c_cap_usd_per_t'] - 0.041120) < 1e-9

# Summarizer tolerates a rejected baseline without KeyError and refuses paired certificates if either side failed collection.
import csv
mini = out / 'mini_campaign'
src_stamp = run.source_stamp()
for model in run.MODELS:
    mdir = mini / model
    mdir.mkdir(parents=True)
    run.paper.atomic_json(mdir / 'identity.json', dict(**src_stamp))
    sel = {'paired_certificates': {}}
    def put(case, branch, *, returncode=0, exec_id='ok', accepted=True, kkt=True, plant=True, cost=48.0, incip=False):
        adir = mdir / case / branch
        adir.mkdir(parents=True, exist_ok=True)
        spec_d = run.paper._json_value(asdict(run.EconomicProblem('stage3_full_7dof', nodes=(33, 33) if '33' in case else (17, 17), flash_branch=branch)))
        run.paper.atomic_json(adir / 'request.json', dict(source=src_stamp, execution_id='ok', specification=spec_d, seed=None, execution=dict(wall_limit_s=600.)))
        run.paper.atomic_json(adir / 'attempt.json', dict(
            **src_stamp, execution_id=exec_id, returncode=returncode, status='Solve_Succeeded',
            accepted=accepted, kkt_accepted=kkt, plant_accepted=plant, flash_phase_stable=(branch == 'flashing'),
            flash_incipience=incip, attempt_id=f'{model}/{case}/{branch}', flash_branch=branch,
            specification=spec_d, c_cap_usd_per_t=cost, linear_solver='ma57',
        ))
    # Reject 33-node baseline for P0 with exit 143; pair subcooled/flashing with valid pair (P0), rejected subcooled (PAS_prime), and rejected flashing (PAS_prime_SO).
    put('standard_33', 'flashing', returncode=143 if model == 'P0' else 0)
    sel['standard_33'] = f'{model}/standard_33/flashing'
    put('rss_33', 'subcooled', returncode=143 if model == 'PAS_prime' else 0, accepted=False, incip=True, cost=49.0)
    put('rss_33', 'flashing', returncode=143 if model == 'PAS_prime_SO' else 0, accepted=False, incip=True, cost=49.0)
    sub_id, fl_id = f'{model}/rss_33/subcooled', f'{model}/rss_33/flashing'
    sel['rss_33'] = sub_id
    sel['paired_certificates'][sub_id] = dict(
        accepted=True, flash_boundary_one_sided_kkt=True,
        flash_boundary_attempt_ids={'subcooled': sub_id, 'flashing': fl_id},
        flash_boundary_pairs=[{'subcooled': sub_id, 'flashing': fl_id}], failure_signature=[],
    )
    run.paper.atomic_json(mdir / 'selected.json', sel)
mini_out = out / 'mini_out'
summarize.retain(mini, mini_out)
with (mini_out / 'summary.csv').open() as f:
    srows = {(r['model'], r['case']): r for r in csv.DictReader(f)}
assert srows[('Baseline', 'standard_33')]['status'] == 'Uncollected_Worker_Result'
assert srows[('Baseline', 'standard_33')]['delta_c_cap_usd_per_t'] == ''
assert srows[('Baseline', 'rss_33')]['accepted'] == 'True'
assert srows[('Baseline', 'rss_33')]['flash_boundary_one_sided_kkt'] == 'True'
assert srows[('Full-Range', 'rss_33')]['status'] == 'Uncollected_Worker_Result'
assert srows[('Full-Range', 'rss_33')]['accepted'] == 'False'
assert srows[('PAS′-SO', 'rss_33')]['accepted'] == 'False'
assert srows[('PAS′-SO', 'rss_33')]['flash_boundary_one_sided_kkt'] == 'False'
""", str(tmp_path)], cwd=ROOT, check=True)
