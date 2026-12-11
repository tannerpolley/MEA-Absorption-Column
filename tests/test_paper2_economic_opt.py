"""Assembled B31B design/transfer degrees of freedom and scaled AD oracles."""

import csv
from dataclasses import asdict, replace
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys

import casadi as ca
import numpy as np
import pytest

from mea_absorption_column.Flowsheet import DESIGN_NAMES, EconomicNLP, EconomicProblem
from mea_absorption_column.Flowsheet.closed_loop import ClosedLoop
from mea_absorption_column.Flowsheet.economic_opt import (
    B31B_PREFLIGHT_DESIGN, DESIGN_BOUNDS, _absorber_mesh, _temperature_ceiling_sensitivities, warm_blocks,
)
from mea_absorption_column.Flowsheet.stripper import TOLERANCE
from mea_absorption_column.Flowsheet.units import INTERCOOLER_DRAW_MIN, INTERCOOLER_RETURN_MIN, TEMPERATURE_MAX
from mea_absorption_column.Thermodynamics.reactive_bundle import PAS_PRIME

ROOT = Path(__file__).resolve().parents[1]
TRANSPORT = ROOT / ("analyses/nccc_validation/results/runs/chapter3_mea_20261128/"
                    "twelve_state/epcsaft_henry/case_3c_b0.9.json")


@pytest.fixture(scope="module")
def preflight():
    transport = json.loads(TRANSPORT.read_text())["physical_inputs"]
    problem = EconomicProblem("preflight")
    nlp = EconomicNLP(PAS_PRIME, transport, problem, wall_limit_s=120.)
    seed = nlp.solve()
    assert seed["accepted"], (seed["status"], seed["failure_signature"], seed.get("certificate_error"))
    return transport, problem, nlp, seed


def counts(nlp):
    system = nlp.system
    equality = sum(np.count_nonzero(low == high) for low, high in system.row_bounds)
    inequality = sum(np.count_nonzero(low != high) for low, high in system.row_bounds)
    variables = sum(block[1].numel() for block in system.blocks)
    return variables, equality, inequality, variables - equality


@pytest.mark.parametrize("stages", [1, 2])
def test_intercooled_mesh_preserves_each_interface_side(stages):
    old = _absorber_mesh(3, stages)
    profile = np.tile(np.arange(old.size, dtype=float), (12, 1))
    stripper = np.ones((12, 3))
    mesh = dict(beds=stages + 1, normalized_elevations=old)
    packet = dict(blocks=dict(absorber=profile, stripper=stripper), absorber_mesh=mesh)
    refined = warm_blocks(packet, (5, 3), stages)["absorber"]
    for k in np.flatnonzero(np.diff(old) == 0.):
        interface = (k + 1) // 3 * 5
        np.testing.assert_array_equal(refined[:, interface - 1:interface + 1], profile[:, k:k + 2])
    legacy = dict(blocks=dict(absorber=profile[:, :3], stripper=stripper))
    split = warm_blocks(legacy, (5, 3), stages)["absorber"]
    for interface in range(5, split.shape[1], 5):
        np.testing.assert_array_equal(split[:, interface - 1], split[:, interface])
    with pytest.raises(ValueError, match="topology disagrees"):
        warm_blocks(dict(packet, blocks=dict(absorber=profile[:, :-1], stripper=stripper)), (5, 3), stages)


def test_zero_duty_interface_preserves_adiabatic_cell_rows():
    from mea_absorption_column.BVP.Methods.Casadi_Collocation import trapezoidal_defects

    state = ca.DM(np.arange(21, dtype=float).reshape(7, 3))
    source = ca.DM(np.arange(7, dtype=float))
    scale = np.arange(1, 8, dtype=float)
    evaluated = [(state[:, i], source) for i in range(3)]
    _, adiabatic = trapezoidal_defects(evaluated, state, [0., .5, 1.], scale, 100., {})
    repeated = [evaluated[i] for i in (0, 1, 1, 2)]
    _, split = trapezoidal_defects(repeated, state[:, [0, 1, 1, 2]], [0., .5, .5, 1.], scale,
                                   100., {1: (.5, 320.)}, cooler_duties={1: 0.})
    np.testing.assert_array_equal(np.asarray(split).reshape(3, 7)[[0, 2]].ravel(), np.asarray(adiabatic).ravel())
    np.testing.assert_array_equal(np.asarray(split)[7:14], np.zeros((7, 1)))


def test_intercooled_fixed_recycle_first_law(preflight):
    transport, problem, _, seed = preflight
    spec = replace(problem, mode="fixed_design", intercooler_stages=1, f_flood_max=1., cooler_seed_depression_k=1.)
    nlp = EconomicNLP(PAS_PRIME, transport, spec, seed=seed, wall_limit_s=120.,
                      hsl_library=os.getenv("EPCSAFT_HSL_LIBRARY"))
    result = nlp.solve()
    assert result["plant_accepted"] and result["kkt_accepted"], result["failure_signature"]
    ic, = result["absorber_intercoolers"]
    assert ic["draw_fraction"] == .5
    assert ic["inlet_k"] - ic["return_k"] == pytest.approx(1., abs=1e-7)
    duty = result["observables"]["ic_1_duty_w"]
    assert duty < -1e5
    assert duty == pytest.approx(ic["enthalpy_jump_w"], abs=.01)
    assert abs(result["plant_energy_residual_w"]) < 1.
    assert abs(result["plant_energy_residual_w"] - duty) > 1.
    assert abs(result["plant_energy_residual_w"] - 2 * duty) > 1.
    assert result["plant_relative_material_error"] <= TOLERANCE
    assert result["plant_charge_defect"] <= TOLERANCE
    profile = result["blocks"]["absorber"]
    np.testing.assert_allclose(profile[[0, 1, 2, 3, 5, 6], 16], profile[[0, 1, 2, 3, 5, 6], 17], rtol=1e-10)
    assert profile[4, 17] - 1. < profile[4, 16] < profile[4, 17]
    assert len(result["hydraulic_audit"]["absorber"]["flooding_fraction"]) == 34 + 32
    for stages in (1, 2):
        free = replace(spec, mode="stage3_full_7dof", intercooler_stages=stages, f_flood_max=.8,
                       cooler_seed_depression_k=None)
        assembled = EconomicNLP(PAS_PRIME, transport, free, seed=seed)
        assert counts(assembled)[-1] == 7 + 2 * stages
        for name in ("absorber_flooding_fraction", "stripper_flooding_fraction"):
            upper = assembled.system.row_bounds[assembled.system.row_names.index(name)][1]
            np.testing.assert_array_equal(upper, np.full_like(upper, .8))
        blocks = assembled.system.blocks
        x = ca.vertcat(*(block[1] for block in blocks))
        x0 = np.concatenate([(block[2] / block[3]).ravel(order="F") for block in blocks])
        draw_slice, return_slice = (
            slice(sum(block[1].numel() for block in blocks[:i]),
                  sum(block[1].numel() for block in blocks[:i + 1]))
            for i, block in enumerate(blocks)
            if block[0] in ("ic_draw_fraction", "ic_return_k")
        )
        cols = [*range(draw_slice.start, draw_slice.stop), *range(return_slice.start, return_slice.stop)]
        duty_exprs = [assembled.observables[f"ic_{s}_duty_w"] for s in range(1, stages + 1)]
        area_exprs = [assembled.ledger["sizes"][f"4.3.{s}"] for s in range(1, stages + 1)]
        pump_exprs = [assembled.ledger["sizes"][f"5.3.{s}"] for s in range(1, stages + 1)]
        outputs = ca.vertcat(*duty_exprs, *area_exprs, *pump_exprs, assembled.ledger["cooling_water_load_w"],
                             assembled.objective, *assembled.system.rows)
        derivatives = ca.jacobian(outputs, x)[:, cols]
        evaluate = ca.Function(f"ic_bounds_{stages}", [x], [outputs, derivatives])
        for draw in (INTERCOOLER_DRAW_MIN, 1.):
            for returned in (INTERCOOLER_RETURN_MIN, TEMPERATURE_MAX):
                x0[draw_slice] = draw
                x0[return_slice] = returned / 100.
                values, jac = map(np.asarray, evaluate(x0))
                assert np.isfinite(values).all() and np.isfinite(jac).all()
                duties = values[:stages, 0]
                areas = values[stages:2 * stages, 0]
                pumps = values[2 * stages:3 * stages, 0]
                cw_load = values[3 * stages, 0]
                assert np.all(areas > 0.) and np.all(pumps > 0.) and cw_load > 0.
                for s in range(stages):
                    assert jac[s, stages + s] > 0.
                if returned == INTERCOOLER_RETURN_MIN:
                    assert np.all(duties < 0.)
                else:
                    assert np.all(duties > 0.)


def test_intercooler_worker_stamps_failures_and_guards_collection(tmp_path):
    subprocess.run([sys.executable, "-c", """
from dataclasses import asdict
from pathlib import Path
import sys

from analyses.economic_optimization.scripts.issue134_absorber_intercooling import run

scratch = Path(sys.argv[1])
spec = asdict(run.EconomicProblem('stage3_full_7dof', intercooler_stages=1))
request = dict(source=run.source_stamp(), execution_id='wrong-mode', specification=dict(spec, mode='invalid'))
request_path, result_path = scratch / 'request.json', scratch / 'result.json'
run.paper.atomic_json(request_path, request)
run.worker(request_path, result_path)
result = run.paper.read_json(result_path)
assert result['status'] == 'ValueError'
assert run.previous.collect(request, result, 0, 'failure') == result
assert run.previous.collect(request, result, 1, 'failure')['status'] == 'Uncollected_Worker_Result'
assert run.previous.collect(request, dict(result, execution_id='stale'), 0, 'failure')['status'] == 'Uncollected_Worker_Result'
""", str(tmp_path)], cwd=ROOT, check=True, capture_output=True, text=True)


def test_assembled_modes_and_bounds(preflight):
    transport, problem, nlp, seed = preflight
    assert counts(nlp) == (439, 439, 106, 0)
    assert seed["re_l_branch"]["absorber"]["all"]["re_l_max"] <= 4.99
    assert seed["re_l_branch"]["stripper"]["all"]["re_l_min"] >= 5.01
    system = nlp.system
    for bed, expected in (("absorber", (-np.inf, 4.99 / 5.)), ("stripper", (5.01 / 5., np.inf))):
        index = system.row_names.index(f"{bed}_reynolds_l")
        for bound, value in zip(system.row_bounds[index], expected, strict=True):
            np.testing.assert_array_equal(bound, np.full(17, value))
    assert not nlp.loop.absorber._inputs["smooth_high_re_pressure_drop"]
    assert nlp.loop.stripper.column._inputs["smooth_high_re_pressure_drop"]
    for mode, expected in (
        ("stage1_thermal", (442, 439, 106, 3)),
        ("stage2_fixed_geom_econ", (442, 439, 106, 3)),
        ("stage3_full_7dof", (446, 439, 106, 7)),
        ("stage3_transfer_regret", (442, 440, 106, 2)),
        ("stage4_fixed_design_film", (440, 440, 106, 0)),
    ):
        area = seed["hx_area_m2"] if mode in ("stage3_transfer_regret", "stage4_fixed_design_film") else None
        films = (dict(absorber_film="finite_rate_film", stripper_film="equilibrium_manifold")
                 if mode == "stage4_fixed_design_film" else {})
        spec = replace(problem, mode=mode, hx_area_m2=area, **films)
        assembled = EconomicNLP(PAS_PRIME, transport, spec, seed=seed)
        dimensions = counts(assembled)
        print(mode, dimensions)
        assert dimensions == expected
        for name, _, _, _, lower, upper in assembled.system.blocks:
            if name in DESIGN_NAMES:
                assert (float(lower[0]), float(upper[0])) == DESIGN_BOUNDS[DESIGN_NAMES.index(name)]
        if area is not None:
            system = assembled.system
            x = ca.vertcat(*(block[1] for block in system.blocks))
            x0 = np.concatenate([(block[2] / block[3]).ravel(order="F") for block in system.blocks])
            hot = system.row_names.index("hx_hot_specification")
            evaluate = ca.Function("transfer_rows", [x], [system.rows[-1], system.rows[hot]])
            area_row, hot_row = evaluate(x0)
            assert abs(float(area_row)) < 1e-12
            x0[2 if mode == "stage3_transfer_regret" else 0] += .01
            actual_area, actual_hot = evaluate(x0)
            assert float(actual_area) == float(area_row)
            assert float(actual_hot - hot_row) == pytest.approx(-.001, abs=1e-12)

    refined = replace(problem, mode="stage4_sensitivity", nodes=(33, 33))
    assert counts(EconomicNLP(PAS_PRIME, transport, refined, seed=seed)) == (830, 823, 202, 7)


def test_assembled_economic_derivatives(preflight):
    transport, problem, _, seed = preflight
    nlp = EconomicNLP(PAS_PRIME, transport, replace(problem, mode="stage3_full_7dof"), seed=seed)
    system = nlp.system
    x = ca.vertcat(*(block[1] for block in system.blocks))
    x0 = np.concatenate([(block[2] / block[3]).ravel(order="F") for block in system.blocks])
    outputs = ca.vertcat(nlp.objective, *system.rows)
    evaluate = ca.Function("economic_outputs", [x], [outputs])
    symbolic = ca.jacobian(outputs, x)
    linearize = ca.Function("economic_ad", [x], [symbolic], {"cse": True})
    jacobian = linearize(x0).sparse()
    coloring = symbolic.sparsity().uni_coloring()
    directions = np.zeros(coloring.shape)
    directions[tuple(coloring.get_triplet())] = 1.
    random_direction = np.random.default_rng(121).uniform(-.125, .125, size=x0.size)
    normalized_errors = np.zeros(2)
    derivative_scale = np.zeros(2)
    noisy_entries = 0
    working_precision_error = 0.
    for direction in (*directions.T, random_direction):
        ad = jacobian @ direction

        def centered(h):
            plus, minus = [np.asarray(evaluate(x0 + sign * h * direction)).ravel() for sign in (1, -1)]
            return (plus - minus) / (2. * h), np.maximum(1., np.maximum(abs(plus), abs(minus)))

        def exceeds(coarse, fine, magnitude, h):
            rounding = 8 * np.finfo(float).eps * magnitude / h
            return abs(ad - fine) > 1e-5 * np.maximum(abs(ad), abs(fine)) + abs(fine - coarse) / 3. + rounding

        original, _ = centered(1e-6)
        fine, magnitude = centered(.5e-6)
        error = abs(ad - fine)
        normalized_errors = np.maximum(normalized_errors, [error[0], max(error[1:])])
        derivative_scale = np.maximum(derivative_scale, [abs(ad[0]), max(abs(ad[1:]))])
        misses = exceeds(original, fine, magnitude, 1e-6)
        noisy_entries += np.count_nonzero(misses)
        # The native enthalpy evaluations lose digits at sub-millikelvin steps.
        # Recheck only those entries across larger centered step pairs.
        fine, magnitude = centered(2e-6) if np.any(misses) else (fine, magnitude)
        for h in (4e-6, 8e-6, 16e-6):
            if not np.any(misses):
                break
            coarse, next_magnitude = centered(h)
            misses &= exceeds(coarse, fine, magnitude, h)
            fine, magnitude = coarse, next_magnitude
        if np.any(misses):
            # The strict relative check is immaterial when a unit scaled
            # perturbation changes the row by less than the primal tolerance.
            working_precision_error = max(working_precision_error, max(abs(ad[misses] - fine[misses])))
    assert working_precision_error <= TOLERANCE, working_precision_error
    errors = normalized_errors / derivative_scale
    print(f"7-DOF {coloring.size2()} FD groups; normalized objective error {errors[0]:.16g}, "
          f"Jacobian error {errors[1]:.16g}; {noisy_entries} entries checked at larger steps; "
          f"max residual discrepancy at working precision {working_precision_error:.16g}")
    assert max(errors) <= 1e-5


@pytest.mark.parametrize(("re", "branch", "accepted"), [
    ([4., 4.9, 4.99], "low", True),
    ([4., 4.9, 4.995], "low", False),
    ([4., 4.9, 5.02], "crosses_5", False),
    ([5.01, 5.02, 5.03], "high", False),
])
def test_absorber_regime_limits_midpoints_and_kkt_certificate(re, branch, accepted):
    loop = ClosedLoop.__new__(ClosedLoop)
    loop.enforce_re_l_min = False
    loop.enforce_absorber_re_l_max = loop.enforce_stripper_re_l_min = True
    loop.flood_max = .8

    def audit(values):
        return dict(reynolds_l=np.asarray(values), flooding_fraction=np.full(5, .7),
                    velocity_l_m_s=np.full(5, .001), pressure_gradient_pa_m=np.full(5, 100.))

    audits = dict(absorber=audit([re[0], re[1], re[0], re[1], re[2]]), stripper=audit([6., 7., 7., 6.5, 7.]))
    branches, regimes, hydraulic_ok = loop._hydraulic_certificate(audits)
    # The last state is an independently evaluated midpoint.
    assert branches["absorber"] == branch
    assert hydraulic_ok is accepted

    nlp = EconomicNLP.__new__(EconomicNLP)
    nlp.problem = EconomicProblem("preflight", nodes=(3, 3))
    result = dict(
        numerical_accepted=True, plant_accepted=True, equality_jacobian_rank=3, equality_count=3,
        scaled_kkt_stationarity_inf=1e-8, scaled_kkt_complementarity_inf=1e-8, scaled_kkt_dual_sign_inf=0.,
        c_cap_usd_per_t=50., observables=dict(flash_vapor_flow_mol_s=[1., 2.], flash_beta=.01),
        reynolds_regime_accepted=regimes, hydraulic_audit=audits,
    )
    nlp._acceptance(result)
    assert result["kkt_accepted"] is result["accepted"] is accepted
    assert ("absorber_reynolds_regime" in result["failure_signature"]) is (not accepted)


def test_temperature_ceiling_keeps_common_and_kettle_only_multipliers_separate():
    kettle = dict(name="reboiler_temperature", index=0, side="upper", multiplier=1.25, bound=TEMPERATURE_MAX)
    bottom_vapor = dict(name="stripper", index=5, side="upper", multiplier=.75, bound=TEMPERATURE_MAX)
    common = _temperature_ceiling_sensitivities([kettle, bottom_vapor])
    assert common == dict(common_ceiling_usd_per_t_k=2., common_ceiling_sensitivity="tightening_both_active_bounds",
                          kettle_only_relaxation_usd_per_t_k=None,
                          kettle_only_relaxation_reason="bottom_vapor_bound_active")
    independent = _temperature_ceiling_sensitivities([dict(kettle, bound=388.15), dict(bottom_vapor, index=17)])
    assert independent == dict(common_ceiling_usd_per_t_k=None, common_ceiling_sensitivity=None,
                               kettle_only_relaxation_usd_per_t_k=-1.25, kettle_only_relaxation_reason=None)
    assert _temperature_ceiling_sensitivities([bottom_vapor])["kettle_only_relaxation_usd_per_t_k"] is None


@pytest.fixture
def campaign(monkeypatch):
    runner_dir = ROOT / "analyses/economic_optimization/scripts/paper2_b31b_cost_opt"
    monkeypatch.syspath_prepend(str(runner_dir))
    aliases = ("run", "summarize")
    previous = {name: sys.modules[name] for name in aliases if name in sys.modules}
    try:
        yield tuple(import_module(name) for name in aliases)
    finally:
        for name in aliases:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


def retained_attempt(model, case, problem, cost=50., *, branch="flashing", finished_at="2026-12-08T22:20:00+00:00"):
    result = dict(design=dict(zip(DESIGN_NAMES, problem.design, strict=True)), c_cap_usd_per_t=cost,
                  hx_area_m2=problem.hx_area_m2 or 4000., accepted=True, status="Solve_Succeeded",
                  flash_branch=branch, failure_signature=[], ledger={}, blocks={"flash_beta": [.01]},
                  reynolds_regime_accepted={"absorber": True, "stripper": True},
                  re_l_branch={"absorber": {"all": {"regime": "low"}}, "stripper": {"all": {"regime": "high"}}})
    record = dict(case_id=f"{model}_{case}", model=model, case=case, state="complete",
                  attempts=[result], selected_branch=branch, specification=asdict(problem), provenance={},
                  log=f"{model}_{case}.log", finished_at=finished_at)
    if case == "preflight":
        record["geometry_selection"] = dict(
            diagnostic_case_id=f"{model}_preflight_diagnostic", diagnostic_state="complete",
            diagnostic_flood_violations=[dict(case_id=f"{model}_preflight_diagnostic", generation=1,
                                              selected_branch=branch, absorber=.155, stripper=1.16)],
        )
    return record


def write_attempt(run, output, record):
    run.atomic_json(output / "attempts" / f"{record['case_id']}.json", record)


def test_default_options_preserve_admission_of_retained_preflights(campaign):
    run, _ = campaign
    assert run._admitted_preflights((run.RETAINED / "attempts",)).keys() == run.MODELS.keys()


def test_campaign_requires_both_exact_preflights_even_with_an_explicit_seed(campaign, tmp_path):
    run, _ = campaign
    attempts = tmp_path / "attempts"
    write_attempt(run, tmp_path, retained_attempt("P0", "preflight", EconomicProblem("preflight")))
    for case in run.CAMPAIGN_CASES[1:]:
        with pytest.raises(ValueError, match="Requires an accepted PAS_prime_preflight"):
            run.plan_case("P0", case, (attempts,), explicit_seed=True)
    missing = run.run_case("P0", "stage1_thermal", tmp_path, None, tmp_path / "seed.json", 1., {})
    assert missing["failure_signature"] == ["Requires an accepted PAS_prime_preflight result"]
    pas = retained_attempt("PAS_prime", "preflight", EconomicProblem("preflight"))
    pas["attempts"][0]["design"]["d_s_m"] = 4.
    write_attempt(run, tmp_path, pas)
    with pytest.raises(ValueError, match="differs from the common fixed B31B admission design"):
        run.plan_case("P0", "stage1_thermal", (attempts,))
    pas["attempts"][0]["design"]["d_s_m"] = 6.5
    pas["attempts"][0].pop("reynolds_regime_accepted")
    write_attempt(run, tmp_path, pas)
    with pytest.raises(ValueError, match="lacks the revised Reynolds-regime certificate"):
        run.plan_case("P0", "stage1_thermal", (attempts,), explicit_seed=True)
    pas["attempts"][0]["reynolds_regime_accepted"] = {"absorber": True, "stripper": True}
    pas["geometry_selection"]["diagnostic_flood_violations"] = [dict(absorber=0., stripper=0.)]
    write_attempt(run, tmp_path, pas)
    with pytest.raises(ValueError, match="lacks a linked positive flood violation"):
        run.plan_case("P0", "stage1_thermal", (attempts,), explicit_seed=True)
    pas["geometry_selection"]["diagnostic_flood_violations"] = [dict(absorber=.155, stripper=.886)]
    write_attempt(run, tmp_path, pas)
    stage1 = run.plan_case("P0", "stage1_thermal", (attempts,), explicit_seed=True)
    assert set(stage1.admission) == {"P0", "PAS_prime"}
    assert stage1.problem.design == B31B_PREFLIGHT_DESIGN
    for case, expected in zip(run.STAGE3[1:], ((.20, 125e3, 7., 24., 14., 15., 5.5),
                                              (.30, 175e3, 18., 16., 12., 9., 4.5)), strict=True):
        assert run.plan_case("P0", case, (attempts,)).problem.design == expected
        with pytest.raises(ValueError, match="Independent Stage 3 starts require a cold seed"):
            run.plan_case("P0", case, (attempts,), explicit_seed=True)
        diagnostic = run.run_case("P0", case, tmp_path, None, tmp_path / "seed.json", 1., {}, retry_tag="probe")
        assert diagnostic["case_id"] == f"P0_{case}__retry_probe"
        assert run.read_case("P0", case, (attempts,)) is None


def test_default_case_matrix_and_all_distinct_stage3_branches(campaign, tmp_path, monkeypatch, capsys):
    run, tables = campaign
    required = (
        "preflight", "stage1_thermal", "stage2_fixed_geom_econ", "stage3", "stage3_start_low", "stage3_start_high",
        "stage3_transfer_regret", "steam_3", "steam_10", "fcf_0p10", "fcf_0p13", "mea_0p5", "mea_3p0",
        "t_reb_383p15", "t_reb_388p15", "flood_0p70", "compression_drying", "mesh_33x33", "film_33x33",
    )
    for model in ("P0", "PAS_prime"):
        monkeypatch.setattr("sys.argv", ["run.py", "--model", model, "--slice", "all", "--list"])
        assert run.main() == 0
        assert capsys.readouterr().out.splitlines() == [f"{model}_{case}" for case in required]
    assert run.SLICES["stage4_extra"] == ("fcf_0p055", "t_reb_391p15", "wash_and_pretreatment")
    assert run.plan_case("P0", "preflight_diagnostic", ()).problem.design == (.22, 150e3, 10., 20., 12.25, 12., 4.)

    base = EconomicProblem("stage3_full_7dof")
    for case in required[3:6]:
        record = retained_attempt("P0", case, base)
        if case == "stage3":
            second = dict(record["attempts"][0], flash_branch="subcooled", c_cap_usd_per_t=50.2,
                          design={**record["attempts"][0]["design"], "d_s_m": 7.}, blocks={"flash_beta": [0.]})
            record["attempts"].append(second)
        write_attempt(run, tmp_path, record)
    tables.summarize(tmp_path)
    basin = run.read_json(tmp_path / "provenance.json")["basins"]["P0"]
    assert basin["starts_accepted"] == 3
    assert basin["basin_agreement"] is False
    assert basin["incumbent"]["selected_branch"] == "flashing"
    assert [(point["flash_branch"], len(point["attempts"])) for point in basin["stationary_points"]] == [
        ("flashing", 3), ("subcooled", 1),
    ]
    # Moving a distinct accepted point into an earlier canonical generation must preserve it in the basin summary.
    old_low = retained_attempt("P0", "stage3_start_low", base, cost=65.35)
    old_low["attempts"][0]["design"]["h_s_m"] = 4.
    new_low = retained_attempt("P0", "stage3_start_low", base, cost=50.0, finished_at="2026-12-08T23:00:00+00:00")
    new_low["previous_runs"] = [old_low]
    write_attempt(run, tmp_path, new_low)
    tables.summarize(tmp_path)
    preserved = run.read_json(tmp_path / "provenance.json")["basins"]["P0"]
    assert preserved["starts_completed"] == preserved["starts_accepted"] == 3
    assert preserved["basin_agreement"] is False
    by_cost = {round(point["c_cap_usd_per_t"], 2): point for point in preserved["stationary_points"]}
    assert 65.35 in by_cost
    assert [ref["generation"] for ref in by_cost[65.35]["attempts"]] == [1]
    assert sorted((ref["case_id"], ref["generation"]) for ref in by_cost[50.0]["attempts"]) == [
        ("P0_stage3", 1), ("P0_stage3_start_high", 1), ("P0_stage3_start_low", 2),
    ]
    # A failed planning rerun without specification must not break basin reporting or incumbent lookup,
    # and Stage 4 must compare against the winning earlier generation rather than a worse newer generation.
    for model in ("P0", "PAS_prime"):
        write_attempt(run, tmp_path, retained_attempt(model, "preflight", EconomicProblem("preflight")))
    failed_low = dict(case_id="P0_stage3_start_low", model="P0", case="stage3_start_low", state="failed",
                      selected_branch=None, attempts=[], retry_tag=None, provenance={}, log="P0_stage3_start_low.log",
                      previous_runs=[old_low, {k: v for k, v in new_low.items() if k != "previous_runs"}])
    write_attempt(run, tmp_path, failed_low)
    worse_stage3 = retained_attempt("P0", "stage3", base, cost=60.0, finished_at="2026-12-08T23:30:00+00:00")
    gen1_stage3 = run.read_case("P0", "stage3", (tmp_path / "attempts",))
    worse_stage3["previous_runs"] = [{k: v for k, v in gen1_stage3.items() if k != "previous_runs"}]
    write_attempt(run, tmp_path, worse_stage3)
    planned_steam = run.plan_case("P0", "steam_3", (tmp_path / "attempts",))
    assert planned_steam.comparison_reference["generation"] == 1
    steam_rec = retained_attempt("P0", "steam_3", planned_steam.problem, cost=49.0)
    steam_rec["comparison_case_id"] = planned_steam.seed_id
    steam_rec["comparison_reference"] = planned_steam.comparison_reference
    write_attempt(run, tmp_path, steam_rec)
    tables.summarize(tmp_path)
    rechecked = run.read_json(tmp_path / "provenance.json")["basins"]["P0"]
    assert rechecked["starts_completed"] == rechecked["starts_accepted"] == 3
    with (tmp_path / "sensitivity_summary.csv").open() as handle:
        steam_row = next(csv.DictReader(handle))
    assert float(steam_row["delta_c_cap_usd_per_t"]) == -1.0
    # Unresolvable generation reference must leave delta unavailable instead of falling back to another generation.
    missing_gen = dict(steam_rec, comparison_reference=dict(steam_rec["comparison_reference"], generation=99))
    assert "delta_c_cap_usd_per_t" not in tables.difference(missing_gen, worse_stage3)


def test_transfer_regret_uses_frozen_attempts_and_checks_all_hardware(campaign, tmp_path):
    run, tables = campaign
    base = EconomicProblem("stage3_full_7dof")
    donor = replace(base, design=(*base.design[:3], 21., 15., 13., 7.))
    for model, problem in (("P0", base), ("PAS_prime", donor)):
        write_attempt(run, tmp_path, retained_attempt(model, "preflight", EconomicProblem("preflight")))
        for index, case in enumerate(run.STAGE3):
            write_attempt(run, tmp_path, retained_attempt(model, case, problem, cost=50. + index))
    planned = run.plan_case("P0", "stage3_transfer_regret", (tmp_path / "attempts",))
    transfer = retained_attempt("P0", "stage3_transfer_regret", planned.problem, cost=48.)
    transfer["transfer_reference"] = planned.transfer_reference
    frozen = transfer["transfer_reference"]
    assert frozen["donor"]["hardware"] == dict(h_a_m=21., d_a_m=15., h_s_m=13., d_s_m=7., hx_area_m2=4000.)
    for model, reference in (("P0", frozen["receiver"]), ("PAS_prime", frozen["donor"])):
        assert (reference["generation"], reference["finished_at"], reference["selected_branch"]) == (
            1, "2026-12-08T22:20:00+00:00", "flashing",
        )
        replacement = retained_attempt(model, "stage3", base, cost=47., branch="subcooled")
        replacement["previous_runs"] = [run.read_case(model, "stage3", (tmp_path / "attempts",))]
        write_attempt(run, tmp_path, replacement)

    write_attempt(run, tmp_path, transfer)
    tables.summarize(tmp_path)
    with (tmp_path / "cross_evaluation_regret.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert float(row["delta_c_cap_usd_per_t"]) == -2.
    assert row["negative_regret"] == row["donor_hardware_matches"] == "True"
    assert row["comparison_generation"] == row["source_hardware_generation"] == "1"
    assert row["comparison_branch"] == row["source_hardware_branch"] == "flashing"
    result = transfer["attempts"][0]
    for name in frozen["donor"]["hardware"]:
        sizes = result if name == "hx_area_m2" else result["design"]
        sizes[name] += .01
        wrong = tables.transfer_regret(transfer)
        assert wrong["transfer_regret_unavailable_reason"] == "donor_hardware_mismatch"
        assert "delta_c_cap_usd_per_t" not in wrong
        sizes[name] -= .01
    transfer.pop("transfer_reference")
    assert tables.transfer_regret(transfer)["transfer_regret_unavailable_reason"] == "missing_frozen_reference"
