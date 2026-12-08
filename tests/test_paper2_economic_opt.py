"""Assembled B31B design/transfer degrees of freedom and scaled AD oracles."""

from dataclasses import replace
import json
from pathlib import Path

import casadi as ca
import numpy as np
import pytest

from mea_absorption_column.Flowsheet import DESIGN_NAMES, EconomicNLP, EconomicProblem
from mea_absorption_column.Flowsheet.economic_opt import DESIGN_BOUNDS
from mea_absorption_column.Flowsheet.stripper import TOLERANCE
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


def test_assembled_modes_and_bounds(preflight):
    transport, problem, nlp, seed = preflight
    assert counts(nlp) == (439, 439, 106, 0)
    assert seed["re_l_branch"]["absorber"]["all"]["re_l_max"] < 5.
    assert seed["re_l_branch"]["stripper"]["all"]["re_l_min"] >= 5.01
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
