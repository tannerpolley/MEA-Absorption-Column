"""Native commercial unit balances and smooth branch derivatives (Issue #121)."""

from hashlib import sha256
import json
from pathlib import Path

import casadi as ca
import numpy as np
import pytest
from scipy.optimize import root

from mea_absorption_column.economics.mea_costing import account_bec_tpc
from mea_absorption_column.Flowsheet.closed_loop import bubble_state
from mea_absorption_column.Flowsheet.stripper import charge_defect
from mea_absorption_column.Flowsheet.units import (
    COMMERCIAL_ENERGY_SCALE, FLASH_FLOW_SCALES, blower_balance, condenser_rows, flash_rows,
    makeup_trim_rows, mixer_rows, phase_at, rich_hx_pressure, vapor_composition, vapor_fugacity_gap,
)
from mea_absorption_column.Thermodynamics.reactive_bundle import (
    BULK_VAPOR, PAS_PRIME, engine_condenser_liquid, engine_liquid, engine_pure_water_liquid,
    engine_stripper_vapor, engine_vapor,
)

P0 = (Path(__file__).resolve().parents[1] /
      "analyses/species_film/results/runs/issue120_pas_prime_absorber/inputs/P0")


def directional_check(name, point, scales, direction, rows, *, at_boundary=False):
    point, scales, direction = map(np.asarray, (point, scales, direction))
    x = ca.MX.sym("normalized_state", point.size)
    residual = ca.vertcat(*rows(x * ca.DM(scales)))
    evaluate = ca.Function("rows", [x], [residual])
    derivative = ca.Function("action", [x], [ca.jtimes(residual, x, ca.DM(direction))])
    normalized = point / scales
    ad = np.asarray(derivative(normalized)).ravel()
    h = 1e-6
    coarse, fine = [np.asarray(evaluate(normalized + step * direction)
                               - evaluate(normalized - step * direction)).ravel() / (2 * step)
                    for step in (h, h / 2)]
    roundoff = 8 * np.finfo(float).eps * np.maximum(1., abs(np.asarray(evaluate(normalized)).ravel())) / h
    error = abs(ad - fine)
    print(name, "AD-FD scaled max absolute", max(error), "relative to max direction", max(error) / max(abs(ad)))
    np.testing.assert_array_less(error, 1e-5 * np.maximum(abs(ad), abs(fine)) + abs(fine - coarse) / 3 + roundoff)
    if at_boundary:
        f0 = evaluate(normalized)
        f1, f2 = (evaluate(normalized + step * direction) for step in (h, 2 * h))
        one_sided = np.asarray((-3 * f0 + 4 * f1 - f2) / (2 * h)).ravel()
        np.testing.assert_allclose(ad, one_sided, rtol=1e-5, atol=2e-7)


@pytest.fixture(scope="module", params=[P0, PAS_PRIME], ids=["P0", "PAS-prime"])
def phases(request):
    dataset = request.param
    return (engine_liquid(dataset, dataset / "ideal-gas-thermochemistry.json"),
            engine_stripper_vapor(dataset), engine_condenser_liquid(dataset))


def test_p0_flash_bundle_matches_issue_120_adoption():
    expected = json.loads((PAS_PRIME / "provenance.json").read_text())["upstream_p0_sha256"]
    assert {name: sha256((P0 / name).read_bytes()).hexdigest() for name in expected} == expected


@pytest.mark.parametrize("temperature", [368.149, 387.])
def test_flash_branches_meet_at_incipient_vapor(phases, temperature):
    liquid, vapor, _ = phases
    rich = np.array([530., 1500., 11500.])
    y, bubble = bubble_state(liquid, vapor, temperature, rich, 150e3)
    h = float(phase_at(liquid, temperature, bubble, rich)[-1])
    scales = np.r_[100., 1., 1., 1., FLASH_FLOW_SCALES]
    initial = np.r_[temperature, y, 0., 0., rich[[0, 2]]] / scales
    trials = [("liquid", bubble * 1.12, h), ("two_phase", bubble * .88, h),
              ("liquid", bubble, h), ("two_phase", bubble, h)]
    if temperature == 368.149:
        # Rich HX outlet at the kettle ceiling and 25 K hot approach.
        top_pressure = 219.5e3
        hx_pressure = float(rich_hx_pressure(bubble, 110e3, top_pressure, 1050., 12.))
        trials.append(("liquid", top_pressure, float(phase_at(liquid, temperature, hx_pressure, rich)[-1])))
    for branch, p, inlet_h in trials:
        def equations(state, pressure=p, h_in=inlet_h):
            raw, _, _ = flash_rows(liquid, vapor, pressure, ca.DM(rich), h_in, *ca.vertsplit(state[:4]),
                                   state[4:], branch=branch)
            return raw[0] / ca.DM(FLASH_FLOW_SCALES), raw[1], raw[2] / COMMERCIAL_ENERGY_SCALE, raw[3]

        solution = root(lambda z: np.asarray(ca.vertcat(*equations(ca.DM(z * scales)))).ravel(), initial, tol=1e-10)
        np.testing.assert_allclose(solution.fun, 0., atol=1e-9)
        t, y_flash, beta, gap, lc, lw = point = solution.x * scales
        l = np.r_[lc, rich[1], lw]
        b = beta * sum(rich[[0, 2]])
        assert charge_defect(liquid, t, p, l) <= 1e-7
        _, stability_pressure = bubble_state(liquid, vapor, t, l, p)
        if branch == "liquid":
            assert beta == pytest.approx(0., abs=1e-12)
            assert stability_pressure <= p + .02
            assert gap > 0. if p != bubble else abs(gap) < 1e-9
        else:
            assert abs(gap) < 1e-9
            assert stability_pressure == pytest.approx(p, abs=.02)
            assert beta > 0. if p != bubble else abs(beta) < 1e-12
        v = b * np.array([y_flash, 1. - y_flash])
        np.testing.assert_allclose(l + np.r_[v[0], 0., v[1]], rich, rtol=1e-9)
        h_out = float(phase_at(liquid, t, p, l)[-1] + b * phase_at(vapor, t, p, [y_flash, 1. - y_flash])[-1])
        assert h_out == pytest.approx(inlet_h, abs=1.)
        if p == bubble:
            np.testing.assert_allclose(point, initial * scales, rtol=0., atol=1e-8)
        directional_check(f"{branch} flash {temperature:g} K at {p:g} Pa", [*point, p, inlet_h],
                          [*scales, 2e5, 1e8], [.03, .18, .003, .05, .05, .07, .03, .1],
                          lambda x: equations(x[:6], x[6], x[7]), at_boundary=p == bubble)


def test_pressure_routing_and_unit_jacobians(phases):
    liquid, vapor, condensate = phases
    rich = np.array([530., 1500., 11500.])
    y, p = bubble_state(liquid, vapor, 375., rich, 150e3)
    assert abs(float(rich_hx_pressure(p, 110e3, 145e3, 1050., 12.))
               - max(p + 50e3, 145e3 + 1050. * 9.80665 * 12. + 55e3)) <= 100.
    directional_check("rich pressure and bubble", [y, p, 375., *rich, 110e3, 145e3, 1050., 12.],
                      [1., 2e5, 100., 1e3, 3e3, 1e4, 2e5, 2e5, 1e3, 20.], np.arange(1., 11.) / 40.,
                      lambda z: (vapor_fugacity_gap(liquid, vapor, z[2], z[1], z[3:6], vapor_composition(z[0])),
                                 rich_hx_pressure(z[1], *ca.vertsplit(z[6:])) / 2e5))
    directional_check("reflux mixer", [145e3, 370., 372., 530., 11500., 530.1, 11600., 1500., .1, 100.],
                      [2e5, 100., 100., 1e3, 1e4, 1e3, 1e4, 3e3, 1e3, 1e3], np.arange(1., 11.) / 100.,
                      lambda z: (mixer_rows(liquid, condensate, z[0], z[3:5], z[1], z[5:7], z[2], z[7], z[8:])[0]
                                 / ca.DM(FLASH_FLOW_SCALES),
                                 mixer_rows(liquid, condensate, z[0], z[3:5], z[1], z[5:7], z[2], z[7], z[8:])[1] / 1e8))

    def condenser(z):
        rows = condenser_rows(vapor, condensate, ca.vertcat(0., 0., z[:2], 0., z[2:4]),
                              z[4:6], z[6:8], z[8], extra_vapor=z[9:11], extra_enthalpy=z[11])
        return tuple(row / scale for row, scale in zip(rows, (1e3, 2e5, 1e8), strict=True))

    directional_check("condenser with flash vapor", [300., 400., 378., 145e3, 340., 15., .3, 410., -30e6, 40., 25., 2e6],
                      [1e3, 1e3, 100., 2e5, 1e3, 1e3, 1e3, 1e3, 1e8, 1e3, 1e3, 1e8],
                      np.arange(1., 13.) / 100., condenser)


def test_blower_bound_and_mixed_trim_jacobians():
    caloric = P0 / "ideal-gas-thermochemistry.json"
    liquid, water, vapor = engine_liquid(P0, caloric), engine_pure_water_liquid(P0), engine_vapor(BULK_VAPOR, caloric)
    gas = ca.DM(9279.1 * np.array([.04226, .05480, .77864, .12430]))
    pressure = ca.MX.sym("absorber_bottom_pressure")
    _, shaft, _, discharge = blower_balance(vapor, gas, pressure, 318.)
    bec, _ = account_bec_tpc("1.3", shaft / .95 / 745.70)
    blower_account = ca.Function("blower_account_driver", [pressure], [bec, ca.gradient(bec, pressure)])
    assert all(np.isfinite(float(value)) and float(value) > 0. for value in blower_account(105e3))
    assert float(ca.Function("minimum_discharge", [pressure], [discharge])(105e3)) == 110e3
    directional_check("blower", [109e3, 320.], [2e5, 100.], [.2, .3],
                      lambda z: (blower_balance(vapor, gas, z[0], z[1])[0] / 1e8,))
    directional_check("mixed trim", [330., 1500., 11900., 313.15, 105e3, 11700., -60e6, 200., -12e6, 333.],
                      [1e3, 3e3, 1e4, 100., 2e5, 1e4, 1e8, 1e3, 1e8, 100.],
                      np.arange(1., 11.) / 100.,
                      lambda z: tuple(row / scale for row, scale in zip(
                          makeup_trim_rows(liquid, water, z[:3], *ca.vertsplit(z[3:9]), mixed_temperature=z[9]),
                          [1e4, 1e8, 1e8], strict=True)))
