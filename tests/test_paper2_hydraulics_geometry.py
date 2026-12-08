"""Issue #121 GPDC parity, geometry derivatives and bounded EO rows."""

from hashlib import sha256
import json
from math import pi
from pathlib import Path

import casadi as ca
import numpy as np
import pytest

from mea_absorption_column.BVP.Coupled_Column import _high_re_pressure_drop, flooding_fraction_expression
from mea_absorption_column.Flowsheet import B31B_TRAIN_COUNT, b31b_reference_inputs
from mea_absorption_column.Flowsheet.closed_loop import declared_diffusion
from mea_absorption_column.Flowsheet.stripper import Equations, PACKING, PackedColumn
from mea_absorption_column.Thermodynamics.reactive_bundle import (
    BULK_VAPOR, FIT_A, engine_liquid, engine_stripper_vapor, engine_vapor,
)
from mea_absorption_column.Transport import Pressure_Drop
from mea_absorption_column.config.column import _column_grid


def idaes_gpdc(mass_l, mass_v, density_l, density_v, viscosity, area):
    # MEAsolvent_column.py: log_flood_H, gas_velocity_fld and flood_fraction rows.
    log_x = np.log(mass_l) - np.log(mass_v) + .5 * (np.log(density_v) - np.log(density_l))
    a_p, void = PACKING[:2]
    log_velocity = .5 * (
        np.log(9.80665) + 3 * np.log(void) - np.log(a_p) + np.log(density_l) - np.log(density_v)
        - .2 * (np.log(viscosity) - np.log(.001)) - 4 * np.exp(.25 * log_x)
    )
    return mass_v / (density_v * area * np.exp(log_velocity))


def check_jacobian(name, variables, expression, point, *extra):
    args, values = zip((variables, point), *extra, strict=True)
    evaluate = ca.Function("values", list(args), [expression])
    derivative = ca.Function("derivative", list(args), [ca.jacobian(expression, variables)])
    ad = np.asarray(derivative(*values))
    step_vectors = np.diag(1e-6 * np.asarray(point))
    fd = np.column_stack([
        np.asarray((evaluate(point + dx, *values[1:]) - evaluate(point - dx, *values[1:])) / (2 * step)).ravel()
        for dx, step in zip(step_vectors, np.diag(step_vectors), strict=True)
    ])
    error = np.max(abs(ad - fd), axis=0) / np.max(abs(ad), axis=0)
    print(name, "max relative error by derivative column", [f"{e:.6e}" for e in error])
    np.testing.assert_array_less(error, 1e-5)
    return ad


def test_gpdc_parity_mass_basis_and_flooding_derivatives():
    variables = ca.MX.sym("gpdc_inputs", 6)
    mass_l, mass_v, density_l, density_v, viscosity, diameter = ca.vertsplit(variables)
    area = pi * diameter ** 2 / 4
    fraction = flooding_fraction_expression(mass_l, mass_v, density_l, density_v, viscosity, area, PACKING)
    evaluate = ca.Function("flood_fraction", [variables], [fraction])
    errors = []
    for point in (np.array([160., 274., 1040., 1.18, .002, 12.]),
                  np.array([125., 28., 1000., 1.01, .0013, 4.]),
                  np.array([3.5, 1.1, 1090., 1.25, .0038, .59])):
        state, diameter = point[:5], point[-1]
        area = pi * diameter ** 2 / 4
        expected = idaes_gpdc(*state, area)
        flooded = float(evaluate(point))
        errors.append(abs(flooded / expected - 1))
        wider = float(evaluate(np.r_[state, 2 * diameter]))
        # At fixed phase flows the GPDC capacity velocity (and X) is invariant to area.
        assert wider * 4 == pytest.approx(flooded, rel=1e-13)
        # Force distinct phase molar masses so a molar-ratio substitution visibly fails.
        apparent_mw_l, mw_v = .022, .029
        molar_ratio_input = np.r_[state[0] * mw_v / apparent_mw_l, state[1:], diameter]
        assert abs(float(evaluate(molar_ratio_input)) / expected - 1) > .01
        ad = check_jacobian("GPDC", variables, fraction, point)
        assert ad[0, -1] < 0.
    print("IDAES GPDC max relative parity error", max(errors))
    assert max(errors) < 1e-10


def test_smooth_high_re_pressure_drop_preserves_pinned_law():
    assert sha256(Path(Pressure_Drop.__file__).read_bytes()).hexdigest() == (
        "3c5e82117033a744032f7d7d64155e9175143134195fd926432f0e0e4abaa707"
    )
    re = ca.MX.sym("reynolds")
    rho_l, mu_l = 1024., .001
    args = (.06, rho_l, 1.4, mu_l, 1.8e-5, 33., re * (PACKING[0] * mu_l / rho_l), 1.2, PACKING)
    trial = _high_re_pressure_drop(*args)
    native = Pressure_Drop.pressure_drop_expression(*args)
    evaluate = ca.Function("pressure_drop", [re], [trial, native, ca.jacobian(trial, re), ca.jacobian(native, re)])
    for value in (5., 5.01, 6., 10., 25., 100.):
        dp, expected, ad, expected_ad = map(float, evaluate(value))
        assert dp == pytest.approx(expected, rel=3e-15)
        assert ad == pytest.approx(expected_ad, rel=3e-14)
    for value in (.25, 3., 4.99, 5., 5.01, 25.):
        dp, _, ad, _ = map(float, evaluate(value))
        # At fixed viscosity the gradient still varies with superficial liquid velocity.
        reference = float(evaluate(10.)[1])
        exponent = 13300. / PACKING[0]**1.5 * (PACKING[0] / 9.80665)**.5 * (PACKING[0] * mu_l / rho_l)
        expected = reference * (value / 10.)**(-.15) * np.exp(exponent * (value - 10.))
        assert dp == pytest.approx(expected, rel=3e-15)
        centered = [(float(evaluate(value + h)[0]) - float(evaluate(value - h)[0])) / (2 * h)
                    for h in (1e-6, .5e-6)]
        error = 1e-5 * max(abs(ad), abs(centered[1])) + abs(centered[1] - centered[0]) / 3
        error += 8 * np.finfo(float).eps * max(1., abs(dp)) / 1e-6
        assert abs(ad - centered[1]) <= error


@pytest.fixture(scope="module")
def reference():
    case = Path("analyses/nccc_validation/results/runs/chapter3_mea_20261128/twelve_state/epcsaft_henry/case_3c_b0.9.json")
    inputs = b31b_reference_inputs(json.loads(case.read_text())["physical_inputs"])
    assert inputs["train_count"] == B31B_TRAIN_COUNT == 4
    gas = inputs["vapor_feed_mol_s"]
    assert gas.sum() == pytest.approx(9279.1, rel=1e-15)
    np.testing.assert_allclose(gas / gas.sum(), [.04226, .05480, .77864, .12430], rtol=1e-15)
    return inputs


@pytest.mark.parametrize("binary", [False, True], ids=["absorber", "stripper"])
def test_symbolic_geometry_jacobian_matches_centered_difference(reference, binary):
    caloric = FIT_A / "ideal-gas-thermochemistry.json"
    liquid = engine_liquid(FIT_A, caloric)
    if binary:
        vapor = engine_stripper_vapor(FIT_A)
        height, diameter = 12., 4.
        inlet = np.array([630., 1400., 11000., 250., 550., 375., 385., 150e3])
        outlet_seed = (550., 10900., 330., 380.)
    else:
        vapor = engine_vapor(BULK_VAPOR, caloric, "geometry_test_vapor")
        height, diameter = 20., 12.
        inlet = np.r_[reference["liquid_feed_mol_s"], reference["vapor_feed_mol_s"],
                      reference["liquid_temperature_k"], reference["vapor_temperature_k"],
                      reference["bottom_pressure_pa"]]
        outlet_seed = (inlet[0] + .9 * inlet[3], inlet[2] + 10., .1 * inlet[3], 325.)
    area = pi * diameter ** 2 / 4
    grid = _column_grid(height, 3, 1.)
    column = PackedColumn(liquid, vapor, inlet, grid, area, PACKING,
                          declared_diffusion(reference["species_diffusivity_model"]))
    profile = column.seed(inlet, *outlet_seed)
    fixed, lifted = Equations(), Equations()
    column.add(fixed, "nodes", ca.DM(inlet), profile)
    geometry = ca.MX.sym("geometry", 2)
    varied_area = pi * geometry[1] ** 2 / 4
    nodes = column.add(lifted, "nodes", ca.DM(inlet), profile, height_m=geometry[0], area_m2=varied_area)
    point = np.array([height, diameter])
    scaled = (profile / lifted.blocks[0][3]).ravel(order="F")
    fixed_at_seed = ca.Function("fixed_rows", [fixed.blocks[0][1]], [ca.vertcat(*fixed.rows)])
    lifted_at_seed = ca.Function("lifted_rows", [geometry, lifted.blocks[0][1]], [ca.vertcat(*lifted.rows)])
    np.testing.assert_allclose(lifted_at_seed(point, scaled), fixed_at_seed(scaled), atol=1e-13, rtol=1e-13)
    extra = (lifted.blocks[0][1], scaled)
    defects = check_jacobian("column defects", geometry, lifted.rows[0], point, extra)
    diameter_decision = ca.MX.sym("diameter")
    algebraic = check_jacobian("column holdup and film", diameter_decision,
                               ca.substitute(lifted.rows[1], geometry, ca.vertcat(height, diameter_decision)),
                               point[1:], extra)
    assert np.max(abs(defects[:, 0])) > 1e-3
    assert np.max(abs(algebraic)) > 1e-3
    flow = column.observables(nodes, ca.DM(inlet), area_m2=varied_area)["flooding_fraction"]
    flooding = ca.Function("nodal_flooding", [geometry, lifted.blocks[0][1]], [flow])
    slope = ca.Function("nodal_flooding_slope", [geometry, lifted.blocks[0][1]],
                        [ca.jacobian(flow, geometry)[:, 1]])
    assert np.all(np.asarray(slope(point, scaled)) < 0.)
    np.testing.assert_allclose(flooding([height, 2 * diameter], scaled), flooding(point, scaled) / 4, rtol=1e-13)


def test_multi_dof_objective_with_scaled_two_sided_rows():
    system = Equations()
    x = system.variable("x", [2.5], 2.)
    y = system.variable("y", [1.5], 3.)
    z = system.variable("z", [6.], 4.)
    system.add(z - 2 * x, 2., lbg=1., ubg=1.)
    limits = system.add(ca.vertcat(z, y), [4., 2.], lbg=[5., -np.inf], ubg=[np.inf, 2.])
    result = system.solve(10., (x - 1) ** 2 + (y - 3) ** 2, observables={"xyz": ca.vertcat(x, y, z)})
    assert result["numerical_accepted"] and result["dof"] == 2
    np.testing.assert_allclose(result["observables"]["xyz"], [2, 2, 5], atol=1e-7)
    np.testing.assert_allclose(result["lam_g"][limits] / [4., 2.], [-1., 2.], atol=1e-6)
    np.testing.assert_allclose(result["lam_x"], 0.)
