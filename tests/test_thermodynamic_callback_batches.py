"""Check exact native action order and CasADi film point blocks."""
from types import SimpleNamespace

import casadi as ca
import numpy as np
import pytest

from mea_absorption_column.Thermodynamics.casadi_reactive import ActionCallback, ActionUnavailable
from mea_absorption_column.Thermodynamics.film_phase import FilmPhase
from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, bulk_vapor_phase, engine_liquid


@pytest.fixture(scope="module")
def liquid():
    return engine_liquid(FIT_A, FIT_A / "ideal-gas-thermochemistry.json")


@pytest.mark.parametrize("kind", ["liquid", "vapor"])
def test_bulk_first_columns_match_ordered_scalar_requests(kind, liquid, monkeypatch):
    if kind == "liquid":
        phase, inputs = liquid, (318.15, 109500., 2.5, 10., 79.)
    else:
        phase, inputs = bulk_vapor_phase(FIT_A), (316.75, 109500., 2., 1.67, 20., 2.)
    observables = (*phase.state_observables, phase.enthalpy)
    order = (len(inputs) - 1, 0, 2)
    expected = np.column_stack([phase.actions(inputs, observables, (j,)) for j in order])
    calls = []
    native = phase._q.solved_state_first_actions

    def counted(compiled, central, outputs, directions):
        calls.append(len(directions))
        return native(compiled, central, outputs, directions)

    monkeypatch.setattr(phase._q, "solved_state_first_actions", counted)
    slopes = ActionCallback("bulk_slopes", phase, observables, along=order)
    np.testing.assert_array_equal(np.asarray(slopes(ca.DM(inputs))).ravel(), expected.ravel(order="F"))
    assert calls == [len(order)]


def test_unavailable_bulk_column_reports_original_input_direction(liquid, monkeypatch):
    inputs = (318.15, 109500., 2.5, 10., 79.)
    observables = (liquid.enthalpy,)
    order = (4, 0, 2)
    native = liquid._q.solved_state_first_actions

    def one_unavailable(*args):
        batches = native(*args)
        batches[1] = SimpleNamespace(results=[SimpleNamespace(
            action=None, status=SimpleNamespace(name="OutsideDomain"), observable=liquid.enthalpy,
            diagnostic_message="unavailable temperature action",
        )])
        return batches

    monkeypatch.setattr(liquid._q, "solved_state_first_actions", one_unavailable)
    with pytest.raises(ActionUnavailable, match=r"directions \(0,\).*unavailable temperature action"):
        liquid.first_actions(inputs, observables, order)


def test_grouped_film_values_and_sparse_jacobian_match_scalar_points(liquid):
    phase = FilmPhase(liquid)
    points = np.column_stack([
        (temperature, 109500., *liquid.solve((temperature, 109500., co2, 10., 79.))[1].phase_mole_fractions(0))
        for temperature, co2 in [(318.15, 2.5), (320.15, 3.)]
    ])
    callback = phase.property_callback(points.shape[1])
    observed = callback(ca.DM(points))
    expected = np.column_stack([phase.actions(point, ()) for point in points.T])
    np.testing.assert_array_equal(np.asarray(observed), expected)

    inputs = ca.MX.sym("film_points", *points.shape)
    jacobian = ca.Function("film_test_jacobian", [inputs], [ca.jacobian(callback(inputs), inputs)])
    blocks = [ca.DM(np.column_stack([phase.actions(point, (), (j,)) for j in range(len(point))]))
              for point in points.T]
    expected = ca.diagcat(*blocks)
    actual = jacobian(points)
    assert actual.sparsity() == expected.sparsity()
    np.testing.assert_array_equal(np.asarray(actual.nonzeros()), expected.nonzeros())
    for j in (phase.water + 2, phase.meah + 2):
        assert all(np.all(np.asarray(block[:, j]) == 0.) for block in blocks)


def test_grouped_film_value_and_jacobian_failures_identify_failed_point(liquid, monkeypatch):
    phase = FilmPhase(liquid)
    points = np.column_stack([
        (temperature, 109500., *liquid.solve((temperature, 109500., co2, 10., 79.))[1].phase_mole_fractions(0))
        for temperature, co2 in [(318.15, 2.5), (320.15, 3.)]
    ])
    callback = phase.property_callback(points.shape[1])

    native_actions = phase.actions

    def fail_second_value(inputs, observables, directions=()):
        if np.isclose(inputs[0], 320.15) and not directions:
            raise ActionUnavailable(phase.name, "value", (), "OutsideDomain", "injected value refusal")
        return native_actions(inputs, observables, directions)

    monkeypatch.setattr(phase, "actions", fail_second_value)
    with pytest.raises(RuntimeError, match=r"point 1 \(T=320\.15, P=109500\.0, composition=\[.*injected value refusal"):
        callback(ca.DM(points))

    native_first = phase.first_actions

    def fail_second_pressure_derivative(inputs, observables, directions):
        if np.isclose(inputs[0], 320.15):
            raise ActionUnavailable(phase.name, "pressure", (1,), "OutsideDomain", "injected pressure refusal")
        return native_first(inputs, observables, directions)

    monkeypatch.setattr(phase, "actions", native_actions)
    monkeypatch.setattr(phase, "first_actions", fail_second_pressure_derivative)
    sym = ca.MX.sym("film_points", *points.shape)
    jacobian = ca.Function("film_fail_jacobian", [sym], [ca.jacobian(callback(sym), sym)])
    with pytest.raises(RuntimeError, match=r"point 1 \(T=320\.15, P=109500\.0, composition=\[.*directions \(1,\).*injected pressure refusal"):
        jacobian(points)
