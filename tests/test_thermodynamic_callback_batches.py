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


@pytest.fixture(scope="module")
def film_points(liquid):
    return np.column_stack([
        (temperature, 109500., *liquid.solve((temperature, 109500., co2, 10., 79.))[1].phase_mole_fractions(0))
        for temperature, co2 in [(318.15, 2.5), (320.15, 3.)]
    ])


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


@pytest.mark.parametrize("route", ["fallback", "stub", "native"])
def test_grouped_film_values_and_sparse_jacobian_match_scalar_points(liquid, film_points, monkeypatch, route):
    phase = FilmPhase(liquid)
    model = phase.model
    model_type = type(model)
    native_batch = getattr(model, "pressure_first_actions", None)
    if route == "native" and native_batch is None:
        pytest.skip("installed Engine lacks pressure_first_actions")
    monkeypatch.delattr(model_type, "pressure_first_actions", raising=False)
    points = film_points
    callback = phase.property_callback(points.shape[1])
    observed = callback(ca.DM(points))
    expected = np.column_stack([phase.actions(point, ()) for point in points.T])
    np.testing.assert_array_equal(np.asarray(observed), expected)

    inputs = ca.MX.sym("film_points", *points.shape)
    jacobian = ca.Function("film_test_jacobian", [inputs], [ca.jacobian(callback(inputs), inputs)])
    blocks = [ca.DM(np.column_stack([phase.actions(point, (), (j,)) for j in range(len(point))]))
              for point in points.T]
    scalar = model.pressure_actions
    scalar_calls, batch_calls = [], []

    def counted_scalar(_model, *args, **kwargs):
        scalar_calls.append(len(kwargs["directions"]))
        return scalar(*args, **kwargs)

    def counted_batch(_model, *args, directions, **kwargs):
        point = (args[0], args[1], *kwargs["x"])
        assert kwargs["anchor"] is phase._states(point)
        batch_calls.append(len(directions))
        if route == "native":
            return native_batch(*args, directions=directions, **kwargs)
        return [scalar(*args, directions=[direction], **kwargs) for direction in directions]

    monkeypatch.setattr(model_type, "pressure_actions", counted_scalar)
    if route != "fallback":
        monkeypatch.setattr(model_type, "pressure_first_actions", counted_batch, raising=False)
    expected = ca.diagcat(*blocks)
    actual = jacobian(points)
    assert actual.sparsity() == expected.sparsity()
    np.testing.assert_array_equal(np.asarray(actual.nonzeros()), expected.nonzeros())
    dependent = (phase.water + 2, phase.meah + 2)
    assert all(np.all(np.asarray(block)[:, dependent] == 0.) for block in blocks)
    order = [8, dependent[0], 1, 0, 8, dependent[1]]
    reordered = phase.first_actions(points[:, 0], (), order)
    np.testing.assert_array_equal(reordered, np.asarray(blocks[0])[:, order])
    if route == "fallback":
        assert scalar_calls == [1] * (2 * (points.shape[0] - 2) + 4)
        assert batch_calls == []
    else:
        assert batch_calls == [points.shape[0] - 2] * 2 + [4]
        assert scalar_calls == []


@pytest.mark.parametrize("batched", [False, True], ids=["fallback", "batch"])
def test_grouped_film_value_and_jacobian_failures_identify_failed_point(liquid, film_points, monkeypatch, batched):
    phase = FilmPhase(liquid)
    points = film_points
    callback = phase.property_callback(points.shape[1])

    native_actions = phase.actions

    def fail_second_value(inputs, observables, directions=()):
        if np.isclose(inputs[0], 320.15) and not directions:
            raise ActionUnavailable(phase.name, "value", (), "OutsideDomain", "injected value refusal")
        return native_actions(inputs, observables, directions)

    monkeypatch.setattr(phase, "actions", fail_second_value)
    with pytest.raises(RuntimeError, match=r"point 1 \(T=320\.15, P=109500\.0, composition=\[.*injected value refusal"):
        callback(ca.DM(points))

    native = phase.model.pressure_actions

    def pressure_column(_model, temperature, pressure, *, directions, **kwargs):
        (direction,) = directions
        if np.isclose(temperature, 320.15) and direction.composition[-1] == 1.:
            return SimpleNamespace(
                results=[], density_action=[],
                density_status=SimpleNamespace(name="OutsideDomain"),
                density_message="injected pressure refusal",
            )
        return native(temperature, pressure, directions=directions, **kwargs)

    def pressure_batch(model, *args, directions, **kwargs):
        return [pressure_column(model, *args, directions=[direction], **kwargs) for direction in directions]

    monkeypatch.setattr(phase, "actions", native_actions)
    model_type = type(phase.model)
    monkeypatch.setattr(model_type, "pressure_actions", pressure_column)
    if batched:
        monkeypatch.setattr(model_type, "pressure_first_actions", pressure_batch, raising=False)
    else:
        monkeypatch.delattr(model_type, "pressure_first_actions", raising=False)
    refused_column = points.shape[0] - 1
    with pytest.raises(ActionUnavailable, match=rf"molar density.*directions \({refused_column},\).*injected pressure refusal") as refusal:
        phase.first_actions(points[:, 1], (), (0, phase.water + 2, refused_column, 1))
    assert refusal.value.status == "OutsideDomain"
    sym = ca.MX.sym("film_points", *points.shape)
    jacobian = ca.Function("film_fail_jacobian", [sym], [ca.jacobian(callback(sym), sym)])
    with pytest.raises(RuntimeError, match=rf"point 1 \(T=320\.15, P=109500\.0, composition=\[.*directions \({refused_column},\).*injected pressure refusal"):
        jacobian(points)


@pytest.mark.parametrize("batched", [False, True], ids=["fallback", "native"])
def test_film_ionic_insertion_reports_native_refusal(liquid, film_points, monkeypatch, batched):
    phase = FilmPhase(liquid)
    model_type = type(phase.model)
    if batched and not hasattr(model_type, "pressure_first_actions"):
        pytest.skip("installed Engine lacks pressure_first_actions")
    if not batched:
        monkeypatch.delattr(model_type, "pressure_first_actions", raising=False)
    point = film_points[:, 0].copy()
    x = point[2:]
    # Remove hydroxide and preserve charge and the unit composition sum.
    x[phase.meah] -= x[-1]
    x[phase.water] += 2. * x[-1]
    x[-1] = 0.
    hydroxide = point.size - 1
    with pytest.raises(ActionUnavailable, match=rf"log fugacity coefficient.*directions \({hydroxide},\).*IonicInsertion") as refusal:
        phase.first_actions(point, (), (phase.water + 2, hydroxide, 1))
    assert refusal.value.status == "IonicInsertion"
