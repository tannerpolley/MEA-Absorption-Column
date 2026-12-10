"""Check exact native action order and CasADi film point blocks."""
from types import SimpleNamespace

import casadi as ca
import numpy as np
import pytest

from mea_absorption_column.Thermodynamics.casadi_reactive import (
    ActionCallback, ActionUnavailable, build_loading_path_function,
)
from mea_absorption_column.Thermodynamics.film_phase import FilmPhase
from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, bulk_vapor_phase, engine_liquid
from mea_absorption_column.Transport.Reactive_Film import equilibrium_manifold_conductance_integral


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


def test_neutral_factor_value_and_jacobian_dispatch(liquid, film_points, monkeypatch):
    phase = FilmPhase(liquid)
    callback = phase.thermodynamic_factors
    point = film_points[:, 0]
    u = ca.MX.sym("neutral_factor_inputs", point.size)
    jac = ca.Function("neutral_factor_jac", [u], [ca.jacobian(callback(u), u)])
    scalar, batch = phase.model.pressure_actions, phase.model.pressure_first_actions
    scalar_calls, batch_calls = [], []

    def counted_scalar(_model, *args, directions, **kwargs):
        scalar_calls.append(len(directions))
        return scalar(*args, directions=directions, **kwargs)

    def counted_batch(_model, *args, directions, **kwargs):
        batch_calls.append(len(directions))
        return batch(*args, directions=directions, **kwargs)

    model_type = type(phase.model)
    monkeypatch.setattr(model_type, "pressure_actions", counted_scalar)
    monkeypatch.setattr(model_type, "pressure_first_actions", counted_batch)
    value, derivative = callback(point), jac(point)
    assert batch_calls == [2, 9]
    assert scalar_calls == [2] * 18
    assert phase._states.cache_info().misses == 1

    water, cation = phase.water + 2, phase.meah + 2
    order = (8, water, 1, 0, 8, cation)
    reordered = callback.phase.first_actions(point, (), order)
    np.testing.assert_array_equal(reordered, np.asarray(derivative)[:, order])
    np.testing.assert_array_equal(reordered[:, [1, 5]], 0.)
    assert batch_calls == [2, 9, 4]

    monkeypatch.delattr(model_type, "pressure_first_actions")
    fallback = FilmPhase(liquid).thermodynamic_factors
    fallback_jac = ca.Function("neutral_factor_fallback_jac", [u], [ca.jacobian(fallback(u), u)])
    scalar_calls.clear()
    np.testing.assert_array_equal(value, fallback(point))
    np.testing.assert_array_equal(derivative, fallback_jac(point))
    assert scalar_calls == [1] * 11 + [2] * 18


def test_neutral_factor_refuses_consumed_addition(liquid, film_points, monkeypatch):
    phase = FilmPhase(liquid)
    point = film_points[:, 0]
    native = phase.model.pressure_first_actions
    consumer = phase.neutrals[0]

    def refuse(_model, *args, **kwargs):
        first, second = native(*args, **kwargs)
        entries = list(first.results)
        entries[consumer] = SimpleNamespace(action=None, status=SimpleNamespace(name="InjectedRefusal"))
        return [SimpleNamespace(results=entries), second]

    monkeypatch.setattr(type(phase.model), "pressure_first_actions", refuse)
    with pytest.raises(ActionUnavailable, match=rf"log fugacity coefficient.*directions \({consumer}, None\).*InjectedRefusal") as refusal:
        phase.thermodynamic_factors.evaluate(point)
    assert refusal.value.status == "InjectedRefusal"


def test_state_only_loading_path_omits_enthalpy_from_value_and_jacobian(liquid, monkeypatch):
    point = [318.15, 109500., 2.5, 10., 79.]
    full = build_loading_path_function(liquid)
    state_only = build_loading_path_function(liquid, state_only=True)
    counts = []
    scalar, batch = liquid.actions, liquid.first_actions

    def counted_scalar(inputs, observables, directions=()):
        if liquid.enthalpy in observables:
            counts.append(len(directions))
        return scalar(inputs, observables, directions)

    def counted_batch(inputs, observables, indices):
        if liquid.enthalpy in observables:
            counts.append(len(indices))
        return batch(inputs, observables, indices)

    monkeypatch.setattr(liquid, "actions", counted_scalar)
    monkeypatch.setattr(liquid, "first_actions", counted_batch)
    u, loading = ca.MX.sym("bulk_inputs", 5), ca.MX.sym("loading")
    for loading_value in (0., .2):
        values, tangent = full(point, loading_value)
        assert counts == [0]
        counts.clear()
        observed, observed_tangent = state_only(point, loading_value)
        x, t = state_only(u, loading)
        jac = ca.Function("isothermal_path_jac", [u, loading], [ca.jacobian(ca.vertcat(x, t), u)])
        assert np.isfinite(np.asarray(jac(point, loading_value))).all()
        assert counts == []
        np.testing.assert_array_equal(observed, values[:-1])
        np.testing.assert_array_equal(observed_tangent, tangent)


def test_manifold_reuses_bulk_state_and_preserves_loading_tangent(liquid, monkeypatch):
    point = [318.15, 109500., 2.5, 10., 79.]
    path = build_loading_path_function(liquid, state_only=True)
    u, loading = ca.MX.sym("bulk_inputs", 5), ca.MX.sym("loading")
    count = 5
    constraints = (np.ones(liquid.amount_count) * 1e-9, liquid.components["co2"],
                   liquid.film_constraints, liquid.output_index["molar-density"], count)
    dispatch = []
    state, slope = liquid._state, path._thermodynamic_callbacks[-1]

    def counted_eval(callback, label):
        native = callback.evaluate

        def call(inputs, extra=()):
            dispatch.append((label, len(extra)))
            return native(inputs, extra)

        monkeypatch.setattr(callback, "evaluate", call)

    native_first = liquid.first_actions

    def counted_first(inputs, observables, indices):
        assert observables == state.observables
        dispatch.append(("state", 1))
        return native_first(inputs, observables, indices)

    counted_eval(state, "state")
    counted_eval(slope, "slope")
    monkeypatch.setattr(liquid, "first_actions", counted_first)
    results = []
    bulk_state = liquid.state_values(u)
    for reuse in (False, True):
        integral, conductances, _, _ = equilibrium_manifold_conductance_integral(
            path, u, loading, *constraints, bulk_state=bulk_state if reuse else None)
        result = ca.vertcat(integral, *conductances, bulk_state[0])
        value = ca.Function("integrated_conductance", [u, loading], [result], {"cse": True})
        jac = ca.Function("integrated_conductance_jac", [u, loading],
                          [ca.jacobian(result, ca.vertcat(u, loading))], {"cse": True})
        dispatch.clear()
        output = value(point, .2)
        expected = count if reuse else count + 1
        assert dispatch.count(("state", 0)) == expected
        assert dispatch.count(("slope", 0)) == count
        dispatch.clear()
        derivative = jac(point, .2)
        assert dispatch.count(("state", 1)) == expected
        assert dispatch.count(("slope", 1)) == count * len(point)
        assert float(derivative[1, -1]) == 0.
        results.append((output, derivative))
    for before, after in zip(*results, strict=True):
        np.testing.assert_allclose(after, before, atol=1e-12, rtol=0.)


def test_callback_throughput_summary_rejects_nonzero_process_exit(tmp_path, monkeypatch):
    import gzip
    import json
    import sys
    import tarfile
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "analyses" / "solver_cost" / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    for name in ("summarize", "benchmark", "worker", "quick_wins",
                 "callback_throughput", "summarize_callback_throughput"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import summarize_callback_throughput as sct

    def write_json(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    src, dst = tmp_path / "src", tmp_path / "dst"
    workload = src / "17-enhancement"
    iterate = np.array([1.0, 2.0])
    sol_hash = sct.sha(sct.finite_array(iterate).tobytes())
    for side in ("A", "B"):
        for name, proc_status in (("01-" + side, 0 if side == "A" else 124), ("replay-" + side, 0)):
            folder = workload / name
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "process.json", {"status": proc_status, "end_to_end_s": 10.0, "load_average": [1.0, 1.0, 1.0]})
            (folder / "run.log").write_text("ok\n", encoding="utf-8")
            if name.startswith("replay-"):
                write_json(folder / "measurement.json", {
                    "solver": [{"iterate": sol_hash, "sha256": {"residual": "abc"}, "wall_s": 1.0,
                                "residual_dispatch": {}, "jac_g_dispatch": {}}],
                })
            else:
                np.savez_compressed(folder / "iterate.npz", initial=iterate, solution=iterate)
                (folder / "result.json.gz").write_bytes(gzip.compress(json.dumps({
                    "design": {"H_a": 8.0}, "blocks": {"absorber": [[1.0]], "stripper": [[1.0]]}
                }).encode()))
                write_json(folder / "measurement.json", {
                    "accepted": True, "status": "Solve_Succeeded", "scaled_residual_inf": 1e-12,
                    "capture_fraction": 0.9, "duties": {d: 1.0 for d in sct.DUTIES},
                    "calls": {"equilibrium_solves": 1}, "call_wall_s": {"equilibrium_solves": 1.0},
                    "solver": [{"name": "mea_flowsheet", "wall_s": 5.0}],
                })
    summary = sct.summarize(src, dst)
    assert summary["17-enhancement"]["complete_pairs"] == 0
    assert (dst / "17-enhancement" / "01-B" / "process.json").exists()
    with tarfile.open(dst / "17-enhancement" / "payloads.tar.xz", "r:xz") as tf:
        assert "01-B/iterate.npz" in tf.getnames()
    # Non-zero replay exit must fail replay acceptance while retaining any computed replay arrays.
    np.savez_compressed(workload / "replay-B" / f"{sol_hash}.npz", residual=np.zeros(2))
    write_json(workload / "replay-B" / "process.json", {"status": 124, "end_to_end_s": 300.0, "load_average": [1.0, 1.0, 1.0]})
    summary_bad_replay = sct.summarize(src, tmp_path / "dst2")
    assert summary_bad_replay["17-enhancement"]["replay"]["accepted"] is False
    assert (tmp_path / "dst2" / "17-enhancement" / "replay-B" / f"{sol_hash}.npz").exists()

