import json
import math
from dataclasses import fields, replace
from pathlib import Path

import casadi as ca
import numpy as np
import pytest

from mea_absorption_column.economics import (
    ACCOUNTS,
    CaptureIslandBoundary,
    CostObservables,
    EconomicBasis,
    IdaesReplayInputs,
    PretreatmentObservables,
    account_bec_tpc,
    capture_island_cost,
    idaes_replay_totals,
    smooth_lmtd,
)

_GEOMETRY = (20.0, 12.0, 12.0, 4.0)
_OBSERVABLES = CostObservables(
    dry_co2_mol_s=352.9, flue_gas_m3_s=230.0,
    rich_solvent_m3_s=0.174, lean_solvent_m3_s=0.158,
    rich_density_kg_m3=1100.0, lean_density_kg_m3=1040.0, lean_mea_kg_s=45.56,
    absorber_bottom_pa=105_000.0, absorber_top_pa=100_000.0, reboiler_pa=183_700.0,
    reboiler_duty_w=56e6, cross_hx_duty_w=32e6, condenser_duty_w=-19e6, trim_duty_w=-8e6,
    reboiler_k=390.0, rich_hot_k=380.0, rich_absorber_k=325.0, lean_cold_k=336.0,
    overhead_vapor_k=367.0, condenser_k=313.15, trim_inlet_k=335.0, lean_inlet_k=313.15,
)


@pytest.fixture(scope="module")
def reference():
    path = Path(__file__).with_name("fixtures") / "idaes_b31b_cost_replay.json"
    return json.loads(path.read_text())


def relative_errors(actual, expected):
    if not isinstance(expected, dict):
        return [abs(float(actual) / expected - 1)]
    assert actual.keys() == expected.keys()
    return [err for k, value in expected.items() for err in relative_errors(actual[k], value)]


def test_idaes_b31b_replay(reference):
    inputs = IdaesReplayInputs(**reference["inputs"])
    result = idaes_replay_totals(inputs)
    expected = reference["expected"]
    errors = relative_errors({key: result[key] for key in expected}, expected)
    print(f"Maximum IDAES replay relative error ({len(errors)} comparisons): {max(errors):.6g}")
    assert max(errors) <= 1e-4  # Issue #121 Gate 1, same-input historical replay.

    # Reference arithmetic in issue #121 §2.2, at the exact catalog size.
    assert round(account_bec_tpc("2.3", 7307.112086)[1], 2) == 16_583_949.83
    assert inputs.sizes["9.3"] == 4000
    assert "16.3" not in result["bec_usd"]
    assert result["compression_cooling_load_w"] == -inputs.compressor_cooling_w
    area = math.pi * inputs.absorber_diameter_m**2 / 4
    assert inputs.sizes["3.3"] == pytest.approx(area * (inputs.absorber_height_m + 6))
    assert inputs.sizes["2.3"] == pytest.approx(1.325 * inputs.sizes["3.3"])
    assert inputs.initial_mea_fill_kg == pytest.approx(746 * 0.06108 * 4 * 5 * 3600)


@pytest.mark.parametrize("wash, compression", [(True, False), (False, True), (False, False)])
def test_optional_replay_boundary(reference, wash, compression):
    inputs = IdaesReplayInputs(**reference["inputs"])
    boundary = CaptureIslandBoundary(wash, compression, idaes_replay_mode=True)
    result = idaes_replay_totals(inputs, boundary=boundary)
    assert boundary.H_w == (6 if wash else 0)
    assert set(result["compression_tpc_usd"]) == ({"5.4", "5.5", "5.12"} if compression else set())
    wash_accounts = {"1.6", "1.9", "1.13", "1.16", "6.3", "7.3", "55.1", "57.1"}
    assert set(result["tpc_usd"]) & wash_accounts == (wash_accounts if wash else set())
    assert result["sizes"]["3.3"] == pytest.approx(math.pi * 12**2 / 4 * (20 + boundary.H_w))


@pytest.mark.parametrize("symbol", [ca.SX, ca.MX])
def test_lmtd_exact_limit_and_symmetry(symbol):
    ends = symbol.sym("ends", 2)
    a, b = ends[0], ends[1]
    lmtd = smooth_lmtd(a, b)
    grad = ca.gradient(lmtd, ends)
    evaluate = ca.Function("lmtd_check", [ends], [lmtd, grad, ca.jacobian(grad, ends)])
    ratios = [*np.geomspace(0.01, 100, 301), 5.6, 1.0]
    for x in (1e-8, 1e-5, 1e-3, 1e-2):
        ratios.extend([(1 + x) / (1 - x), (1 - x) / (1 + x)])
    errors = []
    for ratio in ratios:
        # With b=1 the ratio passed to math.log has already been formed.
        expected = 1.0 if ratio == 1 else (ratio - 1) / math.log(ratio)
        value, gradient, hessian = evaluate([ratio, 1.0])
        errors.extend(relative_errors(value, expected))
        assert float(value) == float(evaluate([1.0, ratio])[0])
        assert np.isfinite(np.asarray(hessian)).all()
        if ratio == 1:
            np.testing.assert_array_equal(np.asarray(gradient).ravel(), [0.5, 0.5])
    print(f"Maximum LMTD relative error ({symbol.__name__}): {max(errors):.6g}")
    assert max(errors) < 1e-10


@pytest.mark.parametrize("include_osbl", [False, True], ids=["capture_island", "with_wash_and_compression"])
def test_cost_gradient_matches_centered_fd(include_osbl):
    names = [field.name for field in fields(CostObservables) if field.name != "pretreatment"]
    values = [getattr(_OBSERVABLES, name) for name in names]
    pretreatment = None
    if include_osbl:
        pre = PretreatmentObservables(252.0, 40e6, 2e4)
        values.extend(getattr(pre, field.name) for field in fields(PretreatmentObservables))
    point = np.array([*values, *_GEOMETRY])
    x = ca.MX.sym("x", len(point))
    if include_osbl:
        pretreatment = PretreatmentObservables(*[x[len(names) + i] for i in range(3)])
    symbolic = CostObservables(**{name: x[i] for i, name in enumerate(names)}, pretreatment=pretreatment)
    geometry = [x[len(values) + i] for i in range(4)]
    boundary = CaptureIslandBoundary(include_osbl, include_osbl)
    objective = capture_island_cost(symbolic, *geometry, boundary=boundary)["c_cap_usd_per_t"]
    function = ca.Function("cost", [x], [objective])
    ad = np.asarray(ca.Function("gradient", [x], [ca.gradient(objective, x)])(point)).ravel()
    fd = []
    for i, value in enumerate(point):
        step = np.zeros_like(point)
        step[i] = abs(value) * 1e-6
        fd.append(float(function(point + step) - function(point - step)) / (2 * step[i]))
    errors = np.abs(ad / fd - 1)
    print(f"Maximum cost derivative relative error (OSBL included={include_osbl}): {errors.max():.6g}")
    if include_osbl:
        names.extend(field.name for field in fields(PretreatmentObservables))
    assert np.max(errors) <= 1e-5, dict(zip([*names, "H_a", "D_a", "H_s", "D_s"], errors, strict=True))


def test_cost_components_and_scaling():
    basis = EconomicBasis()
    for cf in (0.50, 0.85, 1.0):
        result = capture_island_cost(_OBSERVABLES, *_GEOMETRY, basis=replace(basis, capacity_factor=cf))
        assert abs(float(sum(result["cost_per_t"].values()) - result["c_cap_usd_per_t"])) < 1e-12
        assert float(result["cost_per_t"]["mea"]) == pytest.approx(basis.mea_usd_kg * basis.mea_kg_t_co2)
    assert result["initial_mea_fill_usd"] == pytest.approx(5 * 3600 * 4 * 45.56 * 2.09)
    for key, account in ACCOUNTS.items():
        low = account_bec_tpc(key, 0.8 * account.reference_size)
        high = account_bec_tpc(key, 1.2 * account.reference_size)
        for y_low, y_high in zip(low, high, strict=True):
            assert math.log(y_high / y_low) / math.log(1.5) == pytest.approx(account.exponent, abs=1e-12)


def test_physical_wash_compression_and_cooling_boundaries():
    base = capture_island_cost(_OBSERVABLES, *_GEOMETRY)
    pretreatment = PretreatmentObservables(252.0, 40e6, 2e4)
    options = CaptureIslandBoundary(include_wash_and_pretreatment=True, include_compression_drying=True)
    extra = capture_island_cost(replace(_OBSERVABLES, pretreatment=pretreatment), *_GEOMETRY, boundary=options)
    assert float(extra["sizes"]["3.3"] / base["sizes"]["3.3"]) == pytest.approx(1.3)
    assert float(extra["sizes"]["2.3"] / base["sizes"]["2.3"]) == pytest.approx(1.3)
    capture_kg_h = 4 * 352.9 * 0.04401 * 3600
    compression_ratio = capture_kg_h / 223619.8061
    compression_power = 745.70 * 22918.0318 * compression_ratio
    compression_cooling = 4 * 16_058_955 * compression_ratio
    assert extra["auxiliary_power_w"]["compression"] == pytest.approx(compression_power)
    assert extra["cooling_water_load_w"] - base["cooling_water_load_w"] == pytest.approx(
        4 * 40e6 + compression_cooling
    )
    tariff = EconomicBasis(cooling_water_usd_m3=0.03)
    flat = capture_island_cost(_OBSERVABLES, *_GEOMETRY, basis=tariff)
    assert "cooling_water" not in flat["auxiliary_power_w"]
    assert flat["annual_cost_usd"]["cooling_water"] == pytest.approx(
        4 * (19e6 + 8e6) / (996.38 * 4181.47 * 11) * 3600 * 7446 * 0.03
    )
