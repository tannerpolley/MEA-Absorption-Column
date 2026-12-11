import json
import math
from dataclasses import fields, replace
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path

import casadi as ca
import numpy as np
import pytest

from mea_absorption_column.economics import (
    ACCOUNTS,
    CaptureIslandBoundary,
    CompressionObservables,
    CostObservables,
    EconomicBasis,
    IdaesReplayInputs,
    IntercoolerObservables,
    PretreatmentObservables,
    account_bec_tpc,
    capture_island_cost,
    equipment_sizing,
    idaes_replay_totals,
    smooth_lmtd,
)
from mea_absorption_column.economics.mea_costing import FIXED_HX_U

_GEOMETRY = (20.0, 12.0, 12.0, 4.0)
_OBSERVABLES = CostObservables(
    dry_co2_mol_s=352.9, flue_gas_m3_s=230.0,
    rich_solvent_m3_s=0.174, lean_solvent_m3_s=0.158,
    rich_density_kg_m3=1100.0, lean_density_kg_m3=1040.0, lean_mea_kg_s=45.56,
    absorber_bottom_pa=110_000.0, absorber_top_pa=105_000.0, reboiler_pa=183_700.0,
    reboiler_duty_w=56e6, cross_hx_duty_w=32e6, condenser_duty_w=-19e6, trim_duty_w=-8e6,
    reboiler_k=390.0, rich_hot_k=380.0, rich_absorber_k=325.0, lean_cold_k=336.0,
    overhead_vapor_k=367.0, condenser_k=313.15, trim_inlet_k=335.0, lean_inlet_k=313.15,
    rich_hx_pa=410_000.0,
)


@pytest.fixture(scope="module")
def reference():
    path = Path(__file__).with_name("fixtures") / "idaes_b31b_cost_replay.json"
    return json.loads(path.read_text())


def replay_errors(actual, expected, zero_scale=1.0):
    if not isinstance(expected, dict):
        # Compare a zero reference on the absolute scale of one reported unit.
        return [abs(float(actual) - expected) / (abs(expected) if expected else zero_scale)]
    assert actual.keys() == expected.keys()
    return [err for k, value in expected.items() for err in replay_errors(actual[k], value, zero_scale)]


def test_idaes_b31b_replay(reference):
    inputs = IdaesReplayInputs(**reference["inputs"])
    result = idaes_replay_totals(inputs)
    expected = reference["expected"]
    errors = replay_errors({key: result[key] for key in expected}, expected)
    print(f"Maximum IDAES replay error ({len(errors)} comparisons): {max(errors):.12g}")
    for label, ledger, oracle in (("capture", result, expected), ("no capture", result["no_capture"], expected["no_capture"])):
        water = "variable_resources_full_load_usd_per_year"
        error, = replay_errors(ledger[water]["water"], oracle[water]["water"])
        print(f"IDAES {label} raw-water cost relative error: {error:.12g}")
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
    assert inputs.sizes["17.3"] == pytest.approx(inputs.mea_kg_t_co2 * inputs.capture_kg_h / 1000)
    # Upstream substitutes the numeric acfm-times-train-count value for US gpm.
    assert inputs.sizes["61.1"] == pytest.approx(inputs.trains * inputs.sizes["60.1"])
    for account in [*(f"{i}.1" for i in range(22, 32)), "33.1"]:
        assert inputs.sizes[account] == pytest.approx(result["process"]["aux_load_ccs_kw"], rel=1e-4)


def test_complete_replay_preserves_historical_implementation(reference):
    def encode(value):
        if isinstance(value, dict):
            entries = {key: encode(item) for key, item in value.items()}
            return sum(count for count, _ in entries.values()), {k: v for k, (_, v) in entries.items()}
        return 1, value.hex() if isinstance(value, float) else value

    inputs = IdaesReplayInputs(**reference["inputs"])
    variants = (
        (idaes_replay_totals(inputs), 218, "cf05400c03eeb1ccd8af056752baaea6e691cebeb43c81ae368483ddc3ebcbc8"),
        (idaes_replay_totals(inputs, boundary=CaptureIslandBoundary(True, False, idaes_replay_mode=True)),
         215, "85a9633964d7891625f500e5843353c01e0ede6fa860bac028390cced675fe98"),
    )
    for result, leaves, digest in variants:
        count, exact = encode(result)
        assert count == leaves
        payload = json.dumps(exact, sort_keys=True, separators=(",", ":")).encode()
        assert sha256(payload).hexdigest() == digest


def test_default_commercial_hx_and_makeup_basis():
    ledger = capture_island_cost(_OBSERVABLES, *_GEOMETRY)
    assert FIXED_HX_U == {"cross_hx": 1000., "reboiler": 1050., "condenser": 375., "trim_cooler": 850.}
    assert ledger["cost_per_t"]["mea"] == pytest.approx(EconomicBasis().mea_usd_kg * 1.5)


def test_absorber_intercooler_sizing_and_utilities():
    ic = IntercoolerObservables(313.15, 302.15, -500_000., .01)
    base_sizes, base_power, base_cw = equipment_sizing(_OBSERVABLES, *_GEOMETRY)
    sizes, power, cw = equipment_sizing(replace(_OBSERVABLES, intercoolers=(ic,)), *_GEOMETRY)
    assert len(set(sizes) - set(base_sizes)) == 2
    assert set(power) - set(base_power) == {"intercooler_pump_1"}
    assert sizes["4.3.1"] == pytest.approx(500_000 / (850 * 13))
    assert sizes["5.3.1"] == pytest.approx(1.1 * .01 * 60 / .003785411784)
    assert power["intercooler_pump_1"] == pytest.approx(4 * .01 * 55_000 / .75 / .95)
    assert cw - base_cw == 4 * 500_000
    reference = capture_island_cost(replace(_OBSERVABLES, intercoolers=(ic,)), *_GEOMETRY)
    for key, changed, ratio in (("4.3.1", replace(ic, duty_w=2*ic.duty_w), 2.),
                                ("5.3.1", replace(ic, draw_m3_s=2*ic.draw_m3_s), 2**.6)):
        doubled = capture_island_cost(replace(_OBSERVABLES, intercoolers=(changed,)), *_GEOMETRY)
        assert doubled["bec_usd"][key] == pytest.approx(ratio * reference["bec_usd"][key])

    controls = ca.MX.sym("controls", 2)
    trial = replace(ic, return_k=controls[0], draw_m3_s=controls[1] * .16)
    costs = capture_island_cost(replace(_OBSERVABLES, intercoolers=(trial,)), *_GEOMETRY)
    outputs = ca.vertcat(costs["c_cap_usd_per_t"], costs["sizes"]["4.3.1"], costs["sizes"]["5.3.1"])
    evaluate = ca.Function("ic_sizing", [controls], [outputs, ca.jacobian(outputs, controls)])
    for draw in (1e-5, 1.):
        values, derivatives = evaluate([302.15, draw])
        assert np.all(np.asarray(values) > 0.)
        assert np.isfinite(np.asarray(derivatives)).all()

    # Infeasible heating / nonpositive-draw trials must stay strictly positive with finite derivatives
    # and never credit negative exchanger area, equipment cost, or cooling-water demand.
    trial_vars = ca.MX.sym("ic_trial", 2)
    heating_ic = IntercoolerObservables(328.15, 393.149, trial_vars[0], trial_vars[1])
    base_cost = capture_island_cost(_OBSERVABLES, *_GEOMETRY)
    heating_cost = capture_island_cost(replace(_OBSERVABLES, intercoolers=(heating_ic,)), *_GEOMETRY)
    check = ca.vertcat(
        heating_cost["sizes"]["4.3.1"],
        heating_cost["sizes"]["5.3.1"],
        heating_cost["bec_usd"]["4.3.1"],
        heating_cost["bec_usd"]["5.3.1"],
        heating_cost["cooling_water_load_w"] - base_cost["cooling_water_load_w"],
        heating_cost["c_cap_usd_per_t"] - base_cost["c_cap_usd_per_t"],
    )
    eval_heating = ca.Function("ic_heating_guard", [trial_vars], [check, ca.jacobian(check, trial_vars)])
    for duty_w, draw_m3_s in ((+1.25e8, 0.16), (0.0, 0.0), (+5e7, -0.05)):
        vals, jac = map(np.asarray, eval_heating([duty_w, draw_m3_s]))
        assert np.all(np.isfinite(vals)) and np.all(np.isfinite(jac))
        assert np.all(vals[:4] > 0.)
        assert np.all(vals[4:] >= 0.)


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
    for x in (1e-8, 1e-5, 0.000499, 0.000501, 0.000999, 0.001, 0.001001, 0.01):
        ratios.extend([(1 + x) / (1 - x), (1 - x) / (1 + x)])
    errors = []
    for ratio in ratios:
        low, high = 1.0, float(max(ratio, 1 / ratio))
        for left, right in ((low, high), (high, low)):
            with localcontext() as ctx:
                ctx.prec = 80
                aa, bb = Decimal(left), Decimal(right)
                expected = aa if aa == bb else (aa - bb) / (1 + (aa - bb) / bb).ln()
            value, gradient, hessian = evaluate([left, right])
            errors.append(abs(float(value) / float(expected) - 1))
            assert float(value) == float(evaluate([right, left])[0])
            assert np.isfinite(np.asarray(gradient)).all()
            assert np.isfinite(np.asarray(hessian)).all()
    value, gradient, hessian = evaluate([20.0, 20.0])
    assert float(value) == 20.0
    np.testing.assert_array_equal(np.asarray(gradient).ravel(), [0.5, 0.5])
    np.testing.assert_allclose(hessian, np.array([[-1, 1], [1, -1]]) / 120, rtol=1e-14)
    for left, right in ((-10, 4), (4, -10), (0, 0.5), (0.5, 0), (0.999999, 1.000001)):
        value, gradient, hessian = evaluate([left, right])
        assert float(value) > 0
        assert np.isfinite(np.asarray(gradient)).all()
        assert np.isfinite(np.asarray(hessian)).all()
    print(f"Maximum LMTD relative error ({symbol.__name__}): {max(errors):.12g}")
    assert max(errors) < 1e-10


@pytest.mark.parametrize("include_osbl", [False, True], ids=["capture_island", "with_wash_and_compression"])
def test_cost_gradient_matches_centered_fd(include_osbl):
    names = [field.name for field in fields(CostObservables)
             if isinstance(getattr(_OBSERVABLES, field.name), (int, float))]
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
    input_scale = np.abs(point)
    cost_scale = 50  # Issue #121 Revision 1 §4 economic objective scale.
    ad *= input_scale / cost_scale
    step = 1e-6
    fd, tolerances = [], []
    for i, scale in enumerate(input_scale):
        delta = np.zeros_like(point)
        delta[i] = scale * step
        coarse = float(function(point + delta) - function(point - delta)) / (2 * step * cost_scale)
        plus = float(function(point + delta / 2)) / cost_scale
        minus = float(function(point - delta / 2)) / cost_scale
        fine = (plus - minus) / step
        roundoff = 8 * (np.finfo(float).eps / 2) * max(1, abs(plus), abs(minus)) / step
        fd.append(fine)
        tolerances.append(1e-5 * max(abs(ad[i]), abs(fine)) + abs(fine - coarse) / 3 + roundoff)
    errors = np.abs(ad - fd)
    fraction = errors / tolerances
    print(f"Maximum normalized AD/FD absolute error (OSBL={include_osbl}): {errors.max():.12g}, "
          f"maximum fraction of tolerance: {fraction.max():.12g}")
    if include_osbl:
        names.extend(field.name for field in fields(PretreatmentObservables))
    assert np.max(fraction) <= 1, dict(zip([*names, "H_a", "D_a", "H_s", "D_s"], fraction, strict=True))


def test_blower_account_at_commercial_lower_bound():
    bottom = ca.MX.sym("absorber_bottom_pa")
    observables = replace(_OBSERVABLES, absorber_bottom_pa=bottom, absorber_top_pa=105_000)
    sizes, _, _ = equipment_sizing(observables, *_GEOMETRY)
    bec, tpc = account_bec_tpc("1.3", sizes["1.3"])
    evaluate = ca.Function("blower_cost", [bottom], [bec, tpc, ca.jacobian(bec, bottom), ca.jacobian(tpc, bottom)])
    bec_value, tpc_value, bec_derivative, tpc_derivative = map(float, evaluate(105_000))
    print(f"Blower endpoint BEC {bec_value:.12g} USD, BEC derivative {bec_derivative:.12g} USD/Pa, "
          f"TPC {tpc_value:.12g} USD, TPC derivative {tpc_derivative:.12g} USD/Pa")
    for value in (bec_value, tpc_value, bec_derivative, tpc_derivative):
        assert math.isfinite(value) and value > 0
    expected_hp = 230 * 5_000 / (0.75 * 0.95 * 745.70)
    assert bec_value == pytest.approx(4856058 * (603.1 / 708) * (expected_hp / 2984.023)**0.6)
    assert bec_derivative == pytest.approx(0.6 * bec_value / 5_000)


def test_cost_components_and_scaling():
    basis = EconomicBasis()
    assert basis.raw_water_usd_m3 == 0.00190 / 0.003785411784
    assert basis.operators_per_shift == 6.3
    for cf in (0.50, 0.85, 1.0):
        result = capture_island_cost(_OBSERVABLES, *_GEOMETRY, basis=replace(basis, capacity_factor=cf))
        assert abs(float(sum(result["cost_per_t"].values()) - result["c_cap_usd_per_t"])) < 1e-12
        assert float(result["cost_per_t"]["mea"]) == pytest.approx(basis.mea_usd_kg * basis.mea_kg_t_co2)
        annual = result["annual_cost_usd"]
        tpc = result["tpc_total_usd"]
        materials = 0.6 * 0.019 * tpc
        labor = 1.25 * (6.3 * 38.5 * 1.30 * 8760 + 0.4 * 0.019 * tpc)
        utilities = sum(annual[k] for k in ("steam", "electricity", "cooling_water", "mea")) / cf
        chemical_inventory = annual["mea"] / cf + result["raw_water_m3_s"] * (
            60 / 0.003785411784 / 4773 * 10.2 * 550 / 24 * 8760)
        assert annual["fixed_om"] == pytest.approx(labor + 0.02 * tpc)
        assert annual["maintenance_materials"] == pytest.approx(cf * materials)
        assert result["toc_usd"] == pytest.approx(
            1.207 * tpc + labor / 2 + materials / 12 + utilities / 12 + chemical_inventory / 6)
        assert annual["capital"] == pytest.approx(0.0707 * 1.093 * result["toc_usd"])
    fill = 5 * 3600 * 4 * 45.56 * 2.09
    assert result["initial_mea_fill_usd"] == pytest.approx(fill)
    assert result["tpc_total_usd"] == pytest.approx(result["removal_system_tpc_usd"] + fill)
    assert ACCOUNTS["61.1"].reference_size == 42332
    base = result
    for rate in (0.5, 1.5, 3.0):
        loss = replace(basis, mea_kg_t_co2=rate)
        result = capture_island_cost(_OBSERVABLES, *_GEOMETRY, basis=loss)
        assert result["sizes"]["61.1"] == pytest.approx(4 * 0.158 * 60 / 0.003785411784)
        plant_capture_t_h = 4 * 352.9 * 0.04401 * 3.6
        assert result["sizes"]["17.3"] == pytest.approx(rate * plant_capture_t_h)
        assert result["annual_cost_usd"]["mea"] == pytest.approx(2.09 * rate * plant_capture_t_h * 7446)
        reclaimer_delta = result["tpc_usd"]["17.3"] - base["tpc_usd"]["17.3"]
        assert result["removal_system_equipment_tpc_usd"] == pytest.approx(
            base["removal_system_equipment_tpc_usd"] + 4 * reclaimer_delta)
    for key, account in ACCOUNTS.items():
        low = account_bec_tpc(key, 0.8 * account.reference_size)
        high = account_bec_tpc(key, 1.2 * account.reference_size)
        for y_low, y_high in zip(low, high, strict=True):
            assert math.log(y_high / y_low) / math.log(1.5) == pytest.approx(account.exponent, abs=1e-12)


def test_physical_wash_compression_and_cooling_boundaries():
    base = capture_island_cost(_OBSERVABLES, *_GEOMETRY)
    assert base["auxiliary_power_w"]["rich_pump"] == pytest.approx(
        4 * 0.174 * (410_000 - 110_000) / (0.75 * 0.95))
    _, fallback_power, _ = equipment_sizing(replace(_OBSERVABLES, rich_hx_pa=None), *_GEOMETRY)
    assert fallback_power["rich_pump"] == pytest.approx(
        4 * 0.174 * (183_700 - 110_000 + 1100 * 9.80665 * 12 + 105_000) / (0.75 * 0.95))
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
    assert extra["tpc_total_usd"] == pytest.approx(
        extra["removal_5_1_tpc_usd"] + sum(extra["compression_tpc_usd"].values()))
    for result, q_cw in ((base, 4 * (19e6 + 8e6)), (extra, 4 * (19e6 + 8e6 + 40e6) + compression_cooling)):
        circulation = q_cw / (996.38 * 4181.47 * 11)
        withdrawal = circulation * (0.016 + 0.00001 + 0.016 / 3)
        gpm = 60 / 0.003785411784
        power = result["auxiliary_power_w"]
        assert result["raw_water_m3_s"] == pytest.approx(withdrawal)
        assert power["cooling_water"] == pytest.approx(circulation * gpm * 6_950_000 / 223629.5473)
        assert result["annual_cost_usd"]["cooling_water"] == pytest.approx(
            7446 * withdrawal * (3600 * 0.00190 / 0.003785411784 + gpm * 10.2 * 550 / (4773 * 24)))
        equipment_power = sum(watts for name, watts in power.items() if name not in {"cooling_water", "compression"})
        assert result["sizes"]["22.1"] == pytest.approx(equipment_power / 1000)
        assert result["annual_cost_usd"]["electricity"] == pytest.approx(7446 * 60 * sum(power.values()) / 1e6)
    tariff = EconomicBasis(cooling_water_usd_m3=0.03)
    flat = capture_island_cost(_OBSERVABLES, *_GEOMETRY, basis=tariff)
    assert "cooling_water" not in flat["auxiliary_power_w"]
    assert flat["annual_cost_usd"]["cooling_water"] == pytest.approx(
        4 * (19e6 + 8e6) / (996.38 * 4181.47 * 11) * 3600 * 7446 * 0.03
    )


@pytest.mark.parametrize("flat_tariff", [None, .03])
def test_solved_train_sizes_and_utilities_are_aggregated_once(flat_tariff):
    from mea_absorption_column.economics.mea_costing import (
        COMPRESSION_COOLER_REFERENCE_W, COMPRESSION_TEG_REFERENCE_KG_H,
    )

    basis = EconomicBasis(cooling_water_usd_m3=flat_tariff)
    boundary = CaptureIslandBoundary(include_compression_drying=True)
    comp = CompressionObservables(6e6, 7e6, COMPRESSION_COOLER_REFERENCE_W / basis.n_trains,
                                  COMPRESSION_TEG_REFERENCE_KG_H / basis.n_trains / 3600, .1e6, .2e6)
    o = replace(_OBSERVABLES, compression=comp)
    original = capture_island_cost(_OBSERVABLES, *_GEOMETRY, basis=basis)
    coupled = capture_island_cost(o, *_GEOMETRY, basis=basis, boundary=boundary)
    n = basis.n_trains
    assert coupled["sizes"] == original["sizes"]
    assert coupled["compression_tpc_usd"]["5.4"] == pytest.approx(59.674e6 * (n * 6e6 / 745.70 / 22918.0318)**.41)
    assert coupled["compression_tpc_usd"]["5.5"] == pytest.approx(.498e6)
    assert coupled["compression_tpc_usd"]["5.12"] == pytest.approx(1.145e6)
    assert coupled["auxiliary_power_w"]["compression"] == pytest.approx(n * 6e6 / .95)
    heat = n * (comp.intercooler_reject_w + comp.aftercooler_reject_w + comp.teg_reject_w)
    assert coupled["cooling_water_load_w"] - original["cooling_water_load_w"] == pytest.approx(heat)
    hours = 8760 * basis.capacity_factor
    assert coupled["annual_cost_usd"]["steam"] - original["annual_cost_usd"]["steam"] == pytest.approx(
        hours * 3.6 * basis.steam_usd_gj * n * comp.teg_regeneration_w / 1e6)
    power_difference = coupled["auxiliary_power_w"]["compression"]
    if flat_tariff is None:
        power_difference += coupled["auxiliary_power_w"]["cooling_water"] - original["auxiliary_power_w"]["cooling_water"]
    else:
        assert "cooling_water" not in coupled["auxiliary_power_w"]
        assert coupled["annual_cost_usd"]["cooling_water"] - original["annual_cost_usd"]["cooling_water"] == pytest.approx(
            hours * 3600 * flat_tariff * heat / (996.38 * 4181.47 * 11))
    assert coupled["annual_cost_usd"]["electricity"] - original["annual_cost_usd"]["electricity"] == pytest.approx(
        hours * basis.electricity_usd_mwh * power_difference / 1e6)
