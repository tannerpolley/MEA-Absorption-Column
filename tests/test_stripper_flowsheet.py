"""Native phases, transport and plant closure for Issue #120."""

import json
from pathlib import Path

import casadi as ca
import numpy as np
import pytest

from mea_absorption_column.Flowsheet.closed_loop import ClosedLoop, declared_diffusion
from mea_absorption_column.Flowsheet.stripper import Equations, Stripper
from mea_absorption_column.Flowsheet.units import (
    StripperEnvelopeRefusal, bubble_seed, condenser_rows, condenser_seed, exchanger_enthalpies,
    liquid_flow, reboiler_rows, rich_pump_work,
)
from mea_absorption_column.Properties.vapor_transport import vapor_conductivity, vapor_diffusivity, vapor_viscosity
from mea_absorption_column.Thermodynamics.reactive_bundle import (
    FIT_A, PAS_PRIME, engine_condenser_liquid, engine_liquid, engine_pure_water_liquid, engine_stripper_vapor, mixture,
)

ROOT = Path(__file__).resolve().parents[1]
CASE = (ROOT / "analyses/nccc_validation/results/runs/chapter3_mea_20261128/twelve_state"
        / "epcsaft_henry/case_3c_b0.9.json")


def test_binary_transport_recovers_dilution_limit_and_preserves_flue_gas():
    for y in ([.2, .8], [.8, .2]):
        binary = vapor_diffusivity(350., y, 150e3, None, None)
        four = vapor_diffusivity(350., [*y, 0., 0.], 150e3, None, None)
        assert binary[0] == binary[1] == binary[2]
        np.testing.assert_allclose(binary[:2], four[:2], rtol=1e-15, atol=0.)
        mu2, parts2 = vapor_viscosity(350., y, None, None)
        mu4, parts4 = vapor_viscosity(350., [*y, 0., 0.], None, None)
        assert mu2 == mu4
        assert vapor_conductivity(350., y, parts2) == vapor_conductivity(
            350., [*y, 0., 0.], parts4)
    y = [.1, .08, .72, .1]
    mu, parts = vapor_viscosity(350., y, None, None)
    assert mu.hex() == "0x1.4449fa520cdfcp-16"
    assert [v.hex() for v in vapor_diffusivity(350., y, 110000., None, None)] == [
        "0x1.53eefc9bb737ep-16", "0x1.020b48adc5d18p-15", "0x1.96a45af17bcd1p-16",
        "0x1.a19345d1d3dbap-16", "0x1.99d1f7972fa7cp-16"]
    assert vapor_conductivity(350., y, parts).hex() == "0x1.c4684eaf2c96dp-6"


@pytest.mark.parametrize("dataset", [FIT_A, PAS_PRIME])
def test_bundle_neutral_phases_and_exact_vapor_action(dataset):
    vapor = engine_stripper_vapor(dataset)
    liquid = engine_condenser_liquid(dataset)
    water = engine_pure_water_liquid(dataset)
    ids = ["carbon-dioxide", "water"]
    assert list(vapor.component_ids) == list(liquid.component_ids) == ids
    assert list(water.component_ids) == ["water"]
    ref = mixture(str(dataset), tuple(ids))
    args = [385., 150e3, .1, .9]
    state = ref.state(args[0], P=args[1], x=args[2:], phase="vapor")
    np.testing.assert_allclose(np.asarray(vapor.fugacities(args)).ravel(),
                               np.exp(state.log_fugacity_coefficient) * args[1] * args[2:], rtol=1e-10)
    symbol = ca.MX.sym("state", 4)
    func = ca.Function("fugacity", [symbol], [vapor.fugacities(symbol)])
    jac = ca.Function("fugacity_action", [symbol], [ca.jacobian(vapor.fugacities(symbol), symbol)])
    dx = np.array([1e-3, 0., 0., 0.])
    derivative = (func(np.asarray(args) + dx) - func(np.asarray(args) - dx)) / .002
    np.testing.assert_allclose(np.asarray(jac(args))[:, 0], np.asarray(derivative).ravel(), rtol=1e-5)
    assert np.isfinite(float(water([313.15, 110e3, 1.])[-1]))


def test_flash_and_heat_exchange_residuals():
    pressure, mea = 150e3, 10.
    liquid = engine_liquid(FIT_A, FIT_A / "ideal-gas-thermochemistry.json")
    vapor = engine_stripper_vapor(FIT_A)
    condensate = engine_condenser_liquid(FIT_A)
    lean = ca.DM([2.5, 79.])
    tr, composition = bubble_seed(liquid, vapor, pressure, liquid_flow(lean, mea))
    boil = ca.DM(3. * composition)
    bottom = ca.vertcat(lean + boil, boil, tr - 2., tr, pressure)
    rows = reboiler_rows(liquid, vapor, pressure, mea, bottom, lean, boil, tr, 0.)
    np.testing.assert_allclose(np.asarray(ca.vertcat(*rows[:2])).ravel() / pressure, 0., atol=1e-10)
    assert float(rows[-1]) < 0.
    feed = [1.5, 4.]
    product, reflux = condenser_seed(vapor, condensate, pressure, feed)
    top = ca.DM([0., 0., *feed, 375., 375., pressure])
    rows = condenser_rows(vapor, condensate, top, ca.DM(product), ca.DM(reflux), 0.)
    np.testing.assert_allclose(np.asarray(rows[0]), 0., atol=1e-10)
    np.testing.assert_allclose(np.asarray(rows[1]) / pressure, 0., atol=1e-10)
    assert float(rows[2]) > 0.
    with pytest.raises(StripperEnvelopeRefusal, match="fugacity"):
        bubble_seed(liquid, vapor, 210e3, liquid_flow(lean, mea))


@pytest.fixture(scope="module")
def plant():
    inputs = json.loads(CASE.read_text())["physical_inputs"]
    model = ClosedLoop(FIT_A, inputs, 150e3, absorber_nodes=5, stripper_nodes=5, wall_limit_s=90.)
    return model, model.solve(.25, wall_limit_s=90.)


def test_desorption_isobaric_and_plant_conservation(plant):
    model, result = plant
    assert result["numerical_accepted"] and result["battery_accepted"] and result["plant_accepted"]
    blocks = result["blocks"]
    stripper = blocks["stripper"]
    assert stripper[0, -1] > stripper[0, 0]
    assert np.median(stripper[8]) < 0.
    np.testing.assert_allclose(stripper[6], model.pressure, atol=1e-6)
    assert abs(result["plant_energy_residual_w"]) < 1.
    assert result["plant_relative_material_error"] < 1e-7
    assert result["plant_temperature_margin_k"] > 0.
    assert result["capture_fraction"] == pytest.approx(.9, abs=1e-7)
    assert result["rich_pump_work_w"] > 1.
    ab = blocks["absorber"][:, 0]
    rich = ca.DM([ab[0], blocks["mea"][0], ab[1]])
    lean = liquid_flow(ca.DM(blocks["lean"]), blocks["mea"][0])
    hc, hh, lh, lc = exchanger_enthalpies(model.liquid, model.pressure, rich, lean, ab[4],
        blocks["rich_hot"][0], blocks["reboiler_temperature"][0], blocks["lean_cold"][0])
    assert float(hh - hc) == pytest.approx(float(lh - lc), abs=.01)
    assert float(rich_pump_work(model.liquid, ab[4], ab[6], model.pressure, rich)) == pytest.approx(
        result["rich_pump_work_w"], abs=1e-9)


def test_stripper_pressure_drop_preserves_battery_energy():
    diffusion = declared_diffusion(json.loads(CASE.read_text())["physical_inputs"]["species_diffusivity_model"])
    model = Stripper(FIT_A, 150e3, [4., 10., 79.], 375., .25, diffusion, nodes=5, isobaric=False)
    result = model.solve(90.)
    assert result["numerical_accepted"] and result["battery_accepted"]
    pressure = result["blocks"]["stripper"][6]
    assert pressure[-1] < pressure[0]
    assert abs(result["battery_energy_residual_w"]) < 1.


def test_direct_objective_uses_fixed_loading_multiplier_seed():
    system = Equations()
    loading = system.variable("loading", [.22], 1., .14, .38)
    flow = system.variable("flow", [.44], 1.)
    system.add(flow - 2. * loading, 1.)
    result = system.solve(10., (flow - .38) ** 2)
    assert result["initial_reduced_gradient"] == pytest.approx(.24)
    assert result["numerical_accepted"] and result["dof"] == 1
    assert result["blocks"]["loading"][0] == pytest.approx(.19, abs=1e-7)
