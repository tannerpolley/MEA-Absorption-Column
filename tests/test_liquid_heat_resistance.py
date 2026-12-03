"""Protect the observed MEA conductivity and the opt-in two-sided energy balance."""
import json
from pathlib import Path

import numpy as np
import pytest

from mea_absorption_column.column import _build_conserved_assembly, _case_frame, _resolved_inputs
from mea_absorption_column.config.column import ConfigurationError, resolve_column_config
from mea_absorption_column.Transport.Liquid_Heat import loaded_mea_conductivity
from mea_absorption_column.column import _initialize_conserved_column, _physical_payload

RUN = Path("analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/7C")
REF = Path("analyses/nccc_validation/results/runs/issue105_continuation_htc/attempts/htc_restart/result.json")


def test_loaded_conductivity():
    w = 5 * 0.061084 / 1.009
    # Independent central knot, midpoint and constant continuation of the measured range.
    assert float(loaded_mea_conductivity(313.15, w, .24)) == pytest.approx(.45913)
    assert float(loaded_mea_conductivity(318.15, w, .305)) == pytest.approx((.45913+.45836+.48629+.48680)/4)
    assert float(loaded_mea_conductivity(350., w, .42)) == pytest.approx(.48680)
    assert float(loaded_mea_conductivity(313.15, w+.01, .24)) < .45913


def test_native_flux_and_disabled_limit():
    request = json.loads(next(RUN.glob("*-seed-1.json")).read_text())["request"]
    settings = request["numerics"]["solver_settings"]
    case = resolve_column_config(request)
    inputs = _resolved_inputs(case, _case_frame(case)[0])
    default = _build_conserved_assembly(case, inputs)
    state = np.asarray(json.loads(REF.read_text())["result"]["profile"])[:,17]
    expected = default["node"](3., state)
    settings["liquid_heat_resistance"] = 0.
    off = _build_conserved_assembly(resolve_column_config(request), inputs)
    for left, right in zip(expected, off["node"](3., state), strict=True):
        np.testing.assert_allclose(left, right, atol=1e-12, rtol=0.)

    settings["liquid_heat_resistance"] = 1.
    on = _build_conserved_assembly(resolve_column_config(request), inputs)
    balance, sources, algebraic = on["node"](3., state)
    np.testing.assert_allclose(balance, expected[0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(sources, expected[1], atol=1e-12, rtol=0)
    fields = on["diagnostics"].liquid_heat(state=state)
    jump = float(fields["interface_temperature_k"]) - state[4]
    assert abs(jump) > .01
    liquid_sensible = float(fields["liquid_h_w_m2_k"]) * jump
    latent = float(fields["co2_latent_w_m2"] + fields["water_latent_w_m2"])
    assert liquid_sensible - float(fields["gas_sensible_w_m2"]) - latent == pytest.approx(float(algebraic[4]), abs=1e-8)
    settings["liquid_heat_resistance"] = -1
    with pytest.raises(ConfigurationError, match="nonnegative"):
        resolve_column_config(request)


def test_finite_resistance_feed_seed_balances_coupled_interface():
    request = json.loads(next(RUN.glob("*-seed-1.json")).read_text())["request"]
    request["numerics"]["solver_settings"]["liquid_heat_resistance"] = 1.
    config = resolve_column_config(request)
    payload = _physical_payload(config)
    inputs = _resolved_inputs(config, _case_frame(config)[0])
    assembly = _build_conserved_assembly(config, inputs)
    checkpoint = {}
    initial, _, _ = _initialize_conserved_column(
        config, {"assembly": assembly, "resolved_inputs": inputs},
        payload["initial_bulk_state"], payload["initial_interface_bracket"],
        payload["physical_residual_tolerance"], checkpoint,
    )
    assert checkpoint["initialization"]["accepted"]
    residual = np.asarray(assembly["node"](0., initial[:, 0])[2]).ravel()
    assert abs(residual[4]) < 1e-5
