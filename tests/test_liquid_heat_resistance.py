"""Protect the observed MEA conductivity and the opt-in two-sided energy balance."""
import json
from pathlib import Path

import numpy as np
import pytest

from mea_absorption_column.column import _build_conserved_assembly, _case_frame, _resolved_inputs
from mea_absorption_column.config.column import ConfigurationError, resolve_column_config
from mea_absorption_column.Thermodynamics.solvent_inputs import copy_declarations_for_pinned_engine
from mea_absorption_column.Transport.Liquid_Heat import loaded_mea_conductivity
from mea_absorption_column.column import _initialize_conserved_column, _physical_payload

RUN = Path("analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/7C")
REF = Path("analyses/nccc_validation/results/runs/issue105_continuation_htc/attempts/htc_restart/result.json")


@pytest.fixture
def seven_c_request(tmp_path):
    request = json.loads(next(RUN.glob("*-seed-1.json")).read_text())["request"]
    request["dependencies"] = copy_declarations_for_pinned_engine(
        request["dependencies"]["thermodynamics_input"], request["dependencies"]["transport_input"],
        tmp_path / "declarations",
    )
    return request


def test_loaded_conductivity():
    w = 5 * 0.061084 / 1.009
    # Independent central knot, midpoint and constant continuation of the measured range.
    assert float(loaded_mea_conductivity(313.15, w, .24)) == pytest.approx(.45913)
    assert float(loaded_mea_conductivity(318.15, w, .305)) == pytest.approx((.45913+.45836+.48629+.48680)/4)
    assert float(loaded_mea_conductivity(350., w, .42)) == pytest.approx(.48680)
    assert float(loaded_mea_conductivity(313.15, w+.01, .24)) < .45913


def test_native_flux_and_disabled_limit(seven_c_request):
    request = seven_c_request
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


def test_finite_resistance_feed_seed_balances_coupled_interface(seven_c_request):
    request = seven_c_request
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


def test_explicit_zero_resistance_defaults_accept_matching_restart(tmp_path, seven_c_request):
    import gzip
    from mea_absorption_column.column import _prepare_conserved_column_in_process

    archived = Path("analyses/nccc_validation/results/runs/issue105_htc_7case/seeds/7C_n65.json.gz")
    seed_data = json.loads(gzip.decompress(archived.read_bytes()))
    request = seven_c_request
    seed_root = next(iter(seed_data["resolved_inputs"]["solvent_identity"])).split("/analyses/")[0]
    origin_cfg = resolve_column_config(request)
    # Build a synthetic restart with the retained profile and the current request identities.
    recorded_config = json.loads(json.dumps(origin_cfg.as_dict()).replace(str(Path.cwd().resolve()), seed_root))
    seed_data["resolved_inputs"]["solvent_identity"] = recorded_config["dependencies"]["input_hashes"]
    seed_data["engine"].update(actual_sha256=origin_cfg.engine.sha256, expected_sha256=origin_cfg.engine.sha256,
                               expected_commit=origin_cfg.engine.commit)
    seed_file = tmp_path / "7C_n65.json"
    seed_file.write_text(json.dumps({
        **seed_data,
        "preset": origin_cfg.preset,
        "formulation": origin_cfg.model.formulation,
        "native_layout": origin_cfg.model.layout,
        "coordinate": origin_cfg.model.coordinate,
        "config": recorded_config,
        "config_sha256": origin_cfg.resolved_config_sha256,
        "source_identity": {"repository_root": seed_root},
        "physical_certification": {"accepted": True},
    }))
    request["initialization"] = {"values": {"retained_profile": str(seed_file)}}
    base_cfg = resolve_column_config(request)
    base_payload = _physical_payload(base_cfg)
    base_prep = _prepare_conserved_column_in_process(base_cfg)
    base_init, _, _ = _initialize_conserved_column(
        base_cfg, base_prep,
        base_payload["initial_bulk_state"], base_payload["initial_interface_bracket"],
        base_payload["physical_residual_tolerance"], {},
    )
    request["numerics"]["solver_settings"]["liquid_heat_resistance"] = 0
    request["numerics"]["solver_settings"]["liquid_heat_film_temperature"] = "bulk"
    explicit_cfg = resolve_column_config(request)
    explicit_payload = _physical_payload(explicit_cfg)
    explicit_prep = _prepare_conserved_column_in_process(explicit_cfg)
    explicit_init, _, _ = _initialize_conserved_column(
        explicit_cfg, explicit_prep,
        explicit_payload["initial_bulk_state"], explicit_payload["initial_interface_bracket"],
        explicit_payload["physical_residual_tolerance"], {},
    )
    np.testing.assert_allclose(explicit_init, base_init, atol=0., rtol=0.)
