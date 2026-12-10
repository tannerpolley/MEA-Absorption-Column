from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mea_absorption_column import run_column
import mea_absorption_column.benchmark as benchmark
import mea_absorption_column.column as column_runner
import mea_absorption_column.config.column as column_config
from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER
from mea_absorption_column.config.column import CapabilityRefusal, ConfigurationError, default_engine, resolve_column_config, verify_worker_identity
from mea_absorption_column.Thermodynamics.solvent_inputs import copy_declarations_for_pinned_engine


def test_new_preset_is_immutable_and_does_not_mutate_request():
    request = {
        "preset": "seven_state_legacy",
        "case": {"source": "C_cases_data", "id": "3C"},
        "numerics": {"method": "scipy-bvp", "solver_settings": {"mesh_points": 21}},
    }
    config = resolve_column_config(request)
    assert request["numerics"]["solver_settings"] == {"mesh_points": 21}
    assert config.numerics.as_dict()["solver_settings"]["mesh_points"] == 21
    assert config.numerics.as_dict()["solver_settings"]["max_nodes"] == 1000
    with pytest.raises(FrozenInstanceError):
        config.preset = "changed"


def test_default_column_resolves_twelve_state_trapezoidal_with_native_dependencies():
    config = resolve_column_config({
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
    })
    assert config.preset == "twelve_state_conserved"
    assert config.numerics.method == "trapezoidal"
    assert config.model.layout == "twelve_conserved"
    assert config.dependencies.mobility_law == "harmonic_mean_onsager_v1"
    assert config.dependencies.references[-1].endswith("MEA_greenfield_exploratory/ideal-gas-thermochemistry.json")
    assert config.engine.required is True


FIT_A_DECLARATIONS = Path("analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/inputs")


@pytest.fixture
def fit_a_column_request(tmp_path):
    return {
        "dependencies": copy_declarations_for_pinned_engine(
            FIT_A_DECLARATIONS / "thermodynamics.json", FIT_A_DECLARATIONS / "3C.transport.json",
            tmp_path / "declarations",
        ),
        "model": {"film_model": "finite_rate_film", "henry_basis": "epcsaft_free_co2"},
    }


def test_default_fit_a_initialization_preserves_config_identity(fit_a_column_request):
    config = resolve_column_config(fit_a_column_request)
    wire = config.as_dict()
    assert wire["initialization"] == {"policy": "case_declared_native_inputs", "values": {}}
    assert resolve_column_config(wire).as_dict() == wire
    assert resolve_column_config(fit_a_column_request | {
        "initialization": {"policy": "case_declared_native_inputs"},
    }).resolved_config_sha256 == config.resolved_config_sha256

    # Return the new declaration copies to their historical paths and hashes for this fingerprint.
    dependencies = wire["dependencies"]
    for key, name in (("thermodynamics_input", "thermodynamics.json"), ("transport_input", "3C.transport.json")):
        old_path = (FIT_A_DECLARATIONS / name).resolve()
        del dependencies["input_hashes"][dependencies[key]]
        dependencies[key] = str(old_path.relative_to(column_config._ROOT))
        dependencies["input_hashes"][str(old_path)] = hashlib.sha256(old_path.read_bytes()).hexdigest()
    wire.pop("resolved_config_sha256")
    wire["execution"].pop("resume")
    wire["execution"].pop("retry")
    wire["engine"].update(python="<python>", wheel="<wheel>", sha256="<sha256>", commit="<engine_commit>")
    normalized = json.dumps(wire, sort_keys=True, separators=(",", ":")).replace(str(column_config._ROOT), "<repo>")
    assert hashlib.sha256(normalized.encode()).hexdigest() == "62a6280e0f66c7cad16f2be1f09d10e7c50e98d43b35971cd88c40939c7b3339"


@pytest.mark.parametrize(("capture", "bulge"), [(0.0, 0.0), (0.5, 30.0), (0.99, -5.0)])
def test_linear_absorption_resolves_with_declared_fit_a(fit_a_column_request, capture, bulge):
    initialization = {"policy": "linear_absorption", "values": {
        "capture_fraction": capture, "temperature_bulge_k": bulge,
    }}
    config = resolve_column_config(fit_a_column_request | {"initialization": initialization})
    assert config.initialization.as_dict() == initialization
    assert resolve_column_config(config.as_dict()).resolved_config_sha256 == config.resolved_config_sha256


@pytest.mark.parametrize(("values", "error"), [
    ({"capture_fraction": -0.01, "temperature_bulge_k": 0.0}, "capture_fraction"),
    ({"capture_fraction": 1.0, "temperature_bulge_k": 0.0}, "capture_fraction"),
    ({"capture_fraction": True, "temperature_bulge_k": 0.0}, "capture_fraction"),
    ({"capture_fraction": float("nan"), "temperature_bulge_k": 0.0}, "capture_fraction"),
    ({"capture_fraction": float("inf"), "temperature_bulge_k": 0.0}, "capture_fraction"),
    ({"capture_fraction": 0.5, "temperature_bulge_k": float("inf")}, "temperature_bulge_k"),
    ({"capture_fraction": 0.5, "temperature_bulge_k": 75.0}, "strictly inside"),
    ({"capture_fraction": 0.5, "temperature_bulge_k": -30.0}, "strictly inside"),
    ({"capture_fraction": 0.5}, "requires capture_fraction and temperature_bulge_k"),
    ({"temperature_bulge_k": 0.0}, "requires capture_fraction and temperature_bulge_k"),
    ({"capture_fraction": 0.5, "temperature_bulge_k": 0.0, "loading_anchor": 0.3}, "cannot be overridden"),
])
def test_linear_absorption_refuses_invalid_values(fit_a_column_request, values, error):
    with pytest.raises(ConfigurationError, match=error):
        resolve_column_config(fit_a_column_request | {
            "initialization": {"policy": "linear_absorption", "values": values},
        })


@pytest.mark.parametrize(("overrides", "extra_values", "error"), [
    ({}, {"retained_profile": "unused.json"}, "retained_profile"),
    ({"model": {"film_model": "species_film"}}, {}, "species_film"),
    ({"numerics": {"solver_settings": {
        "source_homotopy_initial_step": 0.25, "source_homotopy_min_step": 0.03125,
    }}}, {}, "source homotopy"),
])
def test_linear_absorption_refuses_incompatible_starts(fit_a_column_request, overrides, extra_values, error):
    request = fit_a_column_request | overrides | {"initialization": {
        "policy": "linear_absorption",
        "values": {"capture_fraction": 0.5, "temperature_bulge_k": 30.0, **extra_values},
    }}
    with pytest.raises(ConfigurationError, match=f"linear_absorption.*{error}"):
        resolve_column_config(request)


@pytest.mark.parametrize("capture", [0.0, 0.5, 0.99])
def test_linear_absorption_profile_preserves_co2_and_boundary_feeds(capture):
    xi = np.array([0.0, 0.125, 0.5, 0.8, 1.0])
    feed = np.array([2.4, 77.0, 1.6, 1.55, 318.0, 316.0, 110900.0, .05, .01, .02, -10., .2])
    lower, upper = column_runner._conserved_state_bounds({
        "temperature_bounds_k": [298.0, 393.15], "void_fraction": .97,
    })
    profile = column_runner._linear_absorption_profile(
        feed, xi, {"capture_fraction": capture, "temperature_bulge_k": 30.0}, lower, upper,
    )
    # The inlet/outlet gas imbalance is the same as the liquid gain.
    expected_net_flow = 1.6 * (1.0 - capture) - 2.4
    np.testing.assert_allclose(profile[2] - profile[0], expected_net_flow, rtol=0., atol=1e-15)
    np.testing.assert_allclose(profile[0, [0, 2, -1]], [2.4 + 1.6 * capture, 2.4 + .8 * capture, 2.4])
    np.testing.assert_allclose(profile[2, [0, -1]], [1.6, 1.6 * (1.0 - capture)])
    np.testing.assert_allclose(profile[4:6, [0, 2, -1]], [[318., 348., 318.], [316., 347., 318.]])
    steady = [1, 3, 6, 7, 8, 9, 10]
    np.testing.assert_array_equal(profile[steady], np.repeat(feed[steady, None], len(xi), axis=1))
    np.testing.assert_array_equal(profile[11], 0.)
    assert np.all((lower[:, None] < profile) & (profile < upper[:, None]))


def test_source_homotopy_configuration_is_paired_and_trapezoidal():
    request = {
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
        "numerics": {"method": "trapezoidal", "solver_settings": {
            "source_homotopy_initial_step": .25, "source_homotopy_min_step": .03125}},
    }
    settings = resolve_column_config(request).numerics.as_dict()["solver_settings"]
    assert (settings["source_homotopy_initial_step"], settings["source_homotopy_min_step"]) == (.25, .03125)
    for numerics in (
        {"method": "trapezoidal", "solver_settings": {"source_homotopy_initial_step": .25}},
        {"method": "central", "solver_settings": {"source_homotopy_initial_step": .25,
                                                    "source_homotopy_min_step": .03125}},
        {"method": "trapezoidal", "solver_settings": {"source_homotopy_initial_step": .25,
                                                        "source_homotopy_min_step": .5}},
    ):
        with pytest.raises(ConfigurationError, match="Source homotopy"):
            resolve_column_config({**request, "numerics": numerics})


def test_twelve_state_selects_only_implemented_film_closures():
    request = {
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
    }
    manifold = resolve_column_config(request)
    reference = resolve_column_config({
        **request,
        "model": {"film_model": "enhancement_reference"},
    })
    assert manifold.model.film_model == "equilibrium_manifold"
    assert manifold.dependencies.mobility_law == "harmonic_mean_onsager_v1"
    assert reference.model.film_model == "enhancement_reference"
    assert reference.dependencies.mobility_law is None
    assert reference.resolved_config_sha256 != manifold.resolved_config_sha256
    with pytest.raises(ConfigurationError, match="equilibrium_manifold.*enhancement_reference"):
        resolve_column_config({
            **request,
            "model": {"film_model": "differential_finite_rate"},
        })


@pytest.mark.parametrize("method", ["shooting", "collocation"])
def test_twelve_state_rejects_reduced_methods_during_resolution(method):
    with pytest.raises(ConfigurationError, match=f"Unsupported twelve-state method: {method!r}"):
        resolve_column_config({
            "preset": "twelve_state_conserved",
            "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
            "numerics": {"method": method},
        })


def test_default_run_column_retains_conserved_execution(monkeypatch):
    monkeypatch.setattr(column_runner, "execute_conserved_column", lambda config: {
        "resolved_inputs": {"case_id": "3C"}, "engine": {}, "assets": {}, "capabilities": {},
        "layout": {"states": 12, "conserved_balances": 7, "algebraic_equations": 5,
                   "boundary_equations": 7, "coordinate": "physical_height"},
        "result": {"accepted": False, "status": "maximum iterations", "profile": None,
                   "solver_statistics": {"success": True}},
        "physical_certification": {"accepted": False},
        "initialization": {"accepted": True}, "scaling": {"state_scale": [1]},
        "initial_profile": [[1]], "native_calls": {"liquid_value_A1": {"started": 1}},
    })
    result = run_column({
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
    })
    assert result["preset"] == "twelve_state_conserved"
    assert result["solver"]["method"] == "trapezoidal"
    assert result["execution"]["status"] == "completed"
    assert result["assembly"] == {
        "states": 12,
        "conserved_balances": 7,
        "algebraic_equations": 5,
        "boundary_equations": 7,
        "coordinate": "physical_height",
    }
    assert result["numerical_acceptance"] == "rejected"
    assert result["physical_acceptance"] == "not_evaluated"
    assert result["physical_certification"] == {"accepted": False}
    assert result["diagnostics"]["physical_acceptance_reason"] == "candidate profile unavailable"
    assert result["solver"]["stages"]["outer"]["success"] is True
    assert result["initialization"]["accepted"] is True
    assert result["native_calls"]["liquid_value_A1"]["started"] == 1


class _ChargeState:
    component_ids = tuple(range(9))
    feed_ids = ("carbon-dioxide", "monoethanolamine", "water")
    roles = {"co2": "carbon-dioxide", "water": "water"}
    from mea_absorption_column.Thermodynamics.casadi_reactive import EnginePhase
    flow = EnginePhase.flow
    charges = (0, 0, 0, 1, -1, -1, -2, 1, -1)

    def __init__(self, charge):
        self.charge = charge
        self.calls = 0

    def __call__(self, inputs):
        self.calls += 1
        values = np.zeros(13)
        values[3] = self.charge * sum(inputs[2:])  # extensive amounts; certificate is per apparent feed mol
        return values


def _certificate_inputs(charge=0.0, outlet=1.0):
    profile = np.tile(np.array([1.0, 1.0, 2.0, 1.0, 300.0, 300.0, 1e5, 0.5, 0.0, 0.0, 0.0, 0.0])[:, None], (1, 2))
    profile[2, -1] = outlet
    reactive = _ChargeState(charge)

    def node(_z, _state):
        return np.array([1., 2., 3., 4., 5., 6., 7.]), np.zeros(7), np.zeros(5)

    assembly = {"node": node, "boundary": lambda *_: np.zeros(7),
                "liquid": reactive, "height_m": 1.0}
    lower = np.r_[[0.] * 4, 293.15, 293.15, 1., 1e-12, [-np.inf] * 4]
    upper = np.r_[[np.inf] * 4, 393.15, 393.15, 1e7, .97, [np.inf] * 4]
    scaling = {"balance_scale": np.ones(7), "algebraic_scale": np.ones(5),
               "boundary_scale": np.ones(7)}
    return {"grid": np.array([0., 1.]), "profile": profile}, assembly, lower, upper, scaling, reactive


def test_equilibrium_physical_certificate_accepts_complete_native_evidence():
    result, assembly, lower, upper, scaling, reactive = _certificate_inputs()
    certificate = column_runner._equilibrium_physical_certification(
        result, assembly, np.array([1., 2., 3.]), lower, upper, scaling, 1e-7, 3,
    )
    assert certificate["accepted"] is True
    assert set(certificate["original_residuals"]) == {"material", "energy", "charge", "interface", "boundary"}
    assert set(certificate["scaled_residual_inf"]) == set(certificate["original_residuals"])
    assert certificate["original_bounds"]["accepted"] is True
    assert certificate["capture"]["accepted"] is True
    assert reactive.calls == 6


def test_equilibrium_physical_certificate_rejects_charge_and_capture():
    result, assembly, lower, upper, scaling, _ = _certificate_inputs(charge=1.0, outlet=3.0)
    certificate = column_runner._equilibrium_physical_certification(
        result, assembly, np.array([1., 2., 3.]), lower, upper, scaling, 1e-7, 3,
    )
    assert certificate["accepted"] is False
    assert certificate["scaled_residual_inf"]["charge"] == 1.0
    assert certificate["capture"]["accepted"] is False


@pytest.mark.parametrize(
    "numerical, physical, expected, reason",
    [
        (True, True, "accepted", "complete physical certification accepted"),
        (False, True, "accepted", "complete physical certification accepted"),
        (True, False, "rejected", "physical check failed"),
    ],
)
def test_conserved_public_physical_acceptance_tracks_physical_certificate(
    monkeypatch, numerical, physical, expected, reason,
):
    monkeypatch.setattr(column_runner, "execute_conserved_column", lambda config: {
        "resolved_inputs": {}, "engine": {}, "assets": {}, "capabilities": {}, "layout": {},
        "result": {"accepted": numerical, "status": "finished", "profile": [[1.0]],
                   "solver_statistics": {"success": numerical}},
        "physical_certification": {"accepted": physical, "reason": "physical check failed"},
    })
    result = run_column({
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
    })
    assert result["physical_acceptance"] == expected
    assert result["diagnostics"]["physical_acceptance_reason"] == reason


def test_conserved_preparation_rejects_wrong_preset_mapping():
    with pytest.raises(ConfigurationError, match="twelve_state_conserved"):
        column_runner.prepare_conserved_column({
            "preset": "seven_state_legacy",
            "case": {"source": "C_cases_data", "id": "3C"},
        })


def test_physical_input_only_resolves_real_source_lineage():
    config = resolve_column_config({
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
    })
    expected = str((column_runner._ROOT / "analyses/bvp_solution_methods/input/case_3c.json").resolve())
    assert config.case.source == expected
    result = column_runner.prepare_conserved_column(config)
    assert result["source"] == expected
    assert result["resolved_inputs"]["source_lineage"]["source"] == expected


def test_conserved_preparation_launches_configured_interpreter(monkeypatch):
    engine = default_engine(required=True)
    called = {}

    def fake_run(command, **kwargs):
        called["command"] = command
        return column_runner.subprocess.CompletedProcess(command, 1, "", "worker unavailable")

    monkeypatch.setattr(column_runner.subprocess, "run", fake_run)
    request = {
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
        "execution": {"process_isolation": True},
        "engine": {
            "wheel": engine.wheel,
            "sha256": engine.sha256,
            "commit": engine.commit,
            "python": "/usr/bin/python3",
        },
    }
    with pytest.raises(CapabilityRefusal, match="worker failed"):
        column_runner.prepare_conserved_column(request)
    assert called["command"][0] == "/usr/bin/python3"


def test_conserved_case_policy_retains_case_values_and_explicit_loading_overrides():
    result = column_runner.prepare_conserved_column({
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
        "numerics": {"solver_settings": {
            "reactive_loading_anchor": .3,
            "reactive_max_log_loading_step": .2,
            "reactive_max_loading_steps": 16,
        }},
    })
    policy = result["resolved_inputs"]["conserved_policy"]
    assert policy["loading_anchor"] == .3
    assert policy["max_log_loading_step"] == .2
    assert policy["max_loading_steps"] == 16
    assert len(policy["species_diffusivity_model"]["other_species_m2_s"]) == 8


def test_conserved_initialization_loading_overrides_reach_resolved_policy():
    result = column_runner.prepare_conserved_column({
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
        "initialization": {"values": {
            "loading_anchor": .123,
            "max_log_loading_step": .2,
            "max_loading_steps": 12,
        }},
    })
    policy = result["resolved_inputs"]["conserved_policy"]
    assert policy["loading_anchor"] == .123
    assert policy["max_log_loading_step"] == .2
    assert policy["max_loading_steps"] == 12


def test_conserved_initialization_interface_bracket_is_refused_during_resolution():
    with pytest.raises(ConfigurationError, match="interface_bracket is not consumed"):
        resolve_column_config({
            "preset": "twelve_state_conserved",
            "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
            "initialization": {"values": {"interface_bracket": [.1, .5]}},
        })


@pytest.mark.parametrize(("overrides", "message"), [
    ({"case": {"source": "C_cases_data", "id": "3C"}}, "requires a physical_input_file JSON"),
    ({"execution": {"threads": 2}}, "only serial"),
    ({"execution": {"process_isolation": True, "cache_policy": "disabled"}}, "does not support disabling native caches"),
    ({"execution": {"resume": True, "retry": True}}, "does not support resume or retry"),
    ({"acceptance": {"capture_error_max_pct": 5.}}, "does not consume acceptance.capture_error_max_pct"),
    ({"numerics": {"solver_settings": {"liquid_co2_transfer_multiplier": 1.2}}}, "multipliers require the finite-rate film"),
    ({
        "model": {"film_model": "species_film"},
        "dependencies": {"mobility_law": "harmonic_mean_onsager_v1"},
    }, "species_film does not consume dependencies.mobility_law"),
    ({
        "initialization": {"values": {"retained_profile": "unused.json"}},
        "numerics": {"solver_settings": {"source_homotopy_initial_step": .5, "source_homotopy_min_step": .25}},
    }, "Retained profiles cannot replace the exact source-homotopy start"),
])
def test_conserved_declared_limits_refuse_during_resolution(overrides, message):
    request = {"case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"}}
    with pytest.raises(ConfigurationError, match=message):
        resolve_column_config(request | overrides)


def _retained_profile_context(tmp_path, mismatch=None, *, max_iterations=20):
    accepted_path = Path("analyses/bvp_solution_methods/results/conserved_public_physical_20260915T204019Z/attempt.json")
    baseline = json.loads(accepted_path.read_text())
    source = json.loads(json.dumps(baseline))
    if mismatch == "status":
        source["physical_acceptance"] = "rejected"
    if mismatch == "certificate":
        source["physical_certification"]["accepted"] = False
    if mismatch == "record":
        source["engine"] = []
    if mismatch == "grid":
        source["native_profile"]["grid"][-1] = 5.0
    if mismatch == "profile":
        source["native_profile"]["state_matrix"] = source["native_profile"]["state_matrix"][:11]
    if mismatch == "identity":
        source["config"]["model"]["film_model"] = "enhancement_reference"
    if mismatch == "physics":
        source["resolved_inputs"]["physical_input_sha256"] = "wrong"
    if mismatch == "solver":
        source["config"]["numerics"]["solver_settings"]["quadrature_points"] = 4
    if mismatch == "engine":
        source["engine"]["actual_sha256"] = "wrong"
    if mismatch == "scale":
        source["scaling"]["state_scale"][0] += 1.0
    if mismatch == "bounds":
        source["native_profile"]["state_matrix"][0][0] = -1.0
    source_path = tmp_path / "attempt.json"
    source_path.write_text(json.dumps(source))
    config = resolve_column_config({
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
        "numerics": {"method": "trapezoidal", "nodes": 3,
                     "solver_settings": {"quadrature_points": 3, "tolerance": 1e-7, "max_iterations": max_iterations}},
        "initialization": {"values": {"retained_profile": str(source_path)}},
    })
    # The retained profile predates the current records; admission is checked on the declared ones.
    source["config"]["dependencies"] = config.as_dict()["dependencies"]
    source_path.write_text(json.dumps(source))
    prepared = {"resolved_inputs": baseline["resolved_inputs"], "engine": baseline["engine"],
                "assembly": {"coordinate": np.linspace(0.0, 6.0, 3), "height_m": 6.0}}
    scaling = {name: np.asarray(baseline["scaling"][name]) for name in
               ("state_scale", "balance_scale", "algebraic_scale", "boundary_scale")}
    margin = .97 * np.finfo(float).eps
    lower = np.r_[[0.] * 4, 293.15, 293.15, 1., margin, [-np.inf] * 4]
    upper = np.r_[[np.inf] * 4, 393.15, 393.15, 1e7, .97-margin, [np.inf] * 4]
    return config, prepared, scaling, lower, upper, baseline, source_path


def test_retained_profile_checkout_paths_require_identical_hashes(tmp_path):
    config, prepared, scaling, lower, upper, _, path = _retained_profile_context(tmp_path)
    source = json.loads(path.read_text())
    old = "/tmp/x/checkout"
    current = str(column_runner._ROOT)
    source["source_identity"] = {"repository_root": old}
    source["config"]["dependencies"] = {"dataset": old + "/data", "input_hashes": {old + "/input": "abc"}}
    prepared["resolved_inputs"]["solvent_identity"] = {current + "/input": "abc"}
    source["resolved_inputs"]["solvent_identity"] = {old + "/input": "abc"}
    current_config = config.as_dict()
    current_config["dependencies"] = {"dataset": current + "/data", "input_hashes": {current + "/input": "abc"}}
    from unittest.mock import patch
    path.write_text(json.dumps(source))
    with patch.object(type(config), "as_dict", return_value=current_config):
        column_runner._retained_initial_profile(path, config, prepared, scaling, lower, upper)
        source["resolved_inputs"]["solvent_identity"][old + "/input"] = "changed"
        path.write_text(json.dumps(source))
        with pytest.raises(ConfigurationError, match="do not match"):
            column_runner._retained_initial_profile(path, config, prepared, scaling, lower, upper)
        source["resolved_inputs"]["solvent_identity"] = {old + "/other": "abc"}
        path.write_text(json.dumps(source))
        with pytest.raises(ConfigurationError, match="do not match"):
            column_runner._retained_initial_profile(path, config, prepared, scaling, lower, upper)
        for old_path, current_path in ((old + "/../ref.json", current + "/../ref.json"), ("../ref.json", "../ref.json")):
            source["resolved_inputs"]["solvent_identity"] = {old_path: "abc"}
            prepared["resolved_inputs"]["solvent_identity"] = {current_path: "abc"}
            path.write_text(json.dumps(source))
            with pytest.raises(ConfigurationError, match="do not match"):
                column_runner._retained_initial_profile(path, config, prepared, scaling, lower, upper)
        prepared["resolved_inputs"]["solvent_identity"] = {current + "/input": "abc"}
        source.pop("source_identity")
        source["resolved_inputs"]["solvent_identity"] = {old + "/input": "abc"}
        path.write_text(json.dumps(source))
        with pytest.raises(ConfigurationError, match="do not match"):
            column_runner._retained_initial_profile(path, config, prepared, scaling, lower, upper)
        source["source_identity"] = {"repository_root": old}
        source["resolved_inputs"]["solvent_identity"] = {old + "/input": "abc", "input": "abc"}
        path.write_text(json.dumps(source))
        with pytest.raises(ConfigurationError, match="duplicate normalized paths"):
            column_runner._retained_initial_profile(path, config, prepared, scaling, lower, upper)


@pytest.mark.parametrize("max_iterations", [20, 60])
def test_retained_profile_interpolates_accepted_n2_seed_before_solver(tmp_path, max_iterations):
    config, prepared, scaling, lower, upper, source, source_path = _retained_profile_context(
        tmp_path, max_iterations=max_iterations,
    )
    initial, provenance = column_runner._retained_initial_profile(
        config.initialization.as_dict()["values"]["retained_profile"],
        config, prepared, scaling, lower, upper,
    )
    profile = np.asarray(source["native_profile"]["state_matrix"])
    expected = np.array([np.interp([0., 3., 6.], [0., 6.], row) for row in profile])
    np.testing.assert_array_equal(initial, expected)
    assert config.initialization.as_dict()["values"]["retained_profile"] == str(source_path.resolve())
    assert provenance["attempt_id"] == source["attempt_id"]
    assert provenance["config_sha256"] == source["config_sha256"]
    assert provenance["source_file_sha256"] == hashlib.sha256(source_path.read_bytes()).hexdigest()
    assert provenance["engine_identity"]["actual_sha256"] == source["engine"]["actual_sha256"]
    assert provenance["source_grid"] == [0.0, 6.0]
    assert provenance["target_grid"] == [0.0, 3.0, 6.0]
    assert provenance["interpolation"] == "numpy.interp row-wise in physical state basis"
    assert provenance["accepted_source"] == {
        "execution": "completed", "numerical_acceptance": "accepted",
        "physical_acceptance": "accepted", "physical_certification": True,
    }
    relative = resolve_column_config({
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
        "initialization": {"values": {"retained_profile":
            "analyses/bvp_solution_methods/results/conserved_public_physical_20260915T204019Z/attempt.json"}},
    })
    assert Path(relative.initialization.as_dict()["values"]["retained_profile"]).is_absolute()
    with pytest.raises(ConfigurationError, match="Unknown initialization values"):
        resolve_column_config({"preset": "seven_state_legacy",
                               "case": {"source": "C_cases_data", "id": "3C"},
                               "initialization": {"values": {"retained_profile": str(source_path)}}})


@pytest.mark.parametrize("mismatch", ["status", "certificate", "record", "grid", "profile", "identity", "physics", "solver", "engine", "scale", "bounds"])
def test_retained_profile_rejects_mismatch_before_solver(tmp_path, mismatch):
    config, prepared, scaling, lower, upper, _, _ = _retained_profile_context(tmp_path, mismatch)
    with pytest.raises(ConfigurationError, match="Retained profile"):
        column_runner._retained_initial_profile(
            config.initialization.as_dict()["values"]["retained_profile"],
            config, prepared, scaling, lower, upper,
        )


def test_retained_profile_reaches_solver_and_rejection_does_not(tmp_path, monkeypatch):
    config, prepared, _, _, _, source, _ = _retained_profile_context(tmp_path)
    payload = {
        "physical_inputs": {"liquid_feed_mol_s": [1., 1., 1.], "vapor_feed_mol_s": [1., 1., 1., 1.],
                            "liquid_temperature_k": 300., "vapor_temperature_k": 300.,
                            "bottom_pressure_pa": 1e5, "packing": [1., .97, 1., 1., 1., 1., 1.]},
        "initial_bulk_state": [1., 1., 1., 1., 300., 300., 1e5, .5],
        "initial_interface_bracket": [0., 1.], "physical_residual_tolerance": 1e-7,
        "liquid_molar_masses_kg_mol": [1., 1., 1.], "vapor_molar_masses_kg_mol": [1., 1., 1., 1.],
    }

    class Phase:
        component_ids = ("carbon-dioxide", "monoethanolamine", "water")
        feed_ids = component_ids
        roles = {"co2": "carbon-dioxide", "water": "water"}
        output_index = {"fugacity:carbon-dioxide": 0, "fugacity:water": 1}
        molar_masses = np.ones(4)
        solve = actions = lambda *args: None
        def enthalpy_temperature_derivative(self, *_args):
            return 1.

    def fake_prepared(_config):
        liquid, vapor = Phase(), Phase()
        liquid.molar_masses = np.ones(3)
        liquid.output_index = {"fugacity:water": 10}
        def diagnostic(state):
            return None, state[-1] - .5, 1., np.ones(2), 1., None, np.ones(2), 1.
        def balance(*_args):
            return None, None, 0., np.r_[np.zeros(10), 1.], np.ones(2)
        assembly = {"node": lambda *_: (np.zeros(7), np.zeros(7), np.zeros(5)), "boundary": lambda *_: np.zeros(7),
                    "diagnostics": diagnostic, "balance": balance, "liquid": liquid, "vapor": vapor,
                    "coordinate": np.array([0., 3., 6.]), "height_m": 6.}
        return {**prepared, "assembly": assembly, "assets": {}, "capabilities": {}, "layout": {}}

    expected = np.asarray(source["native_profile"]["state_matrix"])
    expected = np.array([np.interp([0., 3., 6.], [0., 6.], row) for row in expected])
    calls = []
    monkeypatch.setattr(column_runner, "_physical_payload", lambda _: payload)
    monkeypatch.setattr(column_runner, "_prepare_conserved_column_in_process", fake_prepared)
    monkeypatch.setattr(column_runner, "_retained_initial_profile", lambda *_: (expected, {"accepted": True}))
    monkeypatch.setattr("mea_absorption_column.BVP.Methods.Casadi_Collocation.solve_conservative_collocation",
                        lambda *args, **kwargs: calls.append(args[3]) or {"profile": None})
    column_runner._run_conserved_column_in_process(config, {})
    np.testing.assert_array_equal(calls, [expected])
    monkeypatch.setattr(column_runner, "_retained_initial_profile",
                        lambda *_: (_ for _ in ()).throw(ConfigurationError("Retained profile rejected")))
    with pytest.raises(ConfigurationError, match="Retained profile rejected"):
        column_runner._run_conserved_column_in_process(config, {})
    assert len(calls) == 1

    homotopy = resolve_column_config({
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
        "numerics": {"method": "trapezoidal", "nodes": 3, "solver_settings": {
            "quadrature_points": 3, "tolerance": 1e-7, "max_iterations": 2,
            "source_homotopy_initial_step": .5, "source_homotopy_min_step": .25}},
    })
    staged = []
    def staged_solver(*args, source_multiplier=None, **_kwargs):
        seed = np.asarray(args[3])
        accepted = bool(staged)
        staged.append((source_multiplier, seed.copy()))
        profile = seed + (source_multiplier if accepted else 100.)
        return {"accepted": accepted, "profile": profile, "grid": args[2],
                "status": "Solve_Succeeded" if accepted else "Maximum_Iterations_Exceeded",
                "scaled_residual_inf": 0. if accepted else 1., "scaled_bound_violation_inf": 0.}
    monkeypatch.setattr("mea_absorption_column.BVP.Methods.Casadi_Collocation.solve_conservative_collocation",
                        staged_solver)
    monkeypatch.setattr(column_runner, "_equilibrium_physical_certification",
                        lambda *_args, **_kwargs: {"accepted": True})
    outcome = column_runner._run_conserved_column_in_process(homotopy, {})
    assert [stage[0] for stage in staged] == [.5, .25, .5, .75, 1.]
    np.testing.assert_array_equal(staged[1][1], staged[0][1])
    np.testing.assert_array_equal(staged[2][1], staged[1][1] + .25)
    assert outcome["result"]["continuation"]["last_accepted_source_multiplier"] == 1.
    np.testing.assert_array_equal(outcome["initial_profile"], staged[0][1])

    def rejected(*args, source_multiplier=None, **_kwargs):
        return {"accepted": False, "profile": np.asarray(args[3]) + 1., "grid": args[2],
                "status": "Maximum_Iterations_Exceeded", "scaled_residual_inf": 1.,
                "scaled_bound_violation_inf": 0., "source_multiplier": source_multiplier}
    monkeypatch.setattr("mea_absorption_column.BVP.Methods.Casadi_Collocation.solve_conservative_collocation", rejected)
    incomplete = column_runner._run_conserved_column_in_process(homotopy, {})
    result = incomplete["result"]
    assert result["status"] == "Source_Homotopy_Incomplete" and result["profile"] is None
    assert incomplete["physical_certification"]["accepted"] is None
    assert [stage["result"]["source_multiplier"] for stage in result["continuation"]["stages"][1:]] == [.5, .25]
    np.testing.assert_array_equal(result["continuation"]["last_accepted_profile"], incomplete["initial_profile"])


def test_conserved_preparation_timeout_retains_timed_out_execution(monkeypatch, tmp_path):
    original_run = column_runner.subprocess.run
    def timeout(*args, **kwargs):
        command = args[0] if args else kwargs.get("args", "worker")
        if isinstance(command, (list, tuple)) and command and command[0] == "git":
            return original_run(*args, **kwargs)
        payload = json.loads(Path(command[-1]).read_text())
        output = Path(payload["output_path"])
        column_runner._record(output.parent, output.name, {
            "last_checkpoint": {"stage": "global_solve", "result": {"profile": [[1.0, 2.0]]}}
        })
        (output.parent / f".{output.name}.tmp").write_text('{"incomplete":')
        raise subprocess.TimeoutExpired(command, 1, output=b"IPOPT iteration 2\n")

    monkeypatch.setattr(column_runner.subprocess, "run", timeout)
    result = column_runner.run_column({
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
        "execution": {"wall_limit_s": 1, "output_dir": str(tmp_path / "attempt")},
    })
    assert result["execution"]["status"] == "timed_out"
    assert result["failure"]["kind"] == "timed_out"
    retained = json.loads((tmp_path / "attempt" / "attempt.json").read_text())
    assert retained["failure"]["phase"] == "global_solve"
    assert retained["failure"]["transport"]["stdout"] == "IPOPT iteration 2\n"
    assert retained["failure"]["last_checkpoint"]["result"]["profile"] == [[1.0, 2.0]]
    assert retained["physical_acceptance"] == "not_evaluated"
    assert retained["physical_certification"]["accepted"] is None


@pytest.mark.parametrize("case, expected", [
    ("negative", "nonzero_exit"), ("timeout_final", "timed_out"), ("checkpoint", "incomplete"),
    ("malformed", "output_invalid"), ("missing", "output_invalid"),
    ("wrong_shape", "output_invalid"), ("launch", "launch_failed"),
    ("interrupt", "interrupted"),
])
def test_conserved_termination_classifies_transport_and_output(monkeypatch, tmp_path, case, expected):
    original_run = column_runner.subprocess.run

    def fake_run(command, **kwargs):
        if isinstance(command, (list, tuple)) and command and command[0] == "git":
            return original_run(command, **kwargs)
        payload = json.loads(Path(command[-1]).read_text())
        output = Path(payload["output_path"])
        if case == "negative":
            column_runner._record(output.parent, output.name, {"last_checkpoint": {"stage": "global_solve"}})
            return subprocess.CompletedProcess(command, 7, "worker out", "worker err")
        if case == "checkpoint":
            column_runner._record(output.parent, output.name, {"last_checkpoint": {"stage": "global_solve"}})
            return subprocess.CompletedProcess(command, 0, "", "")
        if case == "malformed":
            output.write_text("{bad", encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, "", "")
        if case == "wrong_shape":
            output.write_text(json.dumps({"stage": "finished", "result": []}), encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, "", "")
        if case == "missing":
            return subprocess.CompletedProcess(command, 0, "", "")
        if case == "launch":
            raise OSError("interpreter missing")
        if case == "interrupt":
            raise KeyboardInterrupt()
        column_runner._record(output.parent, output.name, {
            "stage": "finished", "result": {"profile": [[1.0]]},
        })
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(column_runner.subprocess, "run", fake_run)
    result = column_runner.run_column({
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"},
        "execution": {"output_dir": str(tmp_path / case)},
    })
    assert result["failure"]["kind"] == expected
    if case == "negative":
        assert result["failure"]["transport"]["returncode"] == 7
        assert result["failure"]["transport"]["stderr"] == "worker err"
    if case == "checkpoint":
        assert result["failure"]["last_checkpoint"]["stage"] == "global_solve"
    if case == "timeout_final":
        assert result["failure"]["completed_payload"]["result"]["profile"] == [[1.0]]
    if case == "launch":
        assert result["failure"]["transport"]["returncode"] is None
    if case == "interrupt":
        assert result["execution"]["status"] == "interrupted"


def test_conserved_worker_retains_preparation_failure_kind(tmp_path):
    payload = json.loads(Path("analyses/bvp_solution_methods/input/case_3c.json").read_text())
    payload["physical_inputs"]["liquid_branch_policy"]["loading_anchor"] = -1.0
    case = tmp_path / "invalid_case.json"
    case.write_text(json.dumps(payload))
    result = run_column({
        "preset": "twelve_state_conserved",
        "case": {"physical_input_file": str(case)},
    })
    assert result["execution"]["status"] == "failed"
    assert result["failure"]["kind"] == "preparation_failed"
    assert "Conserved loading policy" in result["failure"]["message"]


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"numerics": {"solver_settings": {"typo": 1}}}, "Unknown or irrelevant"),
        ({"execution": {"process_isolation": "false"}}, "must be boolean"),
        ({"initialization": {"policy": "typo"}}, "Only legacy"),
        ({"acceptance": {"boundary_residual_max": -1}}, "nonnegative"),
    ],
)
def test_new_config_rejects_ambiguous_controls(extra, message):
    with pytest.raises(ConfigurationError, match=message):
        resolve_column_config({
            "preset": "seven_state_legacy",
            "case": {"source": "C_cases_data", "id": "3C"},
            **extra,
        })


@pytest.mark.parametrize("transform_mode", ["positive_flow_pressure", "case_bounded_flow_pressure"])
def test_new_config_rejects_unvalidated_flow_transforms(transform_mode):
    with pytest.raises(ConfigurationError, match="Unsupported seven-state transform_mode"):
        resolve_column_config({
            "preset": "seven_state_legacy",
            "case": {"source": "C_cases_data", "id": "3C"},
            "numerics": {"solver_settings": {"transform_mode": transform_mode}},
        })


def test_direct_physical_inputs_reject_fractional_intercoolers():
    config = resolve_column_config({
        "preset": "seven_state_legacy",
        "case": {"source": "C_cases_data", "id": "3C"},
    })
    with pytest.raises(ConfigurationError, match="integer intercooler count"):
        column_runner._direct_physical_inputs({
            "physical_inputs": {
                "liquid_feed_mol_s": [1.0, 2.0, 3.0],
                "vapor_feed_mol_s": [1.0, 2.0, 3.0, 4.0],
                "beds": 1,
                "intercoolers": 0.5,
            },
        }, config)


def test_worker_rejects_same_version_with_different_wheel_hash():
    engine = default_engine(required=True)
    with pytest.raises(CapabilityRefusal, match="SHA-256 mismatch"):
        verify_worker_identity({
            "wheel": engine.wheel,
            "sha256": "0" * 64,
            "commit": engine.commit,
            "python": engine.python,
        })


def test_worker_checks_all_installed_archive_hash_evidence(monkeypatch):
    engine = default_engine(required=True)
    real_distribution = importlib.metadata.distribution("epcsaft")

    class DistributionProxy:
        def __init__(self, archive_info):
            self.archive_info = archive_info

        def __getattr__(self, name):
            return getattr(real_distribution, name)

        def read_text(self, name):
            if name == "direct_url.json":
                return json.dumps({
                    "url": Path(engine.wheel).resolve().as_uri(),
                    "archive_info": self.archive_info,
                })
            return real_distribution.read_text(name)

    def check(archive_info):
        monkeypatch.setattr(
            column_config.importlib.metadata,
            "distribution",
            lambda name: DistributionProxy(archive_info),
        )
        return verify_worker_identity({
            "wheel": engine.wheel,
            "sha256": engine.sha256,
            "commit": engine.commit,
            "python": engine.python,
        })

    correct = check({"hashes": {"sha256": engine.sha256}})
    assert correct["archive_hash_status"] == "verified"
    absent = check({})
    assert absent["archive_hash_status"] == "verified_from_installed_contents"
    with pytest.raises(CapabilityRefusal, match="archive hash"):
        check({"hashes": {"sha256": "0" * 64}})
    with pytest.raises(CapabilityRefusal, match="archive hash fields conflict"):
        check({"hash": f"sha256={engine.sha256}", "hashes": {"sha256": "0" * 64}})


def test_run_column_retains_legacy_and_acceptance_outcomes(tmp_path, monkeypatch):
    def fake_run(df, run, case_source, method, thermo_model, settings):
        return {
            "case_id": str(df.index[run]),
            "success": True,
            "message": "solver terminated",
            "solver_iterations": 2,
            "final_mesh_nodes": 21,
            "capture_pct": 90.0,
            "raw_capture_pct": 90.0,
            "temperature_rmse_K": None,
            "boundary_residual_norm": 1e-8,
        }

    monkeypatch.setattr(benchmark, "_run_one_case", fake_run)
    result = run_column({
        "preset": "seven_state_legacy",
        "case": {"source": "C_cases_data", "id": "3C"},
        "execution": {"output_dir": str(tmp_path / "attempt")},
    })
    assert result["preset"] == "seven_state_legacy"
    assert result["solver"]["method"] == "single"
    assert result["execution"]["status"] == "completed"
    assert result["legacy_outcome"] == {"success": True, "message": "solver terminated"}
    assert result["numerical_acceptance"] == "not_evaluated"
    retained = json.loads((tmp_path / "attempt" / "attempt.json").read_text())
    assert retained["resolved_inputs"]["physical_input_sha256"]
    assert retained["source_identity"]["source_tree_sha256"]
    assert retained["source_identity"]["dirty_patch_sha256"]
    if not retained["source_identity"]["dirty"]:
        assert retained["source_identity"]["dirty_patch"] == ""


def test_legacy_success_does_not_imply_numerical_acceptance(monkeypatch):
    def fake_run(*args, **kwargs):
        return {"success": True, "message": "root failed; final IVP converged", "boundary_residual_norm": 0.2}

    monkeypatch.setattr(benchmark, "_run_one_case", fake_run)
    result = run_column({
        "preset": "seven_state_legacy",
        "case": {"source": "C_cases_data", "id": "3C"},
        "acceptance": {"boundary_residual_max": 0.01},
    })
    assert result["legacy_outcome"]["success"] is True
    assert result["numerical_acceptance"] == "rejected"
    assert result["solver"]["stages"] == {}


def test_capture_criterion_cannot_change_numerical_acceptance(monkeypatch):
    monkeypatch.setattr(benchmark, "_run_one_case", lambda *args, **kwargs: {
        "success": True,
        "message": "ok",
        "boundary_residual_norm": 0.0,
        "capture_error_pct": 50.0,
        "solver_stage_status": {"root": {"success": True}, "ivp": {"success": True}},
    })
    result = run_column({
        "preset": "seven_state_legacy",
        "case": {"source": "C_cases_data", "id": "3C"},
        "numerics": {"method": "single"},
        "acceptance": {"boundary_residual_max": 0.01, "capture_error_max_pct": 5.0},
    })
    assert result["numerical_acceptance"] == "accepted"
    assert result["observation_agreement"] == "rejected"


@pytest.mark.parametrize("jacobian_status,phase", [("capability_refusal", "worker_preparation"), (None, "solver")])
def test_run_column_retains_worker_capability_refusal(monkeypatch, jacobian_status, phase):
    monkeypatch.setattr(benchmark, "_run_one_case", lambda *args, **kwargs: {
        "success": False,
        "message": "Engine identity unavailable in worker",
        "failure_kind": "capability_refusal",
        "jacobian_status": jacobian_status,
    })
    result = run_column({
        "preset": "seven_state_legacy",
        "case": {"source": "C_cases_data", "id": "3C"},
    })
    assert result["execution"]["status"] == "failed"
    assert result["failure"]["kind"] == "capability_refusal"
    assert result["failure"]["phase"] == phase


def test_timeout_row_is_retained_as_timeout(monkeypatch):
    monkeypatch.setattr(benchmark, "_run_one_case", lambda *args, **kwargs: {
        "success": False,
        "message": "Benchmark subprocess exceeded subprocess_timeout_s=1",
        "jacobian_status": "subprocess_timeout",
    })
    result = run_column({"preset": "seven_state_legacy", "case": {"source": "C_cases_data", "id": "3C"}})
    assert result["execution"]["status"] == "timed_out"
    assert result["failure"]["kind"] == "timed_out"


def test_resume_reuses_matching_retained_attempt(tmp_path, monkeypatch):
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(True)
        return {"success": True, "message": "solver terminated", "boundary_residual_norm": 0.1}

    monkeypatch.setattr(benchmark, "_run_one_case", fake_run)
    output = tmp_path / "resume"
    request = {
        "preset": "seven_state_legacy",
        "case": {"source": "C_cases_data", "id": "3C"},
        "execution": {"output_dir": str(output)},
    }
    first = run_column(request)
    second = run_column({**request, "execution": {"output_dir": str(output), "resume": True}})
    assert first["attempt_id"] == second["attempt_id"]
    assert len(calls) == 1


def test_resume_rejects_changed_source_with_same_dirty_paths(tmp_path, monkeypatch):
    source = {
        "repository_root": str(tmp_path),
        "commit": "a" * 40,
        "dirty_paths": ["src/mea_absorption_column/column.py"],
        "dirty": True,
        "source_tree_sha256": "b" * 64,
        "source_file_sha256": {"src/mea_absorption_column/column.py": "c" * 64},
        "dirty_patch": "patch-a",
        "dirty_patch_sha256": "d" * 64,
    }
    changed = {**source, "source_tree_sha256": "e" * 64, "dirty_patch_sha256": "f" * 64}
    monkeypatch.setattr(column_runner, "_source_identity", iter((source, changed)).__next__)
    monkeypatch.setattr(benchmark, "_run_one_case", lambda *args, **kwargs: {
        "success": True, "message": "solver terminated", "boundary_residual_norm": 0.1,
    })
    request = {
        "preset": "seven_state_legacy",
        "case": {"source": "C_cases_data", "id": "3C"},
        "execution": {"output_dir": str(tmp_path / "resume")},
    }
    run_column(request)
    with pytest.raises(ConfigurationError, match="source identity mismatch"):
        run_column({**request, "execution": {"output_dir": str(tmp_path / "resume"), "resume": True}})


def test_thermodynamic_choice_preserves_unrelated_resolved_choices():
    request = {"preset": "seven_state_legacy",
               "case": {"source": "C_cases_data", "id": "3C"},
               "numerics": {"method": "scipy-bvp", "solver_settings": {"mesh_points": 11}}}
    baseline = resolve_column_config(request).as_dict()
    for thermo in ("epcsaft_neutral", "epcsaft_ionic", "epcsaft_reactive_nine"):
        changed = resolve_column_config({**request, "model": {"thermo_model": thermo}}).as_dict()
        for section in ("case", "numerics", "initialization", "acceptance", "execution", "dependencies"):
            assert changed[section] == baseline[section]
        assert {k: v for k, v in changed["model"].items() if k != "thermo_model"} == {
            k: v for k, v in baseline["model"].items() if k != "thermo_model"}


@pytest.mark.parametrize("thermo_model, settings, reason", [
    ("enrtl_local6", {}, "eNRTL requires the unstaged seven-state column"),
    ("enrtl_zhang2011", {}, "eNRTL requires the unstaged seven-state column"),
    ("epcsaft_reactive_nine", {"jacobian_mode": "native", "energy_model": "epcsaft"},
     "Native Jacobian is implemented only for unstaged scipy-bvp"),
    ("ideal_henry", {"intercooler_model": "pumparound_temperature_approach"},
     "requires explicit thermal_state_mode='temperature'"),
])
def test_seven_state_auto_staging_refuses_incompatible_cases(thermo_model, settings, reason):
    request = {
        "preset": "seven_state_legacy",
        "case": {"source": "NCCC_2017_cases", "id": "3A"},
        "model": {"thermo_model": thermo_model},
        "numerics": {"method": "scipy-bvp", "solver_settings": settings},
    }
    with pytest.raises(ConfigurationError, match=reason):
        resolve_column_config(request)
    resolve_column_config(request | {"case": {"source": "C_cases_data", "id": "3C"}})


@pytest.mark.parametrize("thermal_settings", [{}, {"thermal_state_mode": "temperature"}])
def test_seven_state_auto_staging_accepts_temperature_pumparound(thermal_settings):
    request = {
        "preset": "seven_state_legacy",
        "case": {"source": "NCCC_2017_cases", "id": "3A"},
        "model": {"thermo_model": "epcsaft_reactive_nine"},
        "numerics": {"method": "scipy-bvp", "solver_settings": {
            "intercooler_model": "pumparound_temperature_approach",
            "energy_model": "epcsaft",
            **thermal_settings,
        }},
    }
    config = resolve_column_config(request)
    assert config.model.layout == "seven_temperature"
    assert config.numerics.as_dict()["solver_settings"].get("thermal_state_mode") == thermal_settings.get("thermal_state_mode")


@pytest.mark.parametrize("suffix, message", [
    ("json", "physical_inputs must be a mapping"),
    ("csv", "Cannot read seven-state case bed counts"),
])
def test_seven_state_refuses_malformed_bed_counts(tmp_path, suffix, message):
    payload = json.loads(Path("analyses/bvp_solution_methods/input/case_3c.json").read_text())
    case = tmp_path / f"case.{suffix}"
    if suffix == "json":
        payload["physical_inputs"] = []
        case.write_text(json.dumps(payload))
    else:
        row = payload["model_input_row"] | {"Beds": float("inf")}
        case.write_text(",".join(("case_id", *row)) + "\n3C," + ",".join(map(str, row.values())) + "\n")
    with pytest.raises(ConfigurationError, match=message):
        resolve_column_config({
            "preset": "seven_state_legacy",
            "case": {"physical_input_file": str(case), "id": "3C"},
            "model": {"thermo_model": "enrtl_local6"},
            "numerics": {"method": "scipy-bvp"},
        })


def _cooled_request(tmp_path, physical=None, row=None, **request):
    payload = json.loads(Path("analyses/bvp_solution_methods/input/case_3c.json").read_text())
    payload["model_input_row"].update(Beds=3, Intercoolers=2)
    payload["model_input_row"].update(row or {})
    payload["physical_inputs"].update(physical or {})
    path = tmp_path / "case.json"
    path.write_text(json.dumps(payload))
    case = {"physical_input_file": str(path), **request.pop("case", {})}
    return {"preset": "twelve_state_conserved", "case": case, **request}


_COOLERS = {"intercooler_draw_fractions": [1., .6], "intercooler_return_temperatures_k": [312., 322.]}


def test_top_first_cooler_order_and_optional_override(tmp_path):
    config = resolve_column_config(_cooled_request(
        tmp_path, _COOLERS, case={"intercooling": {"intercooler_draw_fractions": [.7, .3]}},
    ))
    inputs = column_runner._resolved_inputs(config, column_runner._case_frame(config)[0])
    assert config.as_dict()["case"]["intercooling"] == {"intercooler_draw_fractions": [.7, .3]}
    grid, cooler_map = column_runner._conserved_grid(17.2, {"nodes": 5, "end_clustering": 1.}, inputs)
    assert grid[-1] == 17.2
    assert grid[4] == grid[5] and grid[9] == grid[10]
    assert cooler_map == {9: (.7, 312.), 4: (.3, 322.)}
    config = resolve_column_config(_cooled_request(tmp_path, row={"Intercoolers": 0}))
    inputs = column_runner._resolved_inputs(config, column_runner._case_frame(config)[0])
    assert "intercooling" not in config.case.as_dict()
    grid, cooler_map = column_runner._conserved_grid(17.2, {"nodes": 5}, inputs)
    np.testing.assert_array_equal(grid, 17.2*np.linspace(0, 1, 5))
    assert cooler_map == {}


@pytest.mark.parametrize("physical,row,request_data,match", [
    ({}, {}, {}, "one value per cooler"),
    (_COOLERS | {"intercooler_return_temperatures_k": [310.]}, {}, {}, "one value per cooler"),
    (_COOLERS | {"intercooler_draw_fractions": [-.1, 1.]}, {}, {}, "physical bounds"),
    (_COOLERS | {"intercooler_draw_fractions": [1.1, 1.]}, {}, {}, "physical bounds"),
    (_COOLERS | {"intercooler_return_temperatures_k": [280., 313.]}, {}, {}, "physical bounds"),
    (_COOLERS | {"intercooler_return_temperatures_k": [313., 393.15]}, {}, {}, "physical bounds"),
    (_COOLERS, {"Beds": 4}, {}, "Beds - 1"),
    *[(_COOLERS, {}, {"numerics": {"method": method}}, "Coolers require") for method in ("upwind", "central")],
    (_COOLERS, {}, {"numerics": {"solver_settings": {"source_homotopy_initial_step": .5,
                                                      "source_homotopy_min_step": .25}}}, "Coolers require"),
    (_COOLERS, {}, {"design": {"capture_target": .75, "scale_bounds": [.5, 2.], "initial_scale": 1.}}, "Coolers require"),
])
def test_intercooling_refusals(tmp_path, physical, row, request_data, match):
    request = _cooled_request(tmp_path, physical, row, **request_data)
    with pytest.raises(ConfigurationError, match=match):
        resolve_column_config(request)


def test_split_bed_seed_preserves_both_interface_states(tmp_path):
    config, prepared, scaling, lower, upper, _, path = _retained_profile_context(tmp_path)
    source = json.loads(path.read_text())
    metadata = dict(beds=2, intercooler_return_temperatures_k=[315.], intercooler_draw_fractions=[.8])
    for inputs in (source["resolved_inputs"], prepared["resolved_inputs"]):
        inputs["metadata"].update(metadata)
    profile = np.array(source["native_profile"]["state_matrix"]).repeat(2, axis=1)
    profile[4] = [320., 315., 340., 330.]
    source["native_profile"].update(grid=[0., 3., 3., 6.], state_matrix=profile.tolist())
    path.write_text(json.dumps(source))
    prepared["assembly"]["coordinate"] = [0., 1.5, 3., 3., 4.5, 6.]
    initial, prov = column_runner._retained_initial_profile(path, config, prepared, scaling, lower, upper)
    np.testing.assert_allclose(initial[4], [320., 317.5, 315., 340., 335., 330.])
    assert prov["intercooler_draw_fractions"] == [.8]
    prepared["resolved_inputs"]["metadata"]["intercooler_draw_fractions"] = [.9]
    with pytest.raises(ConfigurationError, match="do not match"):
        column_runner._retained_initial_profile(path, config, prepared, scaling, lower, upper)


def test_species_seed_checks_cooler_override_on_identical_grid(tmp_path):
    seed = tmp_path / "reduced.json"
    seed.write_text("{}")
    config = resolve_column_config(_cooled_request(
        tmp_path, _COOLERS, model={"film_model": "species_film"},
        numerics={"solver_settings": {"film_cells": 96, "film_rate_multiplier": FIT_A_FILM_RATE_MULTIPLIER}},
        initialization={"values": {"retained_profile": str(seed)}},
    ))
    inputs = column_runner._resolved_inputs(config, column_runner._case_frame(config)[0])
    old_config = config.as_dict()
    old_config["model"]["film_model"] = "finite_rate_film"
    original = json.loads(json.dumps(inputs))
    original["metadata"]["intercooler_draw_fractions"] = [.7, .6]
    seed.write_text(json.dumps({"numerical_acceptance": "accepted", "physical_acceptance": "accepted",
                                "config": old_config, "resolved_inputs": original,
                                "engine": {"actual_sha256": config.engine.sha256, "expected_commit": config.engine.commit}}))
    with pytest.raises(ConfigurationError, match="matched, accepted reduced-film"):
        column_runner._build_conserved_assembly(config, inputs)


@pytest.mark.parametrize("built_in, defect", [
    *((False, defect) for defect in (
        None, "hash", "relative_path", "mixed_roots", "physical_input_sha256",
        "solvent_identity", "feed_ids", "physical_input_basis", "symlink", "symlink_traversal",
        "dangling_symlink", "engine",
    )),
    (True, None), (True, "asset_hash"), (True, "missing_assets"),
])
def test_species_seed_checkout_identity(tmp_path, built_in, defect):
    request_path = (
        Path("analyses/bvp_solution_methods/results/runs/issue19_slice_b_intercooled/inputs")
        / "3C_33_species.request.json"
    )
    request = json.loads(request_path.read_text())
    source = Path(request["initialization"]["values"]["retained_profile"])
    request["dependencies"] = copy_declarations_for_pinned_engine(
        request["dependencies"]["thermodynamics_input"], request["dependencies"]["transport_input"],
        tmp_path / "declarations",
    )
    config = resolve_column_config(request)
    retained = json.loads(source.read_text())
    old_root = tmp_path / "previous_checkout"
    original_root = Path(retained["source_identity"]["repository_root"])
    retained["source_identity"]["repository_root"] = str(old_root)
    # This synthetic restart exercises the identity gate using the retained grid and state matrix.
    if defect != "engine":
        retained["engine"].update(actual_sha256=config.engine.sha256, expected_commit=config.engine.commit)
    if built_in:
        request["case"] = {"physical_input_file": "analyses/bvp_solution_methods/input/case_3c.json"}
        request["dependencies"] = {
            key: getattr(config.dependencies, key) for key in ("dataset", "thermal_reference", "references")
        }
        config = resolve_column_config(request)
        assert config.solvent is None and not config.dependencies.input_hashes
    retained["resolved_inputs"] = column_runner._resolved_inputs(config, column_runner._case_frame(config)[0])
    dependencies = config.as_dict()["dependencies"]

    def move_path(value):
        path = Path(value)
        return str(old_root / path.relative_to(column_runner._ROOT)) if path.is_relative_to(column_runner._ROOT) else value

    dependencies["dataset"] = move_path(dependencies["dataset"])
    dependencies["thermal_reference"] = move_path(dependencies["thermal_reference"])
    dependencies["references"] = [move_path(path) for path in dependencies["references"]]
    if not built_in:
        dependencies["thermodynamics_input"] = move_path(dependencies["thermodynamics_input"])
        dependencies["transport_input"] = move_path(dependencies["transport_input"])
        dependencies["input_hashes"] = {move_path(path): digest for path, digest in dependencies["input_hashes"].items()}
        path = next(iter(dependencies["input_hashes"]))
    assets = retained["dependencies"]["assets"]
    retained["dependencies"]["assets"] = {
        str(old_root / Path(path).relative_to(original_root)): digest for path, digest in assets.items()
    }
    if defect == "asset_hash":
        retained["dependencies"]["assets"][dependencies["thermal_reference"]] = "0" * 64
    elif defect == "missing_assets":
        del retained["dependencies"]["assets"]
    if defect == "hash":
        dependencies["input_hashes"][path] = "0" * 64
    elif defect == "relative_path":
        dependencies["input_hashes"][path + ".other"] = dependencies["input_hashes"].pop(path)
    elif defect == "mixed_roots":
        dependencies["input_hashes"][str(tmp_path / "another_checkout" / Path(path).relative_to(old_root))] = (
            dependencies["input_hashes"].pop(path)
        )
    elif defect == "dangling_symlink":
        link = Path(path)
        link.parent.mkdir(parents=True)
        link.symlink_to(tmp_path / "absent.json")
        assert link.is_symlink() and not link.exists()
    elif defect in ("symlink", "symlink_traversal"):
        relative = Path(path).relative_to(old_root)
        outside = tmp_path / "outside"
        external_file = outside / relative
        external_file.parent.mkdir(parents=True)
        external_file.touch()
        if defect == "symlink":
            link = old_root / relative.parts[0]
            link.parent.mkdir()
            link.symlink_to(outside / relative.parts[0], target_is_directory=True)
            escaped = Path(path)
        else:
            old_root.mkdir()
            (outside / "nested").mkdir()
            (old_root / "proxy").symlink_to(outside / "nested", target_is_directory=True)
            escaped = old_root / "proxy" / ".." / relative
            dependencies["input_hashes"][str(escaped)] = dependencies["input_hashes"].pop(path)
        assert escaped.resolve(strict=True) == external_file
    inputs = retained["resolved_inputs"]
    if not built_in:
        inputs["solvent_identity"] = {move_path(path): digest for path, digest in inputs["solvent_identity"].items()}
    if defect == "physical_input_sha256":
        inputs[defect] = "0" * 64
    elif defect == "solvent_identity":
        inputs[defect][next(iter(inputs[defect]))] = "0" * 64
    elif defect == "feed_ids":
        inputs[defect]["liquid"].reverse()
    elif defect == "physical_input_basis":
        inputs["metadata"][defect] = "different_basis"
    retained["config"]["dependencies"] = dependencies
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps(retained))
    config = resolve_column_config(request | {"initialization": {"values": {"retained_profile": str(seed)}}})
    inputs = column_runner._resolved_inputs(config, column_runner._case_frame(config)[0])
    if defect is None:
        assembly = column_runner._build_conserved_assembly(config, inputs)
        assert assembly["film_reference"] == retained
    else:
        message = "seed thermodynamic assets" if defect in ("asset_hash", "missing_assets") else "matched, accepted reduced-film"
        with pytest.raises(ConfigurationError, match=message):
            column_runner._build_conserved_assembly(config, inputs)
