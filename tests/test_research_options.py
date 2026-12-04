"""Configuration checks never evaluate an absorber or import its runtime."""
import importlib.util
import csv
import json
from pathlib import Path
from runpy import run_path
import sys
from types import SimpleNamespace
from dataclasses import make_dataclass

import pytest

spec = importlib.util.spec_from_file_location("research_options", Path(__file__).parents[1] / "src/mea_absorption_column/research.py")
research = importlib.util.module_from_spec(spec)
spec.loader.exec_module(research)


def selection():
    return dict(formulation="seven_state", thermo_model="epcsaft_reactive_nine", film_model="enhancement_factor", method="scipy-bvp")


def test_resolve_preserves_choices_and_input():
    original = selection()
    result = research.resolve_config(original)
    assert result["solver_settings"] == {"co2_mass_transfer_model": "enhancement_factor"}
    assert original == selection()
    for patch in ({"solver_settings": {"liquid_density_source": "solved_state"}}, {"solver_settings": {"enhancement_type": "typo"}}, {"method": "typo"}, {"formulation": "coupled"}, {"thermo_model": "enrtl"}, {"settings": {"typo": 1}}, {"cases": {"c_case_limit": -1}}, {"solver_settings": {"co2_mass_transfer_model": "reactive_film_linearization"}}):
        with pytest.raises(research._column_api().ConfigurationError):
            research.resolve_config(original | patch)


_NCCC_3A = {"nccc_dataset": "2017", "nccc_case_ids": ["3A"], "c_case_limit": 0, "srp_case_limit": 0}


@pytest.mark.parametrize("model, film, solver, settings, message", [
    ("enrtl_local6", "enhancement_factor", {}, {}, "eNRTL requires the unstaged"),
    ("enrtl_zhang2011", "enhancement_factor", {}, {"staged_beds": "auto"}, "eNRTL requires the unstaged"),
    ("epcsaft_reactive_nine", "enhancement_factor", {"jacobian_mode": "native"}, {}, "Native Jacobian"),
    ("ideal_henry", "reactive_film_linearization", {
        "reactive_film_linearization": [[0., 1.], [1., 1.], [1., 1.]],
    }, {}, "reactive_film_linearization requires unstaged"),
    *[("epcsaft_reactive_nine", "enhancement_factor", {
        "intercooler_model": "pumparound_temperature_approach", "thermal_state_mode": "enthalpy",
    }, options, "requires explicit thermal_state_mode") for options in ({}, {"staged_beds": True})],
])
def test_flat_seven_state_refuses_incompatible_staging(model, film, solver, settings, message):
    request = selection() | {"thermo_model": model, "film_model": film,
                             "solver_settings": solver, "settings": settings, "cases": _NCCC_3A}
    with pytest.raises(research._column_api().ConfigurationError, match=message):
        research.resolve_config(request)
    research.resolve_config(request | {"cases": _NCCC_3A | {"nccc_case_ids": ["3C"]}})


def test_flat_seven_state_pumparound_uses_runtime_thermal_default():
    solver = {"intercooler_model": "pumparound_temperature_approach"}
    request = selection() | {"cases": _NCCC_3A, "solver_settings": solver}
    assert "thermal_state_mode" not in research.resolve_config(request)["solver_settings"]
    with pytest.raises(research._column_api().ConfigurationError, match="requires explicit thermal_state_mode"):
        research.resolve_config(request | {"thermo_model": "ideal_henry"})


def test_flat_seven_state_pumparound_refuses_malformed_reactive_dataset():
    request = selection() | {"cases": _NCCC_3A, "solver_settings": {
        "intercooler_model": "pumparound_temperature_approach", "reactive_dataset": [],
    }}
    with pytest.raises(research._column_api().ConfigurationError, match="Cannot check seven-state staging"):
        research.resolve_config(request)


def test_flat_seven_state_staging_respects_case_limits():
    request = selection() | {"thermo_model": "enrtl_local6",
                             "cases": _NCCC_3A | {"nccc_case_limit": 0, "c_case_limit": 1}}
    research.resolve_config(request)
    with pytest.raises(research._column_api().ConfigurationError, match=r"Unknown NCCC_2017_cases case id"):
        research.resolve_config(request | {"cases": _NCCC_3A | {"nccc_case_limit": 1}})


def test_preview_does_not_execute(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.toml"
    path.write_text('\n'.join(f'{key} = "{value}"' for key, value in selection().items()))
    monkeypatch.setattr(research, "run_research", lambda _: pytest.fail("Preview executed"))
    research.main([str(path)])
    assert json.loads(capsys.readouterr().out)["selection"]["method"] == "scipy-bvp"


def test_cli_lists_implemented_capabilities_and_limits(capsys):
    research.main(["--list-options"])
    choices = json.loads(capsys.readouterr().out)
    assert choices["default_preset"] == "twelve_state_conserved"
    assert choices["twelve_state_methods"] == ["trapezoidal", "central", "upwind"]
    assert choices["conserved_methods"] == ["trapezoidal", "central", "upwind", "shooting", "collocation"]
    twelve = choices["twelve_state_conserved"]
    assert twelve["default_method"] == "trapezoidal"
    assert set(twelve["thermo_model"]) == {"reactive_epcsaft", "mathematical_neutral", "enrtl_zhang2011", "enrtl_local6"}
    assert set(twelve["film_model"]) == {"equilibrium_manifold", "finite_rate_film", "enhancement_reference", "species_film"}
    assert set(twelve["initialization"]) == {"case_declared_native_inputs", "linear_absorption"}
    assert "cooled species_film" in twelve["case.intercooling"]
    assert "upwind or trapezoidal" in twelve["design"]
    assert "resume and retry" in twelve["declared_limits"]["execution"]
    assert choices["seven_state_legacy"]["film_model"] == ["enhancement_factor"]


def test_capability_matrix_checks_current_presets(tmp_path):
    script = Path(__file__).parents[1] / "analyses/research_options/scripts/check_capabilities.py"
    output = tmp_path / "matrix"
    assert run_path(str(script))["main"]([str(output)]) == 0
    with (output / "resolution.csv").open(newline="") as stream:
        rows = {row["case"]: row for row in csv.DictReader(stream)}
    for label in (
        "linear_absorption", "mathematical_neutral", "3C-split_17_cooled_species",
        "enrtl_zhang2011/species_film", "enrtl_local6/declared density", "upwind/design",
    ):
        assert rows[label]["resolution"] == "resolves"
        assert rows[label]["resolved_config_sha256"]
    for label in (
        "3A_17/upwind", "enrtl_local6/solved density", "seven/case.intercooling", "central/design",
        "seven/staged/enrtl_local6", "seven/staged/enrtl_zhang2011", "seven/staged/native Jacobian",
        "seven/staged/pumparound enthalpy",
    ):
        assert rows[label]["resolution"] == "refuses"
        assert rows[label]["reason"]
    assert rows["enrtl_local6/declared density"]["resolved_config_sha256"] == (
        rows["enrtl_local6/explicit density"]["resolved_config_sha256"]
    )


def test_preview_resolves_declarations_without_a_case_table(tmp_path, capsys):
    directory = Path(__file__).parents[1] / "analyses/bvp_solution_methods/input/issue85/column"
    path = tmp_path / "mathematical.toml"
    path.write_text(
        f'[dependencies]\nthermodynamics_input = "{directory / "thermodynamics.json"}"\n'
        f'transport_input = "{directory / "transport.json"}"\n'
        '[numerics.solver_settings]\nquadrature_points = 129\n'
    )
    research.main([str(path)])
    assert json.loads(capsys.readouterr().out)["selection"]["model"]["thermo_model"] == "mathematical_neutral"


def test_execution_forwards_and_retains_settings(tmp_path, monkeypatch):
    received = []
    Settings = make_dataclass("Settings", [(key, object) for key in ("methods", "thermo_models", "output_dir", "solver_settings")])
    fake = SimpleNamespace(BenchmarkSettings=Settings, run_benchmark=lambda settings: received.append(settings))
    monkeypatch.setitem(sys.modules, "mea_absorption_column.benchmark", fake)
    output = tmp_path / "new-results"
    config = selection() | {"output_dir": str(output)}
    research.run_research(config)
    assert received[0].thermo_models == ("epcsaft_reactive_nine",)
    assert received[0].solver_settings["co2_mass_transfer_model"] == "enhancement_factor"
    record = json.loads((output / "research_config.json").read_text())
    assert record["benchmark_settings"]["methods"] == ["scipy-bvp"]
    with pytest.raises(FileExistsError):
        research.run_research(config)
    assert len(received) == 1


def test_conserved_routes_exact_kwargs(monkeypatch):
    received = []
    def collocate(*, node, scheme):
        received.append((node, scheme))
        return {"accepted": False}
    def reduced(*, model, method):
        received.append((model, method))
        return {"accepted": False}
    monkeypatch.setitem(sys.modules, "mea_absorption_column.BVP.Methods.Casadi_Collocation", SimpleNamespace(solve_conservative_collocation=collocate))
    monkeypatch.setitem(sys.modules, "mea_absorption_column.BVP.Methods.Conserved_Reduction", SimpleNamespace(solve_reduced_bvp=reduced))
    for method in ("trapezoidal", "central", "upwind"):
        research.run_conserved({"node": "explicit"}, method)
    for method in ("shooting", "collocation"):
        research.run_conserved({"model": "explicit"}, method)
    assert received == [("explicit", name) for name in ("trapezoidal", "central", "upwind", "shooting", "collocation")]
    with pytest.raises(TypeError):
        research.run_conserved({"typo": 1}, "central")


def test_conserved_failure_is_retained(tmp_path, monkeypatch):
    def factory(config):
        assert config["thermo_model"] == "custom"
        raise ValueError("invalid problem")
    monkeypatch.setitem(sys.modules, "study_builder", SimpleNamespace(build=factory))
    output = tmp_path / "failed"
    config = dict(formulation="conserved", thermo_model="custom", film_model="custom", method="central", problem_factory="study_builder:build", output_dir=str(output))
    with pytest.raises(ValueError, match="invalid problem"):
        research.run_research(config)
    assert json.loads((output / "failure.json").read_text())["error"] == "ValueError"
