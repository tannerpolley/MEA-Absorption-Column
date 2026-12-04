"""Result-level checks for the common-basis stripper screen."""

from pathlib import Path

import pytest

import run


@pytest.fixture(scope="module", params=run.MODELS)
def thermo(request):
    return run.Thermo(request.param)


@pytest.mark.filterwarnings("ignore:.*mea-working-313-15-to-353-15-k.*")
def test_bubble_pressure_and_steam_ratio(thermo):
    for pressure in run.PRESSURES:
        t, low, high = run.bubble(thermo, .48, pressure)
        assert low < 0 < high
        state = thermo.state(t, .48, pressure)
        assert state.co2_pa + state.water_pa == pytest.approx(pressure, abs=run.PRESSURE_TOL)
        assert state.steam_per_co2 == pytest.approx(
            state.water_pa / (pressure - state.water_pa), rel=5e-7)
        assert state.residual < 1e-8


@pytest.mark.filterwarnings("ignore:.*mea-working-313-15-to-353-15-k.*")
def test_energy_conservation_and_signs(thermo):
    p, t, lean, rich = 200_000., 393., .25, .47
    t_steam, _, _ = run.bubble(thermo, rich, p)
    lo, ref, hi = [run.duty(thermo, lean, rich, p, t, hx, t_steam) for hx in run.HX_APPROACHES]
    assert 0 < lo["q_sens_gj_t"] < ref["q_sens_gj_t"] < hi["q_sens_gj_t"]
    assert ref["q_des_gj_t"] > 0 and ref["q_vap_gj_t"] > 0
    assert lo["q_des_gj_t"] == hi["q_des_gj_t"]
    assert lo["q_vap_gj_t"] == hi["q_vap_gj_t"]
    # Reconstruct the change between streams without using the rich-hot intermediate.
    entering = thermo.liquid_h(t - 10, rich, p)
    leaving = (thermo.liquid_h(t, lean, p) +
               (rich - lean) * (thermo.gas_h(t) + ref["steam_mol_per_mol_co2"] *
                                run.water_latent(t_steam)))
    assert ref["q_total_gj_t"] == pytest.approx(
        (leaving - entering) * 1e-6 / ((rich - lean) * .044009), abs=2e-5)
    with pytest.raises(ValueError, match="Rich loading"):
        run.duty(thermo, rich, lean, p, t, 10, t_steam)


@pytest.mark.filterwarnings("ignore:.*mea-working-313-15-to-353-15-k.*")
def test_differential_matches_enthalpy_swing(thermo):
    t, a, p, da = 383., .40, 180_000., 1e-4
    exact = thermo.desorption(t, a - da, a + da, p) / (2 * da)
    direct = thermo.gas_h(t) - (thermo.liquid_h(t, a + da, p) -
                                thermo.liquid_h(t, a - da, p)) / (2 * da)
    assert thermo.heat(t, a, p) == pytest.approx(exact, abs=2)
    assert thermo.heat(t, a, p) == pytest.approx(direct, abs=2)


def test_zhang_quadrature_and_declared_domain():
    p, t, lean, rich = 200_000., 393., .31, .39
    coarse, fine = run.Thermo("Zhang"), run.Thermo("Zhang", points=24)
    for thermo in (coarse, fine):
        tb, _, _ = run.bubble(thermo, rich, p)
        result = run.duty(thermo, lean, rich, p, t, 15., tb)
        if thermo is coarse:
            reference = result
        assert result["q_total_gj_t"] == pytest.approx(reference["q_total_gj_t"], abs=.001)
        assert any(a < .05 and not s.in_validated_domain for (_, a, _), s in thermo.states.items())
        assert all(s.in_validated_domain for (_, a, _), s in thermo.states.items() if a >= .05)
    assert fine.heat(run.Z_MAX, .45, p) > 0
    assert max(t for t, _, _ in fine.states) <= run.Z_MAX


def test_models_share_case_pressure_loading_and_temperature_bases():
    rows = run.read_csv(Path(__file__).with_name("summary.csv"))
    dimensions = ("case", "loading_lean", "loading_rich", "pressure_pa",
                  "vapor_basis", "t_reboiler_k", "hx_approach_k")
    keys = [set(tuple(row[key] for key in dimensions) for row in rows if row["model"] == model)
            for model in run.MODELS]
    assert keys[0] == keys[1] == keys[2]
    assert len(keys[0]) == 90
    # The rich- and lean-side saturation checks answer different physical questions.
    reference = [row for row in rows if row["vapor_basis"] == "rich_bubble"]
    assert all(row["status"] == "pressure_closed" for row in reference)
    assert any(not row["lean_bubble_k"] and float(row["lean_bracket_high_defect_pa"]) < 0
               for row in reference)
    assert max(abs(float(row["heat_balance_error_gj_t"])) for row in reference) < 2e-5
