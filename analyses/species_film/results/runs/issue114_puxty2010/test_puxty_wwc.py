"""Regression checks for the Puxty-specific pressure and coefficient basis."""

from math import log

import pytest

import puxty_wwc as study


def test_published_apparatus_and_source_basis():
    rows = list(study.observations())
    assert {(row["temperature_K"], row["loading_mol_mol"]) for row in rows} == {
        (temperature, loading)
        for temperature in (313, 333)
        for loading in (0., .1, .25, .4, .5)
    }
    assert len(rows) == 10
    assert study.AREA == pytest.approx(.003275647, rel=1e-6)
    assert study.INLET_PA.tolist() == [0., 4000., 8000., 12000., 16000., 20000.]
    kg, molar_flow = study.gas_transport(313., 8.314462618, "reactor")
    standard_kg, standard_molar_flow = study.gas_transport(313., 8.314462618, "standard")
    assert molar_flow == pytest.approx(.0032446, rel=1e-4)
    assert kg == pytest.approx(8.6068e-6, rel=.03)
    assert standard_molar_flow / molar_flow == pytest.approx(313. / 273.15)
    assert standard_kg / kg == pytest.approx((313. / 273.15)**.85)


def test_axial_sweep_agrees_with_integrated_first_order_gas_balance():
    k = 3e-6  # mol/(m² s Pa)
    total_flow = .0033  # mol/s
    sweep = list(study.gas_sweep(lambda p: k * p, total_flow))
    assert sweep[0]["representative_co2_pressure_Pa"] == 0.
    assert sweep[0]["predicted_flux_mol_m2_s"] == 0.
    point = sweep[-1]
    p_in = point["inlet_pa"]
    p_out = point["predicted_outlet_pa"]
    p_total = study.ATM_PA
    co2_in = total_flow * p_in / p_total
    inert = total_flow - co2_in
    co2_out = inert * p_out / (p_total - p_out)
    assert p_out < p_in
    # Closed-form integral of dn/dz = -A k P n/(n + inert).
    assert inert * log(co2_out / co2_in) + co2_out - co2_in == pytest.approx(
        -study.AREA * k * p_total, rel=1e-6)
    assert point["predicted_flux_mol_m2_s"] == pytest.approx((co2_in - co2_out) / study.AREA)
    assert point["representative_co2_pressure_Pa"] == pytest.approx(
        (p_in - p_out) / log(p_in / p_out))


def test_log_mean_endpoint_limits():
    assert study.log_mean_pressure(100., 0.) == 0.
    assert study.log_mean_pressure(0., 100.) == 0.
    assert study.log_mean_pressure(100., 100.) == 100.
    assert study.log_mean_pressure(100., 100.00000001) == pytest.approx(100.000000005)
