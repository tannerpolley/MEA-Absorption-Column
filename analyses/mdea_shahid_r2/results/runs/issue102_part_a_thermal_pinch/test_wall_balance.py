"""Catch a reversed or omitted wall source on the countercurrent energy balance."""
import numpy as np
import pytest

from run_thermal import ThermalColumn, balance_errors, r2


def test_wall_duty_on_nonuniform_grid(monkeypatch):
    z = np.array([0., 0.3, 1.5])
    # At D_i=46 mm and U_w=10, T_L-T_amb=5+2z gives
    # integral of q_w = (10)(pi)(0.046)(5z+z^2).
    exact_duty = 0.46 * np.pi * (5 * z + z**2)
    gas_h = 100. - 3 * z
    liquid_h = gas_h + 31. + exact_duty
    conserved = np.column_stack([0.03 + z * 0.001, 0.07 + z * 0.002,
                                 0.02 + z * 0.001, 0.01 + z * 0.002,
                                 liquid_h, gas_h, np.full_like(z, 4e6)])
    interphase = np.array([0.001, 0.002, 0.001, 0.002, -3., -3., 0.])
    monkeypatch.setattr(r2.Column, "node", lambda self, scaled: (conserved[0], interphase, {}))
    column = object.__new__(ThermalColumn)
    column.case = {"wall": 10, "ambient": 298.15}
    states = np.zeros((len(z), len(interphase)))
    states[:, 4] = (298.15 + 5 + 2 * z - r2.OFFSET[4]) / r2.SCALE[4]
    _, sources, diagnostics = zip(*(column.node(row) for row in states), strict=True)
    source_cells = np.diff(z)[:, None] * (np.array(sources[:-1]) + sources[1:]) / 2
    cells = np.diff(conserved, axis=0) - source_cells
    checks = balance_errors(z, conserved, cells, diagnostics, isothermal=False)
    assert checks["passed"]
    assert checks["cumulative_wall_duty_w"] == pytest.approx(exact_duty, abs=1e-8)
    assert np.all(source_cells[:, 4] > source_cells[:, 5])
    assert interphase[4] == -3.

    omitted_wall = [{"wall_w_m": 0.} for _ in z]
    rejected = balance_errors(z, conserved, cells, omitted_wall, isothermal=False)
    assert not rejected["passed"]
    assert rejected["energy_global_w"] == pytest.approx(exact_duty[-1], abs=1e-8)
