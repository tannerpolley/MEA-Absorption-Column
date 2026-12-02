"""Check the retained solution balances and the finite-resistance limiting case."""
import numpy as np

from htc import build
from solve import BASELINE, HERE, _build_conserved_assembly, read, setup, thermal


def check_htc_limit():
    _, _, config, inputs, _, _, _ = setup("htc", 0., HERE / "attempts")
    base = _build_conserved_assembly(config, inputs)
    probe, diagnostics, _ = build(config, inputs, 0.)
    baseline = read(BASELINE)["result"]
    grid, profile = np.asarray(baseline["grid"]), np.asarray(baseline["profile"])
    for i in (0, 16, 26, 32):
        z, u = grid[i], profile[:, i]
        for reference, actual in zip(base["node"](z, u), probe["node"](z, u), strict=True):
            np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-9)
        assert float(diagnostics(state=u)["interface_temperature_k"]) == u[4]

    u = profile[:, 16]
    fields = diagnostics(state=u)
    liquid = base["liquid"]
    state = np.r_[u[4], u[6], np.asarray(liquid.flow(u[0], u[1], inputs["parameters"][0])).ravel()]

    def enthalpy(args):
        return float(liquid(args)[-1])

    for index, expected in (
        (0, float(liquid.enthalpy_temperature_derivative(state))),
        (liquid.co2_input, float(fields["co2_liquid_partial_j_mol"])),
        (2 + liquid.feed_index[liquid.roles["water"]], float(fields["water_liquid_partial_j_mol"])),
    ):
        h = 1e-4 * state[index]
        shift = np.eye(len(state))[index] * h
        finite_difference = (enthalpy(state + shift) - enthalpy(state - shift)) / (2. * h)
        np.testing.assert_allclose(expected, finite_difference, rtol=1e-5)

    _, _, _, _, _, hydro = base["balance"](u[:8], u[8:11])
    cp = float(fields["liquid_cp_j_kg_k"] * fields["liquid_rho_kg_m3"] * hydro[0])
    np.testing.assert_allclose(cp, liquid.enthalpy_temperature_derivative(state), rtol=1e-9)
    computed_thickness = float(fields["bulk_co2_diffusivity_m2_s"] / fields["liquid_k_m_s"])
    np.testing.assert_allclose(computed_thickness, float(base["diagnostics"](state=u)["thickness"]), rtol=1e-12)
    print("Pass: zero-resistance recovery, native liquid caloric slopes and liquid k_L basis.")


def check_endpoints():
    summary = read(HERE / "summary.json")["attempts"]
    endpoints = {row["attempt"]: row for row in summary if row["amplitude"] == 1. and row["accepted"]}
    for mode in ("aronu_linear_pressure", "aronu_log_pressure", "pas", "htc"):
        if mode == "htc":
            assert any(row["mode"] == mode for row in endpoints.values())
        else:
            path = read(HERE / "attempts" / mode / "path.json")
            assert path["last_accepted_amplitude"] == 1.
    assert "pas_direct" in endpoints
    for name, row in endpoints.items():
        path = HERE / row["result_file"]
        inputs = read(path.parent / "inputs.json")
        tolerance = inputs["request"]["numerics"]["solver_settings"]["tolerance"]
        record = read(path)
        assert row["scaled_residual_inf"] <= tolerance
        assert row["scaled_bound_violation_inf"] == 0.
        assert row["energy_source_mismatch_w_m"] == 0.
        gap = np.array([row["model_co2_gap_mol_s"], row["model_water_gap_mol_s"],
                        1000. * row["enthalpy_out_minus_in_kw"]])
        defects = np.asarray(record["result"]["defects"])
        expected_gap = (defects[[2, 3, 5]] - defects[[0, 1, 4]]).sum(axis=1)
        np.testing.assert_allclose(gap, expected_gap, rtol=0., atol=1e-8)
        if row["mode"] == "htc":
            energy_scale = record["scaling"]["algebraic_scale"][-1]
            assert row["max_interface_balance_w_m2"] <= tolerance * energy_scale + 1e-8
        print(f"Pass: {name}, max scaled residual {row['scaled_residual_inf']:.3g}, conservation verified.")

    a = endpoints["pas_direct"]
    b = next(row for name, row in endpoints.items() if name.startswith("pas/"))
    fields = ["capture_pct", *(key for key in a if key.startswith("liquid_") and key.endswith("m_c"))]
    np.testing.assert_allclose([a[key] for key in fields], [b[key] for key in fields], rtol=0., atol=0.005)
    print("Pass: direct PAS and continued PAS agree at the printed capture and tap precision.")

    tables, _, _ = thermal.isotherms(merge_inverted=True)
    for curve in tables["aronu"]:
        assert np.all(np.diff(curve(curve.x)) > 0.)
    print("Pass: retained Aronu continuation uses strictly increasing isotherm knots.")


if __name__ == "__main__":
    check_htc_limit()
    check_endpoints()
