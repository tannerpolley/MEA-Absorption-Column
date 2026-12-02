"""Check the controlled intervention on shared, fixed physical states."""
import numpy as np

from run import OUTPUT, _case_frame, _resolved_inputs, build_probe, read, resolve_column_config, sample


def check():
    baseline = OUTPUT / "attempts/fit_a_hot"
    config = resolve_column_config(read(baseline / "inputs.json")["request"])
    frame, _ = _case_frame(config)
    inputs = _resolved_inputs(config, frame)
    profile = np.asarray(read(baseline / "result.json")["result"]["profile"])
    archived = np.asarray(read(OUTPUT.parent / "issue105_energy/probes/7C/baseline_n33/result.json")["result"]["profile"])
    np.testing.assert_allclose(profile, archived, rtol=1e-9, atol=1e-9)
    assembly, driving, _, _ = build_probe(config, inputs, "fit_a", 1., "log_pressure", 1.)
    grid = assembly["coordinate"]
    original = sample(driving, profile)
    assert np.min(original["aronu_bulk_gap_pa"]) < 0 < np.min(original["jou_bulk_gap_pa"])
    samples = [0, 20, 24, 32]
    for source in ("aronu", "jou"):
        probe, shift, _, _ = build_probe(config, inputs, source, 1., "log_pressure", 1.)
        for i in samples:
            state, z = profile[:, i], grid[i]
            b_base, s_base, a_base = (np.asarray(value).ravel() for value in assembly["node"](z, state))
            b_test, s_test, a_test = (np.asarray(value).ravel() for value in probe["node"](z, state))
            kg = float(assembly["diagnostics"](state)[3][0])
            expected = np.zeros(5)
            expected[2] = kg * float(shift(state=state)["applied_offset_pa"])
            np.testing.assert_array_equal(b_test, b_base)
            np.testing.assert_array_equal(s_test, s_base)
            np.testing.assert_allclose(a_test - a_base, expected, rtol=1e-8, atol=1e-10)
        np.testing.assert_array_equal(
            np.asarray(probe["boundary"](profile[:, 0], profile[:, -1])),
            np.asarray(assembly["boundary"](profile[:, 0], profile[:, -1])),
        )
    print("Pass: retained fit A replay, opposite Aronu/Jou sign behavior, and change confined to CO2 gas-film residual.")


if __name__ == "__main__":
    check()
