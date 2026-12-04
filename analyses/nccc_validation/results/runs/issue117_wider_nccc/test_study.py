"""Check the independently transcribed feeds and packing observations."""

import numpy as np
import pytest
import run
from run import CASES, case_packet
from summarize import sources


def test_morgan_feeds_reconstruct_the_reported_total_mass():
    expected_flows = ((4912, 1500), (4600, 2000), (9534, 2502), (4733, 1966))
    for case, expected in zip(CASES[:4], expected_flows, strict=True):
        packet, _ = case_packet(case)
        physical = packet["physical_inputs"]
        actual = [
            np.dot(
                physical[f"{phase}_feed_mol_s"], packet[f"{phase}_molar_masses_kg_mol"]
            )
            * 3600
            for phase in ("liquid", "vapor")
        ]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
        assert physical["height_m"] == 12
        if case == "3D":
            assert packet["model_input_row"]["lean_solvent_temp_imputed"]
            assert physical["liquid_temperature_k"] == 318.15


def test_k4_retains_wet_gas_composition_and_cooler_order():
    packet, _ = case_packet("K4")
    physical = packet["physical_inputs"]
    gas_kg_h = (
        np.array(physical["vapor_feed_mol_s"])
        * packet["vapor_molar_masses_kg_mol"]
        * 3600
    )
    np.testing.assert_allclose(gas_kg_h.sum(), 2261, rtol=1e-12)
    raw_wet_fractions = np.array([0.1724, 0.0525, 0.7072, 0.0678])
    np.testing.assert_allclose(
        gas_kg_h / gas_kg_h.sum(),
        raw_wet_fractions / raw_wet_fractions.sum(),
        rtol=1e-12,
    )
    assert physical["intercooler_draw_fractions"] == [1.0, 2429.55 / 3343]
    np.testing.assert_allclose(
        physical["intercooler_return_temperatures_k"],
        [316.49, 316.48],
        rtol=0,
        atol=1e-12,
    )


def test_tap_counts_and_positions_agree_with_source_tables():
    _, taps = sources()
    assert [len(taps[case]) for case in ("1C", "7C", "1D", "4D", "K4", "3A")] == [
        5,
        5,
        8,
        8,
        0,
        12,
    ]
    position, temperature = zip(*taps["2D"], strict=True)
    assert position == (0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0)
    np.testing.assert_allclose(
        np.array(temperature) - 273.15, [70.5, 65.1, 61.3, 57.2, 52.9, 50.5, 49.8, 48.4]
    )


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (
            "2D",
            [
                ("reduced_65", 65, 1200),
                ("species_65", 65, 1200),
                ("reduced_129", 129, 1800),
            ],
        ),
        (
            "K4",
            [
                ("reduced_17", 17, 1200),
                ("reduced_33", 33, 1800),
                ("species_17", 17, 1800),
            ],
        ),
    ],
)
def test_replay_runs_independent_solve_before_rejected_attempt(
    monkeypatch, tmp_path, case, expected
):
    work = tmp_path / "attempts" / case
    coarse = work / expected[0][0] / "result/attempt.json"
    rejected = expected[-1][0]
    paths = (tmp_path / "case.json", tmp_path / "transport.json")
    calls = []

    def solve(directory, label, nodes, wall, case_paths, seed=None, species=False):
        assert directory == work
        assert case_paths == paths
        calls.append((label, nodes, wall, seed, species))
        if label == rejected:
            raise RuntimeError(f"Rejected {label}")
        return directory / label / "result/attempt.json"

    monkeypatch.setattr(run, "STUDY", tmp_path)
    monkeypatch.setattr(run, "case_packet", lambda case: ({}, {}))
    monkeypatch.setattr(run, "verify_bracket", lambda *args: paths)
    monkeypatch.setattr(run, "solve", solve)

    with pytest.raises(RuntimeError, match=f"Rejected {rejected}"):
        run.campaign(case)

    assert calls == [
        (label, nodes, wall, coarse if index else None, label.startswith("species_"))
        for index, (label, nodes, wall) in enumerate(expected)
    ]
