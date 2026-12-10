"""Continuation and admission regressions for the mixed-film B31B campaign."""

from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path
import subprocess

import numpy as np
import pytest

from mea_absorption_column.Flowsheet.economic_opt import EconomicNLP, EconomicProblem, warm_blocks


@pytest.fixture(scope="module")
def campaign():
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1]))
        return import_module("analyses.economic_optimization.scripts.issue132_mixed_film_eo.run")


def test_exact_winner_survives_later_same_branch_certificate(campaign, tmp_path):
    spec = asdict(EconomicProblem("stage3_full_7dof", **campaign.MIXED, flash_branch="subcooled"))
    record = {"attempts": [
        dict(attempt_id="stage3/1/1", flash_branch="subcooled", accepted=True,
             objective=47. / 50., c_cap_usd_per_t=47., specification=spec, blocks={"mea": [12.]}),
    ]}
    campaign.select(record)
    record["attempts"].extend([
        dict(attempt_id=f"stage3/1/{index}", flash_branch=branch, accepted=False,
             objective=49. / 50., c_cap_usd_per_t=49., specification=spec, blocks={"mea": [14.]},
             flash_incipience=True, kkt_accepted=True, plant_accepted=True,
             flash_phase_stable=branch == "subcooled", failure_signature=["flash_incipience_requires_one_sided_check"])
        for index, branch in enumerate(("flashing", "subcooled"), 2)
    ])
    campaign.select(record)
    path = tmp_path / "stage3.json"
    campaign.paper.atomic_json(path, record)
    reloaded = campaign.paper.read_json(path)
    later = reloaded["attempts"][2]
    assert later["accepted"]
    assert later["flash_boundary_attempt_ids"] == {"flashing": "stage3/1/2", "subcooled": "stage3/1/3"}
    assert campaign.selected_attempt(reloaded)["c_cap_usd_per_t"] == 47.
    continuation = campaign.continuation(reloaded)
    assert continuation["attempt_id"] == "stage3/1/1"
    assert continuation["result"]["blocks"] == {"mea": [12.]}
    assert campaign.branch_seed([reloaded], "subcooled", None) == continuation


@pytest.mark.parametrize(("cap", "peaks", "expected"), [
    (.8, (.79, .76), "admitted_canonical"),
    (1., (.83, .94), "seed_evidence"),
    (.8, (.83, .79), None),
    (1., (.76, .79), None),
])
def test_mixed_preflight_admission(campaign, cap, peaks, expected):
    problem = EconomicProblem("preflight", f_flood_max=cap, **campaign.MIXED)
    spec = campaign.paper._json_value(asdict(problem))
    attempt = dict(attempt_id="preflight/1/1", accepted=True, flash_branch="flashing",
                   design=dict(zip(campaign.DESIGN_NAMES, problem.design, strict=True)), specification=spec,
                   reynolds_regime_accepted=dict.fromkeys(campaign.BEDS, True),
                   re_l_branch={bed: {"all": {"flood_max": peak}}
                                for bed, peak in zip(campaign.BEDS, peaks, strict=True)})
    record = dict(attempts=[attempt], selected_attempt_id=attempt["attempt_id"])
    actual = campaign.admission(record)
    if expected is None:
        assert actual is None
    else:
        assert actual["admission_status"] == expected
        assert actual["flood_violation_at_0p80"] == pytest.approx(
            dict(zip(campaign.BEDS, (max(0., peak - .8) for peak in peaks), strict=True)))
        spec["absorber_film"] = "enhancement_reference"
        assert campaign.admission(record) is None


@pytest.mark.parametrize(("nodes", "timeout"), [(17, 600.), (33, 900.)])
def test_deadline_preserves_worker_checkpoint(campaign, monkeypatch, tmp_path, nodes, timeout):
    def expire(command, *, timeout, **_):
        request, result = map(Path, command[-2:])
        assert timeout == expected
        assert campaign.paper.read_json(request)["ipopt_wall_limit_s"] == .9 * expected
        campaign.paper.atomic_json(result.with_suffix(".checkpoint-1.json"), {"blocks": {"mea": [12.]}})
        raise subprocess.TimeoutExpired(command, timeout)

    expected = timeout
    monkeypatch.setattr(campaign.subprocess, "run", expire)
    attempt = campaign.branch_attempt(
        tmp_path, dict(model="P0", case_id="test", generation=1, attempts=[]),
        EconomicProblem("preflight", nodes=(nodes, nodes), **campaign.MIXED), None,
    )
    assert attempt["status"] == "Branch_Wall_Deadline"
    assert not attempt["accepted"]
    assert attempt["checkpoints"] == [{"blocks": {"mea": [12.]}}]


@pytest.mark.parametrize("bad", [{"quadrature_points": 5.0}, {"quadrature_points": True},
                                {"quadrature_points": 1}, {"mea_diffusivity_anchors": 1}])
def test_film_settings_validation(bad):
    with pytest.raises(ValueError):
        EconomicProblem("preflight", **bad)


def test_warm_mixed_film_refresh_preserves_bulk_and_closes_interfaces(campaign):
    source = campaign.historical("P0", "preflight")
    initial = source["result"]
    transport = campaign.paper.read_json(campaign.paper.TRANSPORT)["physical_inputs"]
    problem = EconomicProblem("stage3_full_7dof", **campaign.MIXED, nodes=(33, 33), quadrature_points=9,
                              mea_diffusivity_anchors=True)
    dataset = campaign.MODELS["P0"]
    legacy = EconomicNLP(dataset, transport, problem, seed=initial)
    nlp = EconomicNLP(dataset, transport, problem, seed=initial, seed_specification=source["specification"])
    expected = warm_blocks(initial, problem.nodes)
    loop = nlp.loop
    absorber_inlet = loop.absorber_inlet(expected["mea"][0], problem.design[0], expected["blower_outlet_temperature"][0])
    for name, column, inlet, scales, sign in (
        ("absorber", loop.absorber, absorber_inlet, [.004 * 1.25e-4, .004, .2, 5e4], 1),
        ("stripper", loop.stripper.column, loop.stripper.column.nominal, [.003 * 1.1e-4, .003, .03, 7e3], -1),
    ):
        profile = loop.seed[name]
        np.testing.assert_array_equal(legacy.loop.seed[name], expected[name])
        np.testing.assert_array_equal(profile[:8], expected[name][:8])
        assert not np.array_equal(profile[8:], expected[name][8:])
        assert np.any(sign * profile[8] > 0.)
        for z, point in zip(column.grid, profile.T, strict=True):
            for function, args in ((column.node, (inlet,)),
                                   (column._variable_area_functions[0], (np.r_[np.asarray(inlet).ravel(), column.area],))):
                algebraic = np.asarray(function(z, point, *args)[2]).ravel()
                assert np.max(np.abs(algebraic[1:] / scales)) < 1e-7
        assert column._inputs["quadrature_points"] == 9
        assert column._inputs["mea_diffusivity_anchors"] is True
        np.testing.assert_array_equal(warm_blocks(initial, problem.nodes)[name], expected[name])
    for name in expected.keys() - set(campaign.BEDS):
        np.testing.assert_array_equal(loop.seed[name], expected[name])
