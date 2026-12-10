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


def test_recheck_recovers_without_overwriting_and_rejects_stale_result(campaign, monkeypatch, tmp_path):
    problem = EconomicProblem("preflight", **campaign.MIXED, flash_branch="flashing")
    opposite = replace(problem, flash_branch="subcooled")
    spec_f = campaign.paper._json_value(asdict(problem))
    spec_s = campaign.paper._json_value(asdict(opposite))
    record = dict(
        case_id="P0_recheck_test", case="recheck_test", model="P0", generation=1, state="running",
        provenance=dict(source_sha256={"analyses/economic_optimization/scripts/issue132_mixed_film_eo/run.py": "abc"},
                        worker_sha256="w"),
        attempts=[
            dict(attempt_id="P0_recheck_test/1/1", flash_branch="flashing", accepted=False,
                 objective=1.0, c_cap_usd_per_t=50.0, specification=spec_f,
                 design=dict(zip(campaign.DESIGN_NAMES, problem.design, strict=True)),
                 blocks={"mea": [12.]}, flash_incipience=True, kkt_accepted=True, plant_accepted=True,
                 flash_phase_stable=False, failure_signature=["flash_incipience_requires_one_sided_check"]),
            dict(attempt_id="P0_recheck_test/1/2", flash_branch="subcooled", accepted=False,
                 objective=1.2, c_cap_usd_per_t=60.0, specification=spec_s,
                 flash_incipience=False, kkt_accepted=False, plant_accepted=False,
                 failure_signature=["failed"]),
        ],
        previous_runs=[], starts=[spec_f, spec_s], seed_ids=[None, None], reference_absorber_start=False,
    )
    # Pre-seed an interrupted recheck attempt 3 with a matching execution_id and log.
    req3, res3, log3 = campaign.branch_paths(tmp_path, "P0_recheck_test/1/3")
    req3.parent.mkdir(parents=True, exist_ok=True)
    campaign.paper.atomic_json(req3, {"execution_id": "exec-orig"})
    campaign.paper.atomic_json(res3, {
        "execution_id": "exec-orig", "status": "Solve_Succeeded", "accepted": False,
        "flash_incipience": True, "kkt_accepted": True, "plant_accepted": True,
        "flash_phase_stable": True, "objective": 1.0, "c_cap_usd_per_t": 50.0,
        "blocks": {"mea": [12.]},
        "failure_signature": ["flash_incipience_requires_one_sided_check"],
    })
    log3.write_text("original-recheck-log\n", encoding="utf-8")
    campaign.paper.atomic_json(tmp_path / "attempts" / "P0_recheck_test.json", record)

    def forbid_launch(*_args, **_kwargs):
        raise AssertionError("Interrupted recheck must recover without relaunching worker")

    monkeypatch.setattr(campaign.subprocess, "run", forbid_launch)
    out = campaign.run_case(tmp_path, "P0", "recheck_test", [(problem, None), (opposite, None)], record["provenance"])
    assert len(out["attempts"]) == 3
    assert log3.read_text(encoding="utf-8") == "original-recheck-log\n"
    assert out["attempts"][2]["status"] == "Solve_Succeeded"

    # A failing worker relaunch must never accept a stale passing result file on disk.
    rec_fail = dict(model="P0", case_id="P0_stale", generation=1, attempts=[])
    _, stale_res, _ = campaign.branch_paths(tmp_path, "P0_stale/1/1")
    stale_res.parent.mkdir(parents=True, exist_ok=True)
    campaign.paper.atomic_json(stale_res, {
        "execution_id": "stale-exec", "status": "Solve_Succeeded", "accepted": True, "failure_signature": [],
    })

    def fail_worker(command, **_kwargs):
        # Simulate a crashed worker that exits nonzero and leaves a stale-id result behind.
        campaign.paper.atomic_json(Path(command[-1]), {
            "execution_id": "stale-exec", "status": "Solve_Succeeded", "accepted": True, "failure_signature": [],
        })
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(campaign.subprocess, "run", fail_worker)
    failed = campaign.branch_attempt(tmp_path, rec_fail, problem, None)
    assert failed["accepted"] is False
    assert failed["status"] == "Branch_Worker_Failed"


def test_summary_coarse_includes_reference_init_recovery(monkeypatch):
    import sys

    scripts = Path(__file__).resolve().parents[1] / "analyses" / "economic_optimization" / "scripts" / "issue132_mixed_film_eo"
    monkeypatch.syspath_prepend(str(scripts))
    for name in ("run", "summarize"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    summary_mod = import_module("summarize")

    def make_case(cost, attempt_id):
        attempt = dict(attempt_id=attempt_id, accepted=True, objective=cost / 50., c_cap_usd_per_t=cost)
        return dict(attempts=[attempt], selected_attempt_id=attempt_id)

    cases = {
        ("PAS_prime_SO", "mixed_stage3"): make_case(49.0, "primary/1/1"),
        ("PAS_prime_SO", "mixed_stage3_start_high_reference_init"): make_case(47.0, "recovery/1/1"),
    }
    chosen = summary_mod.coarse(cases, "PAS_prime_SO", "mixed")
    assert chosen["attempt_id"] == "recovery/1/1"
    assert chosen["c_cap_usd_per_t"] == 47.0


def test_worker_stamps_execution_and_driver_hashes_on_success_and_error(campaign, monkeypatch, tmp_path):
    spec = campaign.paper._json_value(asdict(EconomicProblem("preflight", **campaign.MIXED)))
    expected_driver = campaign.paper._sha(Path(campaign.__file__))

    class FakeNLP:
        def __init__(self, *_args, **_kwargs):
            pass

        def solve(self):
            return {"status": "Solve_Succeeded", "accepted": True, "failure_signature": []}

    req_ok, res_ok = tmp_path / "ok.request.json", tmp_path / "ok.result.json"
    campaign.paper.atomic_json(req_ok, {"model": "P0", "specification": spec, "seed": None,
                                        "ipopt_wall_limit_s": 10.0, "execution_id": "exec-ok"})
    monkeypatch.setattr(campaign, "EconomicNLP", FakeNLP)
    campaign.worker(req_ok, res_ok)
    ok_payload = campaign.paper.read_json(res_ok)
    assert ok_payload["status"] == "Solve_Succeeded"
    assert ok_payload["execution_id"] == "exec-ok"
    assert ok_payload["driver_sha256"] == expected_driver
    assert ok_payload["worker_sha256"]

    class FailingNLP:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("injected solver failure")

    req_err, res_err = tmp_path / "err.request.json", tmp_path / "err.result.json"
    campaign.paper.atomic_json(req_err, {"model": "P0", "specification": spec, "seed": None,
                                         "ipopt_wall_limit_s": 10.0, "execution_id": "exec-err"})
    monkeypatch.setattr(campaign, "EconomicNLP", FailingNLP)
    campaign.worker(req_err, res_err)
    err_payload = campaign.paper.read_json(res_err)
    assert err_payload["status"] == "RuntimeError"
    assert err_payload["accepted"] is False
    assert err_payload["execution_id"] == "exec-err"
    assert err_payload["driver_sha256"] == expected_driver
    assert err_payload["worker_sha256"]


def test_provenance_resolves_recorded_commit_and_unknown_hashes(campaign, monkeypatch):
    import sys

    scripts = Path(__file__).resolve().parents[1] / "analyses" / "economic_optimization" / "scripts" / "issue132_mixed_film_eo"
    monkeypatch.syspath_prepend(str(scripts))
    for name in ("run", "summarize"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    summary_mod = import_module("summarize")

    head = subprocess.check_output(
        ["git", "-C", str(campaign.ROOT), "rev-parse", "HEAD"], text=True,
    ).strip()
    driver_key = "analyses/economic_optimization/scripts/issue132_mixed_film_eo/run.py"
    real_prov = campaign.provenance("P0")
    head_driver_sha = real_prov["source_sha256"][driver_key]
    cases = {
        ("P0", "fresh_case"): {
            "provenance": real_prov,
            "attempts": [
                {"attempt_id": "fresh/1/1", "worker_sha256": real_prov["worker_sha256"],
                 "driver_sha256": head_driver_sha},
                {"attempt_id": "fresh/1/2", "worker_sha256": real_prov["worker_sha256"],
                 "driver_sha256": "0" * 64},
            ],
        },
    }
    prov = summary_mod.build_case_provenance(cases)["P0_fresh_case"]
    assert prov["source_revisions"][driver_key] == head
    assert prov["attempt_execution"][0]["inferred_driver_revision"] == head
    assert prov["attempt_execution"][0]["driver_attribution"] == "recorded_by_worker"
    assert prov["attempt_execution"][1]["inferred_driver_revision"] == "unknown"



