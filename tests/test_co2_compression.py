"""Native caloric bounds, compression balances, and commercial EO guards."""

from dataclasses import replace
from importlib import import_module
import json
from pathlib import Path
import sys

import casadi as ca
import numpy as np
import pytest

from mea_absorption_column.Flowsheet.compression import (
    COOLER_TEMPERATURES, DELIVERY_PA, DRY_START_PA, DRY_WATER_FRACTION, MAX_DISCHARGE_K,
    SUCTION_BOUNDS_PA, SUCTION_TEMPERATURES, CompressionTrain,
)
from mea_absorption_column.Flowsheet.economic_opt import DESIGN_BOUNDS, DESIGN_NAMES, EconomicNLP, EconomicProblem
from mea_absorption_column.Flowsheet.units import CONDENSER_TEMPERATURE, condenser_tie_line
from mea_absorption_column.Thermodynamics.reactive_bundle import (
    PAS_PRIME, PAS_PRIME_SO, engine_condenser_liquid, engine_pure_water_liquid, engine_stripper_vapor,
)
from mea_absorption_column.Thermodynamics.solvent_inputs import NativeEvaluationFailure
from mea_absorption_column.economics import CaptureIslandBoundary

ROOT = Path(__file__).resolve().parents[1]
ATTEMPTS = ROOT / "analyses/economic_optimization/results/runs/paper2_b31b_cost_opt/attempts"
P0 = ROOT / "analyses/species_film/results/runs/issue120_pas_prime_absorber/inputs/P0"
TRANSPORT = ROOT / ("analyses/nccc_validation/results/runs/chapter3_mea_20261128/"
                    "twelve_state/epcsaft_henry/case_3c_b0.9.json")


def saturated_feed(train, pressure):
    y, _ = condenser_tie_line(train.vapor, train.liquid, pressure)
    return np.array([352.9, 352.9 * (1 - y) / y])


@pytest.fixture(scope="module", params=[P0, PAS_PRIME, PAS_PRIME_SO], ids=["Baseline", "Full-Range", "PAS′-SO"])
def train(request):
    return CompressionTrain(*(f(request.param) for f in (
        engine_stripper_vapor, engine_condenser_liquid, engine_pure_water_liquid,
    )))


@pytest.mark.parametrize("pressure", SUCTION_BOUNDS_PA)
def test_native_caloric_stage_bounds(train, pressure):
    feed = saturated_feed(train, pressure)
    result = train.certificate(pressure, feed, train.seed(pressure, feed))
    assert result["compression_accepted"], result
    if pressure == SUCTION_BOUNDS_PA[0]:
        assert result["compression_stages"][0]["tout"] < MAX_DISCHARGE_K
    for i, stage in enumerate(result["compression_stages"]):
        u = ca.MX.sym("tpn", 4)
        h_s = train.caloric[i](u)
        rho = train.vapor.state_values(u)[-1]
        properties = ca.vertcat(h_s, rho)
        evaluate = ca.Function("discharge_properties", [u], [properties, ca.jacobian(properties, u)])
        for temperature in (SUCTION_TEMPERATURES[i], MAX_DISCHARGE_K):
            values, actions = evaluate([temperature, stage["pout"], *stage["inlet_flow"]])
            assert np.isfinite(np.asarray(values)).all() and np.isfinite(np.asarray(actions)).all()
            assert float(actions[0, 0]) == pytest.approx(temperature * float(actions[1, 0]), rel=1e-7)
            assert float(actions[0, 1] - temperature * actions[1, 1]) == pytest.approx(1. / float(values[2]), rel=1e-7)
            assert float(actions[2, 1]) > 0.


def test_balances_stability_and_work_slope(train):
    shaft = []
    for pressure in (120e3, 150e3, 185e3, 220e3, 250e3):
        feed = saturated_feed(train, pressure)
        blocks = train.seed(pressure, feed)
        result = train.certificate(pressure, feed, blocks)
        cert = result["compression_certificate"]
        assert result["compression_accepted"], result
        assert cert["delivered_co2_fraction"] < 1.
        assert sum(stage["drain_flow"][0] for stage in result["compression_stages"][:4]) == pytest.approx(
            feed[0] - cert["product_mol_s"][0], abs=1e-10)
        assert cert["product_mol_s"][1] / sum(cert["product_mol_s"]) == pytest.approx(DRY_WATER_FRACTION)
        assert cert["teg_water_removed_kg_s"] > 0. and abs(cert["energy_residual_w"]) < 1.
        shaft.append(cert["shaft_work_w"])
    assert np.all(np.diff(shaft) < 0.)

    def stability(phase, t, p, flow):
        compiled, solved = phase.solve((t, p, *flow))
        return phase._q.stability_test(compiled, solved)

    for i, stage in enumerate(result["compression_stages"]):
        if i < 4:
            report = stability(train.vapor, COOLER_TEMPERATURES[i], stage["pout"], stage["inlet_flow"])
            assert report.witnesses and report.completed
        else:
            report = stability(train.vapor, SUCTION_TEMPERATURES[i], stage["pin"], stage["inlet_flow"])
            assert report.no_descent_in_trial_set and report.completed
            report = stability(train.vapor, stage["tout"], stage["pout"], stage["forward_flow"])
            assert report.no_descent_in_trial_set and report.completed

    dry = cert["product_mol_s"]
    report = stability(train.liquid, COOLER_TEMPERATURES[-1], DELIVERY_PA, dry)
    assert report.no_descent_in_trial_set and report.completed
    assert stability(train.vapor, CONDENSER_TEMPERATURE, DRY_START_PA, dry).no_descent_in_trial_set
    with pytest.raises(NativeEvaluationFailure):
        train.vapor.solve((COOLER_TEMPERATURES[-1], DELIVERY_PA, *dry))

    state = [CONDENSER_TEMPERATURE, DELIVERY_PA, *dry]
    np.testing.assert_allclose(np.asarray(train.vapor(state)[-2:]), np.asarray(train.liquid(state)[-2:]),
                               rtol=1e-9)
    liquid_h_s = train.liquid.caloric_callback("delivery_caloric")
    np.testing.assert_allclose(np.asarray(train.caloric[-1](state)), np.asarray(liquid_h_s(state)), rtol=1e-9)
    for t, phase in [(303.15, train.liquid), (313.15, train.vapor), (328.15, train.vapor)]:
        assert phase.first_actions([t, DELIVERY_PA, *dry], phase.state_observables[-1:], (1,))[0, 0] > 0.

    blocks["compression_stage_4_split"][1] += .1
    changed = train.certificate(pressure, feed, blocks)
    assert not changed["compression_accepted"]
    assert changed["compression_stages"][3]["relative_material_defect"] > 1e-3


@pytest.fixture(scope="module")
def case():
    record = json.loads((ATTEMPTS / "PAS_prime_stage3.json").read_text())
    seed = next(row for row in record["attempts"] if row["accepted"])
    design = tuple(seed["design"][key] for key in DESIGN_NAMES)
    transport = json.loads(TRANSPORT.read_text())["physical_inputs"]
    return transport, EconomicProblem("stage3_full_7dof", design=design, flash_branch=seed["flash_branch"]), seed


def test_pressure_envelope_and_infeasible_trial_derivatives(case):
    transport, problem, seed = case
    for model in ("P0", "PAS_prime"):
        record = json.loads((ATTEMPTS / f"{model}_stage3.json").read_text())
        for attempt in record["attempts"]:
            if attempt["accepted"]:
                p_reb = attempt["design"]["p_reb_pa"]
                suction = attempt["observables"]["stripper_top_pressure_pa"]
                assert 0. < p_reb - suction < 2e3
                assert SUCTION_BOUNDS_PA[0] < suction < SUCTION_BOUNDS_PA[1]
    low, high = DESIGN_BOUNDS[1]
    assert SUCTION_BOUNDS_PA[0] < low - 2e3 < high < SUCTION_BOUNDS_PA[1]

    capture = EconomicNLP(PAS_PRIME, transport, problem, seed=seed)
    boundary = CaptureIslandBoundary(include_compression_drying=True)
    assert capture.compression is None
    proxy_spec = replace(problem, boundary=boundary)
    proxy = EconomicNLP(PAS_PRIME, transport, proxy_spec, seed=seed)
    assert [b[0] for b in proxy.system.blocks] == [b[0] for b in capture.system.blocks]
    with pytest.raises(ValueError, match="requires the compression"):
        replace(problem, compression_model="pressure_coupled")
    coupled = EconomicNLP(PAS_PRIME, transport, replace(proxy_spec, compression_model="pressure_coupled"), seed=seed)
    blocks = coupled.system.blocks
    equalities = sum(np.count_nonzero(lo == hi) for lo, hi in coupled.system.row_bounds)
    assert sum(b[1].numel() for b in blocks) - equalities == 7
    x = ca.vertcat(*(block[1] for block in blocks))
    outputs = ca.vertcat(coupled.objective, *coupled.system.rows)
    f = ca.Function("compression_eo_values", [x], [outputs])
    actions = ca.Function("compression_eo_jacobian", [x], [ca.jacobian(outputs, x)])
    initial = []
    for name, _, guess, scale, lower, upper in blocks:
        if name == "product":
            guess = np.array([352., .10])
        if name == "compression_stage_4_split":
            # Below the dry specification, so the raw TEG-removal expression is negative.
            guess = guess.copy()
            guess[2] = .9999
        if name in ("compression_shaft_work_w", "compression_teg_water_removed_kg_s",
                    "compression_aftercooler_reject_w", "compression_pipeline_co2_mol_s"):
            assert 0 < lower[0] < upper[0] < np.inf
        initial.append((guess / scale).ravel(order="F"))
    trial = np.concatenate(initial)
    values, jac = np.asarray(f(trial)), np.asarray(actions(trial))
    assert np.isfinite(values).all() and np.isfinite(jac).all()
    assert np.max(abs(values[1:])) > .05
    direction = np.zeros_like(trial)
    cursor = 0
    for name, _, guess, _, _, _ in blocks:
        if name in ("compressor_suction", "compression_stage_1_temperature", "compression_shaft_work_w",
                    "compression_teg_water_removed_kg_s", "compression_aftercooler_reject_w"):
            direction[cursor:cursor + guess.size] = .1
        cursor += guess.size
    delta = 2e-6
    finite_difference = (np.asarray(f(trial + delta * direction)) - np.asarray(f(trial - delta * direction))) / (2 * delta)
    np.testing.assert_allclose(jac @ direction, finite_difference.ravel(), rtol=1e-5, atol=1e-7)


def test_campaign_collector_and_paired_incipience_persistence_in_fresh_interpreter(tmp_path):
    import subprocess
    import textwrap

    script = textwrap.dedent(f"""
        import csv, json, sys
        from dataclasses import asdict
        from pathlib import Path

        root = Path({str(ROOT)!r})
        scripts = root / "analyses/economic_optimization/scripts/issue133_co2_compression"
        sys.path.insert(0, str(scripts))
        import run, summarize
        from mea_absorption_column.Flowsheet.economic_opt import EconomicProblem

        # 1. Collector rejects nonzero exit and stale execution_id.
        stamp = run.source_stamp()
        request = dict(source=stamp, execution_id="current")
        result = dict(**stamp, execution_id="current", accepted=True)
        assert run.collect(request, result, 0, "failure") is result
        assert not run.collect(request, result, 1, "failed exit")["accepted"]
        assert not run.collect(request, {{**result, "execution_id": "earlier"}}, 0, "stale")["accepted"]

        # 2. Paired incipient certificate is persisted without mutating raw worker attempt.json,
        # and summarize.retain reads the persisted disposition into summary.csv and attempt_summary.csv.
        camp = Path({str(tmp_path / "camp")!r})
        out = Path({str(tmp_path / "out")!r})
        spec = asdict(EconomicProblem("stage3_full_7dof"))
        model_root = camp / "P0"
        run.paper.atomic_json(model_root / "identity.json", stamp)
        run.paper.atomic_json(camp / "property_audit.json", {{"synthetic": True}})
        raw_attempts = []
        for idx, (branch, cost, mea_val) in enumerate((
            ("flashing", 58.0, 12.0),
            ("subcooled", 58.0, 12.0),
            ("flashing", 60.0, 14.0),
            ("subcooled", 60.0, 14.0),
        ), 1):
            aid = f"P0/incumbent/{{idx}}_{{branch}}"
            folder = camp / aid
            exec_id = f"exec-{{idx}}"
            run.paper.atomic_json(folder / "request.json", {{"execution_id": exec_id, "source": stamp}})
            att = {{
                **stamp,
                "execution_id": exec_id,
                "attempt_id": aid,
                "flash_branch": branch,
                "status": "Solve_Succeeded",
                "accepted": False,
                "kkt_accepted": True,
                "plant_accepted": True,
                "flash_incipience": True,
                "flash_phase_stable": branch == "subcooled",
                "objective": cost / 50.0,
                "c_cap_usd_per_t": cost - 11.0,
                "c_total_usd_per_t": cost,
                "blocks": {{"mea": [mea_val]}},
                "specification": spec,
                "failure_signature": ["flash_incipience_requires_one_sided_check"],
            }}
            run.paper.atomic_json(folder / "attempt.json", att)
            raw_attempts.append(att)

        selected = {{}}
        winner = run.select_and_record(camp, "P0", selected, "coupled", raw_attempts)
        assert winner is not None and winner["accepted"] is True
        assert selected["coupled"] == "P0/incumbent/2_subcooled"
        certs = selected["paired_certificates"]
        assert set(certs) == {{"P0/incumbent/2_subcooled", "P0/incumbent/4_subcooled"}}
        assert certs["P0/incumbent/2_subcooled"]["flash_boundary_attempt_ids"] == {{
            "flashing": "P0/incumbent/1_flashing",
            "subcooled": "P0/incumbent/2_subcooled",
        }}
        assert certs["P0/incumbent/4_subcooled"]["flash_boundary_attempt_ids"] == {{
            "flashing": "P0/incumbent/3_flashing",
            "subcooled": "P0/incumbent/4_subcooled",
        }}
        # Raw worker files stay untouched.
        assert run.paper.read_json(camp / "P0/incumbent/2_subcooled/attempt.json")["accepted"] is False
        assert run.paper.read_json(camp / "P0/incumbent/4_subcooled/attempt.json")["accepted"] is False

        summarize.retain(camp, out)
        sel_rows = list(csv.DictReader((out / "summary.csv").open()))
        att_rows = {{r["attempt_id"]: r for r in csv.DictReader((out / "attempt_summary.csv").open())}}
        assert sel_rows[0]["accepted"] == "True"
        assert sel_rows[0]["flash_boundary_one_sided_kkt"] == "True"
        assert sel_rows[0]["failure_signature"] == ""
        assert "flashing=P0/incumbent/1_flashing" in sel_rows[0]["flash_boundary_attempt_ids"]
        assert "subcooled=P0/incumbent/2_subcooled" in sel_rows[0]["flash_boundary_attempt_ids"]
        for winner_id, flash_id in (("P0/incumbent/2_subcooled", "P0/incumbent/1_flashing"),
                                    ("P0/incumbent/4_subcooled", "P0/incumbent/3_flashing")):
            assert att_rows[winner_id]["accepted"] == "True"
            assert att_rows[winner_id]["flash_boundary_one_sided_kkt"] == "True"
            assert att_rows[winner_id]["failure_signature"] == ""
            assert f"flashing={{flash_id}}" in att_rows[winner_id]["flash_boundary_attempt_ids"]
            assert att_rows[flash_id]["accepted"] == "False"
    """)
    subprocess.run([sys.executable, "-c", script], check=True)

