"""Retain the certified B31B exchanger and degradation comparison."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from analyses.economic_optimization.scripts.issue136_dynamic_hx_degradation import run
from mea_absorption_column.economics.mea_costing import FIXED_HX_U, HX_ACCOUNTS
from mea_absorption_column.Flowsheet.economic_opt import select_flash_candidate

PAPER = run.paper
KKT = ("scaled_kkt_stationarity_inf", "scaled_kkt_complementarity_inf", "scaled_kkt_dual_sign_inf")


def verify_pairs(results, certificates):
    for attempt_id, certificate in certificates.items():
        for pair in certificate["flash_boundary_pairs"]:
            if pair["subcooled"] != attempt_id:
                continue
            witnesses = []
            for branch in ("subcooled", "flashing"):
                witness = results.get(pair[branch])
                if (witness is None or witness.get("flash_branch") != branch or witness.get("returncode") != 0
                        or witness.get("status") == "Uncollected_Worker_Result"
                        or not witness.get("kkt_accepted") or not witness.get("plant_accepted")):
                    break
                witnesses.append(witness)
            else:
                select_flash_candidate(witnesses)


def flatten(model, case, result, reference, reference_case):
    spec = result.get("specification", {})
    obs, ledger = result.get("observables", {}), result.get("ledger", {})
    cost = result.get("c_cap_usd_per_t")
    active = (*result.get("active_bounds", []), *result.get("active_constraints", []))
    kkt = [result.get(key) for key in KKT]
    row = dict(
        model=run.mixed.DISPLAY[model], case=case, attempt_id=result.get("attempt_id"),
        seed_attempt_id=result.get("seed_attempt_id"), nodes_per_bed=int(case.removesuffix("_independent").split("_")[-1]),
        branch=result.get("flash_branch"), status=result["status"], accepted=result["accepted"],
        failure_signature="; ".join(result.get("failure_signature", [])),
        flash_boundary_one_sided_kkt=result.get("flash_boundary_one_sided_kkt", False),
        flash_boundary_pairs=json.dumps(result.get("flash_boundary_pairs", []), separators=(",", ":")),
        linear_solver=result.get("linear_solver"), exit_code=result.get("returncode"),
        **{key: result.get(key, result.get("expected_source", {}).get(key)) for key in (
            "execution_id", "git_commit", "worker_sha256", "driver_sha256",
        )},
        wall_limit_s=result.get("execution", {}).get("wall_limit_s"), elapsed_s=result.get("branch_elapsed_s"),
        c_cap_usd_per_t=cost, delta_reference_case=reference_case,
        delta_c_cap_usd_per_t=cost - reference if result["accepted"] and None not in (cost, reference) else None,
        **{key: result.get("design", {}).get(key) for key in PAPER.DESIGN_NAMES},
        **{key: obs.get(key) for key in (
            "q_reb_gj_per_t", "reboiler_temperature_k", "reboiler_duty_w", "hx_duty_w", "condenser_duty_w",
            "trim_duty_w", "kettle_co2_loading",
        )},
        capture_fraction=result.get("capture_fraction"),
        dynamic_hx_u=spec.get("dynamic_hx_u"), degradation_model=spec.get("degradation_model"),
        kettle_residence_min=spec.get("kettle_residence_min"), oxidative_mea_kg_t=spec.get("oxidative_mea_kg_t"),
        degradation_rate_multiplier=spec.get("degradation_rate_multiplier"),
        thermal_kinetic_rate_s_inv=ledger.get("mea_degradation/kinetic_rate_s_inv"),
        kettle_mea_inventory_kg=ledger.get("mea_degradation/kettle_mea_inventory_kg"),
        thermal_mea_kg_t=ledger.get("mea_degradation/thermal_kg_t"),
        oxidative_loss_kg_t=ledger.get("mea_degradation/oxidative_kg_t"),
        total_mea_kg_t=ledger.get("mea_degradation/total_kg_t",
                                  (spec.get("basis") or {}).get("mea_kg_t_co2") if cost is not None else None),
        **{f"{kind}_mea_usd_t": ledger.get(f"mea_degradation/{kind}_usd_t") for kind in ("thermal", "oxidative")},
        mea_makeup_usd_t=ledger.get("cost_per_t/mea"), reclaimer_driver_kg_h=ledger.get("sizes/17.3"),
        reclaimer_tpc_usd_per_train=ledger.get("tpc_usd/17.3"),
        active_limits="; ".join(f'{r["name"]}[{r["index"]}] {r["side"]}' for r in active),
        active_multipliers=json.dumps(active, separators=(",", ":")),
        absorber_flood=result.get("re_l_branch", {}).get("absorber", {}).get("all", {}).get("flood_max"),
        stripper_flood=result.get("re_l_branch", {}).get("stripper", {}).get("all", {}).get("flood_max"),
        equality_rank=result.get("equality_jacobian_rank"), equality_count=result.get("equality_count"),
        scaled_primal_inf=result.get("scaled_residual_inf"),
        scaled_kkt_inf=max(kkt) if all(isinstance(v, (int, float)) for v in kkt) else None,
        **dict(zip(KKT, kkt, strict=True)),
        plant_energy_w=result.get("plant_energy_residual_w"),
        plant_material_relative=result.get("plant_relative_material_error"),
        plant_charge_relative=result.get("plant_charge_defect"),
    )
    for name, account in HX_ACCOUNTS.items():
        area = row[f"{name}_area_m2"] = ledger.get(f"sizes/{account}")
        row[f"{name}_u_w_m2_k"] = ledger.get(
            f"heat_exchangers/{name}/u_w_m2_k", FIXED_HX_U[name] if area is not None and not spec["dynamic_hx_u"] else None)
    return row


def summarize_model(campaign, model):
    root = campaign / model
    selected = PAPER.read_json(root / "selected.json")
    identity = PAPER.read_json(root / "identity.json")
    results = {}
    for path in sorted(root.glob("*/*/attempt.json")):
        request = PAPER.read_json(path.with_name("request.json"))
        result = run.read_attempt(path.parent, request=request)
        expected = result.get("expected_source", result)
        assert expected["execution_id"] == request["execution_id"], path
        for key in ("git_commit", "worker_sha256", "driver_sha256"):
            assert expected[key] == request["source"][key] == identity[key], path
        results[result["attempt_id"]] = result
    verify_pairs(results, selected["paired_certificates"])

    unavailable = dict(status="No_certified_candidate", accepted=False)

    def selected_result(case):
        attempt_id = selected.get(case)
        if not isinstance(attempt_id, str):
            return unavailable
        parts = attempt_id.split("/")
        if len(parts) != 3 or parts[0] != model or parts[1] not in (case, f"{case}_independent"):
            return unavailable
        result = results.get(attempt_id)
        mesh = int(case.split("_")[-1])
        if result is None or list(result.get("specification", {}).get("nodes") or ()) != [mesh, mesh]:
            return unavailable
        return result

    def row(case, result):
        root_case = case.removesuffix("_independent")
        mesh = root_case.split("_")[-1]
        reference = (f"combined_{mesh}" if root_case.startswith(tuple(run.SENSITIVITIES)) else f"standard_{mesh}")
        baseline = selected_result(reference)
        cost = baseline.get("c_cap_usd_per_t") if baseline.get("accepted") else None
        return flatten(model, case, result, cost, reference)

    core = [f"{mode}_{mesh}" for mesh in run.MESHES for mode in run.CORE]
    fixed = [f"{mode}_fixed_33" for mode in run.CORE[1:]]
    sensitivity = [f"{name}_fixed_33" for name in run.SENSITIVITIES]
    selected_rows = {
        case: row(case, selected_result(case))
        for case in [*core, *fixed, *sensitivity]
    }
    attempt_rows = [row(attempt_id.split("/")[1], result) for attempt_id, result in results.items()]

    def mesh_check(mode):
        difference = [selected_rows[f"{mode}_{m}"]["delta_c_cap_usd_per_t"] for m in run.MESHES]
        change = None if None in difference else abs(difference[1] - difference[0])
        return dict(delta_17_usd_t=difference[0], delta_33_usd_t=difference[1], mesh_change_usd_t=change,
                    mesh_accepted=None if change is None else change <= .10)

    def start_check(case):
        costs = []
        for label in (case, f"{case}_independent"):
            candidates = [r["c_cap_usd_per_t"] for r in attempt_rows if r["case"] == label and r["accepted"]]
            if candidates:
                costs.append(min(candidates))
        spread = max(costs) - min(costs) if len(costs) == 2 else None
        return dict(certified_starts=len(costs), spread_usd_t=spread, accepted=None if spread is None else spread <= .05)

    checks = dict(mesh={mode: mesh_check(mode) for mode in run.CORE[1:]},
                  starts={case: start_check(case) for case in core})
    return selected_rows.values(), attempt_rows, identity, checks


def retain(campaign, output):
    output.mkdir(parents=True, exist_ok=True)
    selected, attempts, identities, checks = [], [], {}, {}
    for model in run.MODELS:
        best, all_rows, identities[model], checks[model] = summarize_model(campaign, model)
        selected.extend(best)
        attempts.extend(all_rows)
    for name, rows in (("summary.csv", selected), ("attempt_summary.csv", attempts)):
        with (output / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    provenance = output / "provenance.json"
    PAPER.atomic_json(provenance, dict(
        issue=136, accepted_design_comments=(7572167735, 7572273185, 7572307797), model_identity=identities,
        hsl_acknowledgment=run.mixed.HSL, exchanger_geometry=asdict(run.GEOMETRY),
        basis=dict(capture_fraction=.90, trains=4, nodes_per_bed=run.MESHES, flood_cap=.80,
                   kettle_ceiling_k=393.149, unloaded_mea_mass_fraction=.30, film="enhancement_reference",
                   compression_model="fixed_proxy", currency_year=2018),
        mesh_and_start_checks=checks,
    ))
    archive = output / "attempts.tar.xz"
    paths = [str(p.relative_to(campaign)) for p in sorted(campaign.rglob("*")) if p.is_file()]
    # Keep the raw request, worker, checkpoint, collector, and log bytes together.
    with archive.open("wb") as file:
        with subprocess.Popen(["xz", "--threads=1", "-9e"], stdin=subprocess.PIPE, stdout=file) as compressor:
            subprocess.run(["tar", "-cf", "-", "-C", str(campaign), *paths], stdout=compressor.stdin, check=True)
            compressor.stdin.close()
            if compressor.wait():
                raise RuntimeError("Failed to compress the attempt archive")
    assert archive.stat().st_size < 5 * 1024**2, archive.stat().st_size
    assert provenance.stat().st_size < 100_000 and len(provenance.read_text().splitlines()) < 3000
    print(f"{sum(r['accepted'] for r in selected)}/{len(selected)} certified comparisons, {len(attempts)} attempts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    retain(args.campaign, args.output)
