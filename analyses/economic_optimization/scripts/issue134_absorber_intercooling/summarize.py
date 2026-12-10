"""Retain designs, attempt dispositions and full worker records for Issue #134."""

import argparse
import csv
import json
from pathlib import Path
import tarfile

import run

PAPER = run.paper
KKT = ("scaled_kkt_stationarity_inf", "scaled_kkt_complementarity_inf", "scaled_kkt_dual_sign_inf")


def flatten(model, case, attempt, base=None):
    obs = attempt.get("observables", {})
    ledger = attempt.get("ledger", {})
    spec = attempt["specification"]
    n = spec["basis"]["n_trains"]
    cost = attempt.get("c_cap_usd_per_t")
    active = (*attempt.get("active_bounds", []), *attempt.get("active_constraints", []))
    kkt = [attempt.get(name) for name in KKT]
    row = dict(
        model=run.mixed.DISPLAY[model], case=case, attempt_id=attempt["attempt_id"],
        cooler_stages=spec["intercooler_stages"], nodes_per_bed=spec["nodes"][0], flood_cap=spec["f_flood_max"],
        seed_only=spec["cooler_seed_depression_k"] is not None, seed_attempt_id=attempt.get("seed_attempt_id"),
        accepted=attempt["accepted"], status=attempt["status"], branch=attempt["flash_branch"],
        failure_signature="; ".join(attempt.get("failure_signature", [])),
        flash_boundary_one_sided_kkt=attempt.get("flash_boundary_one_sided_kkt", False),
        flash_boundary_attempt_ids=json.dumps(attempt.get("flash_boundary_attempt_ids"), sort_keys=True),
        linear_solver=attempt["linear_solver"], execution_id=attempt.get("execution_id"),
        git_commit=attempt.get("git_commit"), worker_sha256=attempt.get("worker_sha256"),
        driver_sha256=attempt.get("driver_sha256"), wall_limit_s=attempt["execution"]["wall_limit_s"],
        elapsed_s=attempt["branch_elapsed_s"],
        c_cap_usd_per_t=cost, delta_c_cap_usd_per_t=cost - base if isinstance(cost, (int, float)) and base is not None else None,
        q_reb_gj_per_t=obs.get("q_reb_gj_per_t"), capture_fraction=attempt.get("capture_fraction"),
        peak_absorber_liquid_k=max(obs.get("absorber_liquid_temperature_k", []), default=None),
        peak_absorber_vapor_k=max(obs.get("absorber_vapor_temperature_k", []), default=None),
        loading_rich=attempt.get("loading_rich"), solvent_mea_kg_s_per_train=obs.get("lean_mea_kg_s"),
        rich_volume_m3_s_per_train=obs.get("rich_volume_m3_s"), hx_area_m2=attempt.get("hx_area_m2"),
        **{key: attempt.get("design", {}).get(key) for key in PAPER.DESIGN_NAMES},
        cooling_water_m3_s_plant=ledger.get("cooling_water_m3_s"),
        cooling_water_load_w_plant=ledger.get("cooling_water_load_w"),
        electricity_usd_t=ledger.get("cost_per_t/electricity"),
        active_limits="; ".join(f'{r["name"]}[{r["index"]}] {r["side"]}' for r in active),
        absorber_flood=attempt.get("re_l_branch", {}).get("absorber", {}).get("all", {}).get("flood_max"),
        stripper_flood=attempt.get("re_l_branch", {}).get("stripper", {}).get("all", {}).get("flood_max"),
        equality_rank=attempt.get("equality_jacobian_rank"), equality_count=attempt.get("equality_count"),
        scaled_primal_inf=attempt.get("scaled_residual_inf"),
        scaled_kkt_inf=max(kkt) if all(isinstance(v, (int, float)) for v in kkt) else None,
        **dict(zip(KKT, kkt, strict=True)), plant_energy_w=attempt.get("plant_energy_residual_w"),
        plant_material_relative=attempt.get("plant_relative_material_error"), plant_charge_relative=attempt.get("plant_charge_defect"),
    )
    for stage in (1, 2):
        power = ledger.get(f"auxiliary_power_w/intercooler_pump_{stage}")
        record = attempt.get("absorber_intercoolers", [])
        record = record[stage - 1] if len(record) >= stage else {}
        row.update({
            **{f"ic_{stage}_{key}": obs.get(f"ic_{stage}_{key}") for key in (
                "height_m", "inlet_k", "return_k", "draw_fraction", "draw_m3_s", "duty_w",
            )},
            f"ic_{stage}_jump_defect_w": record.get("jump_defect_w"),
            f"ic_{stage}_area_m2": ledger.get(f"sizes/4.3.{stage}"),
            f"ic_{stage}_pump_gpm": ledger.get(f"sizes/5.3.{stage}"),
            f"ic_{stage}_pump_shaft_kw_per_train": .95 * power / (1000 * n) if power is not None else None,
            f"ic_{stage}_pump_electric_kw_per_train": power / (1000 * n) if power is not None else None,
            **{f"ic_{stage}_{item}_tpc_usd_per_train": ledger.get(f"tpc_usd/{account}.3.{stage}")
               for item, account in (("exchanger", 4), ("pump", 5))},
        })
    return row


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def retain(campaign, output):
    output.mkdir(parents=True, exist_ok=True)
    selected_rows, attempt_rows, identities = [], [], {}
    for model in run.MODELS:
        root = campaign / model
        selected = PAPER.read_json(root / "selected.json")
        paired = selected["paired_certificates"]
        identity = identities[model] = PAPER.read_json(root / "identity.json")
        results = {}
        for path in sorted(root.glob("*/*/attempt.json")):
            result = PAPER.read_json(path)
            request = PAPER.read_json(path.with_name("request.json"))
            if result["status"] != "Uncollected_Worker_Result":
                assert result["execution_id"] == request["execution_id"], path
                for key in ("git_commit", "worker_sha256", "driver_sha256"):
                    assert result[key] == request["source"][key] == identity[key], path
            result.update(paired.get(result["attempt_id"], {}))
            results[result["attempt_id"]] = result
        baseline = {nodes: results[attempt_id]["c_cap_usd_per_t"] for nodes in (17, 33)
                    if (attempt_id := selected.get(f"adiabatic_{nodes}"))}
        for case, attempt_id in selected.items():
            if case != "paired_certificates" and attempt_id is not None:
                result = results[attempt_id]
                selected_rows.append(flatten(model, case, result, baseline.get(result["specification"]["nodes"][0])))
        for attempt_id, result in results.items():
            attempt_rows.append(flatten(model, attempt_id.split("/")[1], result, baseline.get(result["specification"]["nodes"][0])))

    write_table(output / "summary.csv", selected_rows)
    write_table(output / "attempt_summary.csv", attempt_rows)
    PAPER.atomic_json(output / "provenance.json", dict(
        issue=134, model_identity=identities, hsl_acknowledgment=run.mixed.HSL,
        accepted_design_comment=7571849690, revision_comment=7571938613,
        basis=dict(capture_fraction=.9, trains=4, nodes_per_bed=[17, 33], flood_cap=.8,
                   cooling_water_temperatures_k=[289.15, 300.15], cooler_return_min_k=302.15,
                   cooler_draw_min=1e-5, side_loop_head_pa=55_000, exchanger_u_w_m2_k=850,
                   pump_efficiency=.75, motor_efficiency=.95, pump_design_margin=1.10),
        reference_manifest_sha256=PAPER._sha(PAPER.RETAINED / "provenance.json"),
    ))
    archive = output / "attempts.tar.xz"
    with tarfile.open(archive, "w:xz", preset=9) as bundle:
        for path in sorted(p for p in campaign.rglob("*") if p.is_file()):
            bundle.add(path, arcname=path.relative_to(campaign), recursive=False)
    assert archive.stat().st_size < 5 * 1024**2, archive.stat().st_size
    provenance = output / "provenance.json"
    assert provenance.stat().st_size < 100_000 and len(provenance.read_text().splitlines()) < 3000
    assert len(selected_rows) == 18, f"{len(selected_rows)} certified designs of 18 requested mesh cases"
    for model in run.mixed.DISPLAY.values():
        deltas = {r["case"]: r["delta_c_cap_usd_per_t"] for r in selected_rows if r["model"] == model}
        for stages in (1, 2):
            print(model, stages, "stages; delta at 17 / 33 nodes (USD/t)",
                  deltas[f"ic{stages}_17"], deltas[f"ic{stages}_33"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    retain(args.campaign, args.output)
