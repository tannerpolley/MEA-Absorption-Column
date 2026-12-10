"""Retain lossless attempts and flatten certified B31B synthesis results."""

import argparse
import csv
import json
from pathlib import Path
import tarfile

import run

PAPER = run.paper
KKT = ("scaled_kkt_stationarity_inf", "scaled_kkt_complementarity_inf", "scaled_kkt_dual_sign_inf")


def flatten(model, case, result, base=None, *, base_case=None, matched_base=None, matched_case=None):
    spec = result.get("specification", {})
    obs, ledger = result.get("observables", {}), result.get("ledger", {})
    lvc = result.get("lvc_certificate", {})
    cost = result.get("c_cap_usd_per_t")
    active = (*result.get("active_bounds", []), *result.get("active_constraints", []))
    kkt = [result.get(key) for key in KKT]
    return dict(
        model=run.mixed.DISPLAY[model], case=case, attempt_id=result.get("attempt_id"),
        seed_attempt_id=result.get("seed_attempt_id"), nodes_per_bed=spec.get("nodes", [None])[0],
        cooler_stages=spec.get("intercooler_stages"), branch=result.get("flash_branch"), status=result["status"],
        accepted=result["accepted"], failure_signature="; ".join(result.get("failure_signature", [])),
        flash_boundary_one_sided_kkt=result.get("flash_boundary_one_sided_kkt", False),
        flash_boundary_attempt_ids=json.dumps(result.get("flash_boundary_attempt_ids"), sort_keys=True),
        flash_boundary_pairs=json.dumps(result.get("flash_boundary_pairs", []), sort_keys=True),
        linear_solver=result.get("linear_solver"), exit_code=result.get("returncode"),
        **{key: result.get(key, result.get("expected_source", {}).get(key)) for key in (
            "execution_id", "git_commit", "worker_sha256", "driver_sha256",
        )},
        wall_limit_s=result.get("execution", {}).get("wall_limit_s"), elapsed_s=result.get("branch_elapsed_s"),
        c_cap_usd_per_t=cost, delta_reference_case=base_case,
        delta_c_cap_usd_per_t=None if cost is None or base is None else cost - base,
        matched_reference_case=matched_case,
        matched_delta_c_cap_usd_per_t=None if cost is None or matched_base is None else cost - matched_base,
        **{key: result.get("design", {}).get(key) for key in PAPER.DESIGN_NAMES},
        q_reb_gj_per_t=obs.get("q_reb_gj_per_t"), capture_fraction=result.get("capture_fraction"),
        rss_fraction=obs.get("rss_fraction", spec.get("rss_fixed_fraction") or 0.) if spec else None,
        rss_bypass_bubble_margin_pa=result.get("rss_bypass_bubble_margin_pa"),
        rss_mixer_bubble_margin_pa=result.get("rss_mixer_bubble_margin_pa"),
        **{key: obs.get(key, 0. if key.endswith("work_w") and spec and not spec["lvc"] else None) for key in (
            "lvc_flash_pressure_pa", "lvc_flash_temperature_k", "lvc_mixed_temperature_k", "lvc_discharge_temperature_k",
            "lvc_shaft_work_w", "lvc_boost_work_w", "lvc_pressure_ratio", "lvc_suction_volume_m3_s", "lvc_flash_beta",
            "lvc_lean_hot_temperature_k", "reboiler_temperature_k", "lean_mea_kg_s", "rich_volume_m3_s",
            "reboiler_duty_w", "hx_duty_w", "condenser_duty_w", "trim_duty_w",
        )},
        lvc_compressor_multiplier=spec.get("lvc_compressor_cost_multiplier"),
        lvc_efficiency_residual_w=lvc.get("efficiency_residual_w"), lvc_entropy_residual_w_k=lvc.get("entropy_residual_w_k"),
        lvc_liquid_only_bubble_margin_pa=lvc.get("liquid_only_bubble_margin_pa"),
        lean_hx_min_pressure_margin_pa=lvc.get("lean_hx_min_pressure_margin_pa"), kettle_loading=lvc.get("kettle_loading"),
        lean_loading=result.get("loading_lean"), rich_loading=result.get("loading_rich"),
        hx_hot_approach_k=result.get("hot_end_approach_k"), hx_cold_approach_k=result.get("cold_end_approach_k"),
        hx_area_m2=result.get("hx_area_m2"), condenser_area_m2=ledger.get("sizes/12.3"),
        reboiler_area_m2=ledger.get("sizes/13.3"), cooling_water_load_w_plant=ledger.get("cooling_water_load_w"),
        electricity_usd_t=ledger.get("cost_per_t/electricity"), steam_usd_t=ledger.get("cost_per_t/steam"),
        lvc_compressor_electric_w_plant=ledger.get("auxiliary_power_w/lvc_compressor"),
        lvc_booster_electric_w_plant=ledger.get("auxiliary_power_w/lvc_lean_booster"),
        lvc_drum_tpc_usd_per_train=ledger.get("tpc_usd/lvc_drum"),
        lvc_compressor_tpc_usd_per_train=ledger.get("tpc_usd/lvc_compressor"),
        lvc_booster_tpc_usd_per_train=ledger.get("tpc_usd/lvc_lean_booster"),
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


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def retain(campaign, output):
    output.mkdir(parents=True, exist_ok=True)
    selected_rows, attempt_rows, identities, checks, costing = [], [], {}, {}, {}
    for model in run.MODELS:
        root = campaign / model
        selected = PAPER.read_json(root / "selected.json")
        paired = selected["paired_certificates"]
        identity = identities[model] = PAPER.read_json(root / "identity.json")
        costing[model] = {p.stem: PAPER.read_json(p) for p in sorted(root.glob("*cost.json")) + list(root.glob("*break_even.json"))}
        results = {}
        for path in sorted(root.glob("*/*/attempt.json")):
            request = PAPER.read_json(path.with_name("request.json"))
            result = run.read_attempt(path.parent, request=request)
            expected = result.get("expected_source", result)
            assert expected["execution_id"] == request["execution_id"], path
            for key in ("git_commit", "worker_sha256", "driver_sha256"):
                assert expected[key] == request["source"][key] == identity[key], path
            results[result["attempt_id"]] = result
        for attempt_id, cert in paired.items():
            entry = results.get(attempt_id)
            if not (entry and entry["status"] != "Uncollected_Worker_Result"
                    and entry.get("kkt_accepted") and entry.get("plant_accepted")):
                continue
            valid_pairs = [
                pair for pair in cert.get("flash_boundary_pairs", [])
                if (witness := results.get(pair["flashing"]))
                and witness["status"] != "Uncollected_Worker_Result"
                and witness.get("kkt_accepted") and witness.get("plant_accepted")
            ]
            if not valid_pairs:
                continue
            updated = dict(cert, flash_boundary_pairs=valid_pairs)
            if cert.get("flash_boundary_attempt_ids", {}).get("flashing") not in {p["flashing"] for p in valid_pairs}:
                updated["flash_boundary_attempt_ids"] = {
                    **cert.get("flash_boundary_attempt_ids", {}), "flashing": valid_pairs[0]["flashing"],
                }
            entry.update(updated)
        baseline = {}
        for nodes, coolers, key in ((17, 0, "standard_17"), (33, 0, "standard_33"), (33, 1, "standard_ic1_33")):
            if ((attempt_id := selected.get(key)) and (ref := results.get(attempt_id))
                    and ref.get("accepted") and ref.get("c_cap_usd_per_t") is not None):
                baseline[(nodes, coolers)] = (key, ref["c_cap_usd_per_t"])
        core = [f"{label}_{mesh}" for mesh in run.MESHES for label in run.CORE]
        for case in dict.fromkeys([*core, *(k for k in selected if k != "paired_certificates")]):
            if (attempt_id := selected.get(case)) is None:
                result = dict(status="No_certified_candidate", accepted=False)
            else:
                result = results[attempt_id]
            spec = result.get("specification", {})
            nodes, coolers = spec.get("nodes", [None])[0], spec.get("intercooler_stages", 0)
            base_case, base_cost = baseline.get((nodes, 0), (None, None))
            matched_case, matched_cost = baseline.get((nodes, coolers), (None, None))
            selected_rows.append(flatten(model, case, result, base_cost, base_case=base_case,
                                         matched_base=matched_cost, matched_case=matched_case))
        for attempt_id, result in results.items():
            spec = result["specification"]
            nodes, coolers = spec["nodes"][0], spec.get("intercooler_stages", 0)
            base_case, base_cost = baseline.get((nodes, 0), (None, None))
            matched_case, matched_cost = baseline.get((nodes, coolers), (None, None))
            attempt_rows.append(flatten(model, attempt_id.split("/")[1], result, base_cost, base_case=base_case,
                                        matched_base=matched_cost, matched_case=matched_case))
        deltas = {r["case"]: r["delta_c_cap_usd_per_t"] for r in selected_rows if r["model"] == run.mixed.DISPLAY[model]}
        checks[model] = {}
        for label in run.CORE[1:]:
            lo, hi = (deltas[f"{label}_{mesh}"] for mesh in run.MESHES)
            difference = None if lo is None or hi is None else abs(hi - lo)
            checks[model][label] = dict(delta_17_usd_t=lo, delta_33_usd_t=hi, mesh_change_usd_t=difference,
                                        mesh_accepted=difference is not None and difference <= .10)
        combo = [deltas.get(f"{label}_33") for label in run.CORE[1:]]
        checks[model]["interaction_usd_t"] = combo[2] - combo[1] - combo[0] if None not in combo else None
        checks[model]["independent_start_differences_usd_t"] = {}
        for label in run.CORE:
            case = f"{label}_17"
            admission = [entry["c_cap_usd_per_t"] for entry in results.values() if entry["accepted"]
                         and (entry["attempt_id"].split("/")[1] == case
                              or entry["attempt_id"].split("/")[1] in
                              [f"{case}_{x}" for x in ("independent", "from_rss", "from_lvc")])]
            checks[model]["independent_start_differences_usd_t"][label] = (
                max(admission) - min(admission) if len(admission) >= 2 else None
            )

    write_table(output / "summary.csv", selected_rows)
    write_table(output / "attempt_summary.csv", attempt_rows)
    provenance = output / "provenance.json"
    PAPER.atomic_json(provenance, dict(
        issue=135, model_identity=identities, linear_solvers=sorted({r["linear_solver"] for r in attempt_rows}),
        hsl_acknowledgment=run.mixed.HSL, accepted_design_comment=7572098748, design_revision_comment=7572198665,
        basis=dict(capture_fraction=.90, trains=4, nodes_per_bed=run.MESHES, flood_cap=.80,
                   flue_gas_mol_s_per_train=9279.1, flue_gas_co2_mol_fraction=.04226, unloaded_mea_mass_fraction=.30),
        mesh_and_start_checks=checks, installed_cost_checks=costing,
        paper2_reference_manifest_sha256=PAPER._sha(PAPER.RETAINED / "provenance.json"),
    ))
    archive = output / "attempts.tar.xz"
    with tarfile.open(archive, "w:xz", preset=9 | (1 << 31)) as bundle:
        for path in sorted(p for p in campaign.rglob("*") if p.is_file()):
            bundle.add(path, arcname=path.relative_to(campaign), recursive=False)
    assert archive.stat().st_size < 5 * 1024**2, archive.stat().st_size
    assert provenance.stat().st_size < 100_000 and len(provenance.read_text().splitlines()) < 3000
    print(json.dumps(checks, indent=2))
    print(f"{sum(r['accepted'] for r in selected_rows if r['case'] in [f'{s}_33' for s in run.CORE])}/12 certified core cases at 33 nodes")
    print(f"Recorded {len(attempt_rows)} attempts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    retain(args.campaign, args.output)
