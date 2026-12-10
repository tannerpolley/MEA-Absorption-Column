"""Compile the Issue #133 audit tables and lossless attempt archive."""

import argparse
import csv
from pathlib import Path
import tarfile

import numpy as np

import run
from mea_absorption_column.economics.accounts import HOURS_PER_YEAR

PAPER = run.paper
DISPLAY = run.mixed.DISPLAY


def flatten(model, case, attempt):
    obs = attempt.get("observables", {})
    train = attempt.get("compression_certificate", {})
    n_trains = attempt["specification"]["basis"]["n_trains"]
    capacity = attempt["specification"]["basis"]["capacity_factor"]
    ledger = attempt.get("ledger", {})
    electricity = ledger.get("auxiliary_power_w/compression")
    if not isinstance(electricity, (int, float)):
        electricity = None
    annual_capture = ledger.get("annual_capture_t")
    captured_t_h = annual_capture / (HOURS_PER_YEAR * capacity) if isinstance(annual_capture, (int, float)) else 0.
    shaft = n_trains * train.get("shaft_work_w", 0.)
    active = (*attempt.get("active_bounds", []), *attempt.get("active_constraints", []))
    witnesses = attempt.get("flash_boundary_attempt_ids")
    return dict(
        model=DISPLAY[model], case=case, attempt_id=attempt["attempt_id"],
        accepted=attempt["accepted"], status=attempt["status"], branch=attempt["flash_branch"],
        failure_signature="; ".join(attempt.get("failure_signature", [])),
        flash_boundary_one_sided_kkt=attempt.get("flash_boundary_one_sided_kkt"),
        flash_boundary_attempt_ids=(
            f'flashing={witnesses["flashing"]}; subcooled={witnesses["subcooled"]}'
            if isinstance(witnesses, dict) else None
        ),
        linear_solver=attempt.get("linear_solver", attempt.get("ipopt_options", {}).get("linear_solver")),
        engine_linear_solver=attempt.get("engine_linear_solver"),
        nodes=attempt["specification"]["nodes"][0], seed_attempt_id=attempt.get("seed_attempt_id"),
        execution_id=attempt.get("execution_id"), git_commit=attempt.get("git_commit"),
        worker_sha256=attempt.get("worker_sha256"), driver_sha256=attempt.get("driver_sha256"),
        wall_limit_s=attempt.get("execution", {}).get("wall_limit_s"),
        elapsed_s=attempt.get("branch_elapsed_s", attempt.get("elapsed_s")),
        **{k: attempt.get("design", {}).get(k) for k in (
            "alpha_lean", "p_reb_pa", "dt_hx_k", "h_a_m", "d_a_m", "h_s_m", "d_s_m",
        )},
        suction_pa=obs.get("stripper_top_pressure_pa"), kettle_k=obs.get("reboiler_temperature_k"),
        hx_area_m2=attempt.get("hx_area_m2"), q_reb_gj_per_t=obs.get("q_reb_gj_per_t"),
        capture_fraction=attempt.get("capture_fraction"),
        c_cap_usd_per_t=attempt.get("c_cap_usd_per_t"), c_total_usd_per_t=attempt.get("c_total_usd_per_t"),
        delivered_cost_usd_per_t=obs.get("c_total_delivered_usd_per_t"),
        shaft_mw=shaft / 1e6 if train else None,
        shaft_kwh_t=shaft / (1000 * captured_t_h) if train and captured_t_h else None,
        electric_mw=electricity / 1e6 if electricity is not None else None,
        electric_kwh_t=electricity / (1000 * captured_t_h) if electricity is not None and captured_t_h else None,
        intercooler_mw=n_trains * train["intercooler_reject_w"] / 1e6 if train else None,
        aftercooler_mw=n_trains * train["aftercooler_reject_w"] / 1e6 if train else None,
        teg_regen_mw=n_trains * train["teg_regeneration_w"] / 1e6 if train else None,
        teg_reject_mw=n_trains * train["teg_reject_w"] / 1e6 if train else None,
        teg_removal_kg_h=n_trains * train["teg_water_removed_kg_s"] * 3600 if train else None,
        delivered_fraction=train.get("delivered_co2_fraction"),
        stripper_pressure_drop_pa=train.get("stripper_pressure_drop_pa"),
        peak_discharge_t_k=max((s["tout"] for s in attempt.get("compression_stages", [])), default=None),
        max_isentrope_work_defect_w=max((s["isentropic_work_defect_w"] for s in attempt.get("compression_stages", [])),
                                        default=None),
        absorber_flood=attempt.get("re_l_branch", {}).get("absorber", {}).get("all", {}).get("flood_max"),
        stripper_flood=attempt.get("re_l_branch", {}).get("stripper", {}).get("all", {}).get("flood_max"),
        active_limits=", ".join(f'{d["name"]}[{d["index"]}] {d["side"]}' for d in active),
        active_multipliers="; ".join(f'{d["name"]}[{d["index"]}] {d["side"]}={d["multiplier"]:.12g}' for d in active),
        common_ceiling_usd_per_t_k=attempt.get("common_ceiling_usd_per_t_k"),
        lambda_f_flood=attempt.get("lambda_f_flood"),
        equality_rank=attempt.get("equality_jacobian_rank"), equality_count=attempt.get("equality_count"),
        scaled_residual_inf=attempt.get("scaled_residual_inf"),
        stationarity_inf=attempt.get("scaled_kkt_stationarity_inf"),
        complementarity_inf=attempt.get("scaled_kkt_complementarity_inf"),
        dual_sign_inf=attempt.get("scaled_kkt_dual_sign_inf"),
        plant_energy_w=attempt.get("plant_energy_residual_w"),
        plant_material_relative=attempt.get("plant_relative_material_error"),
        train_energy_w=train.get("energy_residual_w"), train_material_relative=train.get("relative_material_error"),
    )


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def apply_paired_disposition(attempt, paired_certificates):
    cert = paired_certificates.get(attempt.get("attempt_id"))
    return {**attempt, **cert} if cert else attempt


def retain(campaign, output):
    output.mkdir(parents=True, exist_ok=True)
    selected_rows, attempt_rows = [], []
    all_identities = {}
    for model in run.MODELS:
        model_root = campaign / model
        if not (model_root / "selected.json").exists():
            continue
        selected = PAPER.read_json(model_root / "selected.json")
        paired = selected.get("paired_certificates", {})
        identity = PAPER.read_json(model_root / "identity.json")
        all_identities[model] = identity
        for label, attempt_id in selected.items():
            if label == "paired_certificates" or attempt_id is None:
                continue
            path = (model_root / f"{label}.json" if attempt_id.startswith("historical/")
                    else campaign / attempt_id / "attempt.json")
            row = flatten(model, label, apply_paired_disposition(PAPER.read_json(path), paired))
            if label in ("fixed_proxy", "historical_proxy"):
                row["c_total_usd_per_t"], row["c_cap_usd_per_t"] = row["c_cap_usd_per_t"], None
            selected_rows.append(row)
        for path in sorted(model_root.glob("*/*/attempt.json")):
            result = PAPER.read_json(path)
            request = PAPER.read_json(path.with_name("request.json"))
            if result["status"] != "Uncollected_Worker_Result":
                assert result["execution_id"] == request["execution_id"], path
                for key in ("git_commit", "driver_sha256", "worker_sha256"):
                    assert result[key] == request["source"][key] == identity[key], path
            attempt_rows.append(flatten(model, path.parents[1].name, apply_paired_disposition(result, paired)))

    write_table(output / "summary.csv", selected_rows)
    write_table(output / "attempt_summary.csv", attempt_rows)
    evidence = PAPER.read_json(campaign / "property_audit.json")
    basis = dict(
        capture_fraction=.9, trains=4, nodes=[17, 33], co2_delivery_pressure_pa=15.27e6,
        co2_delivery_temperature_k=303.15, co2_delivery_water_mol_ppm=500,
        fluid_advisories=dict(adopted_pressure_ceiling_pa=10e6, working_temperature_k=[313.15, 353.15]),
    )
    PAPER.atomic_json(output / "provenance.json", dict(
        issue=133, basis=basis, model_identity=all_identities, property_validation=evidence,
        readout_sha256=PAPER._sha(Path(__file__)),
        paper2_reference_manifest_sha256=PAPER._sha(PAPER.RETAINED / "provenance.json"),
        reference_sources={
            "b31b": "https://www.netl.doe.gov/projects/files/NaturalGasCombinedCycleNGCCPowerPlantswithCarbonCaptureandExhaustGasRecycleEGR_101623.pdf#page=59",
            "pure_co2": "https://doi.org/10.1063/1.555991",
            "moisture_data": "https://doi.org/10.1016/S0016-7037(03)00273-4",
        },
        hsl_acknowledgment=run.mixed.HSL,
    ))
    with tarfile.open(output / "attempts.tar.xz", "w:xz", preset=9) as archive:
        for path in sorted(p for p in campaign.rglob("*") if p.is_file()):
            archive.add(path, arcname=path.relative_to(campaign), recursive=False)
    archive = output / "attempts.tar.xz"
    assert archive.stat().st_size < 5 * 1024**2, (archive.stat().st_size, archive)
    provenance = output / "provenance.json"
    assert provenance.stat().st_size < 100_000 and len(provenance.read_text().splitlines()) < 3000

    for model in DISPLAY.values():
        by_case = {r["case"]: r for r in selected_rows if r["model"] == model}
        if not all(label in by_case for label in ("coupled", "coupled_33")):
            continue
        mesh = by_case["coupled_33"]["c_total_usd_per_t"] - by_case["coupled"]["c_total_usd_per_t"]
        values = [r["c_total_usd_per_t"] for r in attempt_rows if r["model"] == model and r["accepted"]
                  and r["case"] in ("incumbent", *PAPER.INDEPENDENT_STARTS)]
        print(model, "mesh delta USD/t", mesh, "17-node accepted multistart spread USD/t", np.ptp(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    retain(args.campaign, args.output)
