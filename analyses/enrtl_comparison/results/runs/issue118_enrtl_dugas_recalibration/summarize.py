"""Build issue #118 ledgers from retained pressure solves, column attempts and controls."""
import re

import numpy as np
import pandas as pd

from mea_absorption_column.Thermodynamics.enrtl import EnrtlLiquid, wheel_identity
from mea_absorption_column.Transport.Species_Film import ELEMENTS
from mea_absorption_column.config.column import ENRTL_PRESETS, FIT_A_FILM_RATE_MULTIPLIER
from run import (ATM_PA, CASES, DEFECTS, FIT_A, INPUT, LOCAL6, MODELS, OUT, PAS, PRIOR, ROOT,
                 FilmCases, identity, nodes_for, read, read_lines, seed_for, settings, write)
from calibrate_dugas import HOLDOUT, TRAIN, rms, slope_error, statistics

FIXED = FIT_A_FILM_RATE_MULTIPLIER
DISCLOSURE = "local6_limitation"
PATTERN = re.compile(r"(\dC)_(\w+)_(\d+)_(\d+)_rate([0-9.]+)_gondal([01])(?:_.*)?")
METRICS = ("capture_mae_pp", "bias_pp", "liquid_rmse_K", "vapor_rmse_K")
CONFOUNDS = ("Fit A and eNRTL jointly differ in liquid calorics (native EOS versus VLE loading heat), "
             "density (solved-state versus correlation), and film speciation (nine versus six species).")


def csv(name, rows):
    frame = pd.DataFrame(rows)
    frame[DISCLOSURE] = LOCAL6
    frame.to_csv(OUT / f"{name}.csv", index=False)


def dugas():
    groups, predictions, summary, domains = [], [], {}, {}
    fit_a_cases = FilmCases()
    rows = settings()
    fit_a_henry = []
    for i in range(8):
        first = rows[6*i]
        pressure = ATM_PA + first["pressure_psig"] * 6894.757293168
        bulk = fit_a_cases.case(first["T_C"] + 273.15, pressure, first["loading"], first["mea_molal"],
                                first["product_kl_m_s"])["bulk"]
        fit_a_henry.append(bulk.fugacity_pa / bulk.concentrations[0])

    for model in ("fit_a", *MODELS):
        directory = FIT_A if model == "fit_a" else OUT / "dugas" / model
        profile = read(directory / "profile.json")
        labels = ("bounded",) if model == "fit_a" else ("frozen", "frozen_no_gondal")
        group_scores = {}
        for label in labels:
            group_scores[label] = []
            for i in range(8):
                record = read_lines(directory / f"{label}_{i}.jsonl")[-1]
                key = dict(model=model, evaluation=label, group=i, split="train" if i in TRAIN else "holdout",
                           rate=record["multiplier"])
                stats = statistics(record)
                repeated = {k: record[k] for k in ("in_validated_domain", "equilibrium_residual",
                            "activity_equilibrium_defect", "transfer_henry_pa_m3_mol") if k in record}
                henry = record.get("transfer_henry_pa_m3_mol", fit_a_henry[i])
                row = {**key, **stats, **repeated, "relative_slope_error": slope_error(stats),
                       "group_best_multiplier": profile["group_best_multipliers"][str(i)]["multiplier"],
                       "group_slope_matched": profile["group_best_multipliers"][str(i)]["matched_slope_within_profile"],
                       "transfer_henry_pa_m3_mol": henry, "henry_ratio_squared": (henry / fit_a_henry[i])**2}
                group_scores[label].append(row)
                groups.append(row)
                predictions.extend({**key, **p, "all_solves_accepted": record["all_solves_accepted"]}
                                   for p in record["rows"])
        primary = group_scores[labels[0]]
        logo_key = "leave_one_training_group_out_range" if model == "fit_a" else "unrestricted_leave_one_training_group_out_range"
        fit = dict(rate=primary[0]["rate"], logo_range=profile[logo_key],
                   holdouts=[primary[i] for i in HOLDOUT], **{DISCLOSURE: LOCAL6})
        for name, indices in (("train", TRAIN), ("holdout", HOLDOUT)):
            fit[name] = {k: float(rms([primary[i][k] for i in indices]))
                         for k in ("relative_slope_error", "rmse_mol_m2_s", "normalized_rmse")}
        if model != "fit_a":
            all_records = [record for label in ("profile", *labels) for i in range(8)
                           for record in read_lines(directory / f"{label}_{i}.jsonl")]
            solves = [solve for record in all_records for solve in record["solves"]]
            shifts = [off["predicted_slope_mol_m2_s_pa"] / on["predicted_slope_mol_m2_s_pa"] - 1
                      for on, off in zip(primary, group_scores["frozen_no_gondal"], strict=True)]
            fit.update(stage_2_eligible=profile["stage_2_eligible"], rate_over_fit_a=fit["rate"] / FIXED,
                       training_henry_ratio_squared_range=[min(primary[i]["henry_ratio_squared"] for i in TRAIN),
                                                           max(primary[i]["henry_ratio_squared"] for i in TRAIN)],
                       gondal_off_relative_slope_shift=shifts, pressure_solves=len(solves),
                       rejected_group_rate_records=sum(not g["all_solves_accepted"] for g in all_records),
                       wall_s=sum(s["solve_s"] for s in solves),
                       maximum_defects={k: max(float(np.max(s[k])) for s in solves) for k in DEFECTS})
            domains[model] = dict(states=len(primary), outside=sum(not r["in_validated_domain"] for r in primary),
                                  max_equilibrium_residual=max(r["equilibrium_residual"] for r in primary),
                                  max_activity_equilibrium_defect=max(r["activity_equilibrium_defect"] for r in primary))
            write(directory / "comparison.json", {**fit, "groups": group_scores})
        summary[model] = fit
    csv("dugas_groups", groups)
    csv("dugas_predictions", predictions)
    write(OUT / "dugas_summary.json", summary)
    return domains


def matched_controls(name):
    table = pd.read_csv(PRIOR / f"{name}.csv")
    table = table[table.gondal & (table.rate == FIXED) & (table.cells == 96)
                  & (table.nodes == table.case.map(nodes_for))].copy()
    table["arm"] = np.where(table.model == "fit_a", "reference", "fixed")
    if name == "cases":
        table.loc[table.model != "fit_a", "source"] = table.loc[table.model != "fit_a", "source"].map(
            lambda source: str((PRIOR / source).relative_to(ROOT)))
    return table


def columns():
    controls, taps = matched_controls("cases"), matched_controls("taps")
    assert len(controls) == 21 and len(taps) == 105
    reference = controls.query("model == 'fit_a'").set_index("case")
    positions = taps.query("model == 'fit_a'")
    cases, temperatures, attempts = [], [], []
    evaluators = {model: EnrtlLiquid(ENRTL_PRESETS[preset]) for model, preset in MODELS.items()}
    for directory in sorted([*(OUT / "attempts").glob("*"), *(OUT / "previous_attempts").glob("*")]):
        match = PATTERN.fullmatch(directory.name)
        if not match:
            continue
        case, model, nodes, cells, rate, gondal = match.groups()
        key = dict(case=case, model=model, nodes=int(nodes), cells=int(cells), rate=float(rate),
                   gondal=gondal == "1", arm="recalibrated")
        paths = [p for p in directory.glob("attempt.json*") if p.is_file()]
        if not paths:
            attempts.append({**key, "source": str((directory / "run.log").relative_to(ROOT)),
                             "status": "launch_refused", "cause": "output directory existed before column launch"})
            continue
        path, = paths
        record = read(path)
        result = record.get("result") or {}
        cert = record.get("physical_certification") or {}
        capture = cert.get("capture") or {}
        failure = record.get("failure") or {}
        execution = record["execution"]
        source = identity(path)["path"]
        solver = record.get("study_linear_solver")
        if directory.name.endswith("_mumps"):
            key["arm"] = "matched_mumps"
            solver = "mumps"
        if directory.name.endswith("_ma57_option_file_probe"):
            key["arm"] = "solver_probe"
        attempts.append({**key, "source": source, "status": execution["status"],
                         "numerical": record["numerical_acceptance"], "physical": record["physical_acceptance"],
                         "linear_solver": solver,
                         "wall_s": execution.get("runtime_s"), "scaled_residual_inf": result.get("scaled_residual_inf"),
                         "capture_pct": capture.get("percent"), "cause": failure.get("message"),
                         "stage_at_failure": failure.get("phase")})
        if not cert.get("species_film"):
            continue
        native = record["native_profile"]
        states, grid = np.asarray(native["state_matrix"]), np.asarray(native["grid"])
        parameters = record["resolved_inputs"]["parameters"]
        fit_a_source = ROOT / reference.loc[case, "source"]
        matches = read(fit_a_source)["resolved_inputs"]["parameters"] == parameters
        assert matches
        evaluator = evaluators[model]
        outside = sum(not evaluator.solve(u[4], (u[0], parameters[0][1], u[1])).in_validated_domain
                      for u in states.T)
        film = cert["species_film"]
        face_defect = []
        elements = ELEMENTS[:, :6]
        for node in film["nodes"]:
            flux = np.insert(np.asarray(node["solute_flux_mol_m2_s"]), 2, node["water_flux_mol_m2_s"], axis=0)
            inventory = elements @ flux
            scale = np.delete(elements, 2, axis=1) @ node["flux_scales_mol_m2_s"]
            face_defect.append(float(np.max(np.abs(inventory - inventory[:, :1]) / scale[:, None])))
        defects = dict(omitted_balance=max(film["scaled_omitted_balance_inf"]), charge=max(film["scaled_charge"]),
                       zero_current=max(film["scaled_current_inf"]), element_defect=max(film["scaled_element_flux_defect_inf"]),
                       actual_face_element_defect=max(face_defect))
        residual = result["scaled_residual_inf"]
        observed = reference.loc[case, "observed_pct"]
        bounded = cert["original_bounds"]["accepted"]
        accepted = (record["numerical_acceptance"] == record["physical_acceptance"] == "accepted"
                    and residual <= 1e-7 and max(defects.values()) <= 1e-6 and not outside
                    and bounded and capture["accepted"] and solver in ("ma57", "mumps"))
        cases.append({**key, **defects, "source": source, "linear_solver": solver, "capture_pct": capture["percent"],
                      "observed_pct": observed, "error_pp": capture["percent"] - observed,
                      "wall_s": execution["runtime_s"], "column_residual": residual, "accepted": accepted,
                      "matches_fit_a_inputs": matches, "bulk_outside_validated_domain": outside,
                      "total_outside_validated_domain_evaluations": result["enrtl_statistics"]["outside_validated_domain"],
                      "bounds_accepted": bounded, "capture_accepted": capture["accepted"]})
        for tap in positions[positions.case == case].itertuples():
            row = {**key, "z_over_H": tap.z_over_H, "observed_K": tap.observed_K}
            for phase, idx in (("liquid", 4), ("vapor", 5)):
                value = np.interp(tap.z_over_H, grid / grid[-1], states[idx])
                row.update({f"{phase}_K": value, f"{phase}_error_K": value - tap.observed_K})
            temperatures.append(row)
    c = pd.concat([controls, pd.DataFrame(cases)], ignore_index=True)
    t = pd.concat([taps, pd.DataFrame(temperatures)], ignore_index=True)
    csv("cases", c)
    csv("taps", t)
    csv("attempts", attempts)
    standard = c[c.gondal & (c.nodes == c.case.map(nodes_for)) & (c.cells == 96)]
    primary = standard[standard.arm.isin(("reference", "fixed", "recalibrated"))]
    metrics = []
    for last in ("7C", "6C"):
        for (model, arm), group in primary[primary.case <= last].groupby(["model", "arm"], sort=False):
            selected = group[group.accepted]
            selected_taps = t[(t.model == model) & (t.arm == arm) & t.gondal & (t.cells == 96)
                              & (t.nodes == t.case.map(nodes_for)) & t.case.isin(selected.case)]
            metrics.append(dict(model=model, arm=arm, subset=f"1C–{last}", cases=len(selected),
                                taps=len(selected_taps), expected_cases=int(last[0]),
                                capture_mae_pp=selected.error_pp.abs().mean(), bias_pp=selected.error_pp.mean(),
                                liquid_rmse_K=rms(selected_taps.liquid_error_K),
                                vapor_rmse_K=rms(selected_taps.vapor_error_K)))
    changes = []
    for base in primary.query("arm == 'recalibrated' and accepted").itertuples():
        paired = c[(c.case == base.case) & (c.model == base.model) & (c.arm == base.arm) & c.accepted]
        paired_taps = t[(t.case == base.case) & (t.model == base.model) & (t.arm == base.arm)]
        original = paired_taps[(paired_taps.nodes == base.nodes) & (paired_taps.cells == 96) & paired_taps.gondal]
        for check in paired.itertuples():
            if (check.nodes, check.cells, check.gondal) == (base.nodes, 96, True):
                continue
            response = paired_taps[(paired_taps.nodes == check.nodes) & (paired_taps.cells == check.cells)
                                   & (paired_taps.gondal == check.gondal)]
            aligned = original.merge(response, on="z_over_H", suffixes=("_original", "_variant"), validate="1:1")
            assert len(aligned) == len(original) == len(response)
            changes.append(dict(case=check.case, model=check.model, nodes=check.nodes, cells=check.cells,
                                gondal=check.gondal, delta_capture_pp=check.capture_pct - base.capture_pct,
                                **{f"max_{phase}_tap_change_K": max(abs(aligned[f"{phase}_K_variant"]
                                                                       - aligned[f"{phase}_K_original"]))
                                   for phase in ("liquid", "vapor")}))
    csv("summary", metrics)
    csv("sensitivities", changes)
    new = primary.query("arm == 'recalibrated'")
    domains = {model: dict(states=int(g.nodes.sum()), outside=int(g.bulk_outside_validated_domain.sum()),
                           outside_evaluator_calls=int(g.total_outside_validated_domain_evaluations.sum()))
               for model, g in new.groupby("model")}
    mumps = standard.query("arm == 'matched_mumps' and accepted")
    solver_pairs = new[new.accepted].merge(mumps, on=["case", "model"], suffixes=("_ma57", "_mumps"))
    differences = dict(paired_cases=len(solver_pairs))
    if len(solver_pairs):
        differences["max_capture_pp"] = float(max(abs(solver_pairs.capture_pct_ma57 - solver_pairs.capture_pct_mumps)))
        paired_taps = t[t.gondal & (t.nodes == t.case.map(nodes_for)) & (t.cells == 96)]
        solver_taps = paired_taps.query("arm == 'recalibrated'").merge(
            paired_taps.query("arm == 'matched_mumps'"), on=["case", "model", "z_over_H"],
            suffixes=("_ma57", "_mumps"), validate="1:1")
        differences.update({f"max_{phase}_tap_K": float(max(abs(solver_taps[f"{phase}_K_ma57"]
                                                                - solver_taps[f"{phase}_K_mumps"])))
                            for phase in ("liquid", "vapor")})
    result = {"metrics": metrics, "sensitivities": changes, "primary_domain": domains, "solver_comparison": differences,
              "local6_limitation": LOCAL6, "fit_a_comparison_limits": CONFOUNDS}
    write(OUT / "summary.json", result)
    return domains


def provenance(dugas_domains, column_domains):
    seed_paths = [seed_for(case, model, nodes_for(case)) for case in CASES for model in MODELS]
    seed_paths.extend(seed_for("3C", model, 65) for model in MODELS)
    sample = read(seed_paths[0])["engine"]
    assert identity(INPUT)["sha256"] == read(PAS)["dugas_settings"]["sha256"]
    write(OUT / "provenance.json", dict(
        engine_commit=sample["expected_commit"], engine_wheel_sha256=sample["expected_sha256"],
        mea_enrtl_wheel_sha256=wheel_identity(), dugas_settings=identity(INPUT), dugas_identity_reference=identity(PAS),
        fit_a_dugas_reference=identity(FIT_A / "comparison.json"), issue115_seeds=list(map(identity, seed_paths)),
        metadata_restored_seeds=list(map(identity, sorted((OUT / "seeds").glob("*.json")))),
        nccc_column_linear_solver="MA57, explicitly selected in the isolated CasADi Ipopt process",
        dugas_bulk_domain=dugas_domains, nccc_primary_bulk_domain=column_domains,
        validated_domain={"temperature_K": [293.15, 393.15], "loading": [0.05, 0.60],
                          "unloaded_mea_mass_fraction": [0.15, 0.40]},
        local6_limitation=LOCAL6, fit_a_comparison_limits=CONFOUNDS))


if __name__ == "__main__":
    provenance(dugas(), columns())
