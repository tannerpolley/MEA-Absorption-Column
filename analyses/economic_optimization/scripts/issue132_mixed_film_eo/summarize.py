"""Package and summarize retained Issue #132 attempts without rerunning the model."""

import argparse
from collections import Counter
import csv
from math import exp, isclose
from pathlib import Path
import tarfile

from run import (
    BEDS, DESIGN_NAMES, DISPLAY, HSL, ROOT, RUN, flood_peaks, historical, paper, selected_attempt,
)

from mea_absorption_column.Flowsheet.stripper import CO2_KG_MOL

OUT = ROOT / "analyses/economic_optimization/results/runs/issue132_mixed_film_eo"
METRICS = (
    "c_cap_usd_per_t", "q_reb_gj_per_t", *DESIGN_NAMES, "hx_area_m2", "capture_fraction",
    "absorber_flood", "stripper_flood",
)
CERTIFICATES = (
    "scaled_residual_inf", "scaled_bound_violation_inf", "equality_jacobian_rank", "equality_count",
    "scaled_kkt_stationarity_inf", "scaled_kkt_complementarity_inf", "scaled_kkt_dual_sign_inf",
    "plant_relative_material_error", "plant_charge_defect", "plant_energy_residual_w",
    "battery_energy_residual_w", "flash_energy_residual_w", "condenser_energy_residual_w",
    "overhead_mixer_energy_residual_w",
)


def table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def numbers(result):
    if result is None:
        return {}
    row = {key: result[key] for key in METRICS if key in result}
    row.update(result.get("design", {}))
    if all(bed in result.get("re_l_branch", {}) for bed in BEDS):
        row.update({f"{bed}_flood": peak for bed, peak in flood_peaks(result).items()})
    return row


def result_row(model, case, attempt):
    row = dict(model=DISPLAY[model], case=case, attempt_id=None, branch=None, accepted=False)
    if attempt is not None:
        row.update(attempt_id=attempt["attempt_id"], branch=attempt["flash_branch"], accepted=attempt["accepted"])
        row.update(numbers(attempt))
        row.update({key: attempt.get(key) for key in CERTIFICATES})
        row["active_bounds"] = ", ".join(
            f'{item["name"]}:{item["side"]}' for item in attempt.get("active_bounds", [])
            if item["name"] in (*DESIGN_NAMES, "reboiler_temperature")
        )
        row["active_constraints"] = ", ".join(
            f'{item["name"]}[{item["index"]}]:{item["side"]}' for item in attempt.get("active_constraints", [])
        )
        item = next((bound for bound in attempt.get("active_bounds", [])
                     if bound["name"] == "h_a_m" and bound["side"] == "lower"), None)
        row["absorber_height_lower_multiplier_usd_per_t_m"] = item["multiplier"] if item is not None else 0.
        row["absorber_height_gap_m"] = attempt["design"]["h_a_m"] - 8. if "design" in attempt else None
    return row


def selected(cases, model, name):
    return selected_attempt(cases.get((model, name), {}))


def coarse(cases, model, prefix):
    tags = ("stage3", "stage3_after_bridge", "stage3_start_low", "stage3_start_high",
            "stage3_start_high_reference_init")
    winners = [a for tag in tags if (a := selected(cases, model, f"{prefix}_{tag}")) is not None]
    return min(winners, key=lambda a: a["objective"]) if winners else None


def delta_row(model, case, a, b):
    left, right = numbers(a), numbers(b)
    return dict(model=DISPLAY[model], case=case, attempt_id=b["attempt_id"] if b else None,
                comparison_attempt_id=a["attempt_id"] if a else None, accepted=bool(a and b),
                **{key: right[key] - left[key] for key in METRICS if key in right and key in left})


def reference(cases, model, nodes):
    if model != "PAS_prime_SO":
        if nodes == 17:
            record, attempt = paper._incumbent(model, (paper.RETAINED / "attempts",))
            index = next(i for i, entry in enumerate(record["attempts"], 1) if entry is attempt)
            return {**attempt, "attempt_id": f'paper2/{record["case_id"]}/{record["generation"]}/{index}'}
        return historical(model, "mesh_33x33")["result"]
    return coarse(cases, model, "reference") if nodes == 17 else selected(cases, model, "reference_mesh_33x33")


def build_summary(cases):
    rows = []
    for model in DISPLAY:
        s17 = coarse(cases, model, "mixed")
        s33 = selected(cases, model, "mixed_mesh_33x33")
        r17, r33 = (reference(cases, model, nodes) for nodes in (17, 33))
        for case, attempt in (("mixed_17", s17), ("mixed_33", s33), ("reference_17", r17), ("reference_33", r33)):
            rows.append(result_row(model, case, attempt))
        for case, a, b in (("mixed_mesh_delta_33_minus_17", s17, s33), ("mixed_minus_reference_17", r17, s17),
                           ("mixed_minus_reference_33", r33, s33)):
            rows.append(delta_row(model, case, a, b))
        if model != "PAS_prime_SO":
            rows.append(delta_row(model, "release_wheel_minus_paper2_fixed_preflight",
                                  historical(model, "preflight")["result"],
                                  selected(cases, model, "preflight_reference")))
    return rows


def attempt_rows(cases):
    for (model, case), record in cases.items():
        for generation in (*record.get("previous_runs", []), record):
            for a in generation["attempts"]:
                yield dict(
                    **result_row(model, case, a), generation=generation["generation"],
                    selected=a["attempt_id"] == generation.get("selected_attempt_id"),
                    admission_status=(generation.get("admission") or {}).get("admission_status")
                    if a["attempt_id"] == generation.get("selected_attempt_id") else None,
                    seed_attempt_id=a.get("seed_attempt_id"), status=a["status"],
                    failure_signature=" | ".join(a["failure_signature"]),
                    flood_violation_absorber=a.get("flood_violation_at_0p80", {}).get("absorber"),
                    flood_violation_stripper=a.get("flood_violation_at_0p80", {}).get("stripper"),
                    linear_solver=a["linear_solver"], engine_linear_solver=a.get("engine_linear_solver"),
                    worker_sha256=a.get("worker_sha256"),
                    elapsed_s=a["branch_elapsed_s"], wall_limit_s=a["wall_limit_s"], iterations=a.get("iterations"),
                    flash_boundary_attempt_ids=a.get("flash_boundary_attempt_ids"),
                )


def reconcile(result):
    """Check the reported cost and duty against the retained annual and per-train bases."""
    obs, ledger = result["observables"], result["ledger"]
    capture = obs["dry_co2_mol_s"] / obs["flue_gas_flow_mol_s"][0]
    duty = obs["reboiler_duty_w"] / (obs["dry_co2_mol_s"] * CO2_KG_MOL * 1e6)
    cost = sum(value for key, value in ledger.items() if key.startswith("annual_cost_usd/")) / ledger["annual_capture_t"]
    for key, recomputed in (("capture_fraction", capture), ("q_reb_gj_per_t", duty), ("c_cap_usd_per_t", cost)):
        if not isclose(result[key], recomputed, rel_tol=1e-7, abs_tol=1e-7):
            raise ValueError(f"{result['attempt_id']} does not reconcile {key}")
    if not isclose(capture, .9, rel_tol=0., abs_tol=1e-7):
        raise ValueError(f"{result['attempt_id']} misses the 90% capture target")


def fmt(value, decimals=3):
    return "—" if value is None else f"{value:.{decimals}f}"


def markdown_table(headers, rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in
                     (headers, ["---"] * len(headers), *rows))


def named_limits(result):
    if result is None:
        return "—"
    bounds = dict(h_a_m="absorber height", d_a_m="absorber diameter", h_s_m="stripper height",
                  d_s_m="stripper diameter", alpha_lean="lean loading", p_reb_pa="kettle pressure",
                  dt_hx_k="HX approach", reboiler_temperature="kettle temperature")
    names = {f"{bounds[b['name']]} {b['side']}" for b in result["active_bounds"] if b["name"] in bounds}
    if any(b["name"] == "stripper" and b["index"] == 5 and b["side"] == "upper" for b in result["active_bounds"]):
        names.add("stripper bottom vapor temperature upper")
    names.update(b["name"].replace("_", " ") for b in result.get("active_constraints", []))
    return ", ".join(sorted(names)) or "—"


def render_report(cases, evidence, summary):
    lines = [
        "# Commercial MEA mixed-film reoptimization",
        "",
        "The NETL B31B case uses four trains, 30 wt% unloaded MEA and 90% dry CO₂ capture. "
        "The absorber uses the finite-rate film and the stripper uses the equilibrium manifold. "
        "Costs cover the Paper 2 ISBL capture island in 2018 USD. The flood cap is 0.80 in both beds, "
        "the kettle ceiling is 393.149 K, and the absorber and stripper Reynolds limits are 4.99 "
        "and 5.01 respectively. Hydraulic checks include the collocation nodes and midpoint audits.",
        "",
        "## Certified designs",
        "",
    ]
    designs = []
    for row in summary:
        if row["case"] not in {"mixed_17", "mixed_33", "reference_17", "reference_33"}:
            continue
        values = [fmt(row.get("c_cap_usd_per_t"), 2), fmt(row.get("q_reb_gj_per_t")), fmt(row.get("alpha_lean"), 4),
                  fmt(row["p_reb_pa"] / 1e3 if "p_reb_pa" in row else None, 2)]
        values.extend(fmt(row.get(key), 2) for key in ("dt_hx_k", "h_a_m", "d_a_m", "h_s_m", "d_s_m", "hx_area_m2"))
        designs.append([row["model"], row["case"].replace("_", " "), row.get("branch") or "—", *values])
    lines += [markdown_table(
        ["Model", "Film and mesh", "Phase", "Cost ($/t)", "Duty (GJ/t)", "Lean loading (mol/mol)",
         "Kettle P (kPa)", "HX ΔT (K)", "Abs. H (m)", "Abs. D (m)", "Strip. H (m)", "Strip. D (m)", "HX area (m²)"],
        designs,
    ), "", "The exact attempts and same-mesh mixed-minus-reference and mesh deltas are in [summary.csv](summary.csv).",
              "",
              "Baseline and Full-Range reference optima are the retained Paper 2 results. A fixed-design "
              "reference replay with the public Engine wheel checks numerical parity at the admission design. "
              "The PAS′-SO reference optima use the current release wheel on both meshes.",
              "", "### Same-mesh film contrast",
              ""]
    for model in DISPLAY:
        best = selected(cases, model, "mixed_mesh_33x33")
        anchor = reference(cases, model, 33)
        coarse_best = coarse(cases, model, "mixed")
        if best is None or anchor is None:
            continue
        design = best["design"]
        contrast = numbers(best)
        ref = numbers(anchor)
        coarse_height = coarse_best["design"]["h_a_m"] if coarse_best else None
        lines.append(
            f"- **{DISPLAY[model]}** · The absorber height is {fmt(coarse_height, 2)} m at 17 nodes "
            f"and {design['h_a_m']:.2f} m at 33 nodes. At 33 nodes the mixed-minus-reference differences "
            f"are {contrast['c_cap_usd_per_t'] - ref['c_cap_usd_per_t']:+.2f} USD/t in capture cost, "
            f"{contrast['q_reb_gj_per_t'] - ref['q_reb_gj_per_t']:+.3f} GJ/t in duty, "
            f"{contrast['d_a_m'] - ref['d_a_m']:+.2f} m in absorber diameter and "
            f"{contrast['d_s_m'] - ref['d_s_m']:+.2f} m in stripper diameter."
        )
    mixed_costs = [(model, selected(cases, model, "mixed_mesh_33x33")) for model in DISPLAY]
    reference_costs = [(model, reference(cases, model, 33)) for model in DISPLAY]
    if all(result is not None for _, result in (*mixed_costs, *reference_costs)):
        orders = [" < ".join(DISPLAY[model] for model, _ in sorted(rows, key=lambda pair: pair[1]["c_cap_usd_per_t"]))
                  for rows in (reference_costs, mixed_costs)]
        lines += [
            "",
            f"At 33 nodes the cost order is {orders[0]} under the reference film and "
            f"{orders[1]} under the mixed film.",
        ]
    lines += ["", "## Quadrature and admission", ""]
    quad = []
    for model, check in evidence["quadrature"].items():
        a, b = ([next((attempt for case in cases.values() for attempt in case["attempts"]
                       if attempt["attempt_id"] == attempt_id), None) for attempt_id in check["attempt_ids"]]
                if "attempt_ids" in check else [None, None])
        qa = next((record.get("admission") for record in cases.values()
                   if a and record.get("selected_attempt_id") == a["attempt_id"]), None)
        qb = next((record.get("admission") for record in cases.values()
                   if b and record.get("selected_attempt_id") == b["attempt_id"]), None)
        resolved_admission = qa if evidence["quadrature_points"] == 5 else qb
        delta = check.get("delta", {})
        quad.append([DISPLAY[model], fmt(delta.get("capture_fraction"), 9),
                     fmt(delta.get("q_reb_gj_per_t"), 7), fmt(delta.get("c_cap_usd_per_t"), 7),
                     "Pass" if check["passed"] else "Open or outside gate",
                     resolved_admission["admission_status"] if resolved_admission else "—"])
    lines += [markdown_table(["Model", "Δ capture fraction", "Δ duty (GJ/t)", "Δ cost ($/t)", "5 vs 9", "Admission"], quad),
              "", f"The campaign uses **{evidence['quadrature_points']} quadrature points** and unanchored MEA diffusivities.",
              "", "## Numerical and physical certificates", ""]
    active, checks, convergence = [], [], []
    for model, label in DISPLAY.items():
        s17, s33 = coarse(cases, model, "mixed"), selected(cases, model, "mixed_mesh_33x33")
        for mesh, result in (("17", s17), ("33", s33)):
            height = result_row(model, f"mixed_{mesh}", result)
            active.append([label, mesh, named_limits(result), fmt(height.get("absorber_height_gap_m"), 4),
                           fmt(height.get("absorber_height_lower_multiplier_usd_per_t_m"), 6)])
            for prefix, anchor in (("mixed", result), ("reference", reference(cases, model, int(mesh)))):
                if anchor is None:
                    continue
                reconcile(anchor)
                checks.append([
                    label, f"{prefix} {mesh}", f'{anchor["equality_jacobian_rank"]}/{anchor["equality_count"]}',
                    f'{max(anchor["scaled_residual_inf"], anchor["scaled_bound_violation_inf"]):.2e}',
                    f'{max(anchor[key] for key in CERTIFICATES if key.startswith("scaled_kkt")):.2e}',
                    f'{anchor["plant_relative_material_error"]:.2e}', f'{anchor["plant_charge_defect"]:.2e}',
                    f'{abs(anchor["plant_energy_residual_w"]):.2e}',
                    f'{max(abs(anchor[key]) for key in CERTIFICATES if key.endswith("energy_residual_w") and key in anchor):.2e}',
                ])
        starts = [selected(cases, model, f"mixed_{tag}") for tag in
                  ("stage3", "stage3_start_low", "stage3_start_high")]
        if starts[0] is None:
            starts[0] = selected(cases, model, "mixed_stage3_after_bridge")
        raw_count = sum(a is not None for a in starts)
        if starts[2] is None and model == "PAS_prime_SO":
            starts[2] = selected(cases, model, "mixed_stage3_start_high_reference_init")
        found = [a for a in starts if a is not None]
        costs = [a["c_cap_usd_per_t"] for a in found]
        spread = max(costs) - min(costs) if len(costs) > 1 else None
        mesh_delta = s33["c_cap_usd_per_t"] - s17["c_cap_usd_per_t"] if s17 and s33 else None
        convergence.append([
            label, f"{raw_count}/3", f"{len(found)}/3", fmt(spread, 5),
            "Pass" if len(found) == 3 and spread < .05 else "Open or outside gate", fmt(mesh_delta, 5),
            "Pass" if mesh_delta is not None and abs(mesh_delta) < .10 else "Open or outside gate",
        ])
    lines += [
        markdown_table(["Model", "Mesh", "Active mixed-film limits", "Abs. height gap (m)",
                        "Abs. height bound multiplier ($/t/m)"], active), "",
        markdown_table(["Model", "Case", "Equality rank", "Scaled primal", "Scaled KKT", "Plant material",
                        "Plant charge", "Plant energy (W)", "Largest energy defect (W)"], checks), "",
        markdown_table(["Model", "Certified original starts", "Certified after recovery", "Cost spread ($/t)", "Start agreement",
                        "33 minus 17 ($/t)", "Mesh cost agreement"], convergence), "",
        "Full node and midpoint hydraulic bounds, design-bound multipliers, cost ledgers and phase checks "
        "are retained with the attempts. Specific duty was independently recomputed from kettle duty and "
        "dry product flow, and cost was recomputed from the annual accounts and annual capture.", "",
        "## Search and claim limits", "",
    ]
    recovered = selected(cases, "PAS_prime_SO", "mixed_stage3_start_high_reference_init")
    if recovered:
        lines += [
            "The PAS′-SO high design was retried from its own cold seven-decision guess, using the "
            "enhancement-reference absorber only to prepare its initial state. The absorber interface was "
            "refreshed before optimizing the target mixed-film model. The commercial solve used the original "
            f"decision set and constraint limits. Its certified cost was {recovered['c_cap_usd_per_t']:.6f} USD/t.",
            "",
        ]
    all_attempts = list(attempt_rows(cases))
    failed = [row for row in all_attempts if not row["accepted"]]
    dispositions = Counter(row["status"] for row in failed)
    wet_seed = selected(cases, "PAS_prime", "preflight_mixed_q5_cap80_wet_seed")
    deadline_notes = []
    for (model, case), record in cases.items():
        for attempt in record["attempts"]:
            if attempt["status"] != "Branch_Wall_Deadline":
                continue
            points = attempt.get("checkpoints", [])
            stages = ", ".join(
                f'{point["status"]} with scaled residual {point["scaled_residual_inf"]:.3g}'
                for point in points if isinstance(point.get("scaled_residual_inf"), (int, float))
            )
            detail = f" Returned checkpoints recorded {stages}." if stages else ""
            deadline_notes.append(
                f"- {DISPLAY[model]}, {case.replace('_', ' ')}, {attempt['flash_branch']} reached "
                f"the {attempt['wall_limit_s']:.0f} s wall deadline.{detail} The branch outcome remains unresolved."
            )
    lines += [
        f"The archive preserves all {len(all_attempts)} branch attempts across {len(cases)} cases. "
        f"Of these, {len(failed)} lack certification. [attempt_summary.csv](attempt_summary.csv) gives each "
        "attempt's status, exact continuation source and failure signature. A failed branch leaves the "
        "corresponding search outcome open unless its numerical evidence establishes a limiting mechanism.",
        "",
        *[f"- {status} · {count}" for status, count in sorted(dispositions.items())],
        "",
        *deadline_notes,
        "",
        *([
            "The Full-Range fixed-design flashing attempt put stripper node 13 vapor water at its "
            "0.001 mol/s lower bound. The largest scaled residual was 0.06875 in the adjoining stripper "
            "water balance. The plant water and CO₂ defects were 7.89% and 2.81%. Peak floods of 0.735 "
            "and 0.651 ruled out a saturated flood cap at that returned point.",
            *([
                f"The wet Baseline mixed-film seed certified the same Full-Range problem at the 0.80 cap. "
                f"Stripper vapor water stayed above {min(wet_seed['blocks']['stripper'][3]):.1f} mol/s, "
                f"and the scaled residual dropped to {wet_seed['scaled_residual_inf']:.2e}. This identifies "
                "a start-dependent dry solution while preserving the original attempt.",
            ] if wet_seed else []),
            "",
        ] if "full_range_preflight_diagnosis" in evidence else []),
        "These are stationary designs for the specified B31B model and economic boundary. The contrast "
        "changes both films together. The Engine working-range advisories apply to these modeled states. "
        "The certifying KKT checks and the independent starts bound the search evidence to the tested starts "
        "and phases. The provenance records the PAS′-SO bulk states and loading-path bounds at each "
        "certified design for comparison with the bundle's qualification envelope.",
        "",
        *([
            "The first interface seeds refused the signed endpoint because $G-Dm$ was nonpositive. "
            "At the Baseline absorber bottom, the zero-jump defect was −0.0001065 mol/(m² s) and the "
            "defect at 0.125 was +0.03574 mol/(m² s). The initializer found the signed root within the "
            "same interval while preserving the kinetic domain check. The refusals and the probe are retained.",
            "",
        ] if "interface_bracket_diagnosis" in evidence else []),
        "Component and derivative evaluations of the reactive state dominate the computational work. "
        "Only branch winners or eligible phase-local precursors are refined to 33 nodes. The campaign uses "
        "one thread per branch, reuses the same solved physical basis at refinement and limits each attempt "
        "to 600 s or 900 s from initialization through certification.",
        "",
        HSL, "",
        "See [provenance.json](provenance.json) for the release wheel and input identities and "
        "[verification.txt](verification.txt) for the repository checks.",
        "",
    ]
    return "\n".join(lines)


def so_column_envelope(cases):
    envelope = {}
    for prefix in ("mixed", "reference"):
        for nodes, result in ((17, coarse(cases, "PAS_prime_SO", prefix)),
                              (33, selected(cases, "PAS_prime_SO", f"{prefix}_mesh_33x33"))):
            if result is None:
                continue
            blocks = result["blocks"]
            mea = blocks["mea"][0]
            beds = {}
            for bed in BEDS:
                co2, temperatures, pressure, jump = (blocks[bed][0], blocks[bed][4], blocks[bed][6], blocks[bed][11])
                bulk = [value / mea for value in co2]
                film = [loading * exp(step) for loading, step in zip(bulk, jump, strict=True)]
                beds[bed] = dict(temperature_k=[min(temperatures), max(temperatures)],
                                 pressure_pa=[min(pressure), max(pressure)], bulk_loading=[min(bulk), max(bulk)],
                                 film_path_loading=[min(bulk + film), max(bulk + film)])
            envelope[f"{prefix}_{nodes}"] = beds
    return envelope


def package_attempts(scratch, output):
    paths = sorted((scratch / "attempts").glob("*.json"))
    with tarfile.open(output, "w:xz", preset=9) as archive:
        for path in paths:
            archive.add(path, arcname=f"attempts/{path.name}")
    if output.stat().st_size >= 5 * 1024**2:
        raise ValueError("Attempt archive exceeds the 5 MiB supporting-evidence limit")
    with tarfile.open(output) as archive:
        if len(archive.getmembers()) != len(paths) or any(
            archive.extractfile(f"attempts/{path.name}").read() != path.read_bytes() for path in paths
        ):
            raise ValueError("Attempt archive does not match the original case JSON bytes")


COMMITTED_CAMPAIGN_COMMIT = "e1f1073945654c7c08017ff7c5dd08c61341ef58"
COMMITTED_E1F10739_DRIVER_SHA = "9ecbb29c845649d5067df0ba09d1903d10cfe7c2111e531ee6b87cf9a5d5b1e2"
COMMITTED_E1F10739_WORKER_SHA = "0081d61eb9906e028a622e9485b7dc15aadf2f6fdf2c33cf5c57fab2cc8b6869"
COMMITTED_E1F10739_FILES = {
    "analyses/economic_optimization/scripts/issue132_mixed_film_eo/run.py": COMMITTED_E1F10739_DRIVER_SHA,
    "analyses/economic_optimization/scripts/paper2_b31b_cost_opt/run.py": "690318b321b91d0d5419038ef466424b1483bd7f878c4531466097d3f58b5884",
    "src/mea_absorption_column/Flowsheet/closed_loop.py": "ea22d5a3234b5741777ba53cb7b4bd8c1849ba3070fec05a5112d3b4d1342034",
    "src/mea_absorption_column/Flowsheet/economic_opt.py": "dce0a0d288db1a33e03fb4d4523de53babd07651e5b26a4cbf8850e2b10eac62",
    "src/mea_absorption_column/Flowsheet/stripper.py": "b9c7c88d6580bfae58ffce7365431adea52ce44f76dd271c7aedbd5d922656bf",
}


UNCOMMITTED_WORKTREE_SHAS = {
    "analyses/economic_optimization/scripts/issue132_mixed_film_eo/run.py": {
        "c91da62787627f3d89c90d182570f58a11b424501b50f2d731e4b5405d7d67cc",
        "6934c295ade9ed20f19fe992ea00ac1445492b6eb7587c552dd1caf7df852c89",
        "87856e9fddf3f54007a713c7f7cce0b8cb49add4c2f8cf7e58da7fe9d1c6d65f",
    },
    "src/mea_absorption_column/Flowsheet/stripper.py": {
        "1a8f1e2a21d78f7566dbdd8f5db429f4fd10a5d8fec6217876f23576063637db",
    },
}


def _git_blob_sha256(commit, relpath, cache):
    key = (commit, relpath)
    if key not in cache:
        import hashlib
        import subprocess

        proc = subprocess.run(
            ["git", "-C", str(paper.ROOT), "show", f"{commit}:{relpath}"],
            capture_output=True, check=False,
        )
        cache[key] = hashlib.sha256(proc.stdout).hexdigest() if proc.returncode == 0 else None
    return cache[key]


def resolve_source_revision(relpath, sha, recorded_commit=None, cache=None):
    if not sha:
        return "unknown"
    cache = {} if cache is None else cache
    if recorded_commit and _git_blob_sha256(recorded_commit, relpath, cache) == sha:
        return recorded_commit
    if sha == COMMITTED_E1F10739_FILES.get(relpath):
        return COMMITTED_CAMPAIGN_COMMIT
    if sha in UNCOMMITTED_WORKTREE_SHAS.get(relpath, ()):
        return "uncommitted_worktree_iteration"
    return "unknown"


def build_case_provenance(cases):
    driver_key = "analyses/economic_optimization/scripts/issue132_mixed_film_eo/run.py"
    blob_cache = {}
    result = {}
    for (model, case), record in cases.items():
        controller_sources = dict(record["provenance"]["source_sha256"])
        controller_worker = record["provenance"].get("worker_sha256")
        recorded_commit = record["provenance"].get("git_commit") or record["provenance"].get("git_head") or record["provenance"].get("commit")
        attempts_info = []
        for attempt in record["attempts"]:
            w_sha = attempt.get("worker_sha256")
            recorded_d_sha = attempt.get("driver_sha256")
            if recorded_d_sha is not None:
                inferred_d_sha = recorded_d_sha
                attribution = "recorded_by_worker"
            elif w_sha == COMMITTED_E1F10739_WORKER_SHA:
                inferred_d_sha = COMMITTED_E1F10739_DRIVER_SHA
                attribution = "inferred_from_worker_sha256"
            else:
                inferred_d_sha = controller_sources.get(driver_key)
                attribution = "inferred_from_controller_record"
            attempts_info.append({
                "attempt_id": attempt["attempt_id"],
                "worker_sha256": w_sha,
                "recorded_driver_sha256": recorded_d_sha,
                "inferred_driver_sha256": inferred_d_sha,
                "inferred_driver_revision": resolve_source_revision(
                    driver_key, inferred_d_sha, recorded_commit=recorded_commit, cache=blob_cache,
                ),
                "driver_attribution": attribution,
            })
        source_revisions = {
            path: resolve_source_revision(path, sha, recorded_commit=recorded_commit, cache=blob_cache)
            for path, sha in controller_sources.items()
        }
        result[f"{model}_{case}"] = {
            "controller_source_sha256": controller_sources,
            "controller_worker_sha256": controller_worker,
            "source_revisions": source_revisions,
            "attempt_execution": attempts_info,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = {}
    for path in sorted((args.scratch / "attempts").glob("*.json")):
        record = paper.read_json(path)
        cases[record["model"], record["case"]] = record
    evidence = paper.read_json(args.scratch / "campaign.json")
    probe = args.scratch / "interface_probe.json"
    if probe.exists():
        evidence["interface_bracket_diagnosis"] = paper.read_json(probe)
    water_probe = args.scratch / "full_range_preflight_diagnosis.json"
    if water_probe.exists():
        evidence["full_range_preflight_diagnosis"] = paper.read_json(water_probe)
    replay_path = args.scratch / "committed_replay_verification.json"
    if replay_path.exists():
        evidence["committed_replay_verification"] = paper.read_json(replay_path)
    evidence.update(
        hsl_acknowledgment=HSL,
        archive_count=len(cases),
        pas_prime_so_column_envelope=so_column_envelope(cases),
        committed_model_revision=COMMITTED_CAMPAIGN_COMMIT,
        provenance_notes=(
            "Every accepted case used the exact committed model equation modules "
            "(closed_loop.py, economic_opt.py, stripper.py, paper2_b31b_cost_opt/run.py) from "
            f"commit {COMMITTED_CAMPAIGN_COMMIT}. For PAS_prime_SO_mixed_mesh_33x33, "
            "PAS_prime_SO_reference_stage3, and PAS_prime_SO_reference_mesh_33x33, the controller "
            "process started from an earlier in-memory driver hash while its worker subprocesses "
            f"recorded committed worker_sha256 {COMMITTED_E1F10739_WORKER_SHA} from {COMMITTED_CAMPAIGN_COMMIT}; "
            "archived attempts did not record a full driver file hash, so attempt_execution records "
            "recorded_driver_sha256=null and marks full-file driver attribution explicitly as "
            "inferred_from_worker_sha256 or inferred_from_controller_record. Earlier worktree-local "
            "driver iterations (c91da627, 6934c295, 87856e9f) and pre-fix stripper.py (1a8f1e2a on "
            "the three rejected cap100 probes) were not separately committed in Git and are marked "
            "uncommitted_worktree_iteration."
        ),
        case_provenance=build_case_provenance(cases),
    )
    summary = build_summary(cases)
    table(args.output / "summary.csv", summary)
    (args.output / "README.md").write_text(render_report(cases, evidence, summary), encoding="utf-8")
    table(args.output / "attempt_summary.csv", list(attempt_rows(cases)))
    paper.atomic_json(args.output / "provenance.json", evidence)
    package_attempts(args.scratch, args.output / "attempts.tar.xz")


if __name__ == "__main__":
    main()
