"""Summarize retained runs and evaluate an exact caloric duty decomposition."""
import csv
import json
from pathlib import Path
from importlib.metadata import version
import warnings

import casadi as ca
import numpy as np

from mea_absorption_column.Flowsheet.stripper import CO2_KG_MOL
from mea_absorption_column.Flowsheet.units import TEMPERATURE_CEILING, phase_at
from mea_absorption_column.Thermodynamics.casadi_reactive import build_caloric_flow_function
from mea_absorption_column.Thermodynamics.reactive_bundle import engine_liquid, engine_stripper_vapor

from run import CASES, MODELS, PART1, ROOT, RUN, measurement, sha, source, verify_bundle


def write_csv(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (RUN / f"{name}.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def duty_terms(liquid, caloric, result, measured, pressure):
    blocks = result["blocks"]
    mea = blocks["mea"][0] if "mea" in blocks else measured["rich"][1]
    tr = blocks["reboiler_temperature"][0]
    bottom = blocks["stripper"]
    lean, boil = blocks["lean"], blocks["boil"]
    bottom_flow = ca.DM([bottom[0][0], mea, bottom[1][0]])
    middle = ca.DM([bottom[0][0], mea, lean[1]])
    lean_feed = ca.DM([lean[0], mea, lean[1]])
    _, _, partial = caloric([tr, pressure, *boil])
    hin = float(phase_at(liquid, bottom[4][0], pressure, bottom_flow)[-1])
    ht, hm, hl = [float(phase_at(liquid, tr, pressure, flow)[-1]) for flow in (bottom_flow, middle, lean_feed)]
    values = np.array([ht - hin, hl - hm + boil[0] * float(partial[0]), hm - ht + boil[1] * float(partial[1])])
    scale = blocks["product"][0] * CO2_KG_MOL * 1e6
    _, native = liquid.solve((tr, pressure, lean[0], mea, lean[1]))
    return dict(zip(("q_sensible_gj_t", "q_desorption_gj_t", "q_water_vaporization_gj_t"), values / scale, strict=True)) | {
        "q_decomposition_error_w": sum(values) - blocks["reboiler_duty"][0],
        "engine_linear_solver": native.linear_solver,
    }


def main():
    summary, profiles = [], []
    pilot_reference = {case: measurement(case, source(case)) for case in CASES}
    for model, dataset in MODELS.items():
        liquid = engine_liquid(dataset, dataset / "ideal-gas-thermochemistry.json")
        vapor = engine_stripper_vapor(dataset)
        caloric = build_caloric_flow_function(vapor)
        pattern = sorted((RUN / "attempts" / model).glob("*.json"))
        for path in pattern:
            if path.name.endswith(".input.json"):
                continue
            attempt = json.loads(path.read_text())
            request, result = attempt["request"], attempt.get("result", {})
            if request["kind"] == "continuation":
                continue
            successful = result.get("numerical_accepted", False) and result.get(
                "plant_accepted", result.get("battery_accepted", False))
            row = {key: value for key, value in request.items() if key not in ("warm", "warm_secondary")}
            row.update(accepted=successful, status=result.get("status", attempt.get("failure")),
                       elapsed_s=attempt.get("elapsed_s"), attempt=str(path.relative_to(RUN)),
                       diagnostic=attempt.get("diagnostic", result.get("certificate_error")))
            row.update({k: v for k, v in result.items() if k not in ("blocks", "initialization", "open_loop")
                        and not isinstance(v, (dict, list))})
            measured = attempt.get("measurements")
            if measured and request["kind"] in ("standalone", "pilot"):
                row.update({key: value for key, value in measured.items() if key.startswith("measured_")})
                row["feed_basis"] = (measured.get("feed_basis", "raw_rich_measurement")
                                     if request["kind"] == "standalone" else "closed_loop_absorber")
                reference = pilot_reference[request["case"]]
                for basis in ("solvent_inferred", "gas_side"):
                    capture_key = f"{basis}_captured_co2_mol_s"
                    captured = reference[capture_key]
                    row[capture_key] = captured
                    row[f"{basis}_normalized_reported_q_reb_gj_per_t"] = (
                        measured["measured_duty_kw"] / (captured * CO2_KG_MOL * 1e3))
                if request["kind"] == "standalone":
                    co2, mea, water = measured["rich"]
                    row.update(feed_rich_co2_mol_s=co2, feed_rich_mea_mol_s=mea,
                               feed_rich_water_mol_s=water, feed_rich_loading=co2 / mea,
                               gas_side_outlet_water_mol_s=measured.get("gas_side_outlet_water_mol_s"))
            blocks = result.get("blocks")
            if blocks:
                tr = blocks["reboiler_temperature"][0]
                mea = blocks["mea"][0] if "mea" in blocks else measured["rich"][1]
                pressure = request["pressure"]
                row.update(duty_kw=blocks["reboiler_duty"][0] / 1e3, reboiler_temperature_k=tr,
                           reboiler_temperature_margin_k=TEMPERATURE_CEILING - tr, mea_mol_s=mea,
                           captured_co2_mol_s=blocks["product"][0],
                           loading_lean=blocks["lean"][0] / mea)
                if successful:
                    try:
                        row.update(duty_terms(liquid, caloric, result, measured, pressure))
                    except (ValueError, RuntimeError) as error:
                        row["decomposition_failure"] = str(error)
                    profile = np.asarray(blocks["stripper"])
                    for k, point in enumerate(profile.T):
                        grid = 12. * (1. - np.cos(np.pi * k / (profile.shape[1] - 1))) / 2.
                        profiles.append(dict(model=model, label=request["label"], pressure=pressure, z_m=grid,
                                             t_liquid_k=point[4], t_vapor_k=point[5], loading=point[0]/mea,
                                             y_co2=point[2] / (point[2] + point[3])))
            summary.append(row)
    # Preserve failed first attempts and prefer the first accepted result for each requested basis.
    principal = {}
    for row in summary:
        key = (row["model"], row["label"].split("_retry")[0])
        previous = principal.get(key)
        if previous is None or (row["accepted"] and (not previous["accepted"] or (
                row["kind"] == "optimum" and row["q_reb_gj_per_t"] < previous["q_reb_gj_per_t"]))):
            principal[key] = row
    direct = {(row["model"], row["pressure"]): row["loading_lean"]
              for row in principal.values() if row["kind"] == "optimum" and row["accepted"]}
    for row in summary:
        target = direct.get((row["model"], row["pressure"]))
        if (row["kind"] == "verification" and row["accepted"] and target is not None
                and abs(row["loading_lean"] - target) <= 1e-6):
            principal[row["model"], row["label"].split("_retry")[0]] = row
    selected = list(principal.values())
    write_csv("attempt_summary", summary)
    write_csv("stripper_profiles", profiles)
    for pressure in (150, 175):
        write_csv(f"closed_loop_sweep_{pressure}kPa", [r for r in selected
                  if r["kind"] == "sweep" and r["pressure"] == pressure * 1000])
    optima = [r | {"optimum_method": "direct EO"} for r in selected if r["kind"] == "optimum"]
    for model in MODELS:
        for pressure in (150e3, 175e3):
            sweep = [r for r in selected if r["kind"] == "sweep" and r["pressure"] == pressure
                     and r["model"] == model and r["accepted"]]
            if sweep:
                optima.append(min(sweep, key=lambda r: r["q_reb_gj_per_t"]) | {"optimum_method": "sampled sweep"})
    write_csv("optima_summary", optima)
    write_csv("nccc_benchmark", [r for r in selected if r["kind"] in ("pilot", "standalone")
                                and "_duty_continuation_" not in r["label"]])
    write_csv("verification_spot_checks", [r for r in selected if r["kind"] in ("verification", "sensitivity")])
    paths = [
        "src/mea_absorption_column/BVP/Coupled_Column.py",
        "src/mea_absorption_column/BVP/Methods/Casadi_Collocation.py",
        "src/mea_absorption_column/Properties/vapor_transport.py",
        "src/mea_absorption_column/Properties/Transport_Properties.py",
        "src/mea_absorption_column/Properties/Thermophysical_Properties.py",
        "src/mea_absorption_column/Thermodynamics/reactive_bundle.py",
        "src/mea_absorption_column/Thermodynamics/casadi_reactive.py",
    ]
    paths += [str(path.relative_to(ROOT)) for path in (ROOT / "src/mea_absorption_column/Flowsheet").glob("*.py")]
    input_files = {}
    for case in CASES:
        variant = "K6-corrected" if case == "K6" else case
        transport = PART1 / f"inputs/{variant}.transport.json"
        declared_case = ROOT / json.loads(transport.read_text())["case"]["repository_path"]
        input_files[case] = {str(path.relative_to(ROOT)): sha(path) for path in (transport, declared_case)}
    provenance = dict(
        issue=120, design_comment=7428111715, base_commit="944a0dcafa5cc2501b34d6f57b25de2b766003a2",
        engine_commit="38fba6d496b64f932c3235359f86fc4ffa7393cf",
        engine_wheel_sha256="9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1",
        amine_thermodynamics_commit="07f9480d6", threads={"OMP": 1, "OPENBLAS": 1, "MKL": 1},
        profiles="State matrices in attempts, cosine-clustered on 12 m stripper",
        bundle_sha256={model: verify_bundle(model) for model in MODELS},
        part1_case_and_transport_sha256=input_files,
        source_sha256={path: sha(ROOT / path) for path in paths},
        nccc_sha256={name: sha(ROOT / "src/mea_absorption_column/data" / name)
                     for name in ("NCCC_2014_cases.csv", "NCCC_2017_cases.csv")},
        package_versions={name: version(name) for name in ("casadi", "epcsaft", "numpy", "scipy", "matplotlib")},
    )
    (RUN / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
