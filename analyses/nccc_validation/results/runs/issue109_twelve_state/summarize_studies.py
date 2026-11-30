"""Summarize retained twelve-state profiles and matched 65-to-129-node responses."""

import csv
import importlib.util
import json
import math
import re

import numpy as np

from run_studies import ENHANCEMENT, MESH, RUN, STUDIES, read, sensitivity_jobs

NODES = (65, 129)
LEAD = "finite_rate_epcsaft_henry"


def load_script(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAPTURE = load_script(ENHANCEMENT / "summarize.py", "capture_summary")
TAPS = load_script(ENHANCEMENT / "tap_temperatures.py", "temperature_summary")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def baseline_path(film, case, nodes):
    case_lower = case.lower()
    if film == LEAD:
        restart = "_restarted" if (case, nodes) == ("5C", 129) else ""
        return MESH / f"finite_rate_{case_lower}_trapezoidal_{nodes}{restart}/attempt.json"
    if case == "7C" and film in {"manifold", "enhancement"}:
        return MESH / f"{film}_{case_lower}_trapezoidal_{nodes}/attempt.json"
    directory = RUN / "baseline" / film / case
    retries = sorted(directory.glob(f"*/n{nodes}/attempt.json"))
    for candidate in [directory / f"n{nodes}/attempt.json", *retries]:
        if candidate.exists() and CAPTURE.summarize_attempt(candidate, film, nodes, require_physical=True):
            return candidate
    return None


def summarize_path(path, film, nodes):
    if path is None or not path.exists():
        return None
    record = CAPTURE.summarize_attempt(path, film, nodes, require_physical=True)
    if record is None:
        return None
    a = read(path)
    assert a["config"]["numerics"]["method"] == "trapezoidal", path
    assert a["config"]["numerics"]["solver_settings"]["end_clustering"] == 1., path
    assert a["config"]["numerics"]["solver_settings"]["nodes"] == nodes, path
    p = np.asarray(a["result"]["profile"])
    assert p.shape == (12, nodes)
    assert np.isfinite(p).all(), path
    z = np.asarray(a["result"]["grid"])
    peak = int(np.argmax(p[4]))
    record.update(
        peak_liquid_K=float(p[4, peak]),
        peak_liquid_z_over_H=float(z[peak] / z[-1]),
        physical_acceptance=a["physical_acceptance"],
        physical_checks=a["physical_certification"]["scope"],
        scaled_physical_residual_inf=a["physical_certification"]["scaled_residual_inf"],
    )
    if a["diagnostics"].get("finite_rate_film"):
        hatta = [node["hatta"] for node in a["diagnostics"]["finite_rate_film"]]
        record["hatta_range"] = [min(hatta), max(hatta)]
    return record


def baseline_summary():
    old = read(ENHANCEMENT / "summary.json")

    def attempt(film, case, nodes):
        return summarize_path(baseline_path(film, case, nodes), film, nodes)

    summary = CAPTURE.summarize(NODES, attempt, require_enhancement=False)
    summary.update(axial_method="trapezoidal", end_clustering=1.)
    for film, rows in summary["films"].items():
        for row, old_row in zip(rows, old["films"][film], strict=True):
            assert row["case"] == old_row["case"]
            upwind = old_row["capture_pct"][-2:]
            row["upwind_capture_pct"] = upwind
            row["trapezoidal_minus_upwind_pp"] = [
                c - previous if c is not None else None for c, previous in zip(row["capture_pct"], upwind, strict=True)
            ]
    dump(RUN / "summary.json", summary)
    TAPS.summarize_temperatures(RUN, 65, "tap_temperatures_n65", by_case=True)
    TAPS.summarize_temperatures(RUN, 129, by_case=True)
    return summary


def response(condition, baseline):
    quantities = ("capture_pct", "peak_liquid_K")
    if any(row is None for row in condition + baseline):
        return None
    changes = {}
    for name in quantities:
        matched = [float(run[name] - ref[name]) for run, ref in zip(condition, baseline, strict=True)]
        changes[name] = {
            "at_65": matched[0], "at_129": matched[1],
            "response_change_65_to_129": matched[1] - matched[0],
            "response_exceeds_mesh_change": abs(matched[1]) >= abs(matched[1] - matched[0]),
            "predicted_change_65_to_129": condition[1][name] - condition[0][name],
        }
    return changes


def sensitivity_summary(summary):
    lead = {r["case"]: r["runs"] for r in summary["films"][LEAD]}
    rows = {study: [] for study in STUDIES if study != "baseline"}
    humidity = {}
    for study, case, quantity, value in sensitivity_jobs():
        label = f"{quantity}_{value}" if quantity is not None else case
        directory = STUDIES[study] / study / label
        attempts = []
        for nodes in NODES:
            candidates = [directory / f"n{nodes}/attempt.json", *sorted(directory.glob(f"*/n{nodes}/attempt.json"))]
            candidates = [r for path in candidates if (r := summarize_path(path, LEAD, nodes)) is not None]
            attempts.append(candidates[0] if candidates else None)
        record = dict(case=case, quantity=quantity, value=value, runs=attempts, reference_runs=lead[case],
                      response=response(attempts, lead[case]))
        if record["response"] and quantity == "unity":
            record["capture_matches_reference_at_0_01_pct"] = [
                f"{run['capture_pct']:.2f}" == f"{ref['capture_pct']:.2f}"
                for run, ref in zip(attempts, lead[case], strict=True)
            ]
        if record["response"] and study == "transport":
            fields = ("hatta", "gas_resistance", "kinetic_resistance", "manifold_resistance")
            perturbed, original = [read(run["path"])["diagnostics"]["finite_rate_film"] for run in (attempts[-1], lead[case][-1])]
            record["median_129_node_perturbed_reference_ratios"] = {
                key: float(np.median([p[key] / b[key] for p, b in zip(perturbed, original, strict=True)]))
                for key in fields
            }
        if study == "humidity":
            humidity[case] = attempts
        if study == "gas_basis":
            record["matched_pcsaft_wet_runs"] = humidity[case]
            record["dry_minus_wet_with_pcsaft_humidity"] = response(attempts, humidity[case])
        rows[study].append(record)
    for directory in set(STUDIES.values()):
        dump(directory / "responses.json", {key: rows[key] for key in rows if STUDIES[key] == directory})
    return rows


TIME = re.compile(r"elapsed_s=([\d.]+) user_s=([\d.]+) system_s=([\d.]+) peak_rss_kib=(\d+) exit=(\d+)")


def attempt_inventory():
    inventory = {}
    for directory in sorted(set(STUDIES.values())):
        for log in sorted(directory.rglob("n*.log")):
            times = TIME.search(log.read_text())
            if times is None:
                interruption_path = log.parent / "interruption.json"
                if interruption_path.exists():
                    interruption = read(interruption_path)
                    if interruption["stdout_stderr"] == log.name:
                        inventory[str(log)] = dict(
                            attempt_path=str(log.parent / interruption["attempt"]),
                            exit_code=interruption["campaign_exit_code"],
                            cpu_s=None, wall_s=None, failure=interruption["campaign_stop"],
                            interruption=str(interruption_path),
                        )
                continue
            wall, user, system, rss, exit_code = times.groups()
            path = log.with_suffix("") / "attempt.json"
            attempt = read(path) if path.exists() else {}
            result = attempt.get("result") or {}
            failure = attempt.get("failure") or {}
            inventory[str(log)] = dict(
                attempt_path=str(path) if path.exists() else None,
                wall_s=float(wall), cpu_s=float(user) + float(system), peak_rss_kib=int(rss), exit_code=int(exit_code),
                numerical_acceptance=attempt.get("numerical_acceptance"),
                physical_acceptance=attempt.get("physical_acceptance"),
                solver_status=result.get("status"), scaled_residual_inf=result.get("scaled_residual_inf"),
                scaled_bound_violation_inf=result.get("scaled_bound_violation_inf"),
                physical_checks=(attempt.get("physical_certification") or {}).get("scope"),
                failure={key: failure.get(key) for key in ("kind", "phase", "message")} if failure else None,
            )
    cpu_hours = math.fsum(row["cpu_s"] for row in inventory.values() if row["cpu_s"] is not None) / 3600
    dump(RUN / "attempts.json", dict(attempts=inventory, cpu_hours=cpu_hours,
                                    untimed_attempts=sum(row["cpu_s"] is None for row in inventory.values())))
    return inventory


def compare_capture(summary):
    path = RUN / "capture_comparison.csv"
    fields = ("case", "film", "axial_nodes", "observed_capture_pct", "upwind_capture_pct",
              "trapezoidal_capture_pct", "trapezoidal_minus_upwind_pp", "attempt_path")
    with path.open("w", newline="") as stream:
        output = csv.writer(stream, lineterminator="\n")
        output.writerow(fields)
        for film, rows in summary["films"].items():
            for row in rows:
                for i, nodes in enumerate(NODES):
                    run = row["runs"][i]
                    output.writerow((row["case"], film, nodes, row["measured_capture_pct"], row["upwind_capture_pct"][i],
                                     row["capture_pct"][i], row["trapezoidal_minus_upwind_pp"][i], run["path"] if run else None))


def main():
    summary = baseline_summary()
    rows = sensitivity_summary(summary)
    compare_capture(summary)
    attempts = attempt_inventory()
    print("Accepted 129-node film and case pairs", sum(r["runs"][-1] is not None for films in summary["films"].values() for r in films))
    print("Matched sensitivity responses", {study: sum(r["response"] is not None for r in records) for study, records in rows.items()})
    print("Retained attempts", len(attempts), "Recorded CPU hours",
          math.fsum(a["cpu_s"] for a in attempts.values() if a["cpu_s"] is not None) / 3600)


if __name__ == "__main__":
    main()
