"""Retain and check the matched solve and fixed-iterate evidence for issue #131."""
import argparse
import gzip
import io
from pathlib import Path
import shutil
import tarfile

import numpy as np
from scipy.sparse import csc_matrix

from benchmark import read, write
from callback_throughput import DUTIES, SWEEP, TIMED, finite_array, sha


THRESHOLD = 1e-12


def process_ok(path):
    process = path / "process.json"
    return process.exists() and read(process).get("status") == 0


def retain_attempt(source, target):
    target.mkdir(parents=True, exist_ok=True)
    for name in ("measurement.json", "process.json"):
        if (path := source / name).exists() and path.resolve() != (target / name).resolve():
            shutil.copyfile(path, target / name)
    if (path := source / "run.log").exists() and path.stat().st_size:
        with path.open("rb") as inp, gzip.open(target / "run.log.gz", "wb") as out:
            shutil.copyfileobj(inp, out)
    elif (path := source / "run.log.gz").exists() and path.resolve() != (target / "run.log.gz").resolve():
        shutil.copyfile(path, target / "run.log.gz")
    for name in ("result.json.gz", "iterate.npz"):
        if (stale := target / name).exists() and source.resolve() != target.resolve():
            stale.unlink()


def archive_payloads(folder, target):
    entries = []
    for attempt in sorted(p for p in folder.iterdir() if p.is_dir()):
        for name in ("result.json.gz", "iterate.npz"):
            if (path := attempt / name).exists():
                entries.append((attempt.name, name, path))
    if not entries:
        return
    archive = target / "payloads.tar.xz"
    with tarfile.open(archive, mode="w:xz") as tf:
        for attempt_name, name, path in entries:
            raw = gzip.decompress(path.read_bytes()) if name.endswith(".gz") else path.read_bytes()
            member = name[:-3] if name.endswith(".gz") else name
            info = tarfile.TarInfo(f"{attempt_name}/{member}")
            info.size = len(raw)
            info.mtime = 0
            tf.addfile(info, io.BytesIO(raw))


def retain_replay_arrays(dirs, target):
    for d in dirs:
        if not d.exists():
            continue
        for npz in sorted(d.glob("*.npz")):
            dest = target / d.name / npz.name
            if npz.resolve() != dest.resolve():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(npz, dest)


def compare_replay(folder, target):
    dirs = [folder / f"replay-{side}" for side in ("A", "B")]
    if not all((d / "measurement.json").exists() and process_ok(d) for d in dirs):
        retain_replay_arrays(dirs, target)
        return {"accepted": False, "failure": "Missing a completed fixed-iterate replay with process status 0"}
    records = [{r["iterate"]: r for r in read(d / "measurement.json")["solver"]} for d in dirs]
    if records[0].keys() != records[1].keys() or not records[0]:
        retain_replay_arrays(dirs, target)
        return {"accepted": False, "failure": "Replay iterate identities differ", "iterates": [list(r) for r in records]}
    result = []
    for iterate, before in records[0].items():
        after = records[1][iterate]
        same = before["sha256"] == after["sha256"]
        deltas = dict.fromkeys(("residual", "residual_jac", "jacobian", "capture", "scaled_duties"), 0.)
        if not same:
            arrays = []
            for d in dirs:
                path = d / f"{iterate}.npz"
                shutil.copyfile(path, target / d.name / path.name)
                with np.load(path) as data:
                    arrays.append(dict(data))
            a, b = arrays
            assert a["jacobian_shape"].tolist() == b["jacobian_shape"].tolist()
            for key in ("residual", "residual_jac"):
                assert a[key].shape == b[key].shape
                deltas[key] = float(np.max(np.abs(a[key] - b[key])))
            matrices = [csc_matrix((c["jacobian"], c["jacobian_row"], c["jacobian_col"]),
                                   shape=c["jacobian_shape"]) for c in (a, b)]
            deltas["jacobian"] = float(np.max(np.r_[0., np.abs((matrices[1] - matrices[0]).data)]))
            assert a["observables"].shape == b["observables"].shape
            deltas["capture"] = float(abs(a["observables"][0] - b["observables"][0]))
            deltas["scaled_duties"] = float(np.max(np.r_[0., abs(a["observables"][1:] - b["observables"][1:])]))
        result.append({"iterate": iterate, "bit_equal": same, "max_abs_difference": deltas,
                       "accepted": max(deltas.values()) <= THRESHOLD})
    return {"accepted": all(r["accepted"] for r in result), "points": result}


def native_dispatch(calls):
    return sum(v for k, v in calls.items() if k == "bulk_scalar" or k.startswith("pressure_")
               or (k.startswith("bulk_") and "_first_width_" in k))


def sample_summary(values):
    low, median, high = np.percentile(values, [25, 50, 75])
    return {"n": len(values), "median": float(median), "iqr": [float(low), float(high)],
            "range": [float(min(values)), float(max(values))]}


def paired_delta(paths, records, workload):
    with np.load(paths[0] / "iterate.npz") as a, np.load(paths[1] / "iterate.npz") as b:
        assert np.array_equal(a["initial"], b["initial"]), "Initial scaled primal iterates differ"
        scaled_state_delta = float(np.max(np.abs(b["solution"] - a["solution"])))
    a, b = [read(path / "result.json.gz") for path in paths]
    if workload == "3C":
        state_delta = (np.asarray(b["result"]["profile"]) - np.asarray(a["result"]["profile"]))[:11]
        design_delta = {}
        raw_state_delta = np.max(abs(state_delta), axis=1).tolist()
    else:
        design_delta = {name: b["design"][name] - a["design"][name] for name in a["design"]}
        raw_state_delta = {name: np.max(abs(np.asarray(b["blocks"][name]) - a["blocks"][name]), axis=1).tolist()
                           for name in ("absorber", "stripper")}
    before, after = records
    return {"capture_fraction": after["capture_fraction"] - before["capture_fraction"],
            "signed_duties_w": {d: after["duties"][d] - before["duties"][d] for d in DUTIES} if "duties" in before else {},
            "design": design_delta, "max_abs_bulk_states_by_row": raw_state_delta,
            "max_abs_scaled_primal": scaled_state_delta,
            "scaled_residual_inf": [before["scaled_residual_inf"], after["scaled_residual_inf"]]}


def summarize(source, retained):
    summary = {}
    for workload in (*TIMED, *SWEEP):
        folder, target = source / workload, retained / workload
        if not folder.exists():
            continue
        for attempt in sorted(p for p in folder.iterdir() if p.is_dir()):
            retain_attempt(attempt, target / attempt.name)
        archive_payloads(folder, target)
        result = {"replay": compare_replay(folder, target)}
        summary[workload] = result
        if workload not in TIMED:
            continue
        measures = {side: [] for side in ("A", "B")}
        deltas, measured_iterates = [], set()
        for before in sorted(folder.glob("[0-9][0-9]-A")):
            paths = [before, before.with_name(before.name[:-1] + "B")]
            if not all((p / "measurement.json").exists() and process_ok(p) for p in paths):
                continue
            records = [read(p / "measurement.json") for p in paths]
            if not all(r.get("accepted") and r["status"] == "Solve_Succeeded" for r in records):
                continue
            deltas.append(paired_delta(paths, records, workload))
            for side, path, r in zip(measures, paths, records, strict=True):
                with np.load(path / "iterate.npz") as arrays:
                    measured_iterates.update(sha(finite_array(arrays[k]).tobytes()) for k in ("initial", "solution"))
                primary = "conservative_column" if workload == "3C" else "mea_flowsheet"
                native_seconds = sum(t for k, t in r["call_wall_s"].items()
                                     if native_dispatch({k: 1}) or k == "equilibrium_solves")
                end_to_end = read(path / "process.json")["end_to_end_s"]
                measures[side].append({
                    "end_to_end_s": end_to_end,
                    "ipopt_s": sum(x["wall_s"] for x in r["solver"] if x["name"] == primary),
                    "native_dispatch": native_dispatch(r["calls"]),
                    "equilibrium_solves": r["calls"].get("equilibrium_solves", 0),
                    "native_action_and_equilibrium_wall_share": native_seconds / end_to_end,
                })
        result["solve_deltas_B_minus_A"] = deltas
        result["complete_pairs"] = len(deltas)
        replayed = {p["iterate"] for p in result["replay"].get("points", [])}
        if missing := measured_iterates - replayed:
            result["replay"].update(accepted=False, missing_timed_iterates=sorted(missing))
        result["samples"] = measures
        result["statistics"] = {side: {key: sample_summary([m[key] for m in samples]) for key in samples[0]}
                                for side, samples in measures.items() if samples}
        if deltas:
            result["paired_end_to_end_speedup"] = sample_summary(
                [a["end_to_end_s"] / b["end_to_end_s"] for a, b in zip(*measures.values(), strict=True)]
            )
    write(retained / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("retained", type=Path)
    args = parser.parse_args()
    summary = summarize(args.source, args.retained)
    failed = [w for w in (*TIMED, *SWEEP)
              if not summary.get(w, {}).get("replay", {}).get("accepted")
              or (w in TIMED and summary[w]["complete_pairs"] != 5)]
    if failed:
        raise SystemExit(f"Incomplete or failed issue #131 acceptance gates: {', '.join(failed)}")
