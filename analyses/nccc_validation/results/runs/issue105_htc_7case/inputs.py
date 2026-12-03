"""Matched wet NCCC requests and exact retained Fit A seed records."""
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from mea_absorption_column.column import _safe, _case_frame, _resolved_inputs, resolve_column_config

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
REPLAY = ROOT / "analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate"
SCRATCH = ROOT / ".tmp_local/issue105_htc_7case"
THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS"), "1")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(value), indent=2, allow_nan=False) + "\n")


def archive(case, stage):
    record_path, = (REPLAY / case).glob(f"*-{stage}-1.json")
    record = json.loads(record_path.read_text())
    data = gzip.decompress((record_path.parent / record["numerical_record"]).read_bytes())
    if hashlib.sha256(data).hexdigest() != record["numerical_record_sha256"]:
        raise ValueError(f"Numerical record digest mismatch for {case} {stage}")
    return record, json.loads(data)


def seed_path(case, nodes):
    return SCRATCH / f"{case}_n{nodes}_restored" / "attempt.json"


def restore_seed(case, nodes):
    """Relocate the verified reduced profile after checking all identified physical inputs."""
    with gzip.open(HERE/"seeds"/f"{case}_n{nodes}.json.gz", "rt") as stream:
        record = json.load(stream)
    config = resolve_column_config(request_for(case, nodes, "seed", SCRATCH))
    inputs = _safe(_resolved_inputs(config, _case_frame(config)[0]))
    assert all(inputs[key] == record["resolved_inputs"][key]
               for key in ("case_id", "parameters", "raw_input", "conserved_policy"))
    hashes = {os.path.relpath(p, ROOT): h for p,h in config.dependencies.input_hashes}
    assert hashes == record["physical_input_hashes"]
    assert config.engine.commit == record["engine"]["expected_commit"]
    assert config.engine.sha256 == record["engine"]["actual_sha256"]
    write(seed_path(case,nodes), {**record, "config":config.as_dict()})


def wall_limit(nodes):
    return 600 if nodes == 33 else 1200


def request_for(case, nodes, stage, directory):
    path, = (REPLAY / case).glob(f"*-{stage}-1.json")
    request = json.loads(path.read_text())["request"]
    request["numerics"]["solver_settings"]["nodes"] = nodes
    request["execution"].update(output_dir=os.path.relpath(directory), wall_limit_s=wall_limit(nodes),
                                threads=1, process_isolation=True)
    if stage == "species":
        request["initialization"]["values"]["retained_profile"] = os.path.relpath(
            seed_path(case, nodes))
    return request


if __name__ == "__main__":
    for i in range(1,8):
        restore_seed(f"{i}C", 33 if i < 6 else 65)
    restore_seed("7C", 33)
