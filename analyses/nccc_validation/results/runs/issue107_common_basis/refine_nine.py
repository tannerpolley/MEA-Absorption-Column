"""Re-solve the matched wet nine-species cases at tolerance 1e-4 to measure their axial discretization error."""
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from mea_absorption_column.Run_Model import run_model
from run_study import CASES, MASS_INPUTS, RUN, read

TAPS = sorted({float(row["z_over_H"]) for row in csv.DictReader((RUN / "taps.csv").open())})


def refine(case):
    request = read(RUN / "nine" / case / "wet_new.request.json")
    attempt = read(RUN / "nine" / case / "wet_new.attempt.json.gz")
    native, old = attempt["native_profile"], attempt["profiles"]["T"]
    result = run_model(
        pd.read_csv(MASS_INPUTS, index_col=0).loc[[case]], method="scipy-bvp", data_type="mass", return_details=True,
        staged_beds=False, thermo_model="epcsaft_reactive_nine", solver_settings={
            **request["settings"], "verbose": 0, "tol": 1e-4, "_resolved_inputs": request["resolved_inputs"],
            "jacobian_mode": "native", "reactive_reuse_states": True,
            "initial_guess_scaled": np.asarray(native["_native_state_scaled"]), "initial_guess_z": native["_native_grid"]})
    new = result["_profiles"]["T"].reset_index()
    shift = max(np.abs(np.interp(TAPS, new["Position"], new[k]) - np.interp(TAPS, old["Position"], old[k])).max()
                for k in ("Tl", "Tv"))
    return dict(case=case, converged=result["success"], tolerance=1e-4, nodes=result["final_mesh_nodes"],
                max_rms_residual=result["max_rms_residual"], capture_pct=result["capture_pct"],
                capture_change_pp=result["capture_pct"] - attempt["result"]["capture_pct"], max_tap_change_K=shift)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(refine, CASES))
    with (RUN / "nine_refinement.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
