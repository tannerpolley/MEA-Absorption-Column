"""Rich loading and bottom CO₂ fugacity of the retained PAS′ intercooled columns.

Re-evaluates saved states with the #114 routines; no column is solved. Run from the
repository root with `uv run --frozen python <this file>`.
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent.relative_to(Path.cwd())
CONTROL = HERE.with_name("issue114_pas_intercooled")
COLUMNS = HERE.with_name("issue120_pas_prime_absorber") / "columns"
sys.path.insert(0, str(CONTROL))
from run import CASES, SLICE, fit_a_seed, read  # noqa: E402
from summarize import COMMON_INPUTS, csv_rows, metrics, observations, phase_probe, profiles, write_csv  # noqa: E402

control = {(row["case"], row["arm"]): row for row in csv_rows(CONTROL / "summary.csv")}
capture = {(row["case"], row["arm"]): row for row in csv_rows(COLUMNS.parent / "summary.csv")}
REPORTED = {"pas_prime_reduced": None, "pas_prime_fixed": "PAS′ fixed", "pas_prime_refit": "PAS′ refit"}
FIELDS = ("capture_pct", "rich_loading", "bottom_gas_fugacity_Pa", "bottom_liquid_fugacity_Pa",
          "bottom_driving_force_Pa", "liquid_tap_RMSE_K", "gas_tap_RMSE_K")


def compact(case, arm, row):
    return {"case": case, "arm": arm, **{key: row.get(key) for key in FIELDS}}


rows, fixed_state = [], []
measured, taps = observations()
for case in CASES:
    fit = read(fit_a_seed(case))
    rows += [compact(case, arm, control[case, arm]) for arm in ("fit_a_reduced", "fit_a_species")]
    fit_species = read(Path(control[case, "fit_a_species"]["attempt"]))
    fit_state = np.asarray(fit_species["native_profile"]["state_matrix"][:12])[:, 0]
    evaluate = None
    for arm, reported in REPORTED.items():
        path = next((COLUMNS / case / arm.removeprefix("pas_prime_")).glob("attempt.json*"))
        attempt = read(path)
        assert attempt["native_profile"]["grid"] == fit["native_profile"]["grid"]
        for key in COMMON_INPUTS:
            assert attempt["resolved_inputs"][key] == fit["resolved_inputs"][key], (case, arm, key)
        row = metrics(path, attempt, "pas_reduced" if reported is None else "pas_fixed")
        assert row["checks_pass"], (case, arm)
        if reported:
            np.testing.assert_allclose(row["capture_pct"], float(capture[case, reported]["capture_pct"]), rtol=1e-12)
        if evaluate is None:
            evaluate, _ = phase_probe(path.parent.with_suffix(".request.json"), attempt)
        row.update(profiles(case, arm, attempt, evaluate, taps)[2])
        rows.append(compact(case, arm, row))
        if arm == "pas_prime_fixed":
            fit_liquid = float(control[case, "fit_a_species"]["bottom_liquid_fugacity_Pa"])
            at_fit_state = evaluate(fit_state)[0]
            fixed_state.append({
                "case": case, "fit_a_at_fit_a_state_Pa": fit_liquid, "pas_prime_at_fit_a_state_Pa": at_fit_state,
                "fixed_state_change_Pa": at_fit_state - fit_liquid,
                "pas_prime_at_pas_prime_state_Pa": row["bottom_liquid_fugacity_Pa"],
                "coupled_driving_force_change_Pa": row["bottom_driving_force_Pa"]
                - float(control[case, "fit_a_species"]["bottom_driving_force_Pa"])})
write_csv(HERE / "summary.csv", rows)
write_csv(HERE / "fixed_state.csv", fixed_state)
