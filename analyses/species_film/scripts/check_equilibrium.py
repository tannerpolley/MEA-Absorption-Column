"""Verify species-film detailed balance and conservation on the fit-A basis."""
import json
from pathlib import Path
import sys

import numpy as np

from film_cases import FilmCases, FilmSolve
from mea_absorption_column.Transport.Species_Film import FINITE

# Element inventories in the fit-A species order (C, H, N, O).
ELEMENTS = np.array([
    [1, 2, 0, 2, 3, 1, 1, 0, 0],
    [0, 7, 2, 8, 6, 1, 0, 3, 1],
    [0, 1, 0, 1, 1, 0, 0, 0, 0],
    [2, 1, 1, 1, 3, 3, 3, 1, 1],
])
FORCED_LIMIT = 1e-6
EPS100 = 100 * np.finfo(float).eps


def conservation(solver, values):
    phase = solver.phase
    flux = np.array(values[1])
    flux_scale = solver.flux_scale
    elemental = ELEMENTS @ np.insert(flux, phase.water, np.asarray(values[7]).ravel(), axis=0)
    element_defect = elemental - elemental[:, :1]
    element_scale = ELEMENTS[:, phase.solutes] @ flux_scale
    gas_transfer_scale = abs(flux[0, 0]) * np.maximum(1, ELEMENTS[:, 0])
    omitted = phase.solutes.index(phase.meah)
    return {
        "omitted_balance_scaled": float(np.max(np.abs(values[4].full()[omitted]))),
        "omitted_balance_mol_m2_s": float(np.max(np.abs(values[3].full()[omitted]))),
        "charge_scaled": float(np.max(np.abs(values[5].full()))),
        "current_scaled": float(np.max(np.abs(values[6].full())) /
                                (np.abs(phase.charge[phase.solutes]) @ flux_scale)),
        "current_over_faraday_mol_m2_s": float(np.max(np.abs(values[6].full()))),
        "element_flux_defect_mol_m2_s": np.max(np.abs(element_defect), axis=1).tolist(),
        "element_flux_defect_scaled": (np.max(np.abs(element_defect), axis=1) / element_scale).tolist(),
        "element_flux_defect_over_surface_transfer": (np.max(np.abs(element_defect), axis=1) /
                                                     gas_transfer_scale).tolist(),
    }


def main(output):
    cases = FilmCases()
    phase = cases.phase
    molal = .30 / (.70 * phase.liquid.molar_masses[1])
    stoichiometry = np.vstack((phase.stoichiometry, FINITE @ phase.stoichiometry))
    element_null = ELEMENTS @ stoichiometry.T
    charge_null = phase.charge @ stoichiometry.T
    assert np.array_equal(element_null, np.zeros_like(element_null))
    assert np.array_equal(charge_null, np.zeros_like(charge_null))
    uniform_rows, forced_rows = [], []
    with (output / "solve.jsonl").open("w") as log:
        for temperature in (313.15, 323.15, 333.15, 343.15, 350.):
            for loading in (.20, .25, .30, .35, .40, .45, .50):
                case = cases.case(temperature, 109500., loading, molal, 6e-5)
                film = FilmSolve(phase, 24, case)
                bulk = case["bulk"]
                result = film.evaluate(film.initial, case["forward"], bulk.fugacity_pa, 5e-6)
                affinity = result[8].full()[:, 0]
                assert np.all(np.isfinite(affinity))
                common_affinities = phase.stoichiometry @ bulk.log_activities - bulk.log_constants
                uniform_rows.append({
                    "temperature_K": temperature, "loading": loading, "pressure_pa": 109500.,
                    "common_log_k": bulk.log_constants.tolist(),
                    "native_affinity": bulk.native_affinities.tolist(),
                    "common_affinity": common_affinities.tolist(),
                    "finite_affinity": affinity.tolist(),
                    "F1_minus_F2_affinity": float(affinity[0] - affinity[1]),
                    "net_rate_over_forward": (result[9].full()[:, 0] / case["forward"]).tolist(),
                    "face_flux_over_diffusive_scale": float(
                        np.max(np.abs(result[1].full() / film.flux_scale[:, None]))),
                })
        for temperature, loading, pressure_factor in ((313.15, .25, 5.), (333.15, .45, .2)):
            case = cases.case(temperature, 109500., loading, molal, 6e-5)
            solver = FilmSolve(phase, 24, case)
            state, values, result = solver.solve(case["bulk"].fugacity_pa * pressure_factor, 5e-6, log, 20.)
            forced_rows.append(result | conservation(solver, values) | {
                "temperature_K": temperature, "loading": loading, "pressure_pa": 109500.,
                "state": state.tolist(),
                "solute_flux_faces_mol_m2_s": values[1].full().tolist(),
                "water_flux_faces_mol_m2_s": values[7].full().ravel().tolist(),
            })

    maximum_native = max(np.max(np.abs(row["native_affinity"])) for row in uniform_rows)
    floor = maximum_native + EPS100
    maximum = {key: float(max(np.max(np.abs(row[key])) for row in uniform_rows))
               for key in ("finite_affinity", "F1_minus_F2_affinity", "net_rate_over_forward",
                           "face_flux_over_diffusive_scale")}
    physical_maximum = {key: float(max(np.max(np.abs(row[key])) for row in forced_rows))
                        for key in ("omitted_balance_scaled", "charge_scaled", "current_scaled",
                                    "element_flux_defect_scaled")}
    record = {"species": list(phase.feed_ids), "elements": ["C", "H", "N", "O"], "cells": 24,
              "element_nullspace_defects": element_null.tolist(), "charge_nullspace_defects": charge_null.tolist(),
              "maxima": maximum | physical_maximum, "native_affinity_floor": floor,
              "equal_state_flux_limit": EPS100, "forced_limit": FORCED_LIMIT,
              "uniform": uniform_rows, "forced": forced_rows}
    (output / "checks.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(record["maxima"] | {"affinity_limit": floor, "forced_limit": FORCED_LIMIT}))
    assert maximum["face_flux_over_diffusive_scale"] <= EPS100
    assert max(maximum[key] for key in ("finite_affinity", "F1_minus_F2_affinity", "net_rate_over_forward")) <= floor
    assert all(row["accepted"] for row in forced_rows)
    assert max(physical_maximum.values()) <= FORCED_LIMIT


if __name__ == "__main__":
    main(Path(sys.argv[1]))
