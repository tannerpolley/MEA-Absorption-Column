"""Extend the retained three-term stripper screen to PAS prime and 1.5 bar."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from warnings import catch_warnings

from mea_absorption_column.Thermodynamics.reactive_bundle import PAS_PRIME

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
METHOD = ROOT / "analyses/stripper_scoping/results/runs/reboiler_duty_fitA_pas_enrtl"
sys.path.insert(0, str(METHOD))
import run as scoping

PRESSURES = (150000., 180000., 200000.)
P0_UPSTREAM = Path("analyses/amines/results/prototype/mea-stripper-gates/column-inputs/P0")
P0_BUNDLE = HERE / "inputs/P0"
P0_NAME = "P0 (Fit A)"
SOURCE = Path("analyses/amines/results/prototype/mea-stripper-readiness/property-rows.csv")
CALORIMETRY = HERE / "inputs/calorimetry_393K.csv"
CALORIMETRY_SOURCE_SHA = "979bff0c77b4541b2ac938a924ab0d0fb69c8be994297cb3a9a44a38dfe6fa7f"
OUTPUT = HERE / "stripper"


class QualifiedThermo(scoping.Thermo):
    def _state(self, t, a, p):
        if t > 393.15:
            raise ValueError(f"Temperature {t} K exceeds the 393.15 K study ceiling")
        state = super()._state(t, a, p)
        if self.eos:
            assert state.solver == "ma57"
            state = replace(state, in_validated_domain=303.15 <= t <= 393.15 and .05 <= a <= .60)
            self.states[t, a, p] = state
        return state


def main(arm):
    OUTPUT.mkdir(exist_ok=arm is not None)
    models = {P0_NAME: P0_BUNDLE, "PAS′": PAS_PRIME, "Zhang eNRTL": None}
    scoping.MODELS, scoping.HERE = models, OUTPUT
    receipt = json.loads((PAS_PRIME / "provenance.json").read_text())
    for dataset, key in ((P0_BUNDLE, "upstream_p0_sha256"), (PAS_PRIME, "pas_prime_sha256")):
        for file, checksum in receipt[key].items():
            assert scoping.digest(dataset / file) == checksum
    swings = scoping.nccc_swings()
    scoping.write_csv("nccc_swings.csv", swings)
    metadata = dict(
        source_model=str((METHOD / "run.py").relative_to(ROOT)),
        source_model_sha256=scoping.digest(METHOD / "run.py"),
        p0_bundle=str(P0_UPSTREAM), p0_sha256=receipt["upstream_p0_sha256"],
        p0_bundle_snapshot=str(P0_BUNDLE.relative_to(HERE)),
        pressure_pa=PRESSURES, hx_approach_k=scoping.HX_APPROACHES,
        temperature_bracket_k=[scoping.T_MIN, scoping.T_MAX], mea_mass_fraction=scoping.MEA_WT,
        pressure_tolerance_pa=scoping.PRESSURE_TOL,
        enrtl_identity=scoping.wheel_identity(),
        calorimetry_path=str(SOURCE), calorimetry_sha256=CALORIMETRY_SOURCE_SHA,
        calorimetry_snapshot=str(CALORIMETRY.relative_to(HERE)),
        calorimetry_snapshot_sha256=scoping.digest(CALORIMETRY),
        calorimetry_commit=receipt["upstream_commit"], engine_commit=receipt["engine_commit"],
        wheel_sha256=receipt["wheel_sha256"],
        swing_source_hashes={s["source"]: scoping.digest(ROOT / s["source"]) for s in swings},
    )
    (OUTPUT / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")

    for name in ((arm,) if arm else models):
        thermo = QualifiedThermo(name)
        with catch_warnings(record=True) as notices:
            rows = [row for swing in swings for pressure in PRESSURES
                    for row in scoping.evaluate_swing(thermo, {k: swing[k] for k in
                        ("case", "loading_lean", "loading_rich")}, pressure)]
        for row in rows:
            closed = row["status"] == "pressure_closed"
            row["lean_end_closes_in_bracket"] = row["lean_bubble_k"] is not None
            row["both_ends_have_bubbles_in_bracket"] = closed and row["lean_end_closes_in_bracket"]
            if row.get("q_total_gj_t") is not None:
                row["heat_balance_at_reported_precision"] = abs(row["heat_balance_error_gj_t"]) < .005
        stem = ("p0" if name.startswith("P0") else "pas_prime" if thermo.eos else "zhang")
        scoping.write_csv(f"{stem}_duty.csv", rows)
        scoping.write_csv(f"{stem}_states.csv", [
            dict(temperature_k=t, loading=a, pressure_pa=p, p_co2_pa=s.co2_pa, p_water_pa=s.water_pa,
                 equilibrium_residual=s.residual, in_qualified_box=s.in_validated_domain, solver=s.solver,
                 liquid_enthalpy_j_per_mol_mea=s.enthalpy, co2_partial_enthalpy_j_mol=s.h_co2)
            for (t, a, p), s in sorted(thermo.states.items())
        ])
        print(name, len(thermo.states), "states, max residual",
              max(state.residual for state in thermo.states.values()),
              "warnings", sorted({str(item.message) for item in notices})[:1], flush=True)

    combined = [row for stem in ("p0", "pas_prime", "zhang")
                for row in scoping.read_csv(OUTPUT / f"{stem}_duty.csv")]
    for row in combined:
        if row["heat_balance_error_gj_t"]:
            row["heat_balance_at_reported_precision"] = abs(float(row["heat_balance_error_gj_t"])) < .005
    scoping.write_csv("summary.csv", combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(P0_NAME, "PAS′", "Zhang eNRTL"))
    args = parser.parse_args()
    main(args.arm)
