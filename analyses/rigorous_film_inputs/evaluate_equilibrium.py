"""Evaluate the concentration equilibrium quotients on the fit-A basis."""

import csv
import math
from pathlib import Path
import sys

from mea_absorption_column.Thermodynamics.reactive_bundle import engine_liquid


def main():
    dataset = (
        Path(__file__).resolve().parents[2]
        / "src/mea_absorption_column/data/epcsaft_datasets/MEA_A_196faf11"
    )
    phase = engine_liquid(dataset, dataset / "ideal-gas-thermochemistry.json")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "temperature_K", "loading_mol_per_mol", "pressure_Pa",
        "prepared_MEA_mass_fraction", "Qc_F1_L_per_mol", "Qc_F2_L_per_mol",
        "Qc_OH_L_per_mol", "Wang_OH_Kc_L_per_mol", "Qc_over_Wang_OH_Kc", "status",
    ])
    pressure = 109500.0
    mea_mass_fraction = 0.30
    water_moles = (0.061083 * (1 - mea_mass_fraction) / mea_mass_fraction) / 0.01801528
    # Interpolate Wang Table 1 in log K to the lower NCCC comparison temperature.
    wang_OH_Kc = {
        313.15: 2.35e7 * math.exp((313.15 - 307.15) / (315.95 - 307.15) * math.log(1.28e7 / 2.35e7)),
        315.95: 1.28e7,
    }
    for temperature in (313.15, 315.95, 333.15, 350.0):
        for loading in (0.20, 0.35, 0.50):
            row = [temperature, loading, pressure, mea_mass_fraction]
            feed = {
                "carbon-dioxide": loading, "monoethanolamine": 1.0, "water": water_moles,
            }
            inputs = (temperature, pressure, *(feed[name] for name in phase.feed_ids))
            try:
                state = phase.actions(inputs, phase.state_observables)
            except Exception as error:
                writer.writerow([*row, None, None, None, None, None, str(error)])
                continue
            amounts = state[:len(phase.component_ids)]
            density_mol_per_litre = state[-1] / 1000
            concentrations = dict(zip(
                phase.component_ids, amounts * density_mol_per_litre / sum(amounts), strict=True,
            ))
            co2 = concentrations["carbon-dioxide"]
            mea = concentrations["monoethanolamine"]
            carbamate = concentrations["carbamate-anion"]
            qc_f1 = concentrations["protonated-monoethanolamine"] * carbamate / (co2 * mea**2)
            qc_f2 = concentrations["hydronium-cation"] * carbamate / (co2 * mea * concentrations["water"])
            qc_oh = concentrations["bicarbonate-anion"] / (co2 * concentrations["hydroxide-anion"])
            k_oh = wang_OH_Kc.get(temperature)
            writer.writerow([
                *row, qc_f1, qc_f2, qc_oh, k_oh, qc_oh / k_oh if k_oh else None, "evaluated",
            ])


if __name__ == "__main__":
    main()
