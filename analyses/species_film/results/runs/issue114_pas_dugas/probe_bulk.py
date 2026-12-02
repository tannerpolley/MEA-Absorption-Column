"""Probe the two rich Dugas feeds at matched pressures on an identified wheel."""
import argparse
import csv
from pathlib import Path

from importlib.metadata import distribution
import numpy as np

from run import DATASET, PAS_DATASET, digest, write
from film_cases import FilmCases
from wetted_wall import ATM_PA, settings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel", type=Path)
    p.add_argument("upstream_speciation", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.upstream_speciation.open(newline="") as stream:
        upstream = {(row["arm"], float(row["T_K"])): row for row in csv.DictReader(stream)
                    if row["selected"] == "True" and row["arm"] in ("P0", "PAS")}
    results = []
    for arm, dataset in (("P0", DATASET), ("PAS", PAS_DATASET)):
        cases = FilmCases(dataset)
        for row in settings()[18::24]:
            temperature = row["T_C"] + 273.15
            source = upstream[arm, temperature]
            feed = np.array([row["loading"], 1., (1 / row["mea_molal"]) / cases.phase.liquid.molar_masses[2]])
            for basis, pressure in (("dugas_apparatus", ATM_PA + row["pressure_psig"] * 6894.757293168),
                                    ("upstream_bubble_total", float(source["pressure_Pa"]))):
                bulk = cases.phase.bulk(temperature, pressure, feed)
                ratios = np.r_[np.exp(bulk.log_ratios), 1.]
                x = ratios / sum(ratios)
                results.append({"dataset": dataset.name, "temperature_K": temperature, "loading": row["loading"],
                                "pressure_basis": basis, "pressure_pa": pressure,
                                "co2_fugacity_pa": bulk.fugacity_pa, "species_mole_fractions_water_last": x.tolist(),
                                "upstream_bubble_co2_partial_pressure_pa": float(source["pCO2_Pa"])})
    write(args.output, {"wheel": args.wheel.name, "sha256": digest(args.wheel), "module": str(distribution("epcsaft").locate_file("epcsaft/__init__.py")),
                        "upstream_speciation_sha256": digest(args.upstream_speciation), "results": results})


if __name__ == "__main__":
    main()
