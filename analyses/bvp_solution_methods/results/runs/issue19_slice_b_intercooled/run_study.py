"""Prepare case packets or execute one bounded attempt from the repository root."""

from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from mea_absorption_column import run_column
from mea_absorption_column.misc.Convert_Data import convert_data

STUDY = Path(__file__).resolve().parent.relative_to(Path.cwd())
INPUT = STUDY / "inputs"
FIT = Path("analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/inputs")
THERMO = FIT / "thermodynamics.json"
DATA = Path("src/mea_absorption_column/data")
FRACTIONS = "intercooler_draw_fractions"
TEMPERATURES = "intercooler_return_temperatures_k"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare():
    si = pd.read_csv(INPUT / "akula_S17_S18.csv", index_col="quantity")
    for name in ("3C-split", "K6", "K6-corrected", "K9", "3A"):
        transport = read(FIT / "3C.transport.json")
        source = read(Path(transport["case"]["repository_path"]))
        physical = source["physical_inputs"]
        case = name.split("-")[0]
        if case == "3C":
            row = source["model_input_row"] | {"Beds": 2, "Intercoolers": 1}
            fractions, temperatures = [0.], [313.15]
        else:
            year = 2017 if case == "3A" else 2014
            frame = pd.read_csv(DATA / f"NCCC_{year}_model_inputs_mass.csv", index_col=0).loc[[case]].copy()
            if case == "3A":
                frame.loc[case, "P"] = 110100.  # Morgan A1 inlet, distinct from top pressure
            else:
                a = si["K6_case5" if case == "K6" else "K9_case7"]
                frame.loc[case, "G"] = a.wet_gas_flow / 3600
            if name == "K6-corrected":
                frame.loc[case, "alpha"] = .365
            parsed, _, _ = convert_data(frame, type="mass", return_metadata=True, vapor_composition_mode="dry_saturated")
            liquid, gas, tl, tv, _, height, area, pressure, packing = parsed
            fractions, temperatures = [1., 1.], [313.15, 313.15]
            if case != "3A":
                masses = np.array([a[f"wet_gas_{s}_mass_fraction"] for s in ("CO2", "H2O", "N2", "O2")])
                gas = (a.wet_gas_flow/3600 * masses/masses.sum() / source["vapor_molar_masses_kg_mol"]).tolist()
                fractions = [min(1., a[f"IC{i}_flow"]/a.rich_flow) for i in (1, 2)]
                temperatures = [273.15 + a[f"IC{i}_return_temperature"] for i in (1, 2)]
            row = frame.iloc[0].dropna().to_dict()
            physical = {"liquid_feed_mol_s": list(liquid), "vapor_feed_mol_s": list(gas),
                        "liquid_temperature_k": tl, "vapor_temperature_k": tv, "area_m2": area,
                        "height_m": height, "packing": list(packing), "bottom_pressure_pa": pressure}
        physical.update(liquid_branch_policy=transport["execution_policy"]["branch_policy"], case_id=name, **{FRACTIONS: fractions, TEMPERATURES: temperatures})
        policy = transport["execution_policy"]
        liquid, gas = physical["liquid_feed_mol_s"], physical["vapor_feed_mol_s"]
        policy.update(id=f"{name}_feed_seed", initial_bulk_state=[
            liquid[0], liquid[2], gas[0], gas[1], physical["liquid_temperature_k"],
            physical["vapor_temperature_k"], physical["bottom_pressure_pa"], policy["initial_bulk_state"][7]])
        if case == "K6":
            policy["initial_interface_bracket"] = [0., .5]
        packet = {"physical_inputs": physical, "model_input_row": row,
                  **{k: source[k] for k in ("liquid_molar_masses_kg_mol", "vapor_molar_masses_kg_mol")},
                  **{k: policy[k] for k in ("initial_bulk_state", "initial_interface_bracket", "physical_residual_tolerance")}}
        path = INPUT / f"{name}.case.json"
        write(path, packet)
        transport["case"] = {"repository_path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        transport["thermodynamic_input"] = os.path.relpath(THERMO, INPUT)
        domain = transport["domain"]["unloaded_amine_mass_fraction"]["monoethanolamine"]
        domain.update(value=row["w_MEA"], source="Case inlet mass fraction on the unloaded MEA + water basis")
        write(INPUT / f"{name}.transport.json", transport)


def run(label):
    basis, n, *variant = label.split("_")
    nodes = int(n)
    packet = basis if basis in ("K6-corrected", "3C-split") else basis.split("-")[0]
    transport = FIT / "3C.transport.json" if packet == "3C" else INPUT / f"{packet}.transport.json"
    settings = {"nodes": nodes, "tolerance": 1e-7, "quadrature_points": 9, "max_iterations": 60,
                "end_clustering": 0. if basis.startswith("3C") and basis != "3C-default" else 1.}
    if settings["end_clustering"] == 0.:
        del settings["end_clustering"]
    request = {"preset": "twelve_state_conserved", "dependencies": {"thermodynamics_input": str(THERMO),
               "transport_input": str(transport)}, "model": {"film_model": "finite_rate_film", "henry_basis": "epcsaft_free_co2"},
               "numerics": {"method": "trapezoidal", "solver_settings": settings}, "execution": {"threads": 1,
               "wall_limit_s": 600 if basis.startswith("3C") else 1800, "output_dir": str(STUDY / "attempts" / label)}}
    values = {}
    if basis in ("K9-swap", "K9-full"):
        physical = read(INPUT / "K9.case.json")["physical_inputs"]
        values = ({k: physical[k][::-1] for k in (FRACTIONS, TEMPERATURES)} if basis.endswith("swap")
                  else {FRACTIONS: [1., 1.]})
    if basis == "3A-hot":
        values = {TEMPERATURES: [316.55]*2}
    if "cooled" in variant:
        values = {FRACTIONS: [1.]}
    if values:
        request["case"] = {"intercooling": values}
    if (basis in ("K9", "3A", "3A-hot") and nodes == 33) or (basis == "K6" and nodes == 65):
        prior = STUDY / "attempts" / f"{basis}_{(nodes+1)//2}" / "attempt.json"
        if prior.is_file() and read(prior)["physical_acceptance"] == "accepted":
            request["initialization"] = {"values": {"retained_profile": str(prior)}}
    if "species" in variant:
        request["model"] = {"film_model": "species_film"}
        settings.update(film_cells=96, film_rate_multiplier=FIT_A_FILM_RATE_MULTIPLIER, film_mobility_power=0)
        seed = label.removesuffix("_species")
        request["initialization"] = {"values": {"retained_profile": str(STUDY / "attempts" / seed / "attempt.json")}}
    write(INPUT / f"{label}.request.json", request)
    attempt = run_column(request)
    print(label, attempt["numerical_acceptance"], attempt["physical_acceptance"],
          (attempt["physical_certification"].get("capture") or {}).get("percent"),
          (attempt.get("failure") or {}).get("message"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    label = parser.parse_args().label
    prepare() if label == "prepare" else run(label)
