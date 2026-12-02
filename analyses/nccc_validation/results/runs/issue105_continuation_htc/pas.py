"""Materialize the native Fit A → provisional PAS parameter continuation."""
import os
from pathlib import Path

from solve import digest, read, write

PAS_INPUT = Path("analyses/species_film/results/runs/issue114_pas_dugas/pas_thermodynamics.json")
FILES = {"parameters": "parameters.json", "reactions": "engine-reactions.json",
         "calorics": "ideal-gas-thermochemistry.json"}


def coefficients(doc):
    return {entry["identity"]: entry["value"] for section in ("components", "pairs")
            for owner in doc[section] for entry in owner["coefficients"] if "value" in entry}


def verified_path(entry):
    path = Path(entry["repository_path"])
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Unexpected PAS continuation input identity: {path}")
    return path


def use_pas(request, folder, amplitude):
    dependencies = request["dependencies"]
    thermo = read(dependencies["thermodynamics_input"])
    pas = read(PAS_INPUT)
    fit_paths = {field: verified_path(thermo[field]) for field in FILES}
    pas_paths = {field: verified_path(pas[field]) for field in FILES}
    if amplitude == 1.:
        thermo_path = PAS_INPUT
    else:
        params = read(fit_paths["parameters"])
        fit = coefficients(params)
        target = coefficients(read(pas_paths["parameters"]))
        if fit.keys() != target.keys() or any(fit[k]["unit"] != target[k]["unit"] for k in fit):
            raise ValueError("Fit A and PAS coefficient bases differ")
        changed = {key: (value["magnitude"], target[key]["magnitude"])
                   for key, value in fit.items() if value["magnitude"] != target[key]["magnitude"]}
        if len(changed) != 16 or digest(fit_paths["calorics"]) != digest(pas_paths["calorics"]):
            raise ValueError("Expected the archived 16 changed native coefficients and identical calorics")
        for key, (left, right) in changed.items():
            fit[key]["magnitude"] = left + amplitude * (right - left)
        dataset = folder / "dataset"
        dataset.mkdir(exist_ok=True)
        params["document_id"] = f"fit-a-pas-continuation-{amplitude:g}"
        params["purpose"] = "Case 7C numerical parameter continuation between the recorded Fit A and provisional PAS inputs."
        param_path = dataset / FILES["parameters"]
        write(param_path, params)
        reactions = read(fit_paths["reactions"])
        other = read(pas_paths["reactions"])
        if {k: v for k, v in reactions.items() if k != "parameter_sha256"} != {
            k: v for k, v in other.items() if k != "parameter_sha256"
        }:
            raise ValueError("PAS changed reaction definitions")
        reactions["parameter_sha256"] = digest(param_path)
        reaction_path = dataset / FILES["reactions"]
        write(reaction_path, reactions)
        for field, path in (("parameters", param_path), ("reactions", reaction_path)):
            thermo[field] = dict(repository_path=os.path.relpath(path), sha256=digest(path))
            thermo["engine"]["reactive_inputs_sha256"][FILES[field]] = digest(path)
        thermo["status"] = "Provisional Case 7C continuation parameter interpolation"
        thermo_path = folder / "thermodynamics.json"
        write(thermo_path, thermo)
        write(folder / "parameter_path.json", dict(
            amplitude=amplitude, fit_a={key: str(value) for key, value in fit_paths.items()},
            pas={key: str(value) for key, value in pas_paths.items()}, changed_coefficients=changed,
        ))
    transport = read(dependencies["transport_input"])
    transport["thermodynamic_input"] = os.path.relpath(thermo_path, folder)
    transport["thermodynamic_input_sha256"] = digest(thermo_path)
    transport_path = folder / "transport.json"
    write(transport_path, transport)
    dependencies.update(thermodynamics_input=os.path.relpath(thermo_path),
                        transport_input=os.path.relpath(transport_path))
