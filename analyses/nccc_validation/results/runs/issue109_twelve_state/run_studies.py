"""Run the matched conservative trapezoidal column calculations from the repository root."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

RUN = Path(__file__).resolve().parent.relative_to(Path.cwd())
NCCC = RUN.parent
MESH = NCCC / "issue103_mesh"
UPWIND = NCCC / "chapter3_mea_20261128/twelve_state"
ENHANCEMENT = NCCC / "issue94_twelve_state"
ANALYSES = Path("analyses")
STUDIES = {
    "baseline": RUN,
    "operating": RUN,
    "thermodynamics": RUN,
    "humidity": RUN,
    "gas_basis": RUN,
    "density": ANALYSES / "liquid_density/results/runs/issue109_twelve_state",
    "transport": ANALYSES / "transport_sensitivity/results/runs/issue109_twelve_state",
}
PROPERTY_SOURCE = "src/mea_absorption_column/Properties/Thermophysical_Properties.py"
OLD_PROPERTY_SHA = "861ab559654d572fe0fad7f628f6dfaedeec624cff1559395e08023a1c04c8f3"
THREADS = {name: "1" for name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(path):
    return {"repository_path": str(path), "sha256": sha(path)}


def baseline_request(film, case):
    if film == "epcsaft_henry":
        return read(MESH / f"finite_rate_{case.lower()}_trapezoidal_65_request.json")
    if film == "enhancement":
        return read(ENHANCEMENT / f"enhancement_{case}_n129_fresh_request.json")
    if film == "finite_rate" and case in {"6C", "7C"}:
        return read(UPWIND / f"bracket_probe/{film}_{case}_n129_b0.5_request.json")
    return read(UPWIND / f"{film}_{case}_n129_request.json")


def declare(request, directory, *, case=None, thermo_path=None):
    """Retain a transport declaration for the selected case and current source hashes."""
    deps = request["dependencies"]
    declaration = read(deps["transport_input"])
    if case is not None:
        case_path = directory / "case.json"
        write(case_path, case)
        request["case"]["physical_input_file"] = str(case_path)
        declaration["case"] = reference(case_path)
        declaration["execution_policy"].update({
            key: case[key] for key in ("initial_bulk_state", "initial_interface_bracket")
        })
    thermo_path = Path(thermo_path or deps["thermodynamics_input"])
    declaration["thermodynamic_input"] = os.path.relpath(thermo_path, directory)
    declaration["thermodynamic_input_sha256"] = sha(thermo_path)
    for law in declaration["property_laws"].values():
        source = law["source"]
        if source["repository_path"] == PROPERTY_SOURCE:
            if source["sha256"] not in {OLD_PROPERTY_SHA, sha(PROPERTY_SOURCE)}:
                raise ValueError(f"Unexpected archived property source hash: {source}")
            source["sha256"] = sha(PROPERTY_SOURCE)
    declaration["hydraulic_density"] = request["numerics"]["solver_settings"]["liquid_density_source"]
    transport_path = directory / "transport.json"
    write(transport_path, declaration)
    request["dependencies"] = {
        "thermodynamics_input": str(thermo_path),
        "transport_input": str(transport_path),
    }


def reusable(attempt):
    return (attempt.get("numerical_acceptance"), attempt.get("physical_acceptance")) == ("accepted", "accepted")


def solve(request, directory, nodes, seed, method="trapezoidal"):
    output = directory / f"n{nodes}"
    record = output / "attempt.json"
    request_path = output.with_suffix(".request.json")
    log_path = output.with_suffix(".log")
    request["numerics"]["method"] = method
    request["numerics"]["solver_settings"].update(nodes=nodes, end_clustering=1.0)
    request["initialization"] = {"values": {"retained_profile": str(seed)} if seed else {}}
    request["execution"] = {
        "output_dir": str(output), "threads": 1,
        "wall_limit_s": {17: 300, 33: 450, 65: 650, 129: 950}[nodes],
    }
    write(request_path, request)
    with log_path.open("x") as log:
        subprocess.run([
            "/usr/bin/time", "-f", "elapsed_s=%e user_s=%U system_s=%S peak_rss_kib=%M exit=%x",
            sys.executable, "-c",
            "import json,sys; from mea_absorption_column.column import run_column; "
            "a=run_column(json.load(open(sys.argv[1]))); "
            "print(a.get('numerical_acceptance'), a.get('physical_acceptance'), (a.get('failure') or {}).get('message'))",
            str(request_path),
        ], stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **THREADS})
    attempt = read(record) if record.exists() else {}
    print(output, attempt.get("numerical_acceptance"), attempt.get("physical_acceptance"), flush=True)
    return record, attempt


def ladder(request, directory, nodes, *, seed=None):
    enhancement = request["model"]["film_model"] == "enhancement_reference"
    for count in nodes:
        record, attempt = solve(request, directory, count, seed)
        if enhancement:
            # Public retained-profile admission requires the full physical certificate.
            continue
        if not reusable(attempt):
            return
        seed = record


def baseline(film, case):
    request = baseline_request(film, case)
    directory = RUN / "baseline" / film / case
    declare(request, directory)
    ladder(request, directory, (65, 129) if film == "enhancement" else (17, 33, 65, 129))


def operating_case(case, quantity, value):
    inputs = case["physical_inputs"]
    row = case["model_input_row"]
    if quantity == "liquid_flow":
        row["L"] *= value
        inputs["liquid_feed_mol_s"] = [feed * value for feed in inputs["liquid_feed_mol_s"]]
    elif quantity == "loading":
        if value != row["alpha"]:
            co2, mea, water = case["liquid_molar_masses_kg_mol"]
            row["alpha"] = value
            unloaded = row["L"] / (1 + value * row["w_MEA"] * co2 / mea)
            amine_feed = unloaded * row["w_MEA"] / mea
            inputs["liquid_feed_mol_s"] = [
                value * amine_feed, amine_feed, unloaded * (1 - row["w_MEA"]) / water,
            ]
    elif quantity == "liquid_temperature":
        if value != row["Tl"]:
            inputs["liquid_temperature_k"] = row["Tl"] = value
            row["lean_solvent_temp_imputed_C"] = value - 273.15
            case["assumptions"] = [
                f"Lean-inlet temperature sensitivity at {value:g} K" if text.startswith("Tl") else text
                for text in case["assumptions"]
            ]
    else:
        raise ValueError(quantity)
    case["initial_bulk_state"][:2] = [inputs["liquid_feed_mol_s"][i] for i in (0, 2)]
    case["initial_bulk_state"][4] = inputs["liquid_temperature_k"]
    return case


def gas_case(case, dry_mass):
    from mea_absorption_column.Thermodynamics.reactive_bundle import saturated_water_fraction

    inputs = case["physical_inputs"]
    row = case["model_input_row"]
    dry_co2, dry_o2 = row["y_CO2"], row["y_O2"]
    dry_n2 = 1. - dry_co2 - dry_o2
    humidity = saturated_water_fraction(row["Tv"], row["P"], dry_co2, dry_n2, dry_o2)
    water_per_dry = humidity / (1. - humidity)
    moles = [dry_co2, water_per_dry, dry_n2, dry_o2]
    masses = case["vapor_molar_masses_kg_mol"]
    mass_basis = [dry_co2, 0., dry_n2, dry_o2] if dry_mass else moles
    molar_flow = row["G"] / math.fsum(x * mass for x, mass in zip(mass_basis, masses, strict=True))
    inputs["vapor_feed_mol_s"] = [molar_flow * x for x in moles]
    inputs["gas_mass_flow_basis"] = (
        "reported_dry_mass; paper moisture basis unspecified" if dry_mass
        else "reported_total_wet; paper moisture basis unspecified"
    )
    inputs["humidity_assumption"] = "PC-SAFT inlet water fugacity equality at the case dry-gas proportions"
    case["assumptions"] = [
        text for text in case["assumptions"]
        if not text.startswith(("Water saturated at inlet", "Reported gasmass interpreted"))
    ] + [inputs["humidity_assumption"], inputs["gas_mass_flow_basis"]]
    case["initial_bulk_state"][2:4] = inputs["vapor_feed_mol_s"][:2]
    return case


def thermodynamics_copy(base, directory, quantity, factor):
    from mea_absorption_column.Thermodynamics.reactive_bundle import parameter_document

    directory.mkdir(parents=True, exist_ok=True)
    thermo = read(base)
    original = Path(thermo["parameters"]["repository_path"])
    parameters = directory / original.name
    reactions = directory / "engine-reactions.json"
    original_reactions = Path(thermo["reactions"]["repository_path"])
    if quantity in {"mea_water", "co2_water"} and factor != 1.:
        species = {"mea_water": "monoethanolamine", "co2_water": "carbon-dioxide"}[quantity]
        write(parameters, parameter_document(str(original.parent), (f"pair/{species}/water/k_ij", factor)))
        document = read(original_reactions)
        document["parameter_sha256"] = sha(parameters)
        write(reactions, document)
    else:
        with parameters.open("xb") as stream:
            stream.write(original.read_bytes())
        if quantity in {"R4", "R5"} and factor != 1.:
            document = read(original_reactions)
            reaction, = (row for row in document["reactions"] if row["name"] == quantity)
            reaction["correlation"]["a"] += math.log(factor)
            write(reactions, document)
        else:
            with reactions.open("xb") as stream:
                stream.write(original_reactions.read_bytes())
    thermo["parameters"] = reference(parameters)
    thermo["reactions"] = reference(reactions)
    thermo["engine"]["reactive_inputs_sha256"].update({
        parameters.name: sha(parameters), reactions.name: sha(reactions),
    })
    target = directory / "thermodynamics.json"
    write(target, thermo)
    return target


def sensitivity(study, case_id, quantity, value, *, prepare=False):
    suffix = f"{quantity}_{value}" if quantity is not None else case_id
    directory = STUDIES[study] / study / suffix
    template = directory / "request.json"
    if not prepare:
        ladder(read(template), directory, (17, 33, 65, 129))
        return
    request = baseline_request("epcsaft_henry", case_id)
    case = read(request["case"]["physical_input_file"])
    settings = request["numerics"]["solver_settings"]
    thermo_path = None
    if study == "operating":
        for name, unchanged in (("liquid_flow", 1.), ("loading", .25), ("liquid_temperature", 318.15)):
            control = operating_case(read(request["case"]["physical_input_file"]), name, unchanged)
            assert control["physical_inputs"] == case["physical_inputs"]
        operating_case(case, quantity, value)
    elif study == "density":
        settings["liquid_density_source"] = "correlation"
        case = None
    elif study in {"humidity", "gas_basis"}:
        gas_case(case, dry_mass=study == "gas_basis")
        request["case"].update(
            vapor_composition_mode="dry_saturated",
            gas_flow_basis="reported_dry_mass" if study == "gas_basis" else "reported_total_wet",
        )
    elif study == "thermodynamics":
        thermo_path = thermodynamics_copy(
            request["dependencies"]["thermodynamics_input"], directory / "inputs", quantity, value,
        )
        case = None
    elif study == "transport":
        keys = {
            "viscosity": "liquid_viscosity_multiplier",
            "diffusivity": "liquid_co2_diffusivity_multiplier",
            "transfer": "liquid_co2_transfer_multiplier",
        }
        if quantity == "unity":
            settings.update(dict.fromkeys(keys.values(), 1.))
        else:
            settings[keys[quantity]] = value
        case = None
    declare(request, directory, case=case, thermo_path=thermo_path)
    from mea_absorption_column.config.column import resolve_column_config

    request["execution"] = {"wall_limit_s": 300, "threads": 1}
    request["initialization"] = {"values": {}}
    resolve_column_config(request)
    write(template, request)


def retry_finite_rate_1c():
    """Test whether the same-input upwind solution repairs the failed feed start."""
    directory = RUN / "baseline/finite_rate/1C"
    request = read(directory / "n17.request.json")
    seed, attempt = solve(request, directory / "upwind_start", 17, None, method="upwind")
    if reusable(attempt):
        ladder(request, directory / "from_upwind", (17, 33, 65, 129), seed=seed)


def retry_interface_bracket(study, label, upper):
    directory = STUDIES[study] / study / label
    request = read(directory / "request.json")
    case = read(request["case"]["physical_input_file"])
    case["initial_interface_bracket"][1] = float(upper)
    retry = directory / f"bracket_{upper}"
    declare(request, retry, case=case)
    ladder(request, retry, (17, 33, 65, 129))


def sensitivity_jobs():
    for i in range(1, 8):
        for study in ("density", "humidity", "gas_basis"):
            yield study, f"{i}C", None, None
    for quantity, values in (
        ("liquid_flow", (.9, 1.1)), ("loading", (.225, .275)), ("liquid_temperature", (313.15, 323.15)),
    ):
        for value in values:
            yield "operating", "3C", quantity, value
    for quantity in ("mea_water", "co2_water", "R4", "R5"):
        for value in (.95, 1.05):
            yield "thermodynamics", "3C", quantity, value
    yield "thermodynamics", "3C", "unity", 1.
    for quantity in ("viscosity", "diffusivity", "transfer"):
        for value in (.9, 1.1):
            yield "transport", "3C", quantity, value
    yield "transport", "3C", "unity", 1.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=["baseline", "prepare", "sensitivity", "retry", "bracket"])
    parser.add_argument("conditions", nargs="*", help="film:case for a baseline or study:label:upper for a bracket retry")
    args = parser.parse_args()
    subprocess.run(["uptime"], check=True)
    subprocess.run(["free", "-h"], check=True)
    workers = 4 if os.getloadavg()[0] > 16 else 5 if args.batch == "sensitivity" else 6
    jobs = [job for job in sensitivity_jobs() if not args.conditions or job[0] in args.conditions]
    if args.batch == "prepare":
        for job in jobs:
            sensitivity(*job, prepare=True)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if args.batch == "baseline":
            list(pool.map(lambda job: baseline(*job), [condition.split(":") for condition in args.conditions]))
        elif args.batch == "retry":
            retry_finite_rate_1c()
        elif args.batch == "bracket":
            list(pool.map(lambda job: retry_interface_bracket(*job), [condition.split(":") for condition in args.conditions]))
        else:
            list(pool.map(lambda job: sensitivity(*job), jobs))


if __name__ == "__main__":
    main()
