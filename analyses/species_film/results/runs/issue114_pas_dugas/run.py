"""Replay #111 on the provisional PAS endpoint and run matched Case 3C."""

from mea_absorption_column.config.column import FIT_A_FILM_RATE_MULTIPLIER
import argparse
import csv
import gzip
import math
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import sys

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[4]
sys.path.insert(0, str(ROOT / "analyses/species_film/scripts"))

from calibrate_dugas import HOLDOUT, TRAIN, read_lines, slope_profile
from film_cases import DATASET, FilmCases
from wetted_wall import INPUT, dugas_group, settings

REFERENCE = RUN.parent / "transport_basis"
FIT_A = REFERENCE / "dugas_slope"
PAS_DUGAS = RUN / "pas_dugas"
PAS_DATASET = RUN / "MEA_PAS_provisional_unadopted"
SOURCE_SHA = "6f38c72acbb02983be32f13b98ea91490c7017fde11f5d2f912ec1be047b7e4b"
SOURCE_RELATIVE = "analyses/amines/results/prototype/mea-rich-stripper/parameters.csv"
SOURCE_COMMIT = "1d4b329d46c3e54d4c8f0c3b6386d78fb29b00b9"
CHART_RELATIVE = "analyses/amines/results/move/mea/reported/fit/A.json.gz"
CHART_SHA = "371f7b5bf02d2e20ca560cff39ab388bb6500223f600d17e41b3fd28f075d8a2"


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def prepare(source, fit_chart):
    reduced = load(REFERENCE / "reduced_n33.request.json")
    thermodynamics = load(ROOT / reduced["dependencies"]["thermodynamics_input"])
    files = thermodynamics["engine"]["reactive_inputs_sha256"].copy()
    if digest(source) != SOURCE_SHA or any(digest(DATASET / name) != checksum for name, checksum in files.items()):
        raise ValueError("Source CSV or fit-A dataset does not match its recorded SHA-256")
    if digest(fit_chart) != CHART_SHA:
        raise ValueError("Fit chart does not match its recorded SHA-256")
    with gzip.open(fit_chart, "rt") as stream:
        chart = {row["identity"]: row for row in json.load(stream)["endpoint"]["coordinates"]}
    with source.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["arm"] == "PAS" and r["selected"] == "True"]
    parameters = load(DATASET / "parameters.json")
    coefficients = {c["identity"]: c for section in ("components", "pairs")
                    for owner in parameters[section] for c in owner["coefficients"]}
    if len(rows) != 11 or {row["parameter"] for row in rows} != set(chart):
        raise ValueError("Selected PAS coordinates disagree with the reported fit chart")
    pas_source_id = "amine-thermodynamics-450-pas-provisional"
    coordinates = []
    for row in rows:
        identity = row["parameter"]
        value = float(row["value"])
        targets = []
        for family, owner, factor in chart[identity]["targets"]:
            target = identity if isinstance(owner, list) else f"component/{owner}/{family}"
            entry = coefficients[target]
            coefficient = entry["value"]
            baseline = coefficient["magnitude"]
            if not math.isclose(baseline, factor * float(row["reported_value"]), rel_tol=1e-7, abs_tol=1e-9):
                raise ValueError(f"Fit-A coefficient does not match the reported chart target: {target}")
            mapped = factor * value
            targets.append({"identity": target, "factor": factor, "unit": coefficient["unit"],
                            "fit_a": baseline, "pas": mapped})
            coefficient["magnitude"] = mapped
            entry["source_sha256"] = f"sha256:{SOURCE_SHA}"
            provenance = dict(entry.get("provenance") or {})
            provenance["source_id"] = pas_source_id
            provenance["locator"] = f"{SOURCE_RELATIVE}:arm=PAS:selected=True:parameter={identity}:factor={factor}"
            entry["provenance"] = provenance
        coordinates.append({"identity": identity, "pas": value, "targets": targets})

    parameters["document_id"] = "amine-thermodynamics-450-pas-provisional-unadopted"
    parameters["purpose"] = (
        "Provisional unadopted Amine-Thermodynamics #450 PAS endpoint materialized on the fit-A MEA basis "
        "(11 fitted coordinates mapped to 17 coefficient targets, 16 magnitudes changed); not an adopted parameter set."
    )
    sources = [s for s in parameters.get("sources", []) if s.get("source_id") != pas_source_id]
    sources.append({
        "source_id": pas_source_id,
        "citation": (
            f"tannerpolley/Amine-Thermodynamics #450 commit {SOURCE_COMMIT}; "
            f"{SOURCE_RELATIVE} SHA-256 {SOURCE_SHA} (arm=PAS, selected=True); "
            f"target chart {CHART_RELATIVE} SHA-256 {CHART_SHA}"
        ),
        "use_basis": (
            "Provisional prototype MEA refit adding rich-loading absorber (Aronu/Idris/Wagner, 313-333 K, "
            "alpha 0.35-0.50) and stripper (373-393 K) static pressures; stationarity and phase stability unverified; "
            "unadopted."
        ),
    })
    parameters["sources"] = sources

    PAS_DATASET.mkdir(exist_ok=True)
    write(PAS_DATASET / "parameters.json", parameters)
    reactions = load(DATASET / "engine-reactions.json")
    reactions["parameter_sha256"] = digest(PAS_DATASET / "parameters.json")
    write(PAS_DATASET / "engine-reactions.json", reactions)
    copyfile(DATASET / "ideal-gas-thermochemistry.json", PAS_DATASET / "ideal-gas-thermochemistry.json")

    for field, name in (("parameters", "parameters.json"), ("reactions", "engine-reactions.json"),
                        ("calorics", "ideal-gas-thermochemistry.json")):
        checksum = digest(PAS_DATASET / name)
        thermodynamics[field] = {"repository_path": relative(PAS_DATASET / name), "sha256": checksum}
        thermodynamics["engine"]["reactive_inputs_sha256"][name] = checksum
    thermodynamics["status"] = "Provisional unadopted issue #450 PAS downstream comparison"
    thermodynamics["qualification"]["assessment"] = "Provisional unadopted PAS coordinates on the fit-A MEA basis."
    write(RUN / "pas_thermodynamics.json", thermodynamics)
    transport = load(ROOT / reduced["dependencies"]["transport_input"])
    transport["thermodynamic_input"] = "pas_thermodynamics.json"
    transport["thermodynamic_input_sha256"] = digest(RUN / "pas_thermodynamics.json")
    write(RUN / "pas_transport.json", transport)
    write(RUN / "provenance.json", {
        "status": "provisional_unadopted",
        "fit_a_dataset": relative(DATASET),
        "fit_a_sha256": files,
        "pas_dataset": relative(PAS_DATASET),
        "pas_sha256": thermodynamics["engine"]["reactive_inputs_sha256"],
        "archived_run_pas_sha256": {
            "parameters.json": "26f9fe531caa7884a4a933f519866351624226586553d77f106ddf37850a6850",
            "engine-reactions.json": "c9ccdded658504c2d5deedf85c866df078546a70f82ea2a6096128f6a9c293d5",
            "ideal-gas-thermochemistry.json": files["ideal-gas-thermochemistry.json"],
        },
        "archived_run_note": (
            "Archived PAS column attempts ran on the pre-metadata-cleanup JSON (archived_run_pas_sha256); "
            "all numerical and structural fields in parameters.json are bit-for-bit identical after updating "
            "document_id, purpose, sources, and modified-coefficient provenance."
        ),
        "engine_commit": thermodynamics["engine"]["engine_commit"],
        "wheel_sha256": thermodynamics["engine"]["wheel_sha256"],
        "source": {"repository": "tannerpolley/Amine-Thermodynamics", "issue": 450, "commit": SOURCE_COMMIT,
                   "path": SOURCE_RELATIVE, "sha256": SOURCE_SHA, "selection": "arm=PAS, selected=True, column=value"},
        "fit_chart": {"path": CHART_RELATIVE, "sha256": CHART_SHA, "field": "endpoint.coordinates"},
        "coordinates": coordinates,
        "dugas_settings": {"path": relative(INPUT), "sha256": digest(INPUT), "train": TRAIN, "holdout": HOLDOUT},
        "fit_a_dugas_reference": relative(FIT_A),
    })


def check_rows(expected, rows):
    measured = [{key: predicted[key] for key in row} for row, predicted in zip(rows, expected["rows"], strict=True)]
    if rows != measured:
        raise ValueError("Dugas rows disagree with the retained fit-A run")


def fitted_group(group, label):
    if label == "profile":
        reference = read_lines(FIT_A / f"profile_{group}.jsonl")
        multipliers = [record["multiplier"] for record in reference]
    else:
        reference = read_lines(FIT_A / f"bounded_{group}.jsonl")
        multipliers = [load(PAS_DUGAS / "profile.json")["bounded_multiplier"]]
    rows = settings()[6 * group:6 * (group + 1)]
    PAS_DUGAS.mkdir(exist_ok=True)
    cases = FilmCases(PAS_DATASET)
    tag = f"{label}_{group}"
    with (PAS_DUGAS / f"{tag}.jsonl").open("x") as out, (PAS_DUGAS / f"{tag}_solves.jsonl").open("x") as log:
        for index, multiplier in enumerate(multipliers):
            baseline = reference[index]
            check_rows(baseline, rows)
            result = dugas_group(cases, rows, baseline["cells"], log, multiplier, baseline["ion_factor"],
                                 include_outlets=(label == "bounded"), ionic_variant=baseline["ionic_variant"])
            result["bulk_equilibrium_fugacity_pa"] = result["fit_a_equilibrium_fugacity_pa"]
            out.write(json.dumps(result, allow_nan=False) + "\n")
            out.flush()


def fit_a_seed(directory):
    from mea_absorption_column.config.column import resolve_column_config

    source = REFERENCE / "reduced_n33/attempt.json"
    attempt = load(source)
    expected = resolve_column_config(load(REFERENCE / "reduced_n33.request.json")).as_dict()["dependencies"]
    archive_root = attempt["source_identity"]["repository_root"]
    relocated = json.loads(json.dumps(attempt["config"]["dependencies"]).replace(archive_root + "/", str(ROOT) + "/"))
    if relocated != expected:
        raise ValueError("Archived fit-A seed inputs differ from this checkout")
    attempt["config"]["dependencies"] = expected
    attempt["seed_relocation"] = {"source": relative(source), "sha256": digest(source)}
    target = directory / "fit_a_reduced_seed.json"
    write(target, attempt)
    return relative(target)


def column(label):
    from mea_absorption_column.column import run_column

    is_reduced = label == "pas_reduced"
    name = "reduced_n33" if is_reduced else "species_n33_m96"
    request = load(REFERENCE / f"{name}.request.json")
    is_pas = label.startswith("pas_")
    directory = RUN / "column"
    directory.mkdir(exist_ok=True)
    request["execution"]["output_dir"] = relative(directory / label)
    if is_pas:
        request["dependencies"].update(
            thermodynamics_input=relative(RUN / "pas_thermodynamics.json"),
            transport_input=relative(RUN / "pas_transport.json"),
        )
        if not is_reduced:
            request["initialization"]["values"]["retained_profile"] = relative(directory / "pas_reduced/attempt.json")
            multiplier = load(PAS_DUGAS / "profile.json")["bounded_multiplier"] if label == "pas_refit" else FIT_A_FILM_RATE_MULTIPLIER
            request["numerics"]["solver_settings"]["film_rate_multiplier"] = multiplier
    else:
        request["initialization"]["values"]["retained_profile"] = fit_a_seed(directory)
    write(directory / f"{label}.request.json", request)
    result = run_column(request)
    print(json.dumps({key: result[key] for key in ("execution", "numerical_acceptance", "physical_acceptance", "failure")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    dataset = stages.add_parser("prepare")
    dataset.add_argument("source", type=Path)
    dataset.add_argument("fit_chart", type=Path)
    for stage in ("profile", "bounded"):
        stages.add_parser(stage).add_argument("group", type=int, choices=range(8))
    stages.add_parser("fit")
    stages.add_parser("column").add_argument("case", choices=("pas_reduced", "fit_a", "pas_refit", "pas_fixed"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.source, args.fit_chart)
    elif args.stage in ("profile", "bounded"):
        fitted_group(args.group, args.stage)
    elif args.stage == "fit":
        slope_profile(PAS_DUGAS, PAS_DUGAS)
    else:
        column(args.case)


if __name__ == "__main__":
    main()
