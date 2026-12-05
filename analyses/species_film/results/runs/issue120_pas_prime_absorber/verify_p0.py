"""Verify and record the relationship of upstream P0 to downstream Fit A."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from columns import digest, read, write
from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, PAS_PRIME, ReactiveLiquid

SOURCE = Path("analyses/amines/results/prototype/mea-stripper-gates")
NAMES = ("parameters.json", "engine-reactions.json", "ideal-gas-thermochemistry.json")
P0_SHA = dict(zip(NAMES, (
    "170580cddffa86c931fa897c9775eb8840d64ecbae116753f917070d6dddf24b",
    "97a8e55af684e6bcd8cec5273c68484da347d3b8821324c470cf9d74a13ac994",
    "d371e5102e6368a51e7db0def4010ac67fa26875b31ee358077ebb904de41efb",
), strict=True))
PAS_SHA = dict(zip(NAMES, (
    "9ce59138c4d44d01f49b112ae5fc06d6a2e0b33bfefd56a73e2ced5aba9203a5",
    "a478f8671bd04b887895927fa3e9a841c83c104a02336ad1828b04890a6874f5",
    P0_SHA[NAMES[2]],
), strict=True))


def normalized_params(folder):
    params = read(folder / NAMES[0])
    for field in ("components", "pairs"):
        for row in params[field]:
            for coefficient in row["coefficients"]:
                coefficient.pop("provenance", None)
                coefficient.pop("source_sha256", None)
    return params


def normalized_reactions(folder):
    reactions = read(folder / NAMES[1])
    for field in ("provenance", "parameter_sha256"):
        reactions.pop(field)
    for row in reactions["reactions"]:
        for term in ("e", "f"):
            row["correlation"].setdefault(term, 0.)
    return reactions


def verify(upstream):
    source = upstream / SOURCE
    p0 = source / "column-inputs/P0"
    manifest_sha = digest(source / "handoff_parameters.json")
    assert manifest_sha == "efecde523edc56cef706e3cd08da79af989bac5d2fa726a43cf988d4fec595b4"
    for folder, expected in ((p0, P0_SHA), (PAS_PRIME, PAS_SHA)):
        assert {name: digest(folder / name) for name in NAMES} == expected
    fit_a_sha = {name: digest(FIT_A / name) for name in NAMES}
    assert fit_a_sha[NAMES[2]] == P0_SHA[NAMES[2]]
    assert normalized_reactions(FIT_A) == normalized_reactions(p0)

    current, upstream_p0 = map(normalized_params, (FIT_A, p0))
    differences = {}
    for section in ("components", "pairs"):
        for left, right in zip(current[section], upstream_p0[section], strict=True):
            for a, b in zip(left["coefficients"], right["coefficients"], strict=True):
                for field in ("value", "temperature_law"):
                    if a.get(field) != b.get(field):
                        differences[a["identity"]] = {"field": field, "fit_a": a[field], "upstream_p0": b[field]}
                        a[field] = b[field]
    assert current == upstream_p0

    water = .061083 * .70 / (.30 * .018015)
    liquid_a, liquid_p0 = map(ReactiveLiquid, (FIT_A, p0))
    probes = []
    for t, loading, pressure in product((313.15, 333.15, 373.15, 393.15), (.15, .25, .45), (101325., 180000.)):
        a, b = (liquid.solve(t, pressure, (loading, 1., water), caloric=True) for liquid in (liquid_a, liquid_p0))
        assert all(s["evidence"]["linear_solver"] == "ma57" for s in (a, b))
        probes.append(dict(
            temperature_K=t, alpha=loading, pressure_Pa=pressure,
            co2_fugacity_abs_difference_Pa=abs(a["fugacities_pa"][0] - b["fugacities_pa"][0]),
            co2_fugacity_relative_difference=abs(a["fugacities_pa"][0] / b["fugacities_pa"][0] - 1),
            liquid_mole_fraction_max_difference=float(np.max(np.abs(a["composition"] - b["composition"]))),
            density_abs_difference_mol_m3=abs(a["density_mol_m3"] - b["density_mol_m3"]),
            enthalpy_abs_difference_J_mol=abs(a["enthalpy"] - b["enthalpy"]),
        ))
    identity = read(Path("integration/epcsaft_contract.json"))["final_identity"]
    write(PAS_PRIME / "provenance.json", dict(
        upstream_repository="https://github.com/tannerpolley/Amine-Thermodynamics",
        upstream_issue=450, downstream_issue=120, upstream_commit="07f9480d638417c553d21d25f3a8f0a30626157e",
        upstream_path=str(SOURCE), upstream_manifest_sha256=manifest_sha,
        engine_commit=identity["engine_commit"], wheel_sha256=identity["wheel_sha256"],
        role="Qualified standalone MEA stripper/process candidate; Fit A remains the reported four-amine donor.",
        temperature_limit_K=393.15, pas_prime_sha256=PAS_SHA, upstream_p0_sha256=P0_SHA,
        retained_fit_a_sha256=fit_a_sha, p0_comparison=dict(
            equivalent_reaction_equations_and_domains=True, identical_calorics=True,
            differing_coefficient_records=differences, liquid_state_probes=probes),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    verify(parser.parse_args().upstream)
