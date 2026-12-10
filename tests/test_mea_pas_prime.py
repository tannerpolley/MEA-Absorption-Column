"""Exercise the qualified native reaction and caloric packet through readback."""

from hashlib import sha256
from importlib import import_module
import json

import pytest

from mea_absorption_column.Thermodynamics.reactive_bundle import (
    FIT_A, PAS_PRIME, PAS_PRIME_SO, ReactiveLiquid, _action_directions, _system_enthalpy, engine_liquid,
)
from mea_absorption_column.Thermodynamics.thermo_models import ensure_epcsaft_importable

SPECIES = (
    "carbon-dioxide", "monoethanolamine", "water", "protonated-monoethanolamine",
    "carbamate-anion", "bicarbonate-anion", "carbonate-anion", "hydronium-cation", "hydroxide-anion",
)


def test_pas_prime_packet_identity():
    assert FIT_A.name == "MEA_A_196faf11"
    expected = {
        "parameters.json": "9ce59138c4d44d01f49b112ae5fc06d6a2e0b33bfefd56a73e2ced5aba9203a5",
        "engine-reactions.json": "a478f8671bd04b887895927fa3e9a841c83c104a02336ad1828b04890a6874f5",
        "ideal-gas-thermochemistry.json": "d371e5102e6368a51e7db0def4010ac67fa26875b31ee358077ebb904de41efb",
    }
    assert json.loads((PAS_PRIME / "provenance.json").read_text())["pas_prime_sha256"] == expected
    for name, digest in expected.items():
        assert sha256((PAS_PRIME / name).read_bytes()).hexdigest() == digest


def test_pas_prime_so_packet_identity():
    expected = {
        "parameters.json": "e1d56c3941a02a606a4288a6edbbf6e0b95c02693a8922d5c3827e4d7c455a7e",
        "engine-reactions.json": "60dc791b48fc11102e68465a932d108f49f64c73b37d4aff7a30ab9bad39dd51",
        "ideal-gas-thermochemistry.json": "d371e5102e6368a51e7db0def4010ac67fa26875b31ee358077ebb904de41efb",
    }
    record = json.loads((PAS_PRIME_SO / "provenance.json").read_text())
    assert record["reactive_inputs_sha256"] == expected
    for name, digest in expected.items():
        assert sha256((PAS_PRIME_SO / name).read_bytes()).hexdigest() == digest


def _qualified_bubble(dataset, water):
    ensure_epcsaft_importable()
    equilibrium = import_module("epcsaft.equilibrium")
    liquid = ReactiveLiquid(dataset)
    assert tuple(liquid.model.component_ids) == SPECIES
    problem = liquid._problem(373.15, equilibrium.Free(20000.), (.25, 1., water))
    problem.phases = [
        equilibrium.Phase("L", kind="liquid", support=SPECIES),
        equilibrium.Phase("V", kind="vapor", support=SPECIES[:3], amount=equilibrium.Pinned(0.)),
    ]
    problem.row_tolerance = 1e-10
    result = equilibrium.solve_equilibrium(liquid.model, problem)
    assert result.success and result.requested_tolerance_met, result.message
    assert max(map(abs, result.residuals)) <= 1e-10
    return equilibrium, liquid.model, problem, result


def test_pas_prime_qualified_bubble_readback():
    # Upstream qualification uses the parameter-record masses, not formula masses.
    water = .06108 * (1 - .30) / (.01801528 * .30)
    _, _, _, result = _qualified_bubble(PAS_PRIME, water)
    assert result.pressure == pytest.approx(93540.99239492218, rel=1e-8)
    assert result.pressure * result.phase_mole_fractions(1)[0] == pytest.approx(4718.8008617924215, rel=1e-8)


def test_pas_prime_so_qualified_bubble_readback():
    phase = engine_liquid(PAS_PRIME_SO, PAS_PRIME_SO / "ideal-gas-thermochemistry.json")
    assert phase.component_ids == phase.support == SPECIES
    assert phase.feed_ids == SPECIES[:3]
    assert [reaction.name for reaction in phase.reactions] == ["R1", "R2", "R3", "R4", "R5"]
    reference = phase.neutral_reference
    declaration = json.loads((PAS_PRIME_SO / "engine-reactions.json").read_text())["neutral_reference"]
    assert reference.solvent == declaration["solvent"]
    assert reference.standard_molality_mol_per_kg == declaration["standard_molality_mol_per_kg"]
    assert reference.solute_molality_ratios == declaration["solute_molality_ratios"]
    assert not reference.species_reference

    # Amine-Thermodynamics #482 column readback on one mol analytical MEA.
    equilibrium, model, problem, result = _qualified_bubble(PAS_PRIME_SO, 7.911062165006594)
    vapor = result.phase_mole_fractions(1)
    assert all(x > 0 for x in vapor[:3])
    assert vapor[3:] == [0.] * 6
    compiled = equilibrium.compile_problem(model, problem)
    observable = equilibrium.SolvedStateObservable(equilibrium.SolvedStateObservableKind.SystemEnthalpy)
    enthalpy = _system_enthalpy(compiled, result, observable, _action_directions(len(SPECIES), len(phase.feed_ids))[0])
    assert result.pressure == pytest.approx(93486.22225593134, rel=1e-9)
    assert result.pressure * vapor[0] == pytest.approx(4595.01933640232, rel=1e-9)
    assert enthalpy == pytest.approx(-2387678.356628928, rel=1e-9)
    assert result.molar_densities[0] == pytest.approx(42051.348085344755, rel=1e-9)


@pytest.mark.parametrize("dataset", (FIT_A, PAS_PRIME))
def test_mea_stripper_reaction_ceiling(dataset):
    liquid = ReactiveLiquid(dataset)
    water = liquid.molar_masses[1] * .70 / (liquid.molar_masses[2] * .30)
    feed = (.25, 1., water)
    state = liquid.solve(393.15, 180000., feed, caloric=True)
    assert state["evidence"]["maximum_residual"] <= 1e-10
    with pytest.raises(ValueError, match=r"R2 temperature .* is outside .*393\.15"):
        liquid.solve(393.150001, 180000., feed)


def test_pas_prime_so_stripper_reaction_ceiling():
    liquid = ReactiveLiquid(PAS_PRIME_SO)
    feed = (.25, 1., 7.911703210287723)
    state = liquid.solve(393.15, 180000., feed, caloric=True)
    assert state["evidence"]["maximum_residual"] <= 1e-10
    assert state["enthalpy"] == pytest.approx(-258939.71531745172, rel=1e-9)
    assert state["density_mol_m3"] == pytest.approx(41431.13732883617, rel=1e-9)
    with pytest.raises(ValueError, match=r"R2 temperature 393\.150001 K is outside \[293\.15, 393\.15\] K"):
        liquid.solve(393.150001, 180000., feed)
