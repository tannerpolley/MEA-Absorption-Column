"""Exercise the qualified native reaction and caloric packet through readback."""

from hashlib import sha256
from importlib import import_module
import json

import pytest

from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, PAS_PRIME, ReactiveLiquid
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


def test_pas_prime_qualified_bubble_readback():
    ensure_epcsaft_importable()
    equilibrium = import_module("epcsaft.equilibrium")
    liquid = ReactiveLiquid(PAS_PRIME)
    assert tuple(liquid.model.component_ids) == SPECIES
    # Upstream qualification uses the parameter-record masses, not formula masses.
    water = .06108 * (1 - .30) / (.01801528 * .30)
    problem = liquid._problem(373.15, equilibrium.Free(20000.), (.25, 1., water))
    problem.phases = [
        equilibrium.Phase("L", kind="liquid", support=SPECIES),
        equilibrium.Phase("V", kind="vapor", support=SPECIES[:3], amount=equilibrium.Pinned(0.)),
    ]
    problem.row_tolerance = 1e-10
    result = equilibrium.solve_equilibrium(liquid.model, problem)
    assert result.success and result.requested_tolerance_met, result.message
    assert max(map(abs, result.residuals)) <= 1e-10
    assert result.pressure == pytest.approx(93540.99239492218, rel=1e-8)
    assert result.pressure * result.phase_mole_fractions(1)[0] == pytest.approx(4718.8008617924215, rel=1e-8)


@pytest.mark.parametrize("dataset", (FIT_A, PAS_PRIME))
def test_mea_stripper_reaction_ceiling(dataset):
    liquid = ReactiveLiquid(dataset)
    water = liquid.molar_masses[1] * .70 / (liquid.molar_masses[2] * .30)
    feed = (.25, 1., water)
    state = liquid.solve(393.15, 180000., feed, caloric=True)
    assert state["evidence"]["maximum_residual"] <= 1e-10
    with pytest.raises(ValueError, match=r"R2 temperature .* is outside .*393\.15"):
        liquid.solve(393.150001, 180000., feed)
