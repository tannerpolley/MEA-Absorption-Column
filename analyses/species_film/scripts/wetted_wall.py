"""Dugas dissertation Tables C.1–C.2 gas balance and retained inputs."""
import csv

import numpy as np
from scipy.constants import R as GAS_CONSTANT
from scipy.interpolate import PchipInterpolator

from film_cases import ROOT, FilmSolve, conservation

AREA = .003852  # m², Dugas 2009 §5.3.1
ATM_PA = 101325.
STANDARD_T_K = 273.15  # Dugas 2009 §3.3.5
INPUT = ROOT / "analyses/reactive_film_evidence/inputs/dugas2009_7m_mea_settings.csv"


def settings():
    with INPUT.open() as source:
        rows = list(csv.DictReader(source))
    return [{k: (v if k == "table" else float(v)) for k, v in row.items()}
            for row in rows if float(row["T_C"]) in (40., 60.)]


def gas_balance(row, pressure, flux):
    """Integrate wet CO₂ flow with fixed water and nitrogen molar flow."""
    inlet = row["inlet_wet_Pa"]
    total = row["wet_gas_slpm"] * 1e-3 / 60 * ATM_PA / (GAS_CONSTANT * STANDARD_T_K)
    inert = total * (1 - inlet / pressure)
    co2_in = total * inlet / pressure
    # Eight RK steps resolve the small gas conversion without evaluating each
    # intermediate pressure in the film. The film pressure curve is refined
    # and checked independently against the group flux-error scale.
    def transfer(co2):
        return AREA * flux(pressure * co2 / (inert + co2))

    co2_out = co2_in
    dx = 1 / 8
    for _ in range(8):
        first = transfer(co2_out)
        second = transfer(co2_out - dx * first / 2)
        third = transfer(co2_out - dx * second / 2)
        fourth = transfer(co2_out - dx * third)
        co2_out -= dx / 6 * (first + 2 * second + 2 * third + fourth)
    return (co2_in - co2_out) / AREA, pressure * co2_out / (inert + co2_out)


def dugas_group(cases, rows, cells, log, multiplier=1., ionic_factor=1., *,
                equilibrium=False, refine_pressure=False, include_outlets=True, finite_rate_sources=False,
                ionic_variant="md", mesh_multiplier=None, gondal_enabled=True):
    first = rows[0]
    pressure = ATM_PA + first["pressure_psig"] * 6894.757293168
    kg = first["kg"]
    case = cases.case(first["T_C"] + 273.15, pressure, first["loading"], first["mea_molal"],
                      first["product_kl_m_s"], ionic_factor, ionic_variant=ionic_variant,
                      gondal_enabled=gondal_enabled)
    # An equilibrium film has no finite kinetic layer. Resolve its own
    # diffusion profile on the reference film mesh.
    if mesh_multiplier is not None:
        case["hatta"] *= np.sqrt(mesh_multiplier)
    elif not equilibrium:
        case["hatta"] *= np.sqrt(multiplier)
    solver = FilmSolve(cases.phase, cells, case, equilibrium=equilibrium, finite_rate_sources=finite_rate_sources)
    bulk_p = case["bulk"].fugacity_pa
    recorded = {}
    pressure_fields = ["inlet_wet_Pa", "outlet_wet_Pa"] if include_outlets else ["inlet_wet_Pa"]
    pressures = np.unique([row[k] for row in rows for k in pressure_fields] + [bulk_p])
    # Refine the flux-pressure curve between measured inlet and outlet settings.
    if refine_pressure:
        pressures = np.sort(np.r_[pressures, (pressures[:-1] + pressures[1:]) / 2])

    for side in (pressures[pressures >= bulk_p], pressures[pressures < bulk_p][::-1]):
        u = None
        for gas_p in side:
            u, values, result = solver.solve(gas_p, kg, log, 20., multiplier, initial=u)
            recorded[gas_p] = result | conservation(solver, values)
            # Reuse finite candidates at the working-precision floor under
            # extreme grading. Acceptance is assessed from retained defects.
            if not result["accepted"] and result["residual_inf"] > 1e-5:
                u = None

    fluxes = np.array([recorded[p]["surface_flux"] for p in pressures])
    interpolator = PchipInterpolator(pressures, fluxes)
    predictions = [gas_balance(row, pressure, interpolator) for row in rows]
    return {"cells": cells, "pressure_pa": pressure, "multiplier": multiplier, "ion_factor": ionic_factor,
            "temperature_K": case["tp"][0], "loading": first["loading"], "hatta": case["hatta"],
            "ionic_variant": ionic_variant, "diffusivities_m2_s": case["diffusion"].tolist(),
            "thickness_m": case["thickness"], "forward_bulk_rates_mol_m3_s": case["forward"].tolist(),
            "equilibrium": equilibrium, "gondal_enabled": gondal_enabled,
            "bulk_equilibrium_fugacity_pa": bulk_p,
            "fit_a_equilibrium_fugacity_pa": bulk_p, "all_solves_accepted": all(r["accepted"] for r in recorded.values()),
            "rows": [row | {"predicted_flux_mol_m2_s": flux, "predicted_outlet_wet_pa": outlet}
                     for row, (flux, outlet) in zip(rows, predictions, strict=True)],
            "solves": list(recorded.values())}
