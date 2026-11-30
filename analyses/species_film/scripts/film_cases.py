"""Inputs and standalone solution of the #113 film equations."""
import csv
import json
from pathlib import Path
from time import monotonic

import casadi as ca
import numpy as np
from scipy.sparse.linalg import spsolve

from mea_absorption_column.Properties.Transport_Properties import viscosity
from mea_absorption_column.Thermodynamics.film_phase import FilmPhase
from mea_absorption_column.Thermodynamics.reactive_bundle import engine_liquid
from mea_absorption_column.Transport.Species_Film import film_faces, species_film

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ROOT / "analyses/rigorous_film_inputs"
DATASET = ROOT / "src/mea_absorption_column/data/epcsaft_datasets/MEA_A_196faf11"


class FilmCases:
    def __init__(self):
        self.phase = FilmPhase(engine_liquid(DATASET, DATASET / "ideal-gas-thermochemistry.json"))
        self.luo = json.loads((INPUTS / "diffusivity_correlations.json").read_text())["correlations"]
        self.ions = json.loads((INPUTS / "transport/ionic_diffusivities.json").read_text())["ions"]
        with (INPUTS / "rate_coefficients.csv").open() as csv_file:
            self.rates = [row for row in csv.DictReader(csv_file)
                          if (row["citekey"] == "Putta2016" and row["basis"] == "true concentration")
                          or (row["reaction"] == "OH" and row["E_over_R_K"] == "5090.9")]

    def case(self, temperature, pressure, loading, mea_molal, kl, ionic_factor=1., *, ionic_variant="md"):
        feed = np.array([loading, 1., (1 / mea_molal) / self.phase.liquid.molar_masses[2]])
        bulk = self.phase.bulk(temperature, pressure, feed)
        x = feed / feed.sum()
        mass = feed * self.phase.liquid.molar_masses[:3]
        eta, eta_water = viscosity(temperature, x, mass[1], mass[2])
        # Conserved water inventory sets the bulk volume, including reacted water.
        analytical_mea_kmol_m3 = feed[1] / (feed[2] / (
            np.array(self.phase.liquid.components["water"]) @ bulk.concentrations)) / 1000
        co2_water, co2_mea, mea_mea, mea_water = self.luo
        co2 = co2_water["A_m2_per_s"] * np.exp(-co2_water["B_K"] / temperature)
        co2 *= (eta_water / eta)**co2_mea["n"]
        mea = np.exp(mea_water["A"] - mea_water["B_K"] / temperature
                     - mea_water["C_m3_per_kmol"] * analytical_mea_kmol_m3)
        mea *= (eta_water / eta)**mea_mea["n"]
        mobilities = {}
        for row in self.ions:
            reference_t = row["reference_T_K"]
            if ionic_variant == "corrected_dilute" and "corrected_dilute_fit" in row:
                source = row["corrected_dilute_fit"]
                reference_t = source["assumed_T_K"]
                ref_d = source["D_m2_s"]
                _, eta_ref = viscosity(reference_t, [loading, 1.], .30, .70)
            elif "MD_anchors" in row:
                anchors = row["MD_anchors"]
                ref_d = np.interp(loading, [a["loading"] for a in anchors], [a["D_m2_s"] for a in anchors])
                eta_ref, _ = viscosity(reference_t, [loading, 1.], .30, .70)
            else:
                ref_d = row["reference_D_m2_s"]
                _, eta_ref = viscosity(reference_t, [loading, 1.], .30, .70)
            mobilities[row["ion"]] = ionic_factor * ref_d * (temperature / reference_t) * eta_ref / eta
        diffusion = np.array([co2, mea, *(mobilities[ion] for ion in
                             ("MEAH+", "MEACOO-", "HCO3-", "CO3-2", "H3O+", "OH-"))])
        c_co2, c_mea, c_water, *_, c_oh = bulk.concentrations
        kinetic = np.array([float(row["A"]) * np.exp(-float(row["E_over_R_K"]) / temperature)
                            for row in self.rates])
        forward = c_co2 * kinetic * [c_mea**2 * 1e-6, c_mea * c_water * 1e-6, c_oh * 1e-3]
        thickness = co2 / kl
        hatta = thickness * np.sqrt(forward.sum() / (c_co2 * co2))
        return {"bulk": bulk, "tp": [temperature, pressure], "diffusion": diffusion,
                "thickness": thickness, "hatta": hatta, "forward": forward}


class FilmSolve:
    def __init__(self, phase, cells, case, *, equilibrium=False, finite_rate_sources=False):
        self.case, self.phase = case, phase
        self.cells = cells
        self.faces = film_faces(cells, case["hatta"])
        self.film = species_film(phase, self.faces, equilibrium=equilibrium, finite_rate_sources=finite_rate_sources)
        bulk = case["bulk"]
        self.flux_scale = case["diffusion"] * bulk.concentrations[phase.solutes] / case["thickness"]
        source_count = self.film.size1_in("instantaneous_sources")
        u = ca.MX.sym("state", 8 + (8 + source_count) * cells)
        rates = ca.MX.sym("rates", 3)
        gas_pressure = ca.MX.sym("gas_pressure")
        kg = ca.MX.sym("gas_coefficient")
        # Use deviations from the exact same bulk log ratios at all points.
        y = ca.reshape(u[:8 * (cells + 1)], 8, -1) + ca.repmat(bulk.log_ratios, 1, cells + 1)
        instant = ca.reshape(u[8 * (cells + 1):], source_count, -1)
        outputs = self.film(y, instant, bulk.log_ratios, case["tp"], case["diffusion"],
                            case["thickness"], bulk.concentrations[phase.solutes],
                            bulk.native_affinities, rates)
        residual = ca.vertcat(outputs[0], (outputs[1][0, 0] - kg * (gas_pressure - outputs[2]))
                              / self.flux_scale[0])
        self.evaluate = ca.Function("wetted_wall_residual", [u, rates, gas_pressure, kg], [residual, *outputs[1:]])
        self.jacobian = ca.Function("wetted_wall_jacobian", [u, rates, gas_pressure, kg],
                                    [ca.jacobian(residual, u)])
        self.initial = np.zeros(u.numel())
        self.equilibrium = equilibrium
        self.finite_rate_sources = finite_rate_sources

    def solve(self, gas_pressure, kg, log, wall_limit_s, multiplier=1., initial=None):
        start = monotonic()
        u = self.initial.copy() if initial is None else initial.copy()
        args = (multiplier * self.case["forward"], gas_pressure, kg)
        attempts = []
        norm = np.inf
        for iteration in range(31):
            values = self.evaluate(u, *args)
            residual = np.asarray(values[0]).ravel()
            norm = np.linalg.norm(residual, np.inf)
            attempts.append(float(norm))
            if norm <= 1e-8 or monotonic() - start >= wall_limit_s:
                break
            step = spsolve(self.jacobian(u, *args).sparse().tocsc(), -residual)
            for length in 0.5 ** np.arange(12):
                if monotonic() - start >= wall_limit_s:
                    break
                trial = u + length * step
                if np.max(abs(trial[:8 * (self.cells + 1)])) > 12:
                    continue
                try:
                    trial_residual = np.asarray(self.evaluate(trial, *args)[0]).ravel()
                except RuntimeError as error:
                    attempts.append({"rejected_trial": str(error)})
                    continue
                if np.linalg.norm(trial_residual, np.inf) < norm:
                    u = trial
                    break
            else:
                break
        values = self.evaluate(u, *args)
        norm = float(np.linalg.norm(np.asarray(values[0]).ravel(), np.inf))
        timing = monotonic() - start
        rows = np.asarray(values[0]).ravel()
        worst_row = int(np.argmax(np.abs(rows)))
        result = {"gas_pressure_pa": gas_pressure, "kg": kg, "multiplier": multiplier,
                  "cells": self.cells, "equilibrium": self.equilibrium, "solve_s": timing,
                  "finite_rate_sources": self.finite_rate_sources, "wall_limit_s": wall_limit_s,
                  "residual_inf": float(norm), "worst_residual_row": worst_row, "iterations": iteration,
                  "gas_flux_defect_mol_m2_s": float(rows[-1] * self.flux_scale[0]),
                  "surface_flux": float(values[1][0, 0]), "surface_fugacity_pa": float(values[2]),
                  "solver_target_met": bool(norm <= 1e-8),
                  "accepted": bool(norm <= 1e-6)}
        log.write(json.dumps(result | {"attempt_residuals": attempts}) + "\n")
        log.flush()
        return u, values, result


# Element inventories in the fit-A species order (C, H, N, O).
ELEMENTS = np.array([
    [1, 2, 0, 2, 3, 1, 1, 0, 0],
    [0, 7, 2, 8, 6, 1, 0, 3, 1],
    [0, 1, 0, 1, 1, 0, 0, 0, 0],
    [2, 1, 1, 1, 3, 3, 3, 1, 1],
])
def conservation(solver, values):
    phase = solver.phase
    flux = np.array(values[1])
    flux_scale = solver.flux_scale
    elemental = ELEMENTS @ np.insert(flux, phase.water, np.asarray(values[7]).ravel(), axis=0)
    element_defect = elemental - elemental[:, :1]
    element_scale = ELEMENTS[:, phase.solutes] @ flux_scale
    gas_transfer_scale = abs(flux[0, 0]) * np.maximum(1, ELEMENTS[:, 0])
    omitted = phase.solutes.index(phase.meah)
    scaled_transfer = (np.max(np.abs(element_defect), axis=1) / gas_transfer_scale
                       if np.all(gas_transfer_scale > 0) else None)
    return {
        "omitted_balance_scaled": float(np.max(np.abs(values[4].full()[omitted]))),
        "omitted_balance_mol_m2_s": float(np.max(np.abs(values[3].full()[omitted]))),
        "charge_scaled": float(np.max(np.abs(values[5].full()))),
        "current_scaled": float(np.max(np.abs(values[6].full())) /
                                (np.abs(phase.charge[phase.solutes]) @ flux_scale)),
        "current_over_faraday_mol_m2_s": float(np.max(np.abs(values[6].full()))),
        "element_flux_defect_mol_m2_s": np.max(np.abs(element_defect), axis=1).tolist(),
        "element_flux_defect_scaled": (np.max(np.abs(element_defect), axis=1) / element_scale).tolist(),
        "element_flux_defect_over_surface_transfer": None if scaled_transfer is None else scaled_transfer.tolist(),
    }
