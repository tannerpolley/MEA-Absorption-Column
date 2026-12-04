"""Inputs and standalone solution of the #113 film equations."""
import json
from pathlib import Path
from time import monotonic

import casadi as ca
import numpy as np
from scipy.sparse.linalg import spsolve

from mea_absorption_column.Thermodynamics.film_phase import FilmPhase
from mea_absorption_column.Thermodynamics.reactive_bundle import engine_liquid
from mea_absorption_column.Transport.Species_Film import FilmTransport, film_conservation, film_faces, species_film

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ROOT / "analyses/rigorous_film_inputs"
DATASET = ROOT / "src/mea_absorption_column/data/epcsaft_datasets/MEA_A_196faf11"


class FilmCases:
    def __init__(self, dataset=DATASET, *, phase=None):
        self.phase = phase if phase is not None else FilmPhase(
            engine_liquid(dataset, dataset / "ideal-gas-thermochemistry.json"))
        self.transport = FilmTransport(INPUTS, self.phase)

    def case(self, temperature, pressure, loading, mea_molal, kl, ionic_factor=1., *,
             ionic_variant="md", gondal_enabled=True):
        feed = np.array([loading, 1., (1 / mea_molal) / self.phase.liquid.molar_masses[2]])
        bulk = self.phase.bulk(temperature, pressure, feed)
        diffusion, thickness, forward, hatta = self.transport.coefficients(
            temperature, feed, bulk.concentrations, kl, ionic_factor,
            ionic_variant=ionic_variant, gondal_enabled=gondal_enabled,
        )
        return {"bulk": bulk, "tp": [temperature, pressure], "diffusion": diffusion,
                "thickness": thickness, "hatta": hatta, "forward": forward}


class FilmSolve:
    def __init__(self, phase, cells, case, *, equilibrium=False, finite_rate_sources=False, surface_water_flux=0.):
        self.case, self.phase = case, phase
        self.cells = cells
        self.surface_water_flux = surface_water_flux
        self.faces = film_faces(cells, case["hatta"])
        self.film = species_film(phase, self.faces, equilibrium=equilibrium, finite_rate_sources=finite_rate_sources)
        bulk = case["bulk"]
        self.flux_scale = case["diffusion"] * bulk.concentrations[phase.solutes] / case["thickness"]
        source_count = self.film.size1_in("instantaneous_sources")
        count = len(phase.solutes)
        self.composition_count = count * (cells + 1)
        u = ca.MX.sym("state", self.composition_count + source_count * cells)
        co2 = phase.solutes.index(getattr(phase, "co2", 0))
        self.co2 = co2
        rates = ca.MX.sym("rates", self.film.size1_in("forward_bulk_rate"))
        gas_pressure = ca.MX.sym("gas_pressure")
        kg = ca.MX.sym("gas_coefficient")
        # Use deviations from the exact same bulk log ratios at all points.
        y = ca.reshape(u[:self.composition_count], count, -1) + ca.repmat(bulk.log_ratios, 1, cells + 1)
        instant = ca.reshape(u[self.composition_count:], source_count, cells)
        outputs = self.film(y, instant, bulk.log_ratios, case["tp"], case["diffusion"],
                            case["thickness"], bulk.concentrations[phase.solutes],
                            bulk.native_affinities, rates, surface_water_flux)
        residual = ca.vertcat(outputs[0], (outputs[1][co2, 0] - kg * (gas_pressure - outputs[2]))
                              / self.flux_scale[co2])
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
                if np.max(abs(trial[:self.composition_count])) > 12:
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
                  "gas_flux_defect_mol_m2_s": float(rows[-1] * self.flux_scale[self.co2]),
                  "surface_flux": float(values[1][self.co2, 0]), "surface_fugacity_pa": float(values[2]),
                  "neutral_thermodynamic_factors": values[11].full().ravel().tolist(),
                  "solver_target_met": bool(norm <= 1e-8),
                  "accepted": bool(norm <= 1e-6)}
        log.write(json.dumps(result | {"attempt_residuals": attempts}) + "\n")
        log.flush()
        return u, values, result


def conservation(solver, values):
    return film_conservation(solver.phase, values, solver.flux_scale, solver.surface_water_flux)
