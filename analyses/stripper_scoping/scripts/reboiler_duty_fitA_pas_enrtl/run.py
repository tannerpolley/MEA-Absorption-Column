"""Three-term thermodynamic MEA stripper screen. T in K, P in Pa, H in J."""

import csv
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.optimize import brentq

from mea_absorption_column.Properties.Thermophysical_Properties import enthalpy, vapor_pressure
from mea_absorption_column.config.Constants import R
from mea_absorption_column.Thermodynamics.enrtl import EnrtlLiquid, wheel_identity
from mea_absorption_column.Thermodynamics.reactive_bundle import (
    FIT_A,
    ReactiveLiquid,
    _pure_vapor_component,
)
from mea_absorption_column.Thermodynamics.vle_calorics import differential_heat

ROOT = Path(__file__).resolve().parents[4]
HERE = ROOT / ".pse-runs/stripper_scoping/reboiler_duty_fitA_pas_enrtl"
RETAINED = ROOT / "analyses/stripper_scoping/results/runs/reboiler_duty_fitA_pas_enrtl"
PAS = ROOT / "analyses/species_film/results/runs/issue114_pas_dugas/MEA_PAS_provisional_unadopted"
PRESET = "zhang_que_chen_2011"
MODELS = {"Fit A": FIT_A, "PAS": PAS, "Zhang": None}
DATA = FIT_A.parent.parent
CASES = ("3C", "6C", "K6", "K9", "3A")
PRESSURES = (180_000.0, 200_000.0)
HX_APPROACHES = (5.0, 10.0, 15.0)
T_MIN, T_MAX = (363.15, 393.15)
Z_MAX = 393.15
MEA_WT = 0.30
M_MEA, M_WATER, M_CO2 = 0.061083, 0.018015, 0.044009
WATER = M_MEA * (1 - MEA_WT) / (MEA_WT * M_WATER)
TO_GJ_T = 1e-6 / M_CO2  # J/mol CO2 -> GJ/metric tonne CO2.
PRESSURE_TOL = 0.02  # Pa, negligible at duty reporting precision.
HEAT_TEMPERATURES = (313.0, 353.0, 373.0, 383.0, 393.0)
HEAT_LOADINGS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48)
SWEEP_LOADINGS = (0.15, 0.20, 0.25, 0.30)

# NIST WebBook saturated pure water, IAPWS-95. Both phases at each temperature.
# Values are (°C, h_liquid kJ/mol, h_vapor kJ/mol).
WATER_SAT = np.array([
    (74.240167, 5.5999183, 47.439891),
    (91.457383, 6.9029491, 47.954822),
    (102.53144, 7.7438400, 48.272745),
    (110.88665, 8.3801252, 48.504412),
    (117.67434, 8.8984093, 48.686785),
    (123.43144, 9.3390920, 48.836999),
])
WATER_SOURCE = (
    "https://webbook.nist.gov/cgi/fluid.cgi?TLow=90&THigh=125&TInc=5&Applet=on&Digits=8"
    "&ID=C7732185&Action=Data&Type=SatT&TUnit=C&PUnit=bar&DUnit=mol%2Fl"
    "&HUnit=kJ%2Fmol&WUnit=m%2Fs&VisUnit=uPa*s&STUnit=N%2Fm&RefState=DEF"
)

# Retained Kim–Svendsen Table 1 intervals surrounding lean and rich loadings.
KIM_INTERVALS = (
    ("kim2007_t120_r1_0.271", .228, .271, 112.343),
    ("kim2007_t120_r1_0.390", .339, .390, 105.631),
    ("kim2007_t120_r1_0.489", .439, .489, 80.834),
)
KIM_SOURCE = (
    "tannerpolley/Amine-Thermodynamics@a6fbc006a8d35bb550c9f7a0faffb07fa85e6c36:"
    "analyses/mea_parameter_bundle/results/"
    "same-data-comparison/part1/historical-calorics/heat.csv"
)
KIM_SHA256 = "9a49bdca3652d21b9476ffa89e74ab10b2ccfe3bd46160dc34175c9c54efd5c7"


def water_latent(t):
    celsius = t - 273.15
    if not WATER_SAT[0, 0] <= celsius <= WATER_SAT[-1, 0]:
        raise ValueError(f"Water latent heat outside retained saturation table at {t} K")
    return 1000 * np.interp(celsius, WATER_SAT[:, 0], WATER_SAT[:, 2] - WATER_SAT[:, 1])


@dataclass(frozen=True)
class State:
    co2_pa: float
    water_pa: float
    residual: float
    in_validated_domain: bool
    solver: str
    enthalpy: float | None = None
    h_co2: float | None = None

    @property
    def pressure(self):
        return self.co2_pa + self.water_pa

    @property
    def steam_per_co2(self):
        return self.water_pa / self.co2_pa


class Thermo:
    def __init__(self, name, points=12):
        self.name = name
        dataset = MODELS[name]
        self.eos = ReactiveLiquid(dataset, reuse_states=True) if dataset else None
        self.zhang = None if dataset else EnrtlLiquid(PRESET)
        self.nodes, self.weights = np.polynomial.legendre.leggauss(points)
        self.states = {}
        self.state = lru_cache(maxsize=None)(self._state)
        self.heat = lru_cache(maxsize=None)(self._heat)
        self.liquid_h = lru_cache(maxsize=None)(self._liquid_h)
        self.gas_h = lru_cache(maxsize=None)(self._gas_h)

    def _state(self, t, a, p):
        feed = (a, 1.0, WATER)
        if self.eos:
            s = self.eos.solve(t, p, feed, caloric=True)
            state = State(float(s["fugacities_pa"][0]), float(s["fugacities_pa"][2]),
                          s["evidence"]["maximum_residual"], 313.15 <= t <= 353.15,
                          s["evidence"]["linear_solver"], s["enthalpy"] * sum(feed),
                          float(s["enthalpy_partials"][1]))
        else:
            s = self.zhang.solve(t, feed)
            in_box = 293.15 <= t <= Z_MAX and .05 <= a <= .60 and .15 <= MEA_WT <= .40
            if s.in_validated_domain != in_box:
                raise RuntimeError(f"Wheel domain disagrees at T={t}, loading={a}")
            state = State(s.fugacity_CO2_Pa, s.activity_H2O * vapor_pressure(t),
                          s.residual, in_box, "enrtl_newton")
        self.states[t, a, p] = state
        return state

    def _gas_h(self, t):
        if self.eos:
            vapor = _pure_vapor_component("carbon-dioxide", self.eos.dataset)
            return vapor.state(t, P=1.0, phase="vapor").ideal_enthalpy
        return enthalpy(t, [1.0, 0.0, 0.0, 0.0], phase="vapor")[0][0]

    def _heat(self, t, a, p):
        if self.eos:
            return self.gas_h(t) - self.state(t, a, p).h_co2
        if t + .001 > Z_MAX:
            # Second-order, backward derivative at the wheel's upper boundary.
            logs = [np.log(self.state(t - i * .001, a, p).co2_pa) for i in range(3)]
            return R * t**2 * (3 * logs[0] - 4 * logs[1] + logs[2]) / .002
        return -differential_heat(lambda temp, feed, p: self.state(temp, feed[0], p).co2_pa,
                                  t, (a, 1.0, WATER), p)

    def integrate_heat(self, t, lean, rich, p):
        midpoint, half = (lean + rich) / 2, (rich - lean) / 2
        return half * sum(w * self.heat(t, midpoint + half * x, p)
                          for x, w in zip(self.nodes, self.weights, strict=True))

    def _liquid_h(self, t, a, p):
        if self.eos:
            return self.state(t, a, p).enthalpy
        solvent = enthalpy(t, [0.0, 1 / (1 + WATER), WATER / (1 + WATER)])[0]
        # The unloaded reference is correlated, and the loading correction is VLE-derived.
        return solvent[1] + WATER * solvent[2] + a * self.gas_h(t) - self.integrate_heat(t, 0, a, p)

    def desorption(self, t, lean, rich, p):
        if self.eos:
            return self.liquid_h(t, lean, p) - self.liquid_h(t, rich, p) + (rich - lean) * self.gas_h(t)
        return self.integrate_heat(t, lean, rich, p)


def bubble(thermo, a, p):
    def closure(t):
        return thermo.state(t, a, p).pressure - p

    low, high = closure(T_MIN), closure(T_MAX)
    if low > 0 or high < 0:
        return None, low, high
    t = brentq(closure, T_MIN, T_MAX, xtol=1e-7)
    if abs(closure(t)) > PRESSURE_TOL:
        raise RuntimeError(f"Binary pressure closure missed at {thermo.name} loading {a}, {p} Pa")
    return t, low, high


def duty(thermo, lean, rich, p, t_reb, hx, t_steam):
    delta = rich - lean
    if delta <= 0:
        raise ValueError("Rich loading must exceed lean loading")
    h_in = thermo.liquid_h(t_reb - hx, rich, p)
    h_rich = thermo.liquid_h(t_reb, rich, p)
    h_lean = thermo.liquid_h(t_reb, lean, p)
    sensible = h_rich - h_in
    desorption = thermo.desorption(t_reb, lean, rich, p)
    steam = thermo.state(t_steam, rich, p).steam_per_co2
    latent = water_latent(t_steam)
    vaporization = steam * delta * latent
    independent_balance = h_lean + delta * thermo.gas_h(t_reb) + vaporization - h_in
    scale = TO_GJ_T / delta
    return dict(q_sens_gj_t=sensible * scale, q_des_gj_t=desorption * scale,
                q_vap_gj_t=vaporization * scale, q_total_gj_t=(sensible + desorption + vaporization) * scale,
                heat_balance_error_gj_t=(sensible + desorption + vaporization - independent_balance) * scale,
                steam_mol_per_mol_co2=steam, water_latent_j_mol=latent)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    keys = tuple(dict.fromkeys(key for row in rows for key in row))
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def nccc_swings():
    result = []
    for case in CASES:
        year = 2014 if case.startswith("K") else 2017
        path = DATA / f"NCCC_{year}_cases.csv"
        raw, = (row for row in read_csv(path) if row["case_no"] == case)
        lean = "absorber_lean_loading_mol_co2_per_mol_mea"
        rich = ("stripper" if year == 2014 else "absorber") + "_rich_loading_mol_co2_per_mol_mea"
        lean_wt = "absorber_" + ("nominal_" if year == 2014 else "") + "lean_solvent_mea_weight_fraction"
        rich_wt = rich.replace("loading_mol_co2_per_mol_mea", "mea_weight_fraction")
        result.append(dict(case=case, loading_lean=float(raw[lean]), loading_rich=float(raw[rich]),
                           delta_loading=float(raw[rich]) - float(raw[lean]),
                           lean_mea_wt_reported=float(raw[lean_wt]), rich_mea_wt_reported=float(raw[rich_wt]),
                           calculation_mea_wt=MEA_WT, source=str(path.relative_to(ROOT)),
                           lean_column=lean, rich_column=rich))
    return result


def evaluate_swing(thermo, swing, p):
    lean, rich = swing["loading_lean"], swing["loading_rich"]
    rich_t, rich_low, rich_high = bubble(thermo, rich, p)
    lean_t, lean_low, lean_high = bubble(thermo, lean, p)
    for mode, t_reb, t_steam in (("rich_bubble", 393.0, rich_t),
                                  ("isothermal", 383.0, 383.0), ("isothermal", 393.0, 393.0)):
        r = thermo.state(t_steam, rich, p) if t_steam is not None else None
        l = thermo.state(t_reb, lean, p)
        lp = thermo.state(lean_t, lean, p) if lean_t is not None else None
        diagnostics = dict(
            rich_pco2_pa=r.co2_pa if r else None, rich_pwater_pa=r.water_pa if r else None,
            rich_pressure_defect_pa=r.pressure - p if r else None,
            lean_reboiler_pco2_pa=l.co2_pa, lean_reboiler_pwater_pa=l.water_pa,
            lean_reboiler_pressure_defect_pa=l.pressure - p,
            lean_bubble_k=lean_t, lean_bubble_pressure_defect_pa=lp.pressure - p if lp else None,
            lean_bubble_steam_mol_mol=lp.steam_per_co2 if lp else None,
            lean_bubble_q_vap_gj_t=lp.steam_per_co2 * water_latent(lean_t) * TO_GJ_T if lp else None,
            lean_bracket_low_defect_pa=lean_low, lean_bracket_high_defect_pa=lean_high,
            rich_bracket_low_defect_pa=rich_low, rich_bracket_high_defect_pa=rich_high,
        )
        for hx in HX_APPROACHES:
            result = duty(thermo, lean, rich, p, t_reb, hx, t_steam) if r else {}
            yield dict(model=thermo.name, **swing, pressure_pa=p, vapor_basis=mode,
                       t_reboiler_k=t_reb, t_rich_steam_k=t_steam, hx_approach_k=hx,
                       status="rich_bubble_outside_bracket" if r is None else
                       "pressure_closed" if abs(r.pressure - p) <= PRESSURE_TOL else "fixed_t_pressure_mismatch",
                       **diagnostics, **result)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    engine_check = subprocess.run(
        ["uv", "run", "--frozen", "python", "scripts/check_epcsaft_integration.py", "--mode", "final"],
        cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE)
    enrtl_hash = wheel_identity()
    thermo_models = [Thermo(name) for name in MODELS]
    swings = nccc_swings()
    write_csv("nccc_swings.csv", swings)

    def campaign(cases):
        return [row for thermo in thermo_models for case in cases for p in PRESSURES
                for row in evaluate_swing(thermo, case, p)]

    write_csv("summary.csv", campaign([{k: row[k] for k in ("case", "loading_lean", "loading_rich")}
                                     for row in swings]))
    write_csv("lean_loading_sweep.csv", campaign([
        dict(case="parametric", loading_lean=a, loading_rich=.48) for a in SWEEP_LOADINGS
    ]))
    heats = []
    for thermo in thermo_models:
        for p in PRESSURES:
            for t in HEAT_TEMPERATURES:
                for a in HEAT_LOADINGS:
                    heat = thermo.heat(t, a, p)
                    state = thermo.state(t, a, p)
                    heats.append(dict(model=thermo.name, kind="differential", temperature_k=t,
                                      loading=a, pressure_pa=p, heat_kj_mol=heat / 1000,
                                      heat_gj_t=heat * TO_GJ_T, equilibrium_residual=state.residual,
                                      in_validated_domain=state.in_validated_domain))
        for label, lo, hi, observed in KIM_INTERVALS:
            heat = thermo.desorption(Z_MAX, lo, hi, PRESSURES[1]) / (hi - lo)
            heats.append(dict(model=thermo.name, kind="kim_interval", observation_id=label,
                              temperature_k=Z_MAX, loading=(lo + hi) / 2, pressure_pa=PRESSURES[1],
                              lower_loading=lo, upper_loading=hi, heat_kj_mol=heat / 1000,
                              heat_gj_t=heat * TO_GJ_T, observed_heat_gj_t=observed * 1000 * TO_GJ_T,
                              model_minus_observed_gj_t=(heat - observed * 1000) * TO_GJ_T))
    write_csv("differential_heats.csv", heats)
    write_csv("equilibrium_states.csv", [
        dict(model=m.name, temperature_k=t, loading=a, pressure_pa=p, mea_wt_fraction=MEA_WT,
             in_validated_domain=s.in_validated_domain, equilibrium_residual=s.residual,
             p_co2_star_pa=s.co2_pa, p_water_star_pa=s.water_pa, solver=s.solver)
        for m in thermo_models for (t, a, p), s in sorted(m.states.items())
    ])
    pinned = json.loads((ROOT / "integration/epcsaft_contract.json").read_text())["final_identity"]
    sources = {ROOT / row["source"] for row in swings}
    sources.update(d / name for d in (FIT_A, PAS) for name in pinned["reactive_inputs_sha256"])
    sources.update(ROOT / p for p in ("integration/epcsaft_contract.json", "integration/mea_enrtl.json"))
    provenance = dict(
        input_base_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        epcsaft=dict(version=version("epcsaft"), **pinned), engine_final_check=engine_check.stdout.strip(),
        enrtl=dict(version=version("mea-enrtl"), sha256=enrtl_hash, preset=PRESET,
                   domain={"temperature_k": [293.15, Z_MAX], "loading": [.05, .60], "mea_wt": [.15, .40]}),
        pas=dict(status="provisional_unadopted", issue="https://github.com/tannerpolley/Amine-Thermodynamics/issues/450",
                 issue_closed_at_utc="2026-12-04T23:28:32Z"),
        input_sha256={str(p.relative_to(ROOT)): digest(p) for p in sorted(sources)},
        threads={key: os.environ[key] for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        water_per_mea=WATER, bubble_bracket_k=[T_MIN, T_MAX], pressure_tolerance_pa=PRESSURE_TOL,
        heat_quadrature_points=12, webbook_water_source=WATER_SOURCE, kim_interval_source=KIM_SOURCE,
        kim_interval_source_sha256=KIM_SHA256, kim_primary_doi="10.1021/ie0616489",
        software={name: version(name) for name in ("numpy", "scipy", "matplotlib")},
    )
    (HERE / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for thermo in thermo_models:
        print(thermo.name, len(thermo.states), "states, max residual",
              max(state.residual for state in thermo.states.values()), flush=True)


if __name__ == "__main__":
    main()
