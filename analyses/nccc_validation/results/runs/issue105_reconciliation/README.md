# Case 7C terminal balance reconciliation

Follow-up to [Issue #105](https://github.com/tannerpolley/MEA-Absorption-Column/issues/105) and `analyses/nccc_validation/results/runs/issue105_energy/`, reconciling the Morgan et al. (2020) Table A1 and Table A2 terminal measurements for Case 7C (with 1C–6C and campaign-wide context) and checking the gas-meter basis and outlet water assumptions.

## Summary of findings

1. **The ~600 kg/h excess outlet mass (and −1,686 kW raw enthalpy gap) is a rich-solvent flowmeter bias, not unmodeled mass entering the absorber.**
   - Across the 28 cases in Morgan et al. (2020) Table A1 with reported rich flowrate, `R - (L + Δm_CO2 + Δm_H2O)` averages `+379 kg/h` (`+23` to `+687 kg/h`), stepping from `~+190 kg/h` in Series A (1A–15A) to `+575–+640 kg/h` in Series B/C/D (except 3C at `+232 kg/h`). In Case 7C, reported `R = 6,127 kg/h` exceeds the mass-conserving rich flow (`5,528 kg/h`) by `+599 kg/h` (`+11.1%`), and the raw MEA molar flow ratio `n_MEA,rich / n_MEA,lean` is `1.147` (unphysical in a closed absorber, and inconsistent with wash-water dilution, which would lower `w_MEA` rather than keep it at `0.29–0.30`).
   - **Independent Lean/Rich Heat Exchanger check (Table A2):** Evaluating `Q_lean = H_L(T_lean,in) - H_L(T_lean,out)` and `Q_rich = H_L(T_rich,out) - H_L(T_rich,in)` with fit A ePC-SAFT shows that using raw `R` and `L` produces an **unphysical heat gain** (`Q_rich > Q_lean`) in all four cases 4C–7C (`+3.16`, `+11.02`, `+7.27`, and **`+12.11 kW` in 7C**). Reconciling `R` to conserve MEA, CO₂, and H₂O from `L` restores a physically consistent HX heat loss in every case (`5.6–13.2%`; `−15.87 kW` / `5.55%` in 7C).
   - Table A4 of Morgan et al. (2020) independently reports 6× higher steady-state noise on the rich flowmeter (`191 ± 76 kg/h`, 3.0%) than on the lean flowmeter (`33 ± 16 kg/h`, 0.5%).

2. **Once MEA and total mass are conserved, the Case 7C absorber enthalpy balance closes to `−10.15 kW` (or `+0.15 kW` allowing for post-bed gas cooling).**
   - The `−1,686 kW` raw gap was entirely formation enthalpy of the unmatched mass (`+5.06 mol/s` H₂O, `+0.98 mol/s` MEA, `+0.39 mol/s` CO₂).
   - For 4C–7C (all with measured `T_lean,in`), reconciled `H_out - H_in` is `−1.17`, `+2.01`, `−4.76`, and `−10.15 kW`. (1C–3C have missing `T_lean,in`, imputed at 45 °C, and `T_gas,out = 63.8–65.3 °C`, giving `+100` to `+118 kW` if saturated at the outlet temperature.)
   - In 7C, the measured outlet flue gas (`41.9 °C`) is `2.8 °C` colder than the lean solvent inlet (`44.7 °C`) and `1.4 °C` colder than the inlet flue gas (`43.3 °C`). Because 7C irrigates only the bottom 6 m bed of the 18 m absorber, gas leaving the active bed passes through 12 m of un-irrigated upper column before the top temperature sensor; cooling saturated gas from the species-film bed exit (`46.8 °C`) to `41.9 °C` removes `10.3 kW` (`13.9 kg/h` condensed water), closing the packing-bed enthalpy balance to **`+0.15 kW`**.

3. **Gas-meter basis, outlet water, and flowmeter choice do not explain the 18–26 K upper-bed hot bias in Case 7C.**
   - **Gas-meter basis (wet vs dry):** Morgan et al. (2020) Table A1 footnote b specifies dry flue gas mole fractions with saturated inlet gas, without stating whether the reported flue gas mass flowrate (`1,000 kg/h`) is wet or dry. Switching from wet to dry changes the reconciled 7C enthalpy gap from `−10.15` to `−13.22 kW` and shifts the four upper taps in the reduced-film model by only `−0.4` to `−0.8 K` (`issue109_twelve_state/gas_basis`).
   - **Dry-gas capture vs reported capture:** Across the 29 cases, capture computed from Table A1 dry `y_CO2` (and confirmed by `O2` inert conservation) averages `2.82 pp` below the reported `absorber_capture_pct_avg` (`72.2%` vs `76.4%` in 7C; `53.9%` vs `60.2%` in 6C). Using `72.2%` shifts the reconciled 7C enthalpy gap from `−10.15` to `−7.10 kW`.
   - **Outlet gas water:** Varying 7C outlet gas relative humidity from 100% to 50% or 0% at `41.9 °C` increases the implied heat loss from `−10.15` to `−24.78` or `−38.32 kW`, but `issue105_energy` showed a `10.23 kW` wall loss cools the upper four taps by only `1.18–3.73 K`.
   - **Trusting the rich flowmeter (`L = 6,013 kg/h`, `+11.1%`):** Tested in the 33-node reduced-film model (`reconcile.py`, converged to `1.09e-11`). Raising `L` pushes the condensation front slightly downward, cooling the top tap (`4.8 m`) by `−16.14 K` (`+25.13` to `+8.99 K`), but leaves the three middle taps (`1.2, 2.4, 3.6 m`) at `70.1–74.9 °C` (`+16.7` to `+18.7 K` hot) and pushes capture up `+10.75 pp` to `81.22%`.
   - **Published Aspen reference (Morgan et al. 2020, Fig. C5):** Morgan's own Aspen Plus e-NRTL model on 7C puts the temperature bulge in the lower half of the bed (`~65.5 °C` at `x ≈ 0.7`, `z ≈ 1.8 m`) and drops to `~44 °C` at `x = 0.2` (`z = 4.8 m`), missing the measured taps (`54.9, 51.4, 54.7, 58.2, 51.2 °C`) by up to `~13 K` with the opposite axial shape.

## Tables

### Lean/Rich Heat Exchanger (Table A2, fit A ePC-SAFT, kW)

| Case | `Q_lean` | `Q_rich` (raw `R`) | `Q_rich - Q_lean` (raw) | `Q_rich` (reconciled `R`) | `Q_rich - Q_lean` (rec) | Implied HX loss (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1C | 395.48 | 372.88 | −22.60 | 343.32 | −52.16 | 13.19 |
| 2C | 483.93 | 457.24 | −26.69 | 431.11 | −52.82 | 10.91 |
| 3C | 435.70 | 401.17 | −34.53 | 392.79 | −42.90 | 9.85 |
| 4C | 342.19 | 345.36 | **+3.16** | 316.36 | −25.83 | 7.55 |
| 5C | 294.38 | 305.40 | **+11.02** | 274.68 | −19.70 | 6.69 |
| 6C | 440.77 | 448.04 | **+7.27** | 414.42 | −26.35 | 5.98 |
| 7C | 285.71 | 297.83 | **+12.11** | 269.85 | −15.87 | 5.55 |

### Case 7C reconciled absorber enthalpy balance (`H_out - H_in`, conserved MEA/CO₂/H₂O)

| Basis | `H_out - H_in` (kW) | Net gas water `ΔH2O` (kg/h) |
| --- | ---: | ---: |
| Wet gas, reported capture (76.4%), RH 100% at 41.9 °C, trust `L` | −10.15 | −7.3 |
| Wet gas, dry-CO₂ capture (72.2%), RH 100% at 41.9 °C, trust `L` | −7.10 | −7.1 |
| Dry gas, reported capture (76.4%), RH 100% at 41.9 °C, trust `L` | −13.22 | −7.7 |
| Wet gas, reported capture (76.4%), RH 100% at 44.7 °C (lean in), trust `L` | −4.57 | +0.2 |
| Wet gas, reported capture (76.4%), RH 100% at 46.8 °C (bed exit), trust `L` | +0.15 | +6.6 |
| Wet gas, reported capture (76.4%), RH 50% at 41.9 °C, trust `L` | −24.78 | −29.9 |
| Wet gas, reported capture (76.4%), RH 0% at 41.9 °C, trust `L` | −38.32 | −50.9 |
| Wet gas, reported capture (76.4%), RH 100% at 41.9 °C, trust `R` (`L = 6,013 kg/h`) | −4.85 | −7.3 |

## Reproduce

```bash
OMP_NUM_THREADS=1 uv run --frozen python analyses/nccc_validation/results/runs/issue105_reconciliation/reconcile.py
```

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
