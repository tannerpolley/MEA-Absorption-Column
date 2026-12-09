# Intercooled MEA absorber on the twelve-state basis

All 20 solves passed conservation and temperature-blend checks. The reduced film predicted 77.01% capture for K6 and 64.66% for K9, compared with gas-side measurements of 59.03% and 55.48%. Correcting the measured K6 lean loading reduced the predicted capture to 70.14%.

## Model and evidence

K6, K9 and 3A each use three 6 m beds with one liquid draw between adjacent beds. The 3C controls use one 6 m bed or two 3 m beds. At an interface the gas flows, gas enthalpy, pressure and both independent liquid flows are continuous. The descending liquid returns at the flow-weighted blend of the upstream and specified return temperatures. The model evaluates enthalpy on both sides at their respective compositions and temperatures. Positive duty is heat removed. It represents the enthalpy change of the blended stream under this temperature-blend assumption.

The native-node certificate adds accumulated cooler duty to the upward drift of gas minus liquid enthalpy. A second check evaluates each temperature blend directly in kelvin. Bulk and film charge, interface equations, inlet conditions, original bounds and the direction of capture retain their existing checks. The species-film runs also test the omitted balance, current and element fluxes throughout the film.

All cases use the Fit A MEA_A_196faf11 declarations, pinned Engine 38fba6d4, solved-state liquid density, trapezoidal balances and a 60-iteration limit. The reduced film uses the ePC-SAFT free-CO₂ Henry basis. The species film uses 96 cells, the 0.5902× Dugas rate multiplier and the accepted reduced solution on the identical axial grid. Validation meshes cluster nodes at both ends of each bed. The zero-draw controls use uniform spacing so the unique physical nodes are bitwise identical. Each solve used one thread. The 3C wall limit was 600 s and the other limits were 1800 s.

## Source and feed basis

- **2014 K6 and K9.** Columns 5 and 7 of Akula et al. SI Table S17 give wet gas mass flows of 2255 and 2250 kg/h. These are the modeled flows. Morgan et al. report 2237 and 2232 kg/h. The four S17 wet mass fractions are normalized for rounding and converted to component molar feeds. With conventional molecular weights, wet/dry CO₂ is 9.12/9.86 mol% for K6 and 9.22/10.09 mol% for K9. On the declared Engine molecular masses, the corresponding dry values are 9.86247 and 10.08498 mol%. The solver consumes the molar feed vector directly. The column pressure is assigned at the gas inlet. The liquid feed uses the reported loaded stream mass and unloaded MEA mass fraction. [Transcribed stream and cooler tables](inputs/akula_S17_S18.csv) · [Akula et al. supplementary information](https://doi.org/10.1021/acs.iecr.0c05035.s001)
- **Pumparound interpretation.** Table S18 gives IC1/IC2 flows of 7539.09/7179.52 kg/h at 43.39/43.26 °C for K6 and 3832.25/2335.07 kg/h at 43.31/40.03 °C for K9. The assumed constant draw fraction is the cooler flow divided by measured rich flow (7063 or 3337 kg/h), capped at unity. This yields 1/1 for K6 and 1/0.69975 for K9. IC1 is upper in the primary runs. The K9 ordering sensitivity exchanges both the fractions and the return temperatures. The full-draw sensitivity changes only the lower draw fraction. Neither the bypass fraction along the column nor the ordering is independently measured here. [Source locators](inputs/source_locators.csv)
- **Composition diagnosis.** The K6 sensitivity changes the inlet loading from 0.347 to the composition-adjusted *data* value of 0.365 mol CO₂/mol MEA at fixed loaded feed mass and unloaded solvent composition. Morgan's adjusted *model* loading is 0.372. Morgan's reported gas-side capture prediction moved from 68.16% to 60.59% against 59.03% measured. [Morgan et al. SI, Tables S3–S4](https://doi.org/10.1021/acs.iecr.8b01472.s001)
- **2017 3A.** Table A1 gives the lean feed at 3354 kg/h, 45.6 °C and 0.24 mol CO₂/mol MEA, and the flue gas at 1500 kg/h and 43.3 °C. The gas inlet pressure is 110.1 kPa and the top pressure is 107.9 kPa. As in the corrected 2017 C cases, the reported CO₂/O₂ are interpreted on a dry basis, the entering gas is assumed saturated and the reported gas mass flow is taken as total wet mass. Both draws are assumed full. Both returns are set to 40.0 °C or both to 43.4 °C as sensitivity cases. The twelve Table C1 temperatures are compared individually to liquid and gas at height H(1 − r), with r the printed relative position. The same observed temperatures enter each RMSE. The capture references are 81.1 ± 0.6% in Table A1 and 79.7% in Table 4. [Morgan et al., Tables 4, A1 and C1](https://doi.org/10.1016/j.apenergy.2020.114533)

## Limiting controls

The unchanged single-bed 33-node 3C solve reproduced the entire Slice A profile and 86.82524% capture exactly. Both reference requests produced the same resolved dictionaries and configuration hashes as the starting revision. [Configuration comparison](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/bvp_solution_methods/issue127-pre-cleanup/analyses/bvp_solution_methods/results/runs/issue19_slice_b_intercooled/uncooled_config_identity.json)

| Uniform-grid 3C model | Single bed capture (%) | Two beds, zero draw (%) | Cooler duty (W) |
|---|---:|---:|---:|
| Reduced film | 86.84623 | 86.84623 | 0 |
| Species film | 88.48098 | 88.48098 | 0 |

The 33 distinct elevations were identical. Both formulations met 0.01 percentage point in capture and 0.01 K at all five liquid and gas taps. With full draw at 40.0 °C, reduced and species film predicted 94.194% and 95.275% capture and removed 81.68 and 90.49 kW, respectively. The unit control uses the exact piecewise-linear solution for two phases of equal heat-capacity rate and a half draw. Changing its specified return temperature by 2 K preserves the enthalpy accounting and produces an independent 1 K blend error that fails certification.

## 2014 capture and cooler duties

Duties are upper and lower, in that order. Rich loading is mol CO₂/mol MEA. The measured gas-side and liquid-side captures are 59.03% and 58.89% for K6, and 55.48% and 52.30% for K9. The corresponding measured rich loadings are 0.469 and 0.474. [Morgan et al. SI, Tables S2–S3](https://doi.org/10.1021/acs.iecr.8b01472.s001)

| Case and assumption | Nodes/bed | Capture (%) | Rich loading | Upper duty (kW) | Lower duty (kW) |
|---|---:|---:|---:|---:|---:|
| K6 | 17 | 77.007 | 0.519 | 38.68 | 18.77 |
| K6 | 33 | 77.008 | 0.519 | 38.71 | 18.86 |
| K6 | 65 | 77.008 | 0.519 | 38.71 | 18.88 |
| K6, corrected lean loading | 17 | 70.144 | 0.522 | 33.15 | 17.68 |
| K6, species film | 17 | 78.343 | 0.522 | 39.59 | 18.15 |
| K9, IC1 upper | 17 | 64.663 | 0.541 | 8.58 | 6.04 |
| K9, IC1 upper | 33 | 64.661 | 0.541 | 8.59 | 6.04 |
| K9, IC2 upper | 17 | 64.551 | 0.540 | 11.71 | 3.81 |
| K9, full draw | 17 | 64.705 | 0.541 | 8.19 | 6.71 |

The 17→33 K6 refinement changed capture by 0.001 percentage point. The maximum change at the twelve comparison elevations was 0.118 K, triggering the 65-node run. The 33→65 change at those elevations fell to 0.025 K. K9 changed by 0.002 percentage point and 0.387 K from 17 to 33. The tap comparison uses the Table C1 locations for both years. These changes describe sampled temperatures, with separate shared-node differences retained in the summary.

The K6 loading correction reduced the gas-side capture excess from 17.98 to 11.11 percentage points. At the gas inlet the modeled gas CO₂ fugacity was 9.74 kPa. The bulk-liquid equilibrium fugacity increased from 4.44 to 4.87 kPa. The bottom driving force therefore decreased from 5.30 to 4.86 kPa, about half the inlet gas fugacity in both runs. The smallest driving forces on the grid occurred in the upper bed, at 1.12 and 1.51 kPa. The profiles exclude a bottom-end equilibrium pinch as the explanation for the remaining excess on this basis. [Original loading](K6_17-driving-force.csv) · [Corrected loading](K6-corrected_17-driving-force.csv)

On the same 17-node K6 grid, resolving the species film increased capture by 1.335 percentage points. The upper duty increased by 0.91 kW and the lower duty decreased by 0.62 kW. In K9, moving IC2 to the top moved approximately 3 kW of duty to the upper cooler. Swapping IC order or assuming full draw shifted capture by at most 0.112 percentage point. Neither resolved the measured capture discrepancy.

## 2017 return-temperature sensitivity

| Both returns (°C) | Nodes/bed | Capture (%) | Excess vs A1 / Table 4 (pp) | Liquid / gas RMSE at 12 taps (K) | Upper / lower duty (kW) |
|---:|---:|---:|---:|---:|---:|
| 40.0 | 17 | 93.209 | 12.11 / 13.51 | 5.89 / 5.78 | 26.57 / 7.63 |
| 40.0 | 33 | 93.201 | 12.10 / 13.50 | 5.93 / 5.80 | 26.51 / 7.64 |
| 43.4 | 17 | 92.741 | 11.64 / 13.04 | 6.40 / 6.28 | 24.57 / 6.73 |
| 43.4 | 33 | 92.737 | 11.64 / 13.04 | 6.43 / 6.29 | 24.52 / 6.73 |

The warmer return reduced capture by 0.46 percentage point on the finer mesh and increased the liquid temperature RMSE by 0.50 K. Both scenarios overpredicted the two published captures. The largest temperature discrepancies occur around the rise through the middle and upper beds. These are sensitivities to assumed cooler operation. [All twelve tap comparisons](3A-taps.csv)

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/bvp_solution_methods/issue127-pre-cleanup/analyses/bvp_solution_methods/results/runs/issue19_slice_b_intercooled/profiles.png)

## Certification and replay

All 20 column solves passed the original-equation and physical checks. Across the campaign the largest scaled residual was 7.4 × 10⁻⁸ or smaller against 10⁻⁷. The global energy imbalance stayed below 0.001 W, and the maximum independently recomputed cooler blend error stayed below 10⁻⁷ K against 10⁻⁵ K. All four species-film runs passed the film conservation limit of 10⁻⁶. These checks establish discrete numerical consistency. The measured capture and temperature discrepancies limit predictive use on these intercooled cases.

Five configuration calls were refused before a solver started. Two specified zero as an explicit clustering coefficient, two requested a species seed before its reduced profile existed, and the first K6 packet omitted its liquid branch policy. The uniform controls were rerun with the clustering option omitted, and the K6 packet was completed with the declared branch policy. All five diagnostics and their requests are retained alongside the solver attempts. [Attempt ledger](attempts.csv) · [Preflight records](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/bvp_solution_methods/issue127-pre-cleanup/analyses/bvp_solution_methods/results/runs/issue19_slice_b_intercooled/attempts/preflight.json) · [Numerical summary](summary.json)

Each attempt contains the configuration, input and software identities, solver status, native profiles, certificates and worker output. Species-film attempts are losslessly gzip-compressed. To replay, copy the study scripts and the two source CSVs in inputs to a fresh run directory under analyses/bvp_solution_methods/results/runs. From the repository root, run run_study.py with prepare and then with each numerical label in the ledger. Run reduced profiles before species profiles and progress from coarse to fine for retained-profile starts. K6 used a direct 33-node start in this campaign. Its exact request is in inputs/K6_33.request.json. The larger accepted profiles can seed refinement within each bed. Run diagnose_pinch.py for K6_17 and K6-corrected_17, then summarize.py and plot_profiles.py. Use uv run --frozen and set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1.

The full regression suite passed 460 tests and 9 subtests, with two warnings. The initial suite exposed a changed monotonicity-error message and caught differing source identities when solver edits overlapped a declaration-replay test. The final suite ran against fixed source. The pinned Engine final integration check and Git whitespace check passed.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
