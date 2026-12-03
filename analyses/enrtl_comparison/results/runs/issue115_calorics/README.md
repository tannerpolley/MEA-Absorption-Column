# VLE-derived differential heat of CO₂ absorption on shared solvent calorics

NCCC 1C–7C use the seven-state absorber, #92 dry-mass saturated feeds, four-component wet PC-SAFT CO₂ fugacity and the same enhancement law. The five temperature taps per case use the reversed measurement coordinate. Capture MAE is in percentage points and the phase-specific tap RMSEs are in kelvin. Wall time is summed over the seven retained attempts. Fit A A1 includes the 1C worker that wrote its converged profile and then reached its original 300 s limit during exit. Interrupted attempts without a returned residual are recorded separately.

| Arm | Liquid | Cases | Taps | Capture MAE (pp) | Liquid tap RMSE (K) | Vapor tap RMSE (K) | Wall time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | Fit A | 7 | 35 | 5.657 | 9.325 | 10.611 | 185.0 |
| A0 | Local6 | 7 | 35 | 4.054 | 8.027 | 9.380 | 55.7 |
| A0 | Zhang | 7 | 35 | 3.985 | 8.257 | 9.595 | 53.6 |
| A1 | Fit A | 7 | 35 | 5.770 | 9.199 | 10.494 | 618.1 |
| A1 | Local6 | 7 | 35 | 4.079 | 7.958 | 9.287 | 151.6 |
| A1 | Zhang | 7 | 35 | 4.052 | 8.149 | 9.429 | 354.8 |
| A2 | Fit A | 7 | 35 | 5.669 | 9.272 | 10.568 | 497.7 |

A0 reuses the #92 results. Its actual differential heat is −84.75 to −86.08 kJ/mol over the retained liquid temperatures after subtracting the correlated CO₂ vapor enthalpy. A1 integrates −RT² ∂ln(fCO₂)/∂T at fixed apparent feed on the shared unloaded MEA/water enthalpy reference. At 333.15 K and loadings 0.25 and 0.50 mol CO₂/mol MEA, the heats are −84.45 and −69.11 kJ/mol for Fit A, −91.43 and −67.67 for Zhang, and −89.36 and −63.63 for Local6. Local6's documented Gibbs–Duhem residual reaches 0.10, limiting interpretation as a Gibbs-derived enthalpy.

For eNRTL, eight Gauss–Legendre nodes integrate the loading term from a trace-carbon anchor. The saved Zhang 3C pilot used direct temperature differences of public equilibrium fugacities. The optimized path differentiates the wheel fugacity and the two reaction equilibria along the balanced composition path. Fit A uses the exact loaded-minus-unloaded SystemEnthalpy primitive and replaces the ideal-gas carbon reference with the shared vapor correlation. A2 uses the full Fit A EOS liquid and vapor enthalpies. A1−A0 measures the caloric change for a given liquid. The difference of those changes between liquids measures how much the caloric choice changes the model comparison. Per-case contrasts are in `attribution.csv`.

Across the seven cases the mean capture shifts A1−A0 were +0.23 pp for Fit A, +0.35 pp for Zhang and +0.19 pp for Local6. This changes the mean Zhang−Fit A and Local6−Fit A contrasts by +0.12 and -0.04 pp. The largest peak-to-peak reconstructed A1 enthalpy-flow imbalance was 4.7 W. Across the 14 main eNRTL profiles, 0 of 1414 reported bulk states fell outside the wheel's validated range. Internal evaluations, including integration near the trace-carbon anchor, extend below that range. On 3C the 21- and 41-node initial grids ended at 42–47 and 53–55 adaptive nodes respectively. Enthalpy drift fell on refinement, but these two adaptive grids do not establish a fourth-order convergence rate.

## Axial refinement on 3C

| Arm | Calorics | Δ capture (pp) | Max Δ liquid tap (K) | Max Δ vapor tap (K) |
| --- | --- | --- | --- | --- |
| Fit A | A1 | -1.122e-07 | 7.555e-05 | 0.0003632 |
| Fit A | A2 | 4.245e-06 | 7.164e-05 | 0.0003635 |
| Local6 | A1 | 1.096e-05 | 5.005e-05 | 0.0002772 |
| Zhang | A1 | -6.709e-06 | 1.248e-05 | 1.933e-05 |

`cases.csv` gives the returned residuals, guard counts, material drifts, and enthalpy drift in watts. The temperature-state solver reconstructs enthalpy from each saved profile. `attempts.csv` retains interrupted and timed-out runs. Reproduce with single-thread BLAS and OpenMP using `uv run --frozen python run.py --workers 1` from the repository root with the path to this script, followed by `summarize.py`.

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
