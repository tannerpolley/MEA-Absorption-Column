# PAS on three-bed intercooled NCCC cases

At the common 0.5902× Dugas rate, switching from Fit A to PAS reduced species-film capture by 2.45–5.21 percentage points across the four cases. PAS still overpredicted capture in all four modeled cases (three distinct experimental runs, since both K6 variants compare against the 59.03% measurement) by 6.82–14.17 pp. The reduction brought simulated rich loadings closer to the measured loadings in each case.

| Case | Measured capture (%) | Fit A (%) | PAS (%) | PAS − Fit A (pp) | Measured rich loading | Fit A rich loading | PAS rich loading |
|---|---:|---:|---:|---:|---:|---:|---:|
| K6 | 59.03 | 78.34 | 73.20 | −5.14 | 0.469 | 0.522 | 0.510 |
| K6-corrected | 59.03 | 71.32 | 66.11 | −5.21 | 0.469 | 0.525 | 0.513 |
| K9 | 55.48 | 64.75 | 62.30 | −2.45 | 0.474 | 0.541 | 0.530 |
| 3A | 81.10 | 93.69 | 90.17 | −3.52 | 0.460 | 0.537 | 0.526 |

The table holds the species-film rate at 0.5902×. Rich loading is in mol CO₂/mol MEA. Relative to the reduced closure, the species film at 0.5902× raised capture by 0.09–1.34 pp with Fit A and 0.26–1.97 pp with PAS. Increasing the PAS Dugas multiplier to 0.6430× raised capture by another 0.01–0.13 pp. For 3A, the Fit A species-film liquid/gas tap RMSEs of 6.04/5.91 K fell to 5.67/5.55 K with PAS at the same rate and to 5.62/5.50 K after the Dugas refit. [Full comparison and individual contrasts](summary.json)

## Bottom-bed driving force

At the Fit A species-film bottom states, replacing the thermodynamic parameters raised the bulk-liquid CO₂ fugacity by 2.00–3.66 kPa at fixed bulk flows, temperature and pressure. Under the coupled PAS solution, a 0.011–0.012 mol/mol decrease in rich loading accompanied an increase of at most 0.085 kPa in the bottom liquid fugacity. Gas inlet fugacity was unchanged by the thermodynamic switch. At 0.5902×, the Fit A → PAS bottom driving forces were 4.90 → 4.83 kPa for K6, 4.49 → 4.47 kPa for K6-corrected, 0.43 → 0.43 kPa for K9, and 2.94 → 2.85 kPa for 3A. K9 had the smallest bottom driving force in both models and its native grid minimum was at the gas inlet. For K6, K6-corrected and 3A, the smallest native grid driving force was in the upper bed and increased with PAS at fixed rate. These profiles show that the reduction in capture is accompanied by state adjustment and only a small change in the gas-inlet driving force. [Fixed-state evaluations](summary.json) · [Axial data](driving_force.csv)

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_intercooled/profiles.png)

## Common basis

The four cases reuse the exact Slice B case JSON and corresponding transport declaration. The PAS transport files change only the thermodynamic declaration and add its SHA-256. They retain the case hash, feed vector, packing, pressure, cooler fractions and returns, and branch and execution policies. The 0.365 mol CO₂/mol MEA K6-corrected case changes the modeled lean loading and uses the same measurements as K6. K9 assigns IC1 to the upper cooler, and 3A uses full draws with both returns at 40.0 °C. PAS uses the provisional Amine-Thermodynamics #450 parameter and reaction files from Part 2, with common ideal-gas calorics and vapor parameters. [Slice B inputs and experimental sources](../../../../bvp_solution_methods/results/runs/issue19_slice_b_intercooled/README.md) · [PAS declaration](../issue114_pas_nccc_7case/inputs/pas_thermodynamics.json)

All arms use the twelve-state conserved model with three 6 m beds, solved-state liquid density and trapezoidal collocation on 17 clustered nodes per bed, including both states at each cooler elevation. End clustering was 1.0 and the scaled column tolerance was 10⁻⁷ with a 60-iteration limit. Slice B 17-to-33-node changes were at most 0.008 pp in capture. The 17-node 3A liquid and gas RMSEs changed by 0.04 and 0.02 K on that refinement, respectively. For the reduced film, both thermodynamic sets use the same ePC-SAFT free-CO₂ Henry basis and nine-point loading-path quadrature. The species film uses 96 spatial cells with mobility power zero and bypasses that quadrature. New attempts used process isolation with one thread and wall limits of 1,200 s for reduced film and 1,500 s for species film. The pinned ePC-SAFT 0.1.2 wheel uses Engine commit 38fba6d4. [Exact requests and attempts](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_intercooled/attempts)

The Fit A reduced profiles and the K6 Fit A species profile come from Slice B. The other three Fit A species profiles use their matching Slice B reduced seeds. The two PAS species rates share each case's accepted PAS reduced profile. The Fit A/PAS species comparison holds the Dugas multiplier at 0.5902×. The PAS 0.5902×/0.6430× comparison changes just the multiplier. Reduced-to-species comparisons change the film closure as well as resolving the spatial film profile.

Primary capture measurements use Morgan's 2014 gas-side values and the 2017 Table A1 result for 3A (81.1 ± 0.6%, reported standard deviation). The CSV also gives the 2014 liquid-side values and the 79.7% 3A Table 4 result. The same 12 Morgan Table C1 measurements enter both phase RMSEs. Predictions are interpolated within each bed at elevations 18(1 − relative depth) m. Positive upper and lower cooler duties indicate heat removed. Bulk CO₂ fugacities are evaluated on the retained axial states using each arm's own thermodynamics. Driving force is gas minus equilibrium bulk-liquid fugacity. [Measurements and per-attempt values](summary.csv) · [3A taps](3A_taps.csv) · [Axial fugacities and temperatures](driving_force.csv)

## Numerical checks

All 20 comparisons passed numerical and physical acceptance, including the five retained Fit A profiles and all 15 new solves. The largest scaled column residual was 8.01 × 10⁻⁸ against 10⁻⁷. The largest absolute global energy defect was 5.81 × 10⁻⁷ W against 0.01 W, and the largest cooler blend error was 9.70 × 10⁻¹¹ K against 10⁻⁵ K. The species-film maxima for charge, zero current, elemental flux and the omitted balance were 3.68 × 10⁻¹¹, 4.96 × 10⁻¹⁶, 2.85 × 10⁻⁹ and 3.36 × 10⁻⁹, respectively, against 10⁻⁶. All four PAS reduced solves passed from the case-declared start. The species-film records identify MA57, and the reduced-film MA57 entries refer to the corresponding bulk-liquid re-evaluations. [Certificate residuals and timings](summary.csv)

New reduced attempts took 120–155 s and new species-film attempts took 131–191 s. Species-film Jacobian evaluations accounted for 83% of the summed wall time of the new species solves. Reusing the five Slice B controls and one reduced seed for both PAS rates removed redundant solves. The final pinned-wheel integration check, 16 focused seed and identity tests, and the Git whitespace checks passed. All 11 new species-film attempts passed gzip integrity checks.

Eight preflight requests stopped before the nonlinear solve. The first four put the density selection in the model section. The next four created the output directory before the column runner could claim it. The replay uses the numerical setting and leaves directory creation to the runner. The eight refused requests and their exact errors are retained. [Preflight records](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/issue114_pas_intercooled/preflight)

The comparison uses the accepted Slice B 17-node-per-bed mesh; PAS mesh sensitivity beyond 17 nodes per bed was not measured for these four cases.

## Replay

From the repository root, use a fresh output directory in the repository. Set up the pinned wheel and use the installed MA57 configuration for comparable timings.

```bash
bash scripts/setup_environment.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=analyses/species_film/scripts/issue114_pas_intercooled
out="${study}_replay"
uv run --frozen python "$study/run.py" --output "$out" --workers 4
uv run --frozen python "$study/summarize.py" --output "$out"
uv run --frozen python "$study/plot.py" --output "$out"
uv run --frozen python scripts/check_epcsaft_integration.py --mode final
git diff --check
```

HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/
