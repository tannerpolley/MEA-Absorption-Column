# Seven-case NCCC species-film comparison

The [full seven-case campaign](https://github.com/tannerpolley/MEA-Absorption-Column/tree/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/seven_case)
preserves the raw profiles, logs, and complete solver replay. The current
checkout retains the tables used by the publication display and the exact
requests, inputs, and initialization records named by maintained consumers.

[Issue #113, step 5](https://github.com/tannerpolley/MEA-Absorption-Column/issues/113) compares the species-resolved film with three previously calculated trapezoidal films on the NCCC 1C–7C conditions. The species calculations use 33 and 65 cosine-clustered axial nodes, 96 graded film cells, and the frozen Dugas slope-only rate multiplier 0.5902. The reference results come from [#109](../../../../nccc_validation/results/runs/issue109_twelve_state/README.md). The main comparison uses the species result at 65 nodes and the published references at 129 nodes. The 65-node reference results supply a common axial-grid comparison.

The column uses the #109 feed, packing, hydraulic solved-state density, gas-side transfer, and energy basis. Its feed model treats reported gas flow as total wet mass with inlet humidity from the correlation. The species film uses the stationary-frame fluxes, thermodynamic-factor conversion for neutral mobilities, forward rates, and viscosity-scaled ionic mobility estimates described in [the transport-basis study](../../../README.md). The joint #112 lower and upper cases divide or multiply the respective HCO₃⁻, CO₃²⁻, OH⁻, H₃O⁺, MEAH⁺, and MEACOO⁻ mobilities by 2, 2, 3, 3, 3, and 2 at 33/96, with the rate multiplier held fixed. These endpoints measure sensitivity to a joint input perturbation.

The [comparison CSV](capture.csv) uses predicted minus measured capture for its signed error. [Tap temperatures](temperature_taps.csv) use the five reported packing temperatures in each case as the reference for both liquid and vapor, as in #109. Interpolation is linear in axial position. The summary reports RMSE over all 35 taps for each phase. [Axial profiles](axial_profiles.csv) give the model temperatures and interfacial fluxes at native nodes. [Axial refinement](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/species_film/issue127-pre-cleanup/analyses/species_film/results/runs/seven_case/axial_refinement.csv) tests the issue's 0.01 pp capture and 0.1 K individual tap limits. [Cost](cost.csv) includes the time charged to the reduced seed and its recorded ancestors and also reports the ratio using the last reduced solve alone. The reused timings come from the corresponding archived runs on the shared machine.

## Seeds and replay

The 3C reduced seeds come from [the transport-basis runs](../transport_basis/summary.json). The other six 65-node seeds preserve the states and certificates of the #103 trapezoidal solutions referenced by #109. Their seed copies record the original path, attempt hash, and input changes needed for the current checkout. The relocation checks the retained case, feed, species, thermodynamic input files, Engine, solver settings, and axial grid. The transport declaration points to the same thermodynamics file and uses the current source hash for the surface tension and conductivity functions. Issue #95 changed the correlation enthalpy in their source file. The twelve-state column uses native thermodynamic enthalpy.

The six other 33-node jobs first solve the reduced trapezoidal balance starting from the retained 65-node profile. These are seed calculations at a grid absent from the #109 comparison. The tabulated enhancement, manifold, and reduced results all reuse #109.

From the repository root, redraw the publication comparison figure from the retained CSVs into ignored scratch (`.pse-runs/species_film/seven_case_display/`) without rerunning the solver:

```bash
uv run --frozen python analyses/species_film/scripts/plot_nccc.py
```

Preparing fresh requests (`uv run --frozen python analyses/species_film/scripts/column_nccc.py prepare <directory>`), running requests (`run <request.json> ...`), and regenerating the CSV/JSON summaries from raw attempt logs (`summarize_nccc.py`) require an archive checkout of tags `archive/species_film/issue127-pre-cleanup` and `archive/nccc_validation/issue127-pre-cleanup`, where the full raw attempt trees, 1C 65-node request inputs, and `reduced_n33.log` logs are preserved. The [summary JSON](summary.json) lists attempts, residuals, balances, timings, and the selected comparisons.

The calculations use Engine commit `10b6a052768833e38cb6ee24ebe2098fa1dd5834`, wheel SHA-256 `dafe828427487b125a254012128ce63d0ad29452304bea52ee5d9c451f1e9875`, dataset `MEA_A_196faf11`, and MA57. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

## Capture and temperature

At 65/96, the species film has a 3.34 pp capture MAE and a +2.27 pp bias, compared with 3.85 and +0.99 pp for the 129-node reduced film. On the common 65-node axial grid the reduced MAE is 3.8514 pp. The species film improves the absolute capture error in 1C–5C and 7C. In 6C it increases the overprediction from +8.88 to +12.47 pp. At the 65-node mesh sustained higher CO₂ flux below mid-bed raises 6C uptake from 1.278 to 1.344 mol/s and 7C uptake from 0.620 to 0.648 mol/s. These are model comparisons on the specified inlet basis.

The species film increases the liquid and vapor RMSE to 9.20 and 10.40 K, compared with 8.57 and 9.82 K for the reduced film. It increases each of the four upper 7C liquid temperature errors from the reduced film's 16.83–25.12 K range to 17.78–25.79 K. The capture improvement in 7C accompanies increased absorption lower in the bed and a warmer calculated profile. The thermal discrepancy persists across the closures, so the comparison leaves its cause open.

The joint mobility range is 86.05–89.23% capture in 3C and 71.62–74.39% in 7C. The 3.18 and 2.77 pp spans exceed the corresponding axial changes. The NCCC observations test physical agreement of the closure on the stated common basis. They do not identify individual ionic mobilities or remove uncertainty in the gas-flow basis.

## Axial resolution and solve checks

The 33→65 capture changes are within 0.01 pp for 1C–5C. In 6C and 7C the changes are +0.0104 and +0.0221 pp, respectively. At fixed 96 film cells a second axial refinement changes capture by +0.0026 pp in 6C and +0.0057 pp in 7C. Both cases show roughly a fourfold reduction in the capture change after halving the axial spacing. The largest 7C change in cumulative gas CO₂ removal within a single coarse cell occurs between 0.887 and 0.916 of the packing height, where the 65-node flux increases from 0.00059 to 0.00121 mol m⁻² s⁻¹. Its contribution is −0.0863 pp, partly offset by adjacent cells. The largest tap change over all seven 33→65 pairs is 0.036 K, and the 65→129 tap changes in 6C and 7C are at most 0.004 K.

The 20 species-resolved solves and six new reduced seeds passed the numerical and physical checks. The maximum scaled column residual is 7.53 × 10⁻⁸ against 10⁻⁷. The maximum of the scaled omitted film balance, charge, current, and water-inclusive elemental flux defects is 4.23 × 10⁻⁸ against 10⁻⁶. The campaign used 1.56 CPU-hours. The retained-profile and transport checks passed 15 tests and the pinned Engine integration check passed.

To replay the additional axial checks from the archive checkout (`archive/species_film/issue127-pre-cleanup`), use `column_nccc.py refine <case-directory> ...` after preparing the regular requests, then run the new 129-node requests with `column_nccc.py run`. Species attempts are stored as losslessly compressed JSON. The reduced seed files are plain JSON for the column initializer.
