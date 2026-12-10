# Finite liquid heat resistance in the NCCC MEA absorber

## Seven-case species-film comparison

Finite liquid resistance lowers pooled liquid-tap RMSE from 9.20 to 8.12 K and gas-tap RMSE from 10.40 to 9.55 K. It increases predicted capture in all seven cases and raises capture MAE from 3.34 to 4.46 percentage points. Each RMSE weights the same 35 temperatures equally. Capture MAE gives each case equal weight.

| Case | Measured capture (%) | Isothermal capture (%) | Finite capture (%) | Liquid tap RMSE, isothermal / finite (K) | Gas tap RMSE, isothermal / finite (K) |
|---|---:|---:|---:|---:|---:|
| 1C | 97.1 | 97.77 | 98.28 | 4.53 / 3.81 | 6.55 / 6.16 |
| 2C | 92.3 | 93.84 | 94.78 | 4.47 / 3.77 | 6.36 / 5.96 |
| 3C | 89.5 | 88.49 | 90.37 | 4.69 / 3.80 | 7.02 / 6.57 |
| 4C | 88.9 | 89.57 | 91.64 | 8.36 / 7.47 | 10.33 / 9.65 |
| 5C | 86.4 | 90.65 | 92.61 | 8.66 / 7.75 | 10.11 / 9.41 |
| 6C | 60.2 | 72.67 | 73.99 | 6.36 / 5.61 | 7.04 / 6.31 |
| 7C | 76.4 | 73.66 | 80.34 | 18.56 / 16.46 | 19.12 / 17.34 |

[Archived figure](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue105_htc_7case/profiles.png)

Peak temperatures are given in °C at the indicated height in metres. All water-flux reversals below run from evaporation to condensation. The isothermal interface temperature jump is zero.

| Case | Liquid peak, isothermal / finite | Gas peak, isothermal / finite | Water reversal, isothermal / finite (m) | Finite interface minus bulk liquid (K) |
|---|---|---|---:|---:|
| 1C | 74.50 at 5.49 / 73.36 at 4.41 | 74.50 at 5.49 / 73.36 at 4.67 | 5.59 / 4.61 | -3.58 to +7.24 |
| 2C | 74.50 at 5.49 / 73.18 at 4.41 | 74.49 at 5.65 / 73.19 at 4.67 | 5.65 / 4.72 | -3.47 to +7.84 |
| 3C | 77.07 at 5.49 / 75.66 at 4.67 | 77.04 at 5.65 / 75.66 at 4.90 | 5.61 / 4.78 | -3.72 to +7.84 |
| 4C | 79.42 at 5.65 / 78.18 at 4.67 | 79.37 at 5.65 / 78.18 at 4.90 | 5.65 / 4.86 | -4.00 to +8.24 |
| 5C | 74.43 at 5.49 / 73.28 at 4.67 | 74.40 at 5.49 / 73.28 at 4.67 | 5.53 / 4.75 | -3.16 to +6.47 |
| 6C | 71.15 at 5.57 / 69.28 at 4.79 | 71.09 at 5.57 / 69.32 at 5.01 | 5.60 / 4.98 | -2.24 to +7.74 |
| 7C | 77.14 at 5.12 / 74.97 at 4.15 | 77.11 at 5.22 / 74.99 at 4.28 | 5.18 / 4.26 | -4.05 to +3.73 |

Numerical checks below give the isothermal value followed by the finite value. The terminal material defect is the larger absolute CO₂ or H₂O gap. The film element defect is the maximum over all axial nodes and conserved elements, normalized by the film transport scale. [All individual signed terminal defects, scaled residuals, axial extrema and heat terms](summary.csv) · [Signed errors at all measured taps](tap_errors.csv).

| Case | Scaled residual | Terminal material (mol/s) | Terminal energy (W) | Interface energy (W/m²) | Scaled film element defect |
|---|---:|---:|---:|---:|---:|
| 1C | 9.0e-08 / 4.3e-08 | 4.4e-16 / 4.4e-16 | 5.9e-09 / 1.3e-08 | 4.4e-11 / 3.2e-11 | 3.1e-09 / 4.5e-09 |
| 2C | 3.5e-08 / 2.5e-08 | 1.0e-14 / 9.3e-15 | 6.2e-09 / 3.4e-09 | 5.8e-11 / 2.6e-10 | 2.3e-09 / 2.8e-09 |
| 3C | 5.2e-08 / 6.2e-08 | 6.7e-16 / 2.9e-15 | 7.2e-09 / 5.5e-09 | 4.4e-11 / 3.5e-11 | 3.5e-08 / 3.5e-08 |
| 4C | 1.5e-08 / 2.8e-08 | 5.8e-15 / 5.8e-15 | 2.0e-09 / 8.1e-09 | 2.9e-11 / 2.8e-11 | 2.5e-09 / 2.2e-09 |
| 5C | 1.1e-08 / 1.2e-08 | 3.3e-16 / 1.1e-16 | 5.2e-09 / 1.9e-08 | 1.5e-11 / 3.0e-11 | 4.2e-09 / 2.5e-09 |
| 6C | 2.4e-08 / 9.9e-09 | 4.4e-15 / 4.4e-16 | 4.0e-09 / 1.3e-08 | 1.5e-11 / 2.9e-11 | 3.2e-09 / 2.8e-09 |
| 7C | 3.0e-08 / 1.9e-08 | 3.6e-15 / 2.0e-15 | 2.8e-09 / 1.8e-08 | 2.2e-08 / 1.4e-10 | 2.5e-09 / 2.4e-09 |

## Case 7C thermal front

Morgan measured 58.2 °C at 3.6 m. At 65 axial nodes the upgraded reduced film predicts 73.78 °C there, and the 96-cell species film predicts 74.67 °C. Both place the hottest sampled tap at 3.6 m. Refining from 33 nodes changes that prediction by 0.025 K in the reduced film and 0.019 K in the species film. On either grid the conductivity upgrade changes it by at most 0.04 K. The 65-node species-film coefficient rises from 668–759 to 684–777 W/(m² K). Evaluating species-film transport, reaction and liquid properties at the interface temperature moves the 3.6 m prediction to 74.74 °C and raises capture by 0.16 percentage points.

Each pair below gives the 33-node value followed by the 65-node value. Peak locations identify the hottest grid point.

| Film | Conductivity | Capture (%) | Peak (°C) | Peak height (m) | Water reversal (m) | 3.6 m liquid error (K) |
|---|---|---:|---:|---:|---:|---:|
| Reduced | Ambient Filippov | 77.69 / 77.72 | 73.98 / 73.96 | 3.87 / 4.01 | 4.17 / 4.15 | 15.57 / 15.54 |
| Reduced | Temperature and loading dependent | 77.55 / 77.58 | 74.03 / 74.02 | 3.87 / 4.01 | 4.18 / 4.17 | 15.60 / 15.58 |
| Species | Ambient Filippov | 80.43 / 80.46 | 74.96 / 74.92 | 4.15 / 4.01 | 4.24 / 4.24 | 16.46 / 16.44 |
| Species | Temperature and loading dependent | 80.31 / 80.34 | 75.02 / 74.97 | 4.15 / 4.15 | 4.26 / 4.26 | 16.49 / 16.47 |

At 3.6 m the upgraded species model still evaporates water. Above its 4.26 m flux reversal the gas recondenses water, releasing 137 kW against 19 kW from CO₂ uptake in that section. This heat is returned in the descending solvent. The isothermal-interface species control reverses water transfer at 5.18 m. The finite resistance moves this return of heat down the bed, while the temperature bulge remains larger than measured.

| 65-node 7C model | Signed liquid errors at 0, 1.2, 2.4, 3.6, 4.8 m (K) | Signed gas errors at the same taps (K) |
|---|---|---|
| Isothermal species film | −0.80, +19.07, +19.42, +17.78, +25.79 | −11.60, +18.66, +19.24, +17.68, +25.73 |
| Finite reduced film | −0.15, +16.67, +17.09, +15.58, +19.19 | −11.60, +15.76, +16.66, +15.36, +21.21 |
| Finite species film | +0.19, +17.54, +18.05, +16.47, +21.19 | −11.60, +16.60, +17.62, +16.26, +22.76 |
| Species film evaluated at interface temperature | +0.24, +17.65, +18.15, +16.54, +20.87 | −11.60, +16.71, +17.73, +16.33, +22.59 |

The 33-node reduced-film perturbations isolate which physical changes can move the predicted thermal front. Each uses the same wet feeds and full finite liquid heat resistance.

| Perturbation | Capture (%) | Liquid error at 3.6 m (K) | Water reversal (m) | Condensation heat (kW) |
|---|---:|---:|---:|---:|
| Upgraded reference | 77.55 | +15.60 | 4.18 | 129.4 |
| Half liquid coefficient | 83.05 | +12.69 | 3.43 | 105.9 |
| Double liquid coefficient | 74.21 | +16.24 | 4.67 | 141.8 |
| Wall cooling, 9.39 kW | 83.79 | +12.96 | 3.54 | 107.8 |
| Half gas coefficient | 78.07 | +15.48 | 4.14 | 128.0 |
| Half effective contact area | 71.82 | -1.34 | 2.09 | 55.3 |
| CO₂ absorption 10 kJ/mol less exothermic | 81.97 | +14.16 | 3.72 | 116.4 |

Halving area moves the water reversal from 4.18 to 2.09 m and reduces condensation heat from 129 to 55 kW. This is sufficient to remove the 3.6 m hot bias in the reduced model. It also lowers capture to 71.82% against 76.4% measured and leaves 1.2 m and 2.4 m hot by 10.87 and 7.41 K. The experiment does not establish the effective contact area. The one-factor perturbations constrain possible explanations for the disparity without identifying a measured cause.

The 65-node species-film calculation confirms the area response. Halving effective area lowers the 3.6 m tap from 74.67 to 58.37 °C, moves the water reversal from 4.26 to 2.25 m, and reduces condensation heat from 137 to 66 kW. Capture moves from 80.34% to 75.89% against 76.4% measured. The liquid tap errors become −0.06, +12.46, +9.69, +0.17 and −1.37 K. These data single out effective area as an influential model input while leaving the physical origin of the lower-bed discrepancy open.

### Hot and cool starts

The 33-node reduced-film solve started with both phase temperatures near the measured profile and returned the same full-resistance result as the hot start. The 65-node species film was also followed from a cool, internally balanced solution. At half area its 3.6 m tap was 58.37 °C. At area fractions 0.625, 0.75, 0.875 and 1.0 it moved through 66.97, 72.40, 73.99 and 74.67 °C. The full-area result returned 80.34% capture with the same gas and liquid temperature profiles as the hot start to much better than 0.01 K. This continuation found one full-area endpoint. Other branches remain possible.

Two direct 65-node cold starts missed the full-area equations. Replacing just the hot phase temperatures with measured-tap temperatures left hot film and flux states, and the solver proposed nonfinite mole fractions. A direct full-area step from the equilibrated half-area profile also produced nonfinite trial equations. The last saved scaled residuals were `1.39e5` and `1.12e6` against `1e-7`. The smaller area increments above converged on the same meshes and final equations. Both interrupted profiles and their logs are archived in [the attempt ledger](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue105_htc_7case/interrupted/summary.csv).

## Comparison basis

The comparison uses Fit A, the corrected published wet NCCC feeds, the solved-state liquid density, the existing packing and the frozen species-film rate multiplier of 0.5902. The column balances use trapezoidal integration. Each species film has 96 cells. Cases 1C–5C use 33 axial nodes and 6C–7C use 65. Both simulated temperatures are compared with the same five Morgan Table C2 readings per case. Reported peak positions are nodal maxima above the gas inlet. Water zeroes are linearly interpolated from evaporation to condensation.

Positive CO₂ and H₂O fluxes point from gas to liquid. The two streams exchange one total energy flux per wetted area, using native vapor partial enthalpies at bulk gas conditions and native reactive liquid apparent-feed partial enthalpies at bulk liquid conditions.

```text
Q = h_G (T_G − T_i) + Σ J_i h̄_G,i
T_i = T_L + r (Q − Σ J_i h̄_L,i) / h_L
h_L = k_L √[k_th (∂H_L/∂T)_P,F / (V̇_L D_L)]
```

The volumetric heat capacity is the native heat-capacity rate divided by the solved-state liquid volume flow. The same bulk CO₂ diffusivity and unenhanced mass-transfer coefficient used together in the packing correlation set the Higbie exposure time for both film models. The species transport equations retain their own Luo diffusivity for the species-film thickness. With resistance multiplier `r = 0`, the default graph evaluates the existing isothermal interface equations. At `r = 1`, liquid and gas sensible heat fluxes may differ by the sum of the CO₂ and water enthalpy-of-transfer terms. The liquid heat transfer coefficient has units of W/(m² K).

The upgraded comparison uses bulk liquid temperature for liquid film transport and reaction, and the calculated interface temperature for surface CO₂ and water equilibrium. The species CO₂ fugacity uses the same neutral surface composition at the new temperature. Water retains the production apparent bulk loading. The separate Case 7C interface-temperature probe evaluates the whole species film uniformly at the interface temperature, including diffusivity, liquid transfer, free-ion equilibrium, concentrations and reaction rates. The apparent liquid feed is re-equilibrated at that temperature before referencing activities. Both variants retain the original film meshes, specified with the same reduced-column seed. This tests a uniform-temperature approximation to the film. Neither variant resolves a film energy profile.

The one-factor 7C probes use the upgraded conductivity at full resistance. The wall probe removes heat from the liquid at `U π D (T_L − T_ambient)` per unit height, with `U = 20 W/(m² K)`, `D = 0.641 m` and `T_ambient = 298.15 K`. The wall diameter is used only for the perimeter. All cases use the original column flow area. Halving effective contact area multiplies the CO₂, water and energy source terms in both streams by 0.5 while retaining the hydraulic pressure gradient and local transfer laws. The heat-of-absorption probe adds 10 kJ/mol to the apparent liquid CO₂ enthalpy with a corresponding shift of the liquid enthalpy balance and interface partial enthalpy. These are imposed sensitivities. Morgan's tap measurements provide no independent measurement of active contact area, wall coefficient or absorption enthalpy.

### Conductivity data and bounds

Example 6 reports platinum-wire conductivity measurements averaged over at least three repeats for 5 M MEA. Table 5 provides three temperatures and three CO₂ loadings. Entries below are W/(m·K). Table 3 gives the unloaded density of 1.009 kg/L at 30 °C, corresponding to a nominal 0.303 CO₂-free MEA mass fraction for the stated 5 mol/L concentration. [US 2026/0091345 A1, Tables 3 and 5](https://patents.google.com/patent/US20260091345A1/en)

| CO₂ loading (mol/mol MEA) | 30 °C | 40 °C | 50 °C |
| ---: | ---: | ---: | ---: |
| 0 | 0.46657 | 0.47486 | 0.48163 |
| 0.24 | 0.45472 | 0.45913 | 0.45836 |
| 0.37 | 0.48353 | 0.48629 | 0.48680 |

The correlation interpolates these measurements bilinearly. Temperatures and loadings outside this rectangle use the nearest edge value. The small difference between the actual CO₂-free solvent mass fraction and the reference fraction enters as the difference in their ambient Filippov conductivities. Ghasem et al. quote 0.30 W/(m·K) for pure MEA at 25 °C in §3.2 and measure 0.6015 W/(m·K) for water at 295 K in Table 2. Equation 1 gives the Filippov mixing coefficient 0.72. The ambient mass-fraction slope extends this binary unloaded reference to other solvent concentrations. The constant extension above 50 °C and above 0.37 mol/mol is an assumption. The table supplies neither hot loaded-solvent observations at the NCCC peak nor an experimental uncertainty for this extension. The earlier ambient closure is replayed on both grids for Case 7C. [Ghasem et al., Eq. 1 and Table 2](https://www.avantipublishers.com/index.php/jceru/article/download/884/535/1588)

The finite species runs cover 44.7–78.2 °C, 0.150–0.446 mol CO₂/mol MEA and a CO₂-free MEA mass fraction of 0.278–0.315. Across the seven native grids, 260 of 295 nodes exceed 50 °C and 102 exceed the loading limit of 0.37. The two counts overlap.

### Reproduction and records

From the repository root with `EPCSAFT_HSL_LIBRARY` set to the machine's MA57 library, run the setup script, restore the matched seeds, then run the comparison. The campaign reuses accepted endpoints. Move an attempt to an archive directory to repeat it.

```bash
bash scripts/setup_environment.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
d=analyses/nccc_validation/results/runs/issue105_htc_7case
bash "$d/campaign.sh"
```

The principal cost is repeated native property and derivative evaluation across the axial nodes and 96-cell species films. Reusing the verified isothermal profiles, starting from matched reduced solutions, and refining from the coarser accepted species profile avoid repeating expensive property sweeps. Each solve uses one thread, at most two campaign solves run concurrently, and the resumed process limits are 600 s at 33 nodes and 1,200 s at 65 nodes. A callback retains the last iterate. The interface energy residual is tested in W/m², film elemental conservation uses the production transport-scale normalization, and the terminal energy defect includes wall heat removal where that probe is active. Axial profiles, original cell and algebraic defects, seeds and solver logs are retained for diagnosis. The compressed numerical records used as hot-start inputs are verified against the retained SHA-256 digests. The prior 33-node finite reduced endpoint and 33-node species profile serve only as initial guesses on the pinned wheel.

Engine `38fba6d496b64f932c3235359f86fc4ffa7393cf`, wheel SHA-256 `9a87674e7e384c9320a3a021fee9c92f5593311d6382e9fbf96fa248c570def1`. HSL, a collection of Fortran codes for large-scale scientific computation. https://www.hsl.rl.ac.uk/

### Recovery and checks

The recovery compared SHA-256 digests before and after transfer from the interrupted checkout. From this directory, `sha256sum -c interrupted/recovered.sha256` checks all retained files in that transfer ledger. Six returned profiles passed the original endpoint checks. The five finite-resistance records for 1C–5C had shell exit code zero. The 1C worker stopped at its wall limit before returning a profile. For 2C–5C the callback stopped the solves with scaled residuals of 1.81–3.06 and interface heat defects of 1.16–2.45 kW/m². The 7C exit-one failures were missing prerequisite profiles. [Interrupted results and causes](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue105_htc_7case/interrupted/summary.csv).

The resumed solves start each species film on the same faces as its matched isothermal case. A converged reduced-film solution initializes the change in bulk variables when turning on resistance. The 33-node species endpoint provides the starting profile for 65-node 7C. The final residuals and film conservation checks use the full coupled graph. Each recovered reduced seed retains its source digest, native grid, states and physical input digests. Restoration checks the parameter arrays and the wheel identity before updating checkout-dependent paths.

All seven explicit zero-resistance baseline profiles reproduce every stored state of the ordinary isothermal species solution exactly. The reduced-model node test also compares omitted and explicit zero resistance. A feed-initialized finite reduced column solves the coupled mass, heat and loading equations at its inlet seed. The film reaction-off check uses the current single-point property callback for the independent fixed-composition tangent. [Pytest](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue105_htc_7case/tests.log) · [Reaction-off checks](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue105_htc_7case/check_film.log) · [Final Engine integration](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue105_htc_7case/engine.log).

The ordinary public configuration also completed 1C with finite resistance, first using the feed-initialized reduced film and then its accepted result as the normal species-film seed. Both returned physical and numerical acceptance on the pinned Engine. This smoke check lets the species model construct its faces from the finite reduced seed. The seven matched pairs above keep the faces fixed to the isothermal reduced reference. [Reduced public request and record](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue105_htc_7case/public_1C_reduced.json) · [Species public request and record](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue105_htc_7case/public_1C_species.json).

All 383 repository tests passed in two disjoint runs. The remaining 24 test files produced two warnings in the MEA parameter-domain check and the explicit legacy transport-domain recording test. [Remaining pytest suites](https://github.com/tannerpolley/MEA-Absorption-Column/blob/archive/nccc_validation/issue127-pre-cleanup/analyses/nccc_validation/results/runs/issue105_htc_7case/remaining_tests.log).
